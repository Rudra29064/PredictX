"""Predict with a saved model, using the settings that were saved with it.

The models in artifacts/ learned from different features than prepare_dataset.PREDICTORS
lists today. So nothing here depends on that list: feature names, their order, the
replacements for missing values and the threshold all come from the model's own
model_config.json.

    saved = load_saved_model("xgboost")
    result = predict(saved, {"last_price": 0.31, "price_change_24h": None, ...})

predict() takes the features of one market as app.features.build_features calculates them:
not scaled, and with None or NaN where a value could not be calculated. The caller never
fills in values or adds "_missing" indicators; that happens here, in the same way as in
prepare_dataset. Scaling happens inside the logistic regression pipeline and inside the
network, and XGBoost needs none.

This module trains nothing, writes nothing, and knows nothing about a web API or database.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd

from app.models import baseline, pytorch_model, xgboost_model
from app.models.baseline import BASELINE_DIR, CLASSES
from app.models.baseline import MODEL as LOGISTIC
from app.models.pytorch_model import PYTORCH, PYTORCH_DIR
from app.models.xgboost_model import XGBOOST, XGBOOST_DIR

# The runs to use unless another folder is given. All learned from the 236-market dataset.
SAVED_RUNS = {
    LOGISTIC: BASELINE_DIR / "20261225T215024_780040Z",
    XGBOOST: XGBOOST_DIR / "20261226T171911_146397Z",
    PYTORCH: PYTORCH_DIR / "20261227T165023_648449Z",
}
LOADERS = {
    LOGISTIC: baseline.load_model,
    XGBOOST: xgboost_model.load_model,
    PYTORCH: pytorch_model.load_model,
}

INDICATOR_SUFFIX = "_missing"

# The same limits as build_features.validate_features(), which checks whole tables.
LIMITS = {
    "last_price": (0, 1),
    "price_change_24h": (-1, 1),
    "rolling_mean_3": (0, 1),
    "rolling_mean_7": (0, 1),
    "rolling_std_3": (0, 1),
    "rolling_std_7": (0, 1),
    "price_points": (1, math.inf),
}
WHOLE_NUMBERS = {"price_points"}


class InferenceError(ValueError):
    """No prediction can be made. The subclasses say why."""


class IncompatibleModelError(InferenceError):
    """The saved model is missing, changed, or does not fit its settings or this code."""


class MissingFeatureError(InferenceError):
    """A feature was not given, or has no value and the model has no replacement for it."""


class InvalidFeatureValueError(InferenceError):
    """A feature has a value that cannot be right."""


@dataclass(frozen=True)
class SavedModel:
    """A loaded model, together with the settings that were saved with it."""

    name: str
    run_id: str
    dataset_run: str
    features: list[str]  # In the order in which the model learned them.
    imputation_values: dict[str, float]
    threshold: float
    model: Any

    @property
    def raw_features(self) -> list[str]:
        """The features that a caller must give: all except the indicators."""
        return [name for name in self.features if not name.endswith(INDICATOR_SUFFIX)]


@dataclass(frozen=True)
class Prediction:
    """The answer of one model for one market."""

    model_name: str
    run_id: str
    probability_yes: float
    predicted_yes: bool
    threshold: float
    imputed_features: list[str]  # Had no value, and got the training median.


# --- Loading ----------------------------------------------------------------


def _read_settings(run_dir: Path) -> dict[str, Any]:
    """Return a run's model_config.json, after checking what inference needs from it."""
    config = json.loads((run_dir / "model_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if "model_config.json" not in manifest["provenance"]["outputs"]:
        raise IncompatibleModelError("its settings have no fingerprint")
    if config["run_id"] != run_dir.name:
        raise IncompatibleModelError(f"its settings belong to run {config['run_id']}")

    features, medians = config["features"], config["imputation_values"]
    if not features or len(set(features)) != len(features):
        raise IncompatibleModelError("its feature list is empty or has duplicates")
    raw = {name for name in features if not name.endswith(INDICATOR_SUFFIX)}
    unknown = sorted(raw - LIMITS.keys())
    if unknown:
        raise IncompatibleModelError(f"this code does not know its features {unknown}")
    if not medians.keys() <= raw:
        raise IncompatibleModelError("it has replacement values for features it does not use")
    if set(features) - raw != {f"{name}{INDICATOR_SUFFIX}" for name in medians}:
        raise IncompatibleModelError("its indicators do not match its replacement values")
    if not all(_is_number(value) and math.isfinite(value) for value in medians.values()):
        raise IncompatibleModelError("its replacement values are not all finite numbers")
    if not _is_number(config["threshold"]) or not 0 <= config["threshold"] <= 1:
        raise IncompatibleModelError("its threshold is not a number from 0 to 1")
    return config


def _check_model(name: str, model: Any, features: list[str]) -> None:
    """Raise unless the model itself confirms the features, their order and the classes."""
    if name == PYTORCH:
        return  # pytorch_model.load_model() has compared them with the weights.
    if name == LOGISTIC:
        learned = list(model.feature_names_in_)
    else:
        learned = model.get_booster().feature_names
    if learned != features:
        raise IncompatibleModelError(f"it learned from {learned}, but its settings say {features}")
    if model.classes_.tolist() != CLASSES:
        raise IncompatibleModelError(f"it knows the classes {model.classes_.tolist()}")


def load_saved_model(name: str, run_dir: Path | None = None) -> SavedModel:
    """Load a model and its settings. Do this once, and use the result many times.

    The project's own loaders check the fingerprints and the library version first.
    """
    if name not in LOADERS:
        raise IncompatibleModelError(f"unknown model {name!r}; choose from {list(LOADERS)}")
    run_dir = run_dir or SAVED_RUNS[name]
    try:
        model = LOADERS[name](run_dir)
        config = _read_settings(run_dir)
        _check_model(name, model, config["features"])
        return SavedModel(
            name=name,
            run_id=config["run_id"],
            dataset_run=config["dataset_run"],
            features=config["features"],
            imputation_values=config["imputation_values"],
            threshold=config["threshold"],
            model=model,
        )
    except KeyError as error:
        raise IncompatibleModelError(f"{name} run {run_dir.name} does not record {error}") from error
    # RuntimeError is what PyTorch raises for weights that do not fit the network.
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError) as error:
        raise IncompatibleModelError(f"cannot use {name} run {run_dir.name}: {error}") from error


# --- Preparing the features -------------------------------------------------


def _is_number(value: Any) -> bool:
    """True for Python and NumPy numbers. True and False do not count."""
    return isinstance(value, Real) and not isinstance(value, bool)


def _has_no_value(value: Any) -> bool:
    return value is None or value is pd.NA or (_is_number(value) and math.isnan(value))


def _check_value(name: str, value: Any) -> float:
    """Return a value as a float, or raise if it cannot be right."""
    if not _is_number(value):
        raise InvalidFeatureValueError(f"{name} must be a number, not {value!r}")
    lowest, highest = LIMITS[name]
    if not math.isfinite(value) or not lowest <= value <= highest:
        raise InvalidFeatureValueError(
            f"{name} must be finite and from {lowest} to {highest}, not {value}"
        )
    if name in WHOLE_NUMBERS and value != int(value):
        raise InvalidFeatureValueError(f"{name} must be a whole number, not {value}")
    return float(value)


def prepare_features(
    saved: SavedModel, raw: Mapping[str, Any]
) -> tuple[pd.DataFrame, list[str]]:
    """Return the model's input as a table with one row, and the features it filled in.

    Other entries in raw, such as market_id or features of newer models, are ignored.
    """
    indicators = sorted(name for name in raw if name.endswith(INDICATOR_SUFFIX))
    if indicators:  # Then the values may be filled in already, which would go unnoticed.
        raise InvalidFeatureValueError(
            f"give features as they were before filling in missing values, without {indicators}"
        )
    absent = [name for name in saved.raw_features if name not in raw]
    if absent:
        raise MissingFeatureError(f"{saved.name} needs these features: {absent}")

    empty = [name for name in saved.raw_features if _has_no_value(raw[name])]
    impossible = [name for name in empty if name not in saved.imputation_values]
    if impossible:
        raise MissingFeatureError(
            f"{impossible} have no value, and {saved.name} run {saved.run_id} "
            "has no replacement for them"
        )
    row: dict[str, float] = {}
    for name in saved.raw_features:
        missing = name in empty
        row[name] = saved.imputation_values[name] if missing else _check_value(name, raw[name])
        if name in saved.imputation_values:
            row[f"{name}{INDICATOR_SUFFIX}"] = float(missing)
    return pd.DataFrame([row], columns=saved.features, dtype="float64"), empty


# --- Predicting -------------------------------------------------------------


def predict(saved: SavedModel, raw: Mapping[str, Any]) -> Prediction:
    """Return the model's probability of YES for one market, and its answer."""
    table, imputed = prepare_features(saved, raw)
    if saved.name == PYTORCH:
        probability = float(pytorch_model.predict_yes(saved.model, table)[0])
    else:  # baseline.predict_yes() always selects today's PREDICTORS, so it does not fit here.
        probability = float(saved.model.predict_proba(table)[0, 1])
    if not 0 <= probability <= 1:  # Also catches NaN.
        raise InferenceError(f"{saved.name} gave {probability}, which is not a probability")
    return Prediction(
        model_name=saved.name,
        run_id=saved.run_id,
        probability_yes=probability,
        predicted_yes=probability >= saved.threshold,
        threshold=saved.threshold,
        imputed_features=imputed,
    )
