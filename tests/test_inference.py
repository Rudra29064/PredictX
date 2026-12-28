"""Tests for predictions with saved models.

The first part uses made-up settings. The second part uses the real files in artifacts/,
which are not in Git, and is skipped where they are missing. Nothing is trained, and the
only partition opened is the training file of the older, 236-market dataset.
"""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from xgboost import DMatrix

from app import provenance
from app.features.build_features import validate_features
from app.models import inference as inf
from app.models import prepare_dataset as prep
from app.models.baseline import calculate_metrics
from tests.test_baseline import change_manifest, read
from tests.test_build_features import make_table

OLD_FEATURES = [
    "last_price", "price_change_24h", "rolling_mean_3", "rolling_mean_7", "rolling_std_3",
    "rolling_std_7", "price_points", "rolling_mean_7_missing", "rolling_std_7_missing",
]
OLD_MEDIANS = {"rolling_mean_7": 0.23285714285714285, "rolling_std_7": 0.008040818484754018}
MARKET = {
    "last_price": 0.42, "price_change_24h": -0.03, "rolling_mean_3": 0.44, "rolling_mean_7": 0.47,
    "rolling_std_3": 0.02, "rolling_std_7": 0.05, "price_points": 21,
}
YOUNG_MARKET = MARKET | {"rolling_mean_7": None, "rolling_std_7": math.nan, "price_points": 4}
NAMES = list(inf.SAVED_RUNS)


class FakeModel:
    """Remembers its input, and answers with a fixed probability."""

    def __init__(self, probability: float = 0.5) -> None:
        self.probability = probability

    def predict_proba(self, table: pd.DataFrame) -> np.ndarray:
        self.table = table
        return np.array([[1 - self.probability, self.probability]])


def make_saved(**changes: Any) -> inf.SavedModel:
    settings = {
        "name": "xgboost", "run_id": "r1", "dataset_run": "d1", "features": OLD_FEATURES,
        "imputation_values": OLD_MEDIANS, "threshold": 0.5, "model": FakeModel(),
    }
    return inf.SavedModel(**settings | changes)


# --- Preparing features, with made-up settings ---


def test_complete_market_is_passed_on_unscaled_and_in_the_saved_order():
    saved = make_saved()
    result = inf.predict(saved, MARKET)
    assert list(saved.model.table.columns) == OLD_FEATURES
    assert saved.model.table.iloc[0].tolist() == [*MARKET.values(), 0.0, 0.0]
    assert result.imputed_features == []


def test_order_comes_from_the_saved_settings_and_not_from_the_caller():
    saved = make_saved(features=OLD_FEATURES[::-1])
    for raw in (MARKET, dict(reversed(MARKET.items()))):
        table, _ = inf.prepare_features(saved, raw)
        assert list(table.columns) == OLD_FEATURES[::-1]
        assert table[list(MARKET)].iloc[0].to_dict() == MARKET


def test_missing_values_get_the_saved_medians_and_indicators():
    table, imputed = inf.prepare_features(make_saved(), YOUNG_MARKET)
    row = table.iloc[0].to_dict()
    assert row == YOUNG_MARKET | OLD_MEDIANS | {
        "rolling_mean_7_missing": 1.0, "rolling_std_7_missing": 1.0,
    }
    assert imputed == ["rolling_mean_7", "rolling_std_7"]


@pytest.mark.parametrize("nothing", [None, math.nan, np.nan, pd.NA])
def test_every_kind_of_missing_value_is_recognised(nothing):
    table, imputed = inf.prepare_features(make_saved(), MARKET | {"rolling_std_7": nothing})
    assert imputed == ["rolling_std_7"]
    assert table[["rolling_mean_7_missing", "rolling_std_7_missing"]].iloc[0].tolist() == [0, 1]


@pytest.mark.parametrize("name", [name for name in MARKET if name not in OLD_MEDIANS])
def test_missing_value_without_a_replacement_is_refused(name):
    with pytest.raises(inf.MissingFeatureError, match=f"{name}.*no replacement"):
        inf.predict(make_saved(), MARKET | {name: None})


@pytest.mark.parametrize("name", MARKET)
def test_feature_that_was_not_given_is_refused_even_if_it_could_be_replaced(name):
    raw = {key: value for key, value in MARKET.items() if key != name}
    with pytest.raises(inf.MissingFeatureError, match=f"needs these features.*{name}"):
        inf.predict(make_saved(), raw)


def test_the_same_code_serves_a_model_with_todays_12_features():
    """Its result must equal what the training pipeline would have prepared."""
    medians = {name: 0.1 * n for n, name in enumerate(prep.IMPUTED_COLUMNS, start=1)}
    raw = MARKET | dict.fromkeys(prep.IMPUTED_COLUMNS) | {"price_points": 1}
    saved = make_saved(features=prep.PREDICTORS, imputation_values=medians)
    table, imputed = inf.prepare_features(saved, raw)
    expected = prep.impute(pd.DataFrame([raw]).astype("float64"), medians)[prep.PREDICTORS]
    pd.testing.assert_frame_equal(table, expected.astype("float64"))
    assert imputed == prep.IMPUTED_COLUMNS


@pytest.mark.parametrize("bad", ["0.4", True, np.True_, [0.4], math.inf, -math.inf, 1.01, -1.01])
@pytest.mark.parametrize("name", ["last_price", "price_change_24h", "rolling_mean_7"])
def test_invalid_value_is_refused_and_named(name, bad):
    with pytest.raises(inf.InvalidFeatureValueError, match=f"^{name} must be"):
        inf.predict(make_saved(), MARKET | {name: bad})


@pytest.mark.parametrize("bad", [0, -1, 2.5, math.inf])
def test_price_points_must_be_a_whole_number_above_0(bad):
    with pytest.raises(inf.InvalidFeatureValueError, match="^price_points must be"):
        inf.predict(make_saved(), MARKET | {"price_points": bad})


def test_values_that_were_already_filled_in_are_refused():
    with pytest.raises(inf.InvalidFeatureValueError, match="before filling.*std_7_missing"):
        inf.predict(make_saved(), MARKET | {"rolling_std_7_missing": 1})


def test_other_entries_are_ignored_and_the_input_is_not_changed():
    raw = YOUNG_MARKET | {"market_id": "5", "price_history_days": 9.5, "yes_won": True}
    before = dict(raw)
    table, _ = inf.prepare_features(make_saved(), raw)
    assert list(table.columns) == OLD_FEATURES
    assert raw == before


def test_limits_are_the_same_as_in_the_feature_pipeline():
    assert list(inf.LIMITS) == prep.BASE_FEATURES
    for name, limits in inf.LIMITS.items():
        for limit, step in zip(limits, (-0.01, 0.01)):
            if math.isinf(limit):
                continue
            inf._check_value(name, limit)
            outside = limit + (round(step * 100) if name in inf.WHOLE_NUMBERS else step)
            with pytest.raises(inf.InvalidFeatureValueError):
                inf._check_value(name, outside)
            with pytest.raises(ValueError, match=f"{name} must be"):
                validate_features(make_table(**{name: outside}))


# --- The answer ---


@pytest.mark.parametrize(("threshold", "answer"), [(0.29, True), (0.3, True), (0.31, False)])
def test_threshold_comes_from_the_saved_settings(threshold, answer):
    result = inf.predict(make_saved(threshold=threshold, model=FakeModel(0.3)), MARKET)
    assert result == inf.Prediction("xgboost", "r1", 0.3, answer, threshold, [])


@pytest.mark.parametrize("probability", [math.nan, 1.5])
def test_impossible_probability_is_refused(probability):
    with pytest.raises(inf.InferenceError, match="not a probability"):
        inf.predict(make_saved(model=FakeModel(probability)), MARKET)


def test_inference_needs_no_web_framework_or_database():
    code = (
        "import sys, app.models.inference; "
        "print({'fastapi', 'starlette', 'sqlalchemy', 'sqlite3'} & sys.modules.keys())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=provenance.PROJECT_ROOT, capture_output=True, text=True,
        check=True,
    )
    assert result.stdout.strip() == "set()"


# --- The real saved models ---


@pytest.fixture(scope="module", params=NAMES)
def real(request: pytest.FixtureRequest) -> inf.SavedModel:
    if not inf.SAVED_RUNS[request.param].exists():
        pytest.skip("the saved models are not in Git")
    return inf.load_saved_model(request.param)


def test_real_settings_are_the_ones_from_the_older_dataset(real):
    assert real.run_id == inf.SAVED_RUNS[real.name].name
    assert real.dataset_run == "20261225T212308_097985Z"
    assert real.features == OLD_FEATURES
    assert real.raw_features == list(MARKET)
    assert real.imputation_values == OLD_MEDIANS
    assert real.threshold == 0.5


def calculate_by_hand(saved: inf.SavedModel, values: list[float]) -> float:
    """Repeat a model's calculation without the project's or the library's prediction code."""
    run_dir = inf.SAVED_RUNS[saved.name]
    if saved.name == "xgboost":
        row = DMatrix(np.array([values]), feature_names=OLD_FEATURES)
        return float(saved.model.get_booster().predict(row)[0])
    config = read(run_dir, "model_config.json")
    mean, scale = (
        np.array([config[key][name] for name in OLD_FEATURES])
        for key in ("training_mean", "training_scale")
    )
    numbers = (np.array(values) - mean) / scale
    if saved.name == "logistic_regression":
        weights = np.array([config["coefficients"][name] for name in OLD_FEATURES])
        logit = weights @ numbers + config["intercept"]
    else:
        state = torch.load(run_dir / "model.pt", weights_only=True)
        for layer in (0, 2, 4):
            weight, bias = (state[f"layers.{layer}.{part}"].numpy() for part in ("weight", "bias"))
            numbers = weight @ numbers + bias
            if layer < 4:
                numbers = np.maximum(numbers, 0)
        logit = numbers[0]
    return float(1 / (1 + np.exp(-logit)))


@pytest.mark.parametrize("raw", [MARKET, YOUNG_MARKET], ids=["complete", "young"])
def test_real_prediction_equals_a_calculation_by_hand(real, raw):
    values = [
        OLD_MEDIANS[name] if name in OLD_MEDIANS and pd.isna(value) else value
        for name, value in raw.items()
    ]
    values += [float(raw is YOUNG_MARKET)] * 2
    result = inf.predict(real, raw)
    assert result.probability_yes == pytest.approx(calculate_by_hand(real, values), abs=1e-6)
    assert result.predicted_yes is (result.probability_yes >= 0.5)
    assert result.imputed_features == (list(OLD_MEDIANS) if raw is YOUNG_MARKET else [])


def test_real_models_repeat_their_saved_training_results(real):
    """From raw features to probability, compared with what was recorded in training."""
    path = prep.DATASETS_DIR / real.dataset_run / "train.parquet"
    if not path.exists():
        pytest.skip("the older dataset is not in Git")
    train = pd.read_parquet(path)
    raw = train[list(MARKET)].astype(object)
    for name in OLD_MEDIANS:  # Undo the filling in, which predict() has to repeat.
        raw.loc[train[f"{name}_missing"] == 1, name] = None
    results = [inf.predict(real, row) for row in raw.to_dict("records")]
    assert sum(bool(result.imputed_features) for result in results) == 1

    probability = [result.probability_yes for result in results]
    if real.name == "logistic_regression":  # Its training results were not saved.
        expected = real.model.predict_proba(train[OLD_FEATURES])[:, 1]
        assert probability == pytest.approx(expected, abs=1e-12)
        return
    saved = read(inf.SAVED_RUNS[real.name], "candidates.json")
    key = "settings" if real.name == "xgboost" else "hidden_layers"
    chosen = next(each for each in saved["candidates"] if each[key] == saved["selected"])
    metrics = calculate_metrics(train["target"], probability)
    assert metrics == pytest.approx(chosen["training_metrics"], abs=1e-6)


# --- Saved models that do not fit ---


def copy_run(name: str, folder: Path) -> Path:
    """Copy a real run, without any test results, so that a test can damage the copy."""
    source = inf.SAVED_RUNS[name]
    if not source.exists():
        pytest.skip("the saved models are not in Git")
    copy = folder / source.name
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("test_metrics.json"))
    change_manifest(copy, lambda m: m["provenance"]["outputs"].pop("test_metrics.json", None))
    return copy


def change_settings(run_dir: Path, **changes: Any) -> None:
    """Change the settings, and give them a valid fingerprint again."""
    path = run_dir / "model_config.json"
    path.write_text(json.dumps(read(run_dir, path.name) | changes))
    new = provenance.fingerprint(path)
    change_manifest(run_dir, lambda m: m["provenance"]["outputs"].update({path.name: new}))


@pytest.mark.parametrize("name", NAMES)
def test_undamaged_copy_is_accepted(tmp_path, name):
    assert inf.load_saved_model(name, copy_run(name, tmp_path)).features == OLD_FEATURES


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("file", ["model", "model_config.json"])
def test_changed_file_is_refused(tmp_path, name, file):
    run_dir = copy_run(name, tmp_path)
    path = next(path for path in run_dir.iterdir() if file in (path.name, path.stem))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(inf.IncompatibleModelError, match="changed after it was saved"):
        inf.load_saved_model(name, run_dir)


@pytest.mark.parametrize("name", NAMES)
def test_settings_that_disagree_with_the_model_are_refused(tmp_path, name):
    run_dir = copy_run(name, tmp_path)
    swapped = [OLD_FEATURES[1], OLD_FEATURES[0], *OLD_FEATURES[2:]]
    change_settings(run_dir, features=swapped)
    with pytest.raises(inf.IncompatibleModelError, match="learned from|in another order"):
        inf.load_saved_model(name, run_dir)


@pytest.mark.parametrize("name", NAMES)
def test_settings_with_todays_12_features_do_not_fit_the_old_models(tmp_path, name):
    run_dir = copy_run(name, tmp_path)
    medians = dict.fromkeys(prep.IMPUTED_COLUMNS, 0.1)
    change_settings(run_dir, features=prep.PREDICTORS, imputation_values=medians)
    with pytest.raises(inf.IncompatibleModelError):
        inf.load_saved_model(name, run_dir)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"run_id": "another"}, "belong to run another"),
        ({"features": []}, "empty or has duplicates"),
        ({"features": [*OLD_FEATURES, "last_price"]}, "empty or has duplicates"),
        ({"features": [*OLD_FEATURES, "volume"]}, "does not know.*volume"),
        ({"imputation_values": {}}, "indicators do not match"),
        ({"imputation_values": OLD_MEDIANS | {"last_price": 0.2}}, "indicators do not match"),
        ({"imputation_values": OLD_MEDIANS | {"volume": 1.0}}, "features it does not use"),
        ({"imputation_values": OLD_MEDIANS | {"rolling_std_7": None}}, "not all finite"),
        ({"threshold": 1.5}, "threshold"),
        ({"threshold": "0.5"}, "threshold"),
    ],
)
def test_unusable_settings_are_refused(tmp_path, changes, message):
    run_dir = copy_run("xgboost", tmp_path)
    change_settings(run_dir, **changes)
    with pytest.raises(inf.IncompatibleModelError, match=message):
        inf.load_saved_model("xgboost", run_dir)


def test_settings_without_an_entry_or_a_fingerprint_are_refused(tmp_path):
    run_dir = copy_run("xgboost", tmp_path)
    config = read(run_dir, "model_config.json")
    del config["threshold"]
    (run_dir / "model_config.json").write_text(json.dumps(config))
    change_settings(run_dir)
    with pytest.raises(inf.IncompatibleModelError, match="does not record 'threshold'"):
        inf.load_saved_model("xgboost", run_dir)
    change_manifest(run_dir, lambda m: m["provenance"]["outputs"].pop("model_config.json"))
    with pytest.raises(inf.IncompatibleModelError, match="no fingerprint"):
        inf.load_saved_model("xgboost", run_dir)


def test_unknown_missing_and_mixed_up_models_are_refused(tmp_path):
    with pytest.raises(inf.IncompatibleModelError, match="unknown model 'forest'"):
        inf.load_saved_model("forest")
    with pytest.raises(inf.IncompatibleModelError, match="cannot use xgboost run nothing"):
        inf.load_saved_model("xgboost", tmp_path / "nothing")
    with pytest.raises(inf.IncompatibleModelError, match="no fingerprint for its model"):
        inf.load_saved_model("pytorch", copy_run("xgboost", tmp_path))
