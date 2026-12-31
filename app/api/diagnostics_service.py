"""Read saved validation diagnostics for the PredictX API. Uses no database.

Only the files named in RUNS, and the manifest next to each, are opened. The folder of
the logistic regression also holds test results. So folders are never listed here, and
provenance.open_run(), which fingerprints every file of a run, is not used.

Nothing is calculated. What was never saved for a model is reported as unavailable.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.api.metrics_service import MODEL_RUNS, PROJECT_ROOT
from app.api.schemas import (
    ApproachDiagnostics,
    DiagnosticsResponse,
    FeatureCoefficient,
    TrainingHistory,
)

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATASET_RUN = "20261225T212308_097985Z"  # The older dataset, of all three saved models.
UNUSABLE = "The saved validation diagnostics are missing, changed or invalid."

SAVED_FOR_EACH = ("confusion_matrix", "precision", "recall", "f1", "calibration")


@dataclass(frozen=True)
class Run:
    """The files to read from one run, and what its manifest must say about it."""

    folder: str
    run_id: str
    files: tuple[str, ...]
    manifest: dict[str, Any]
    configuration: dict[str, Any]


EVALUATION = Run(
    "evaluation",
    "20261227T154525_974875Z",
    ("validation_diagnostics.json",),
    manifest={"partition": "validation"},
    configuration={"evaluated_on": "validation"},
)
# Only what the model learned in training. Its results are in other files.
LOGISTIC = Run(
    *MODEL_RUNS["logistic_regression"],
    ("model_config.json",),
    manifest={},
    configuration={"trained_on": "train"},
)
PYTORCH = Run(
    *MODEL_RUNS["pytorch"],
    ("model_config.json", "training_history.json"),
    manifest={"test_set_used": False},
    configuration={"trained_on": "train", "stopped_on": "validation", "selected_on": "validation"},
)


class DiagnosticsDataError(Exception):
    """The saved diagnostics cannot be used. The message is safe to show to a client."""


def _require(found: dict[str, Any], expected: dict[str, Any], what: str) -> None:
    for name, value in expected.items():
        if name not in found or found[name] != value:
            raise ValueError(f"{what}: {name} is {found.get(name)!r}, not {value!r}")


def _read_run(run: Run) -> dict[str, Any]:
    """Return the content of a run's files by name, after checking all of them."""
    run_dir = ARTIFACTS_DIR / run.folder / run.run_id
    manifest = json.loads((run_dir / "manifest.json").read_bytes())
    ids = {"run_id": run.run_id, "dataset_run": DATASET_RUN}
    recorded = manifest["provenance"]
    what = f"manifest of {run.folder}"
    _require(manifest, {**ids, "complete": True, "error": None, **run.manifest}, what)
    _require(recorded["configuration"], {"dataset_run": DATASET_RUN, **run.configuration}, what)

    contents = {}
    for name in run.files:
        data = (run_dir / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != recorded["outputs"][name]:
            raise ValueError(f"{name} of {run.folder} was changed after it was saved")
        contents[name] = json.loads(data)
        _require(contents[name], ids, f"{name} of {run.folder}")
    return contents


def _build_response() -> DiagnosticsResponse:
    """Combine the three runs. Any missing or impossible value raises an error."""
    evaluation = _read_run(EVALUATION)["validation_diagnostics.json"]
    logistic = _read_run(LOGISTIC)["model_config.json"]
    pytorch = _read_run(PYTORCH)
    used = {f"{name}_run": MODEL_RUNS[name][1] for name in ("logistic_regression", "xgboost")}
    _require(evaluation, {"partition": "validation", **used}, "validation diagnostics")

    rows, saved = evaluation["rows"], evaluation["approaches"]
    approaches = []
    for name in (*MODEL_RUNS, "market_price"):
        if name == "pytorch":  # Day 9 examined the other approaches, before it existed.
            values = dict.fromkeys(SAVED_FOR_EACH)
            unavailable = [*SAVED_FOR_EACH, "feature_importance"]
        else:
            values = {key: saved[name][key] for key in SAVED_FOR_EACH}
            unavailable = []
            counts = values["confusion_matrix"].values(), [b["count"] for b in values["calibration"]]
            if any(sum(each) != rows for each in counts):
                raise ValueError(f"the diagnostics of {name} do not cover all {rows} markets")
        approaches.append(ApproachDiagnostics(name=name, unavailable=unavailable, **values))

    selected = pytorch["model_config.json"]["hidden_layers"]
    histories = pytorch["training_history.json"]["candidates"]
    history = next(each for each in histories if each["hidden_layers"] == selected)

    training_rows = logistic["training_rows"]
    return DiagnosticsResponse(
        partition=evaluation["partition"],
        dataset_run=DATASET_RUN,
        training_markets=training_rows,
        validation_markets=rows,
        validation_events=evaluation["events"],
        class_distribution=evaluation["class_distribution"],
        threshold=evaluation["threshold"],
        approaches=approaches,
        logistic_coefficients=[
            FeatureCoefficient(feature=name, coefficient=logistic["coefficients"][name])
            for name in logistic["features"]
        ],
        xgboost_importance=evaluation["xgboost_feature_importance"],
        pytorch_training=TrainingHistory.model_validate(history),
        caveats=[
            f"The saved models learned from {training_rows} markets of an older dataset, not "
            "from all markets in this API. These diagnostics describe only the "
            f"{rows} validation markets of that dataset.",
            "These are validation results, not final test results. XGBoost and PyTorch were "
            "selected on the same markets, so their results may be optimistically biased, by "
            "an unknown amount.",
            "Some calibration bins hold very few markets. Always read them with their count.",
            "Calibration, a confusion matrix and feature importance were never calculated for "
            "PyTorch.",
            "Coefficients belong to scaled features, and cannot be compared with XGBoost's "
            "gain. Neither shows that a feature causes an outcome.",
            "Validation predictions of single markets were not saved, so ROC curves cannot be "
            "drawn.",
        ],
        split_warning=evaluation["split_warning"],
    )


def get_diagnostics() -> DiagnosticsResponse:
    """Return the diagnostics, or raise if any saved file cannot be trusted."""
    try:
        return _build_response()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration) as exc:
        # The reason may contain local paths, so it goes to the log and not to the client.
        logger.error("Diagnostics are unavailable: %s: %s", type(exc).__name__, exc)
        raise DiagnosticsDataError(UNUSABLE) from exc
