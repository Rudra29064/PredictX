"""Look closely at how the saved models behave on the validation markets.

Nothing is trained, tuned or selected here. Two saved models and the market price are
scored on the same rows, and the results go to a new folder every time:

    artifacts/evaluation/<run_id>/
        validation_diagnostics.json  every number that is printed
        manifest.json                written last: inputs, code, versions, fingerprints

The only partition that is opened is validation.parquet. The training and test files are
not even fingerprinted, which is why this does not use provenance.open_run() for the
dataset. load_model() does fingerprint every file in a model's folder. For the baseline
that includes test_metrics.json, whose bytes are hashed but never parsed.

Run from the project root. The runs are fixed, so there are no options:

    .\\.venv\\Scripts\\python.exe -m scripts.evaluate_validation
"""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

from app import provenance
from app.models import baseline, xgboost_model
from app.models.baseline import BASELINE_DIR, CLASSES, MARKET, MODEL, PRICE, THRESHOLD, ModelError
from app.models.prepare_dataset import DATASETS_DIR, PREDICTORS, SPLIT_WARNING, TARGET
from app.models.xgboost_model import XGBOOST, XGBOOST_DIR

EVALUATION_DIR = provenance.PROJECT_ROOT / "artifacts" / "evaluation"

DATASET_RUN = "20261225T212308_097985Z"
LOGISTIC_RUN = "20261225T215024_780040Z"
XGBOOST_RUN = "20261226T171911_146397Z"

# Each bin includes its lower limit. Only the last one also includes its upper limit, 1.
BIN_LIMITS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

WARNING = (
    "VALIDATION RESULTS, not final test results. XGBoost was selected on these same rows, "
    "so its scores are slightly too good. The sample is small."
)


# --- Diagnostics ------------------------------------------------------------


def classification_report(target: pd.Series, probability: np.ndarray) -> dict[str, Any]:
    """Count right and wrong answers, where YES means a probability of THRESHOLD or more.

    A ratio is None, not 0, if there is nothing to divide by: a model that never says YES
    has no precision.
    """
    answer = (probability >= THRESHOLD).astype(int)
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(target, answer, labels=CLASSES).ravel())

    def ratio(part: int, whole: int) -> float | None:
        return part / whole if whole else None

    return {
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def summarise_probabilities(probability: np.ndarray) -> dict[str, float | int]:
    """Describe the range of a model's probabilities of YES."""
    return {
        "minimum": float(probability.min()),
        "maximum": float(probability.max()),
        "mean": float(probability.mean()),
        "median": float(np.median(probability)),
        "at_or_above_threshold": int((probability >= THRESHOLD).sum()),
    }


def calibration_table(target: pd.Series, probability: np.ndarray) -> list[dict[str, Any]]:
    """Compare predicted probabilities with what happened, in five equal bins."""
    truth = np.asarray(target)
    positions = np.digitize(probability, BIN_LIMITS[1:-1])  # 0 for the first bin, 4 for the last.
    table = []
    for position, (lower, upper) in enumerate(zip(BIN_LIMITS, BIN_LIMITS[1:])):
        inside = positions == position
        count = int(inside.sum())
        table.append(
            {
                "lower": lower,
                "upper": upper,
                "count": count,
                "yes": int(truth[inside].sum()),
                "average_probability": float(probability[inside].mean()) if count else None,
                "actual_yes_frequency": float(truth[inside].mean()) if count else None,
            }
        )
    return table


def feature_importance(model: XGBClassifier) -> list[dict[str, Any]]:
    """Return the average gain and number of splits per feature, the highest gain first.

    The names come from the model itself. XGBoost leaves unused features out of its
    scores; here they are listed with 0 splits and no gain.
    """
    booster = model.get_booster()
    names = booster.feature_names
    if names is None or sorted(names) != sorted(PREDICTORS):
        raise ModelError(f"the model was trained on other features than expected: {names}")
    gain = booster.get_score(importance_type="gain")
    splits = booster.get_score(importance_type="weight")
    table = [
        {"feature": name, "average_gain": gain.get(name), "splits": int(splits.get(name, 0))}
        for name in names
    ]
    return sorted(table, key=lambda row: (-(row["average_gain"] or 0), row["feature"]))


def diagnose(target: pd.Series, probability: Any) -> dict[str, Any]:
    """Return every diagnostic for one approach."""
    metrics = baseline.calculate_metrics(target, probability)  # Also checks the values.
    probability = np.asarray(probability, dtype="float64")
    return {
        "metrics": metrics,
        **classification_report(target, probability),
        "probabilities": summarise_probabilities(probability),
        "calibration": calibration_table(target, probability),
    }


# --- Loading ----------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_validation(dataset_dir: Path) -> pd.DataFrame:
    """Return the validation rows, after checking them. No other partition is opened."""
    manifest = _read_json(dataset_dir / "manifest.json")
    if manifest.get("run_id") != dataset_dir.name:
        raise ModelError(f"{dataset_dir} contains dataset run {manifest.get('run_id')}")
    if manifest.get("complete") is not True or manifest.get("error") is not None:
        raise ModelError(f"dataset {dataset_dir.name} is incomplete or failed")
    if manifest.get("predictors") != PREDICTORS or manifest.get("target") != TARGET:
        raise ModelError(f"dataset {dataset_dir.name} has other predictors than this code expects")
    name = "validation.parquet"
    if provenance.fingerprint(dataset_dir / name) != manifest["provenance"]["outputs"].get(name):
        raise ModelError(f"{name} was changed after it was saved")
    return baseline.load_partition(dataset_dir, manifest, "validation")


def check_model_run(run_dir: Path, dataset_dir: Path) -> dict[str, Any]:
    """Return a model's manifest, if its run ID, dataset and validation file are right."""
    manifest = _read_json(run_dir / "manifest.json")
    if manifest.get("run_id") != run_dir.name:
        raise ModelError(f"{run_dir} contains run {manifest.get('run_id')}")
    if manifest.get("dataset_run") != dataset_dir.name:
        raise ModelError(
            f"run {run_dir.name} used dataset {manifest.get('dataset_run')}, "
            f"not {dataset_dir.name}"
        )
    expected = provenance.fingerprint_inputs([dataset_dir / "validation.parquet"])
    if not expected.items() <= manifest["provenance"]["inputs"].items():
        raise ModelError(f"run {run_dir.name} used another validation.parquet")
    return manifest


def check_repeats(approaches: dict[str, Any], saved: dict[str, Any]) -> None:
    """Raise unless every approach still gives the results saved on Day 8."""
    for name, result in approaches.items():
        outcome = xgboost_model.compare(result["metrics"], saved["metrics"][name])
        if set(outcome.values()) - {"tie", "undefined"}:
            raise ModelError(f"{name} does not repeat its saved validation results")


# --- Running ----------------------------------------------------------------


def _record_this_script(recorded: dict[str, Any]) -> None:
    """Add this file and the model code, which provenance does not cover."""
    xgboost_model._record_modules(recorded)
    path = Path(__file__).resolve()
    recorded["inputs"] |= provenance.fingerprint_inputs([path])
    git = recorded["git"]
    if git["commit"] is None:
        return
    try:
        changes = provenance._git(provenance.PROJECT_ROOT, "status", "--porcelain", "--", str(path))
        git["evaluation_code_matches_commit"] = not changes
    except (OSError, subprocess.SubprocessError):
        git["evaluation_code_matches_commit"] = None  # Unknown.
    git["code_matches_commit"] = (
        git["code_matches_commit"] and git["evaluation_code_matches_commit"] is True
    )


def run_evaluation(
    dataset_dir: Path = DATASETS_DIR / DATASET_RUN,
    logistic_dir: Path = BASELINE_DIR / LOGISTIC_RUN,
    xgboost_dir: Path = XGBOOST_DIR / XGBOOST_RUN,
    evaluation_dir: Path = EVALUATION_DIR,
) -> Path:
    """Diagnose the saved models on validation, and return the new folder."""
    started = datetime.now(timezone.utc)
    validation = load_validation(dataset_dir)
    check_model_run(logistic_dir, dataset_dir)
    selection = check_model_run(xgboost_dir, dataset_dir)
    if selection.get("baseline_run") != logistic_dir.name:
        raise ModelError(f"XGBoost was compared with baseline {selection.get('baseline_run')}")
    logistic = baseline.load_model(logistic_dir)
    boosted = xgboost_model.load_model(xgboost_dir)

    recorded = provenance.start_provenance(
        {
            "dataset_run": dataset_dir.name,
            "logistic_regression_run": logistic_dir.name,
            "xgboost_run": xgboost_dir.name,
            "evaluated_on": "validation",
            "threshold": THRESHOLD,
            "bin_limits": BIN_LIMITS,
        },
        random_seed=None,
    )
    recorded["inputs"] = provenance.fingerprint_inputs(
        [
            dataset_dir / "validation.parquet", dataset_dir / "manifest.json",
            logistic_dir / "model.joblib", logistic_dir / "manifest.json",
            xgboost_dir / "model.json", xgboost_dir / "validation_metrics.json",
            xgboost_dir / "manifest.json",
        ]
    )
    _record_this_script(recorded)

    target = validation[TARGET]
    approaches = {
        XGBOOST: diagnose(target, baseline.predict_yes(boosted, validation)),
        MODEL: diagnose(target, baseline.predict_yes(logistic, validation)),
        MARKET: diagnose(target, validation[PRICE]),
    }
    check_repeats(approaches, _read_json(xgboost_dir / "validation_metrics.json"))

    yes = int(target.sum())
    details = {
        "run_id": provenance.new_run_id(started),
        "created_at": started.isoformat(),
        "dataset_run": dataset_dir.name,
        "logistic_regression_run": logistic_dir.name,
        "xgboost_run": xgboost_dir.name,
        "partition": "validation",
        "warning": WARNING,
    }
    report = {
        **details,
        "split_warning": SPLIT_WARNING,
        "threshold": THRESHOLD,
        "rows": len(validation),
        "events": int(validation["event_id"].nunique()),
        "class_distribution": {"no": len(validation) - yes, "yes": yes},
        "always_no_accuracy": (len(validation) - yes) / len(validation),
        "approaches": approaches,
        "xgboost_feature_importance": feature_importance(boosted),
    }
    run_dir = provenance.create_run_dir(evaluation_dir, details["run_id"])
    baseline._save_strict_json(report, run_dir / "validation_diagnostics.json")
    xgboost_model._save_manifest(run_dir, details, recorded)
    return run_dir


# --- Printing ---------------------------------------------------------------


def _number(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return str(value) if isinstance(value, int) else f"{value:.4f}"


def _print_row(label: str, values: list[float | int | None]) -> None:
    print(f"{label:<22}" + "".join(f"{_number(value):>21}" for value in values))


def print_report(report: dict[str, Any]) -> None:
    """Print a readable comparison."""
    counts, results = report["class_distribution"], list(report["approaches"].values())
    print(f"\n{report['warning']}")
    print(
        f"{report['rows']} markets from {report['events']} events, {counts['yes']} YES and "
        f"{counts['no']} NO. Threshold {report['threshold']}."
    )
    print(f"\n{'':<22}" + "".join(f"{name:>21}" for name in report["approaches"]))
    for name, label in (
        ("tn", "NO, said NO (TN)"), ("fp", "NO, said YES (FP)"),
        ("fn", "YES, said NO (FN)"), ("tp", "YES, said YES (TP)"),
    ):
        _print_row(label, [result["confusion_matrix"][name] for result in results])
    _print_row("accuracy", [result["metrics"]["accuracy"] for result in results])
    for name in ("precision", "recall", "f1"):
        _print_row(name, [result[name] for result in results])
    for name in ("brier_score", "log_loss", "roc_auc"):
        _print_row(name, [result["metrics"][name] for result in results])
    print(f"Accuracy of always answering NO: {report['always_no_accuracy']:.4f}")

    print("\nProbabilities of YES")
    for name in results[0]["probabilities"]:
        _print_row(name.replace("_", " "), [result["probabilities"][name] for result in results])

    print("\nCalibration: average probability, and how often YES really happened")
    for approach, result in report["approaches"].items():
        print(f"{approach}\n  {'bin':<12}{'markets':>8}{'predicted':>11}{'actual':>9}")
        for row in result["calibration"]:
            limits = f"{row['lower']:.1f} to {row['upper']:.1f}"
            predicted, actual = row["average_probability"], row["actual_yes_frequency"]
            print(f"  {limits:<12}{row['count']:>8}{_number(predicted):>11}{_number(actual):>9}")

    print(f"\nXGBoost features\n{'':<26}{'average gain':>13}{'splits':>8}")
    for row in report["xgboost_feature_importance"]:
        print(f"{row['feature']:<26}{_number(row['average_gain']):>13}{row['splits']:>8}")
    print(f"\nNote: {report['split_warning']}")


def main() -> int:
    try:
        run_dir = run_evaluation()
    except (OSError, ValueError) as error:
        print(f"Evaluation failed: {error}")
        return 1
    print(f"Saved {run_dir}")
    print_report(_read_json(run_dir / "validation_diagnostics.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
