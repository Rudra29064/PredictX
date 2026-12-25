"""Train the first model, and compare it with the market's own probability.

Logistic regression is compared with the simplest possible forecast: the market price
itself (probability of YES = last_price). A model is only useful if it beats that.

Reads one run of app.models.prepare_dataset, and writes a new folder every time:

    artifacts/baseline/<run_id>/
        model.joblib             the fitted scaler and classifier, as one pipeline
        model_config.json        settings, feature names and what the model learned
        validation_metrics.json  for comparing models while developing
        test_metrics.json        only with --final-test
        manifest.json            written last: dataset, code, versions, fingerprints

The model learns from the training rows only. Validation and test rows are read after
it has been fitted. The test set is for ONE final evaluation: every decision made
after seeing its results makes them less trustworthy. So it is left alone unless you
add --final-test.

joblib files can run code when they are loaded. Only load models that you made.

Run from the project root, after app.models.prepare_dataset:

    .\\.venv\\Scripts\\python.exe -m app.models.baseline --dataset-run RUN_ID
"""

import argparse
import json
import math
import subprocess
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app import provenance
from app.data.collect_markets import save_json
from app.features.build_features import LeakageError
from app.models.prepare_dataset import (
    DATASETS_DIR,
    PREDICTORS,
    SPLIT_WARNING,
    TARGET,
    check_dataset,
)

BASELINE_DIR = provenance.PROJECT_ROOT / "artifacts" / "baseline"
MODULES = ["app/models/baseline.py", "app/models/prepare_dataset.py"]
MODEL_PACKAGES = ["scikit-learn", "scipy", "joblib"]

THRESHOLD = 0.5  # YES if the probability is at least this. Never tuned.
CLASSES = [0, 1]
PRICE = "last_price"

MODEL, MARKET = "logistic_regression", "market_price"
HIGHER_IS_BETTER = {"accuracy": True, "brier_score": False, "log_loss": False, "roc_auc": True}

ROLES = {
    "validation": "Validation results: for comparing models during development.",
    "test": "Final test results: not to be used for tuning or for choosing a model.",
}


class ModelError(ValueError):
    """The data cannot be used for training, or the model cannot be trusted."""


# --- Step 1: load -----------------------------------------------------------


def load_partition(dataset_dir: Path, manifest: dict[str, Any], name: str) -> pd.DataFrame:
    """Return one partition of a dataset run, after checking it."""
    table = pd.read_parquet(dataset_dir / f"{name}.parquet")
    check_dataset(table)
    expected = manifest["rows_saved"][name]
    if len(table) != expected or table.empty:
        raise ModelError(f"{name} has {len(table)} rows, but the manifest says {expected}")
    if not pd.api.types.is_integer_dtype(table[TARGET]) or not table[TARGET].isin(CLASSES).all():
        raise ModelError(f"{name} has targets other than 0 and 1")
    if table["market_id"].duplicated().any():
        raise ModelError(f"{name} has duplicate market IDs")
    return table


def check_later(train: pd.DataFrame, other: pd.DataFrame, name: str) -> None:
    """Raise unless a partition is after training, and shares no market or event."""
    if train["prediction_time"].max() >= other["prediction_time"].min():
        raise ModelError(f"{name} does not begin after the training rows end")
    for key in ("market_id", "event_id"):
        shared = sorted(set(train[key]) & set(other[key]))
        if shared:
            raise ModelError(f"{name} shares {key} values with training: {shared[:5]}")


# --- Step 2: train ----------------------------------------------------------


def train_model(train: pd.DataFrame) -> Pipeline:
    """Fit the scaler and the classifier. Give this the training rows only."""
    if set(train[TARGET]) != set(CLASSES):
        raise ModelError("training needs both YES and NO markets")
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            # No class weights: they would distort the probabilities that we measure.
            ("classifier", LogisticRegression(alpha=1.0, max_iter=1000, solver="auto")),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(train[PREDICTORS], train[TARGET])
        except ConvergenceWarning as warning:
            raise ModelError(f"the model did not converge: {warning}") from warning
    return model


def predict_yes(model: Pipeline, table: pd.DataFrame) -> np.ndarray:
    """Return the model's probability of YES for each row."""
    missing = [name for name in PREDICTORS if name not in table.columns]
    if missing:
        raise ModelError(f"columns are missing: {missing}")
    classes = model.classes_.tolist()
    if classes != CLASSES:
        raise ModelError(f"the model knows the classes {classes}, not {CLASSES}")
    return model.predict_proba(table[PREDICTORS])[:, 1]


def describe_model(model: Pipeline) -> dict[str, Any]:
    """Return every setting, and what the model learned from the training rows."""
    scaler, classifier = model.named_steps["scaler"], model.named_steps["classifier"]
    return {
        "steps": [type(step).__name__ for _, step in model.steps],
        "scaler_parameters": scaler.get_params(),
        "classifier_parameters": classifier.get_params(),
        "solver_used": classifier.solver_,
        "iterations": int(classifier.n_iter_[0]),
        "class_weight": classifier.class_weight,
        "threshold": THRESHOLD,
        "features": PREDICTORS,
        "training_mean": dict(zip(PREDICTORS, scaler.mean_.tolist())),
        "training_scale": dict(zip(PREDICTORS, scaler.scale_.tolist())),
        "coefficients": dict(zip(PREDICTORS, classifier.coef_[0].tolist())),
        "intercept": float(classifier.intercept_[0]),
    }


# --- Step 3: evaluate -------------------------------------------------------


def calculate_metrics(target: pd.Series, probability: Any) -> dict[str, float | None]:
    """Score probabilities of YES. roc_auc is None if only one class is present."""
    truth = np.asarray(target)
    probability = np.asarray(probability, dtype="float64")
    if len(truth) == 0 or truth.shape != probability.shape:
        raise ModelError(f"{probability.shape} probabilities do not fit {truth.shape} targets")
    if not np.isin(truth, CLASSES).all():
        raise ModelError("targets must be 0 or 1")
    if not (np.isfinite(probability) & (probability >= 0) & (probability <= 1)).all():
        raise ModelError("probabilities must be from 0 to 1")

    both_classes = len(np.unique(truth)) == 2
    return {
        "accuracy": float(accuracy_score(truth, (probability >= THRESHOLD).astype(int))),
        "brier_score": float(brier_score_loss(truth, probability, labels=CLASSES)),
        "log_loss": float(log_loss(truth, probability, labels=CLASSES)),
        "roc_auc": float(roc_auc_score(truth, probability)) if both_classes else None,
    }


def compare(model: dict[str, float | None], market: dict[str, float | None]) -> dict[str, str]:
    """Name the better approach for each metric, or say that there is none."""
    result = {}
    for name, higher in HIGHER_IS_BETTER.items():
        ours, theirs = model[name], market[name]
        if ours is None or theirs is None:
            result[name] = "undefined"
        elif math.isclose(ours, theirs, abs_tol=1e-12):
            result[name] = "tie"
        else:
            result[name] = MODEL if (ours > theirs) == higher else MARKET
    return result


def conclude(better: dict[str, str]) -> str:
    """Put the comparison into words, using nothing but the results."""
    won = [name for name, winner in better.items() if winner == MODEL]
    lost = [name for name, winner in better.items() if winner == MARKET]
    other = [name for name in better if name not in won + lost]
    parts = [
        f"Logistic regression is better than the market price on: {', '.join(won) or 'nothing'}",
        f"worse on: {', '.join(lost) or 'nothing'}",
    ]
    if other:
        parts.append(f"tied or undefined on: {', '.join(other)}")
    return "; ".join(parts) + ". This describes these rows only."


def evaluate(model: Pipeline, table: pd.DataFrame, name: str) -> dict[str, Any]:
    """Score the model and the market price on the same rows."""
    target = table[TARGET]
    yes = int(target.sum())
    price = table[PRICE]
    metrics = {
        MODEL: calculate_metrics(target, predict_yes(model, table)),
        MARKET: calculate_metrics(target, price),
    }
    better = compare(metrics[MODEL], metrics[MARKET])
    undefined = "only one class is present" if yes in (0, len(table)) else None
    return {
        "partition": name,
        "role": ROLES[name],
        "rows": len(table),
        "events": int(table["event_id"].nunique()),
        "class_distribution": {"no": len(table) - yes, "yes": yes},
        "threshold": THRESHOLD,
        "metrics": metrics,
        "roc_auc_undefined_because": undefined,
        "always_no_accuracy": (len(table) - yes) / len(table),
        # scikit-learn moves these slightly, as log loss would otherwise be infinite.
        "prices_of_exactly_0_or_1": int(price.isin([0, 1]).sum()),
        "better": better,
        "conclusion": conclude(better),
        "split_warning": SPLIT_WARNING,
    }


# --- Step 4: save and load --------------------------------------------------


def _save_strict_json(data: Any, path: Path) -> None:
    """Save JSON, refusing NaN and infinity, which are not valid in it."""
    json.dumps(data, allow_nan=False)
    save_json(data, path)


def _record_modules(recorded: dict[str, Any]) -> None:
    """Add the model code to the provenance, whose own checks do not cover it."""
    root = provenance.PROJECT_ROOT
    recorded["inputs"] |= provenance.fingerprint_inputs([root / name for name in MODULES])
    recorded["environment"] |= {name: metadata.version(name) for name in MODEL_PACKAGES}
    git = recorded["git"]
    if git["commit"] is None:
        return
    try:
        changes = provenance._git(root, "status", "--porcelain", "--", *MODULES)
        git["model_code_matches_commit"] = not changes
    except (OSError, subprocess.SubprocessError):
        git["model_code_matches_commit"] = None  # Unknown.
    git["code_matches_commit"] = (
        git["code_matches_commit"] and git["model_code_matches_commit"] is True
    )


def load_model(run_dir: Path) -> Pipeline:
    """Load a saved model, if its files are unchanged and scikit-learn is the same."""
    _, manifest = provenance.open_run(run_dir.parent, run_dir.name)
    if "model.joblib" not in manifest.get("provenance", {}).get("outputs", {}):
        raise ModelError(f"run {run_dir.name} has no fingerprint for its model")
    saved = manifest["provenance"]["environment"].get("scikit-learn")
    current = metadata.version("scikit-learn")
    if saved != current:
        raise ModelError(f"the model was saved with scikit-learn {saved}, not {current}")
    return joblib.load(run_dir / "model.joblib")


# --- Running ----------------------------------------------------------------


def run_baseline(
    dataset_run: str | None = None,
    final_test: bool = False,
    datasets_dir: Path = DATASETS_DIR,
    baseline_dir: Path = BASELINE_DIR,
) -> Path:
    """Train, evaluate and save in a new folder, and return the folder.

    The test partition is not even read unless final_test is True.
    """
    started = datetime.now(timezone.utc)
    dataset_dir, dataset = provenance.open_run(datasets_dir, dataset_run)
    if dataset.get("predictors") != PREDICTORS or dataset.get("target") != TARGET:
        raise ModelError(f"dataset {dataset_dir.name} has other predictors than this code expects")
    evaluated = ["validation", "test"] if final_test else ["validation"]

    recorded = provenance.start_provenance(
        {
            "dataset_run": dataset_dir.name,
            "trained_on": "train",
            "evaluated_on": evaluated,
            "model": "StandardScaler, then LogisticRegression(alpha=1.0, max_iter=1000)",
            "market_baseline": f"probability of YES = {PRICE}",
            "threshold": THRESHOLD,
        },
        random_seed=None,
    )
    files = [f"{name}.parquet" for name in ("train", *evaluated)]
    recorded["inputs"] = provenance.fingerprint_inputs(
        [dataset_dir / name for name in (*files, "manifest.json")]
    )
    _record_modules(recorded)

    train = load_partition(dataset_dir, dataset, "train")
    model = train_model(train)
    run_id = provenance.new_run_id(started)
    details = {"run_id": run_id, "created_at": started.isoformat(), "dataset_run": dataset_dir.name}
    yes = int(train[TARGET].sum())
    config = {
        **details,
        **describe_model(model),
        "training_rows": len(train),
        "training_class_distribution": {"no": len(train) - yes, "yes": yes},
        "imputation_values": dataset["imputation_values"],
        "versions": recorded["environment"],
    }
    reports = {}
    for name in evaluated:  # Only now, with the model fixed, are other rows read.
        table = load_partition(dataset_dir, dataset, name)
        check_later(train, table, name)
        reports[name] = {**details, **evaluate(model, table, name)}

    run_dir = provenance.create_run_dir(baseline_dir, run_id)
    joblib.dump(model, run_dir / "model.joblib")
    reloaded = joblib.load(run_dir / "model.joblib")
    if not np.array_equal(predict_yes(reloaded, train), predict_yes(model, train)):
        raise ModelError("the saved model does not give the same predictions")
    _save_strict_json(config, run_dir / "model_config.json")
    for name, report in reports.items():
        _save_strict_json(report, run_dir / f"{name}_metrics.json")

    outputs = ["model.joblib", "model_config.json", *(f"{name}_metrics.json" for name in reports)]
    recorded["outputs"] = {name: provenance.fingerprint(run_dir / name) for name in outputs}
    manifest = {
        **details,
        "evaluated_on": evaluated,
        "test_set_used": final_test,
        "provenance": recorded,
        "complete": True,
        "error": None,
    }
    _save_strict_json(manifest, run_dir / "manifest.json")  # Last: it marks the run as finished.
    return run_dir


def _print_report(report: dict[str, Any]) -> None:
    counts = report["class_distribution"]
    print(f"\n{report['role']}")
    print(f"{report['rows']} markets, {counts['yes']} YES and {counts['no']} NO")
    print(f"{'':<14}{'model':>10}{'market':>10}  better")
    for name in HIGHER_IS_BETTER:
        values = [report["metrics"][approach][name] for approach in (MODEL, MARKET)]
        ours, theirs = ("n/a" if value is None else f"{value:.4f}" for value in values)
        print(f"{name:<14}{ours:>10}{theirs:>10}  {report['better'][name]}")
    print(f"Accuracy of always answering NO: {report['always_no_accuracy']:.4f}")
    print(report["conclusion"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate logistic regression.")
    parser.add_argument("--dataset-run", metavar="RUN_ID", help="dataset run (default: latest)")
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="also score the test set; do this once, when nothing will change any more",
    )
    args = parser.parse_args()
    try:
        run_dir = run_baseline(args.dataset_run, args.final_test)
    except (LeakageError, OSError, ValueError) as error:
        print(f"Baseline failed: {error}")
        return 1
    print(f"Saved {run_dir}")
    for name in ROLES:
        path = run_dir / f"{name}_metrics.json"
        if path.exists():
            _print_report(json.loads(path.read_text(encoding="utf-8")))
    print(f"\nNote: {SPLIT_WARNING}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
