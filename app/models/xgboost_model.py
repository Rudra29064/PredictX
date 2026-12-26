"""Choose an XGBoost model on validation, and later test it once.

XGBoost adds up many small decision trees. Each new tree corrects a part of what the
trees before it got wrong. Four settings are compared with the Day 7 logistic
regression, and with the market price itself.

Step 1, selection. It trains on the training rows only, and never loads the test set:

    artifacts/xgboost/<run_id>/
        model.json               the selected model
        model_config.json        its settings, and what it learned
        candidates.json          all four candidates and their validation results
        validation_metrics.json  XGBoost, logistic regression and the market price
        manifest.json            written last: dataset, code, versions, fingerprints

Step 2, the final test. It loads the selected model, without training it again:

    artifacts/xgboost_final_test/<run_id>/
        test_metrics.json, manifest.json

The final test works ONCE for each set of test markets. A record in final_tests/ is
written before anything is scored, and any later attempt is refused, also for another
model, run ID or output folder. Commit that record to Git, and never delete it.

Run from the project root, after app.models.prepare_dataset and app.models.baseline:

    .\\.venv\\Scripts\\python.exe -m app.models.xgboost_model --dataset-run RUN_ID
    .\\.venv\\Scripts\\python.exe -m app.models.xgboost_model --final-test SELECTION_RUN_ID
"""

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from app import provenance
from app.features.build_features import LeakageError
from app.models import baseline
from app.models.baseline import BASELINE_DIR, HIGHER_IS_BETTER, THRESHOLD, ModelError
from app.models.prepare_dataset import DATASETS_DIR, PREDICTORS, SPLIT_WARNING, TARGET

XGBOOST_DIR = provenance.PROJECT_ROOT / "artifacts" / "xgboost"
FINAL_TEST_DIR = provenance.PROJECT_ROOT / "artifacts" / "xgboost_final_test"

# Deliberately not an option of any function or command, and not inside artifacts/,
# which Git ignores: this is what stops a second final test.
FINAL_TEST_RECORDS = provenance.PROJECT_ROOT / "final_tests"

XGBOOST = "xgboost"
SEED = 42
TIE = 1e-12  # Scores closer than this count as equal.

CANDIDATES = [
    {"max_depth": 1, "n_estimators": 25},
    {"max_depth": 1, "n_estimators": 50},
    {"max_depth": 2, "n_estimators": 25},
    {"max_depth": 2, "n_estimators": 50},
]
SHARED_SETTINGS = {
    "learning_rate": 0.05,
    # Not a number of rows, but the sum of p * (1 - p) that each side of a split needs.
    # With 5, the 96 training rows would hardly allow a single split.
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 5,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "device": "cpu",
    "n_jobs": 1,  # One thread, so that every run gives the same model.
    "random_state": SEED,
}
SELECTION_RULE = (
    "lowest validation Brier score, then lowest validation log loss, then the smallest "
    "max_depth, then the fewest trees"
)


# --- Step 1: train ----------------------------------------------------------


def train_candidate(train: pd.DataFrame, candidate: dict[str, int]) -> XGBClassifier:
    """Fit one candidate. Give this the training rows only."""
    if set(train[TARGET]) != set(baseline.CLASSES):
        raise ModelError("training needs both YES and NO markets")
    model = XGBClassifier(**SHARED_SETTINGS, **candidate)
    # No eval_set: the number of trees is fixed, so there is no early stopping.
    model.fit(train[PREDICTORS], train[TARGET])
    if not count_splits(model):
        raise ModelError(f"{candidate} learned nothing: none of its trees has a split")
    return model


def count_splits(model: XGBClassifier) -> dict[str, int]:
    """Return how often the trees split on each feature that they use."""
    nodes = model.get_booster().trees_to_dataframe()["Feature"]
    counts = nodes[nodes != "Leaf"].value_counts()
    return {str(name): int(count) for name, count in sorted(counts.items())}


# --- Step 2: select ---------------------------------------------------------


def select_candidate(results: list[dict[str, Any]]) -> int:
    """Return the position of the best candidate, according to SELECTION_RULE."""
    remaining = list(range(len(results)))
    for metric in ("brier_score", "log_loss"):
        scores = {n: results[n]["validation_metrics"][metric] for n in remaining}
        best = min(scores.values())
        remaining = [n for n in remaining if math.isclose(scores[n], best, abs_tol=TIE)]

    def size(n: int) -> tuple[int, int]:
        settings = results[n]["settings"]
        return settings["max_depth"], settings["n_estimators"]

    return min(remaining, key=size)


# --- Step 3: compare --------------------------------------------------------


def compare(ours: dict[str, float | None], theirs: dict[str, float | None]) -> dict[str, str]:
    """Say for each metric whether ours is better, worse, a tie or undefined."""
    result = {}
    for name, higher in HIGHER_IS_BETTER.items():
        if ours[name] is None or theirs[name] is None:
            result[name] = "undefined"
        elif math.isclose(ours[name], theirs[name], abs_tol=TIE):
            result[name] = "tie"
        else:
            result[name] = "better" if (ours[name] > theirs[name]) == higher else "worse"
    return result


def evaluate(
    model: XGBClassifier, logistic: Pipeline, table: pd.DataFrame, name: str
) -> dict[str, Any]:
    """Score XGBoost, logistic regression and the market price on the same rows."""
    target = table[TARGET]
    yes = int(target.sum())
    probabilities = {
        XGBOOST: baseline.predict_yes(model, table),
        baseline.MODEL: baseline.predict_yes(logistic, table),
        baseline.MARKET: table[baseline.PRICE],
    }
    metrics = {
        approach: baseline.calculate_metrics(target, values)
        for approach, values in probabilities.items()
    }
    return {
        "partition": name,
        "role": baseline.ROLES[name],
        "rows": len(table),
        "events": int(table["event_id"].nunique()),
        "class_distribution": {"no": len(table) - yes, "yes": yes},
        "threshold": THRESHOLD,
        "metrics": metrics,
        "always_no_accuracy": (len(table) - yes) / len(table),
        "markets_predicted_yes": {
            approach: int((values >= THRESHOLD).sum()) for approach, values in probabilities.items()
        },
        "xgboost_compared_with": {
            rival: compare(metrics[XGBOOST], metrics[rival])
            for rival in (baseline.MODEL, baseline.MARKET)
        },
        "split_warning": SPLIT_WARNING,
    }


# --- Step 4: load earlier results -------------------------------------------


def _check_made_from(manifest: dict[str, Any], dataset_dir: Path, what: str) -> None:
    """Raise unless a run used exactly these training and validation files."""
    files = [dataset_dir / name for name in ("train.parquet", "validation.parquet")]
    expected = provenance.fingerprint_inputs([*files, dataset_dir / "manifest.json"])
    used = manifest["provenance"]["inputs"]
    if manifest.get("dataset_run") != dataset_dir.name or not expected.items() <= used.items():
        raise ModelError(f"{what} was not made from dataset {dataset_dir.name} as it is now")


def load_logistic(run_dir: Path, dataset_dir: Path, validation: pd.DataFrame) -> Pipeline:
    """Load the Day 7 model, and check that it still gives its saved results.

    Its test results are never opened here.
    """
    logistic = baseline.load_model(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    _check_made_from(manifest, dataset_dir, f"logistic regression {run_dir.name}")

    saved = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    probability = baseline.predict_yes(logistic, validation)
    now = baseline.calculate_metrics(validation[TARGET], probability)
    if set(compare(now, saved["metrics"][baseline.MODEL]).values()) - {"tie", "undefined"}:
        raise ModelError(f"logistic regression {run_dir.name} does not repeat its saved results")
    return logistic


def _read_model(path: Path) -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(path)
    return model


def load_model(run_dir: Path) -> XGBClassifier:
    """Load a selected model, if its files are unchanged and XGBoost is the same."""
    _, manifest = provenance.open_run(run_dir.parent, run_dir.name)
    if "model.json" not in manifest.get("provenance", {}).get("outputs", {}):
        raise ModelError(f"run {run_dir.name} has no fingerprint for its model")
    saved, current = manifest["provenance"]["environment"].get("xgboost"), _xgboost_version()
    if saved != current:
        raise ModelError(f"the model was saved with xgboost {saved}, not {current}")
    return _read_model(run_dir / "model.json")


# --- Step 5: provenance -----------------------------------------------------


def _xgboost_version() -> str:
    return metadata.version("xgboost")


def _record_modules(recorded: dict[str, Any]) -> None:
    """Add this file and the modules it uses, which provenance does not cover."""
    baseline._record_modules(recorded)
    path = Path(__file__).resolve()
    recorded["inputs"] |= provenance.fingerprint_inputs([path])
    recorded["environment"]["xgboost"] = _xgboost_version()
    git = recorded["git"]
    if git["commit"] is None:
        return
    try:
        changes = provenance._git(provenance.PROJECT_ROOT, "status", "--porcelain", "--", str(path))
        git["xgboost_code_matches_commit"] = not changes
    except (OSError, subprocess.SubprocessError):
        git["xgboost_code_matches_commit"] = None  # Unknown.
    git["code_matches_commit"] = (
        git["code_matches_commit"] and git["xgboost_code_matches_commit"] is True
    )


def _save_manifest(run_dir: Path, details: dict[str, Any], recorded: dict[str, Any]) -> None:
    """Record the outputs, and mark the run as finished. Call this last."""
    recorded["outputs"] = {
        path.name: provenance.fingerprint(path) for path in sorted(run_dir.iterdir())
    }
    manifest = {**details, "provenance": recorded, "complete": True, "error": None}
    baseline._save_strict_json(manifest, run_dir / "manifest.json")


# --- Running: selection -----------------------------------------------------


def run_selection(
    dataset_run: str | None = None,
    baseline_run: str | None = None,
    datasets_dir: Path = DATASETS_DIR,
    baseline_dir: Path = BASELINE_DIR,
    xgboost_dir: Path = XGBOOST_DIR,
) -> Path:
    """Train every candidate, save the best in a new folder, and return the folder.

    The test partition is never loaded. open_run() only checks its fingerprint.
    """
    started = datetime.now(timezone.utc)
    dataset_dir, dataset = provenance.open_run(datasets_dir, dataset_run)
    if dataset.get("predictors") != PREDICTORS or dataset.get("target") != TARGET:
        raise ModelError(f"dataset {dataset_dir.name} has other predictors than this code expects")
    logistic_dir, _ = provenance.open_run(baseline_dir, baseline_run)

    recorded = provenance.start_provenance(
        {
            "dataset_run": dataset_dir.name,
            "baseline_run": logistic_dir.name,
            "trained_on": "train",
            "selected_on": "validation",
            "selection_rule": SELECTION_RULE,
            "candidates": CANDIDATES,
            "shared_settings": SHARED_SETTINGS,
            "threshold": THRESHOLD,
        },
        random_seed=SEED,
    )
    dataset_files = ("train.parquet", "validation.parquet", "manifest.json")
    logistic_files = ("model.joblib", "validation_metrics.json", "manifest.json")
    recorded["inputs"] = provenance.fingerprint_inputs(
        [dataset_dir / name for name in dataset_files]
        + [logistic_dir / name for name in logistic_files]
    )
    _record_modules(recorded)

    train = baseline.load_partition(dataset_dir, dataset, "train")
    models = [train_candidate(train, candidate) for candidate in CANDIDATES]

    # Only now, with every candidate trained, are the validation rows read.
    validation = baseline.load_partition(dataset_dir, dataset, "validation")
    baseline.check_later(train, validation, "validation")
    logistic = load_logistic(logistic_dir, dataset_dir, validation)

    results = []
    for candidate, model in zip(CANDIDATES, models):
        scores = {
            name: baseline.calculate_metrics(table[TARGET], baseline.predict_yes(model, table))
            for name, table in (("training", train), ("validation", validation))
        }
        results.append(
            {
                "settings": candidate,
                "validation_metrics": scores["validation"],
                "training_metrics": scores["training"],  # Only to show overfitting.
                "splits_by_feature": count_splits(model),
            }
        )
    chosen = select_candidate(results)
    model = models[chosen]

    run_id = provenance.new_run_id(started)
    details = {
        "run_id": run_id,
        "created_at": started.isoformat(),
        "dataset_run": dataset_dir.name,
        "baseline_run": logistic_dir.name,
    }
    yes = int(train[TARGET].sum())
    config = {
        **details,
        "selected": CANDIDATES[chosen],
        "shared_settings": SHARED_SETTINGS,
        "starting_probability": float(model.intercept_[0]),
        "splits_by_feature": results[chosen]["splits_by_feature"],
        "features": PREDICTORS,
        "threshold": THRESHOLD,
        "training_rows": len(train),
        "training_class_distribution": {"no": len(train) - yes, "yes": yes},
        "imputation_values": dataset["imputation_values"],
        "versions": recorded["environment"],
    }
    comparison = {
        **details,
        "selection_rule": SELECTION_RULE,
        "selected": CANDIDATES[chosen],
        "candidates": results,
    }
    report = {**details, **evaluate(model, logistic, validation, "validation")}

    run_dir = provenance.create_run_dir(xgboost_dir, run_id)
    model.save_model(run_dir / "model.json")
    reloaded = _read_model(run_dir / "model.json")
    before, after = (baseline.predict_yes(each, train) for each in (model, reloaded))
    if not np.array_equal(before, after):
        raise ModelError("the saved model does not give the same predictions")
    baseline._save_strict_json(config, run_dir / "model_config.json")
    baseline._save_strict_json(comparison, run_dir / "candidates.json")
    baseline._save_strict_json(report, run_dir / "validation_metrics.json")
    _save_manifest(run_dir, {**details, "test_set_used": False}, recorded)
    return run_dir


# --- Running: the final test ------------------------------------------------


def final_test_record(test: pd.DataFrame) -> Path:
    """Return where the record of a final test on exactly these markets belongs.

    It depends on the markets alone, so copying, renaming or rebuilding the dataset
    leads to the same record.
    """
    markets = "\n".join(sorted(test["market_id"].astype(str)))
    return FINAL_TEST_RECORDS / f"xgboost_{hashlib.sha256(markets.encode()).hexdigest()}.json"


def _refuse_second_test(record: Path) -> None:
    raise ModelError(
        f"the final test for these markets was already used; see {record}. "
        "A new model needs new test data."
    )


def _claim_final_test(record: Path, details: dict[str, Any]) -> None:
    """Use up the one final test. Creating the file fails if it already exists."""
    record.parent.mkdir(parents=True, exist_ok=True)
    try:
        with record.open("x", encoding="utf-8") as file:
            json.dump(details, file, indent=2)
    except FileExistsError:
        _refuse_second_test(record)


def run_final_test(
    selection_run: str,
    datasets_dir: Path = DATASETS_DIR,
    baseline_dir: Path = BASELINE_DIR,
    xgboost_dir: Path = XGBOOST_DIR,
    final_test_dir: Path = FINAL_TEST_DIR,
) -> Path:
    """Score a selected model on the test set, once, and return the new folder.

    Everything that can be checked is checked first. An attempt that fails after
    that still counts, because results may already have been seen.
    """
    started = datetime.now(timezone.utc)
    selection_dir, selection = provenance.open_run(xgboost_dir, selection_run)
    model = load_model(selection_dir)
    dataset_dir, dataset = provenance.open_run(datasets_dir, selection["dataset_run"])
    _check_made_from(selection, dataset_dir, f"selection {selection_run}")
    logistic_dir, _ = provenance.open_run(baseline_dir, selection["baseline_run"])

    train, validation, test = (
        baseline.load_partition(dataset_dir, dataset, name)
        for name in ("train", "validation", "test")
    )
    baseline.check_later(train, test, "test")
    logistic = load_logistic(logistic_dir, dataset_dir, validation)

    record = final_test_record(test)
    if record.exists():
        _refuse_second_test(record)

    recorded = provenance.start_provenance(
        {
            "selection_run": selection_dir.name,
            "dataset_run": dataset_dir.name,
            "baseline_run": logistic_dir.name,
            "evaluated_on": "test",
            "threshold": THRESHOLD,
        },
        random_seed=None,
    )
    recorded["inputs"] = provenance.fingerprint_inputs(
        [
            dataset_dir / "test.parquet", dataset_dir / "manifest.json",
            selection_dir / "model.json", selection_dir / "manifest.json",
            logistic_dir / "model.joblib", logistic_dir / "manifest.json",
        ]
    )
    _record_modules(recorded)
    run_id = provenance.new_run_id(started)
    details = {
        "run_id": run_id,
        "created_at": started.isoformat(),
        "selection_run": selection_dir.name,
        "dataset_run": dataset_dir.name,
        "baseline_run": logistic_dir.name,
        "final_test_record": record.name,
    }
    run_dir = provenance.create_run_dir(final_test_dir, run_id)

    _claim_final_test(record, details)  # From here on, the test set is used up.
    report = {**details, **evaluate(model, logistic, test, "test")}
    baseline._save_strict_json(report, run_dir / "test_metrics.json")
    _save_manifest(run_dir, {**details, "test_set_used": True}, recorded)
    return run_dir


# --- Command line -----------------------------------------------------------


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _print_candidates(comparison: dict[str, Any]) -> None:
    print(f"\n{'depth':>5}{'trees':>7}{'Brier':>10}{'log loss':>10}   on validation")
    for result in comparison["candidates"]:
        settings, scores = result["settings"], result["validation_metrics"]
        mark = "   selected" if settings == comparison["selected"] else ""
        print(
            f"{settings['max_depth']:>5}{settings['n_estimators']:>7}"
            f"{scores['brier_score']:>10.4f}{scores['log_loss']:>10.4f}{mark}"
        )


def _print_report(report: dict[str, Any]) -> None:
    counts = report["class_distribution"]
    print(f"\n{report['role']}")
    print(f"{report['rows']} markets, {counts['yes']} YES and {counts['no']} NO")
    print(f"{'':<13}" + "".join(f"{approach:>21}" for approach in report["metrics"]))
    for name in HIGHER_IS_BETTER:
        values = [scores[name] for scores in report["metrics"].values()]
        texts = ["n/a" if value is None else f"{value:.4f}" for value in values]
        print(f"{name:<13}" + "".join(f"{text:>21}" for text in texts))
    print(f"Accuracy of always answering NO: {report['always_no_accuracy']:.4f}")
    for rival, results in report["xgboost_compared_with"].items():
        words = ", ".join(f"{name} {result}" for name, result in results.items())
        print(f"XGBoost compared with {rival}: {words}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Select an XGBoost model, or test it once.")
    parser.add_argument("--dataset-run", metavar="RUN_ID", help="dataset run (default: latest)")
    parser.add_argument("--baseline-run", metavar="RUN_ID", help="baseline run (default: latest)")
    parser.add_argument(
        "--final-test",
        metavar="SELECTION_RUN_ID",
        help="score this selected model on the test set; possible only once",
    )
    args = parser.parse_args()
    if args.final_test and (args.dataset_run or args.baseline_run):
        parser.error("--final-test uses the dataset and baseline of its selection run")
    try:
        if args.final_test:
            run_dir = run_final_test(args.final_test)
        else:
            run_dir = run_selection(args.dataset_run, args.baseline_run)
    except (LeakageError, OSError, ValueError) as error:
        print(f"XGBoost failed: {error}")
        return 1
    print(f"Saved {run_dir}")
    if args.final_test:
        _print_report(_read(run_dir / "test_metrics.json"))
    else:
        _print_candidates(_read(run_dir / "candidates.json"))
        _print_report(_read(run_dir / "validation_metrics.json"))
    print(f"\nNote: {SPLIT_WARNING}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
