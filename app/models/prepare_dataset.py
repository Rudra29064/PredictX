"""Prepare the training, validation and test tables for a yes/no classifier.

Reads one run of features and the price history run it was made from, and writes a
new folder every time:

    data/processed/datasets/<run_id>/
        train.parquet, validation.parquet, test.parquet
        summary.json       counts, classes, missing values and dates
        manifest.json      written last: code, settings, inputs and outputs

Every row is one market: KEY_COLUMNS for reference, PREDICTORS for the model, and
TARGET, which is 1 if the market resolved YES. Give a model table[PREDICTORS] only.

This is a PRELIMINARY RESEARCH SPLIT, not a realistic test of live use. It is in
order of prediction time, but results arrive days later. When validation begins, a
live model might not have known any of the training results yet. summary.json shows
how many markets had closed by then. A later version should split by the time each
label became available.

Missing values in IMPUTED_COLUMNS are replaced with training-set medians and marked
with indicators. Any other missing, unexpected or impossible value stops the build.

Run from the project root, after app.features.build_features:

    .\\.venv\\Scripts\\python.exe -m app.models.prepare_dataset --features-run RUN_ID
"""

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app import provenance
from app.data.collect_markets import save_json
from app.data.collect_price_history import LABEL_COLUMNS, VERIFICATION_SOURCE
from app.features.build_features import (
    FEATURES_DIR,
    KEY_COLUMNS,
    PRICES_DIR,
    PROHIBITED_COLUMNS,
    LeakageError,
    validate_features,
)

DATASETS_DIR = FEATURES_DIR.parent / "datasets"

# price_history_days is left out: it holds the same information as price_points.
BASE_FEATURES = [
    "last_price", "price_change_24h", "rolling_mean_3", "rolling_mean_7", "rolling_std_3",
    "rolling_std_7", "price_points",
]

# Missing values are replaced by the training median and marked in a new column.
# All five price-history features can be missing when insufficient history is available.
IMPUTED_COLUMNS = [
    "price_change_24h",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_std_3",
    "rolling_std_7",
]
INDICATORS = {name: f"{name}_missing" for name in IMPUTED_COLUMNS}

PREDICTORS = BASE_FEATURES + list(INDICATORS.values())
TARGET = "target"
DATASET_COLUMNS = [*KEY_COLUMNS, *PREDICTORS, TARGET]

# First and last day of each partition, by prediction time. Days are UTC, both included.
SPLITS = {
    "train": ("2025-05-17", "2025-05-26"),
    "validation": ("2025-05-27", "2025-05-27"),
    "test": ("2025-05-28", "2025-05-30"),
}

SPLIT_WARNING = (
    "Preliminary chronological research split, not a realistic live backtest. "
    "At validation start, only 216 of 358 training markets had closed; "
    "actual label availability may have occurred later. At test start, "
    "none of the 105 validation markets had closed. Label-availability "
    "timestamps are unavailable, so historical live-trading performance "
    "cannot be established."
)


class DatasetError(ValueError):
    """The inputs do not fit together, or cannot give a sound dataset."""


# --- Step 1: check the labels and join --------------------------------------


def validate_labels(labels: pd.DataFrame) -> None:
    """Raise unless there is one proven Yes/No result per market."""
    if set(labels.columns) != set(LABEL_COLUMNS):
        different = sorted(set(labels.columns) ^ set(LABEL_COLUMNS))
        raise DatasetError(f"labels have missing or unexpected columns: {different}")
    empty = labels.columns[labels.isna().any()].tolist()
    if empty:
        raise DatasetError(f"labels have missing values in: {empty}")
    if labels["market_id"].duplicated().any():
        raise DatasetError("labels have duplicate market IDs")
    if not pd.api.types.is_bool_dtype(labels["yes_won"]):
        raise DatasetError(f"yes_won must be true or false, not {labels['yes_won'].dtype}")

    winner = labels["yes_won"].map({True: "Yes", False: "No"})
    checks = {
        "are not resolved": labels["gamma_resolution_status"] == "resolved",
        "have another verification source": labels["verification_source"] == VERIFICATION_SOURCE,
        "have a payout that disagrees": labels["verified_final_price"] == labels["yes_won"],
        "name another winner": (labels["winning_outcome"] == winner)
        & (labels["gamma_winning_outcome"].str.strip().str.lower() == winner.str.lower()),
    }
    for problem, passed in checks.items():
        if not passed.all():
            markets = labels.loc[~passed, "market_id"].tolist()
            raise DatasetError(f"{len(markets)} labels {problem}, such as market {markets[0]}")


def join_labels(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Return one row per market: its keys, base features, target and closed_time.

    closed_time is only for the summary. It is removed before anything is saved.
    """
    validate_features(features)
    validate_labels(labels)
    unmatched = sorted(set(features["market_id"]) ^ set(labels["market_id"]))
    if unmatched:
        raise DatasetError(
            f"{len(unmatched)} markets have only features or only a label: {unmatched[:5]}"
        )
    results = labels[["market_id", "event_id", "yes_won", "closed_time"]]
    table = features.merge(
        results, on="market_id", validate="one_to_one", suffixes=("", "_of_label")
    )
    wrong = table.loc[table["event_id"] != table["event_id_of_label"], "market_id"].tolist()
    if wrong:
        raise DatasetError(f"{len(wrong)} markets have two different event IDs: {wrong[:5]}")

    table[TARGET] = table["yes_won"].astype("int64")
    # A fixed order, so that the same inputs always give the same files.
    table = table.sort_values(["prediction_time", "event_id", "market_id"], ignore_index=True)
    return table[[*KEY_COLUMNS, *BASE_FEATURES, TARGET, "closed_time"]]


# --- Step 2: split by time, keeping events whole ----------------------------


def _day_range(first: str, last: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the start of the first day, and the end of the last day (not included)."""
    return pd.Timestamp(first, tz="UTC"), pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1)


def split_by_time(
    table: pd.DataFrame, splits: dict[str, tuple[str, str]] = SPLITS
) -> dict[str, pd.DataFrame]:
    """Divide the rows by prediction time, without shuffling or dropping any."""
    ranges = {name: _day_range(*days) for name, days in splits.items()}
    limits = [moment for days in ranges.values() for moment in days]
    if limits != sorted(limits) or any(start >= end for start, end in ranges.values()):
        raise DatasetError(f"split periods overlap or are out of order: {splits}")

    times = table["prediction_time"]
    if not isinstance(times.dtype, pd.DatetimeTZDtype):
        raise DatasetError("prediction_time must have a timezone")
    names = pd.Series(pd.NA, index=table.index, dtype="string")
    for name, (start, end) in ranges.items():
        names[(times >= start) & (times < end)] = name
    if names.isna().any():
        outside = table.loc[names.isna(), "market_id"].tolist()
        raise DatasetError(f"{len(outside)} markets are outside every period: {outside[:5]}")

    partitions = names.groupby(table["event_id"]).nunique()
    divided = partitions.index[partitions > 1].tolist()
    if divided:
        raise DatasetError(f"events in more than one partition: {divided[:5]}")

    parts = {name: table[names == name].reset_index(drop=True) for name in splits}
    for name, part in parts.items():
        if set(part[TARGET]) != {0, 1}:
            raise DatasetError(f"{name} must contain both classes; it has {len(part)} rows")
    return parts


# --- Step 3: fill missing values --------------------------------------------


def fit_medians(train: pd.DataFrame) -> dict[str, float]:
    """Learn the replacement values. Give this the training rows only."""
    medians = {name: float(train[name].median()) for name in IMPUTED_COLUMNS}
    unknown = [name for name, value in medians.items() if not np.isfinite(value)]
    if unknown:
        raise DatasetError(f"no training values to learn a median from: {unknown}")
    return medians


def impute(table: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Return a copy with missing values replaced, and marked with 1 in new columns."""
    others = [name for name in BASE_FEATURES if name not in IMPUTED_COLUMNS]
    missing = table[others].columns[table[others].isna().any()].tolist()
    if missing:
        raise DatasetError(
            f"missing values in {missing}, which have no indicator column; decide how to "
            "handle them before adding them to IMPUTED_COLUMNS"
        )
    filled = table.copy()
    for name, indicator in INDICATORS.items():
        filled[indicator] = table[name].isna().astype("int64")
        filled[name] = table[name].fillna(medians[name])
    return filled


def check_dataset(table: pd.DataFrame) -> None:
    """Raise unless a finished table has exactly the agreed columns, all filled."""
    leaks = set(PREDICTORS) & (PROHIBITED_COLUMNS.keys() | set(LABEL_COLUMNS) | set(KEY_COLUMNS))
    if leaks or TARGET in PREDICTORS:
        raise LeakageError(f"not allowed as predictors: {sorted(leaks) or [TARGET]}")
    if list(table.columns) != DATASET_COLUMNS:
        different = sorted(set(table.columns) ^ set(DATASET_COLUMNS))
        raise LeakageError(f"unexpected, missing or reordered columns: {different}")
    if table.isna().any(axis=None) or not np.isfinite(table[PREDICTORS]).all(axis=None):
        raise DatasetError("the finished table has missing or infinite values")


# --- Step 4: summarise ------------------------------------------------------


def _describe(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
    """Summarise one partition, before and after filling missing values."""
    times = after["prediction_time"]
    by_time = times.value_counts(sort=False)
    yes = int(after[TARGET].sum())
    return {
        "rows": len(after),
        "events": int(after["event_id"].nunique()),
        "yes": yes,
        "no": len(after) - yes,
        "yes_share": round(yes / len(after), 4),
        "first_prediction_time": times.min().isoformat(),
        "last_prediction_time": times.max().isoformat(),
        "rows_by_prediction_time": {
            moment.isoformat(): int(count) for moment, count in by_time.items()
        },
        "missing_before": {name: int(before[name].isna().sum()) for name in BASE_FEATURES},
        "missing_after": {name: int(after[name].isna().sum()) for name in BASE_FEATURES},
    }


def label_availability(parts: dict[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
    """Count the markets of each partition that had closed when the next one begins.

    Closing is the earliest moment a result could be known. It is often later.
    """
    names = list(parts)
    result = {}
    for name, following in zip(names, names[1:]):
        begins = parts[following]["prediction_time"].min()
        result[name] = {
            "next_partition": following,
            "next_partition_begins": begins.isoformat(),
            "markets_closed_by_then": int((parts[name]["closed_time"] <= begins).sum()),
            "markets": len(parts[name]),
        }
    return result


# --- Running ----------------------------------------------------------------


def _record_this_module(recorded: dict[str, Any]) -> None:
    """Add this file to the provenance, whose own code check does not cover it."""
    path = Path(__file__).resolve()
    recorded["inputs"] |= provenance.fingerprint_inputs([path])
    git = recorded["git"]
    if git["commit"] is None:
        return
    try:
        # The same command that git_state() uses for the rest of the pipeline.
        changes = provenance._git(provenance.PROJECT_ROOT, "status", "--porcelain", "--", str(path))
        git["dataset_module_matches_commit"] = not changes
    except (OSError, subprocess.SubprocessError):
        git["dataset_module_matches_commit"] = None  # Unknown.
    git["code_matches_commit"] = (
        git["code_matches_commit"] and git["dataset_module_matches_commit"] is True
    )


def _open_inputs(
    features_run: str | None, prices_run: str | None, features_dir: Path, prices_dir: Path
) -> tuple[Path, Path]:
    """Return both run folders, and make sure that they belong together."""
    features_path, features_manifest = provenance.open_run(features_dir, features_run)
    source = features_manifest.get("price_history_run")
    if source is None or prices_run not in (None, source):
        raise DatasetError(f"features {features_path.name} were made from price run {source}")
    prices_path, _ = provenance.open_run(prices_dir, source)
    used = features_manifest.get("provenance", {}).get("inputs", {}).values()
    if provenance.fingerprint(prices_path / "manifest.json") not in used:
        raise DatasetError(f"price run {source} is not the version the features were made from")
    return features_path, prices_path


def prepare_dataset(
    features_run: str | None = None,
    prices_run: str | None = None,
    features_dir: Path = FEATURES_DIR,
    prices_dir: Path = PRICES_DIR,
    datasets_dir: Path = DATASETS_DIR,
) -> Path:
    """Build the dataset in a new folder, and return the folder.

    By default it uses the latest features, and the price run they were made from.
    """
    started = datetime.now(timezone.utc)
    features_path, prices_path = _open_inputs(features_run, prices_run, features_dir, prices_dir)
    features_file, labels_file = features_path / "features.parquet", prices_path / "labels.parquet"
    split_settings = {
        "method": "by prediction_time, keeping each event_id in one partition; no shuffling",
        "periods": {name: list(days) for name, days in SPLITS.items()},
        "timezone": "UTC; both days included",
        "warning": SPLIT_WARNING,
    }
    recorded = provenance.start_provenance(
        {
            "features_run": features_path.name,
            "price_history_run": prices_path.name,
            "predictors": PREDICTORS,
            "target": f"{TARGET}: 1 if yes_won, else 0",
            "imputation": f"median of the training rows, for {', '.join(IMPUTED_COLUMNS)}",
            "split": split_settings,
        },
        random_seed=None,
    )
    recorded["inputs"] = provenance.fingerprint_inputs(
        [
            features_file, features_path / "manifest.json",
            labels_file, prices_path / "manifest.json",
        ]
    )
    _record_this_module(recorded)

    parts = split_by_time(join_labels(pd.read_parquet(features_file), pd.read_parquet(labels_file)))
    medians = fit_medians(parts["train"])
    tables = {name: impute(part, medians)[DATASET_COLUMNS] for name, part in parts.items()}
    for table in tables.values():
        check_dataset(table)

    run_id = provenance.new_run_id(started)
    summary = {
        "run_id": run_id,
        "rows": sum(len(table) for table in tables.values()),
        "metadata_columns": KEY_COLUMNS,
        "predictors": PREDICTORS,
        "target": TARGET,
        "split": split_settings,
        "partitions": {name: _describe(parts[name], tables[name]) for name in tables},
        "label_availability": label_availability(parts),
        "imputation_values": medians,
    }

    run_dir = provenance.create_run_dir(datasets_dir, run_id)
    for name, table in tables.items():
        table.to_parquet(run_dir / f"{name}.parquet", index=False)
    save_json(summary, run_dir / "summary.json")
    outputs = [*(f"{name}.parquet" for name in tables), "summary.json"]
    recorded["outputs"] = {name: provenance.fingerprint(run_dir / name) for name in outputs}
    manifest = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "features_run": features_path.name,
        "price_history_run": prices_path.name,
        "rows_saved": {name: len(table) for name, table in tables.items()},
        "predictors": PREDICTORS,
        "target": TARGET,
        "imputation_values": medians,  # Use these same values for new markets.
        "provenance": recorded,
        "complete": True,
        "error": None,
    }
    save_json(manifest, run_dir / "manifest.json")  # Last: it marks the run as finished.
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare train, validation and test tables.")
    parser.add_argument("--features-run", metavar="RUN_ID", help="feature run (default: latest)")
    parser.add_argument(
        "--prices-run", metavar="RUN_ID", help="must be the run that the features were made from"
    )
    args = parser.parse_args()
    try:
        run_dir = prepare_dataset(args.features_run, args.prices_run)
    except (LeakageError, OSError, ValueError) as error:
        print(f"Preparing the dataset failed: {error}")
        return 1
    print(f"Saved {run_dir}")
    for name in SPLITS:
        table = pd.read_parquet(run_dir / f"{name}.parquet")
        yes = int(table[TARGET].sum())
        print(
            f"{name:<11}{len(table):>4} markets, {table['event_id'].nunique():>3} events, "
            f"{yes:>3} YES, {len(table) - yes:>3} NO"
        )
    print(f"Note: {SPLIT_WARNING}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
