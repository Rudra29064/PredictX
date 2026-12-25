"""Build the table of model inputs from prices known at prediction time.

Raw data, labels and features are kept apart:

    data/raw/                                     what the APIs sent
    data/processed/market_tables/<run>/           markets as they were when collected
    data/processed/price_history/<run>/labels.parquet     the results
    data/processed/features/<run>/                this module's output, a new run each time

This module reads only prices.parquet, and only the columns it names. A column may
enter the output only if it is listed in KEY_COLUMNS or FEATURE_COLUMNS, so a new
column elsewhere in the project cannot slip in. Labels are never read here; join
them on market_id when training. The manifest names the price run to join with.

One bad row stops the build. Dropping it instead would hide a fault in an earlier
step, and quietly change which markets the model sees.

Run from the project root, after app.data.collect_price_history:

    .\\.venv\\Scripts\\python.exe -m app.features.build_features
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.data.collect_markets import save_json
from app.data.collect_price_history import ASSUMED_BUCKET_SECONDS
from app.data.collect_price_history import PROCESSED_DIR as PRICES_DIR
from app.provenance import (
    create_run_dir,
    fingerprint,
    fingerprint_inputs,
    new_run_id,
    open_run,
    start_provenance,
)

FEATURES_DIR = PRICES_DIR.parent / "features"

INPUT_COLUMNS = ["market_id", "event_id", "observed_at", "price", "prediction_time"]

# For joining, grouping and splitting. These are not model inputs.
KEY_COLUMNS = ["market_id", "event_id", "prediction_time"]

# The model inputs, each with the reason it was known at prediction time.
FEATURE_COLUMNS = {
    "last_price": "last YES price whose assumed window ended by prediction time",
    "hours_since_last_price": "prediction time minus the time of that price",
    "price_points": "number of prices before prediction time",
    "price_history_days": "prediction time minus the time of the first price",
}

_AFTER = "recorded when collected, usually after the market ended"
_RESULT = "is the result, or reveals it"
_EDITABLE = "can be edited at any time, and the API gives no history of changes"

# Never allowed, even if someone adds one to FEATURE_COLUMNS by mistake. A name that
# is missing here is still refused, because it is not in the lists above.
PROHIBITED_COLUMNS = {
    "volume": _AFTER,
    "liquidity": _AFTER,
    "last_trade_price": _AFTER,
    "best_bid": _AFTER,
    "best_ask": _AFTER,
    "updated_at": _AFTER,
    "collected_at": _AFTER,
    "active": _AFTER,
    "closed": _AFTER,
    "archived": _AFTER,
    "invalid_fields": _AFTER,
    "outcome_prices": _RESULT,
    "winning_outcome": _RESULT,
    "yes_won": _RESULT,
    "market_status": _RESULT,
    "resolution_status": _RESULT,
    "outcome_check": _RESULT,
    "closed_time": _RESULT,
    "winning_token_id": _RESULT,
    "verification_source": _RESULT,
    "verified_token_id": _RESULT,
    "verified_final_price": _RESULT,
    "evidence_file": _RESULT,
    "evidence_requested_at": _RESULT,
    "gamma_resolution_status": _RESULT,
    "gamma_winning_outcome": _RESULT,
    "question": _EDITABLE,
    "description": _EDITABLE,
    "slug": _EDITABLE,
    "category": _EDITABLE,
    "tags": _EDITABLE,
    "start_date": _EDITABLE,
    "end_date": _EDITABLE,
}


class LeakageError(Exception):
    """The feature table contains, or was built from, something it must not."""


class InvalidFeatureError(ValueError):
    """A row is missing, repeated, or holds a value that cannot be right."""


def check_feature_table(table: pd.DataFrame) -> None:
    """Raise unless the table has exactly the allowed columns."""
    allowed = set(KEY_COLUMNS) | set(FEATURE_COLUMNS)
    for name in sorted((allowed | set(table.columns)) & PROHIBITED_COLUMNS.keys()):
        raise LeakageError(f"'{name}' must not be a feature: {PROHIBITED_COLUMNS[name]}")
    unexpected = sorted(set(table.columns) - allowed)
    if unexpected:
        raise LeakageError(f"columns not in the allowlist: {unexpected}")
    missing = sorted(allowed - set(table.columns))
    if missing:
        raise LeakageError(f"expected columns are missing: {missing}")


def _check_rows(table: pd.DataFrame, key: list[str], limits: dict[str, tuple]) -> None:
    """Raise unless rows are complete and unique, with finite numbers within limits."""
    empty = table.columns[table.isna().any()].tolist()
    if empty:
        raise InvalidFeatureError(f"missing values in: {empty}")
    repeated = int(table.duplicated(key).sum())
    if repeated:
        raise InvalidFeatureError(f"{repeated} duplicate rows with the same {' and '.join(key)}")
    for name, (lowest, highest) in limits.items():
        values = table[name]
        if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            raise InvalidFeatureError(f"{name} must hold numbers, not {values.dtype}")
        bad = ~(np.isfinite(values) & values.between(lowest, highest))
        if bad.any():
            row = table.loc[bad].iloc[0]
            raise InvalidFeatureError(
                f"{name} must be finite and from {lowest} to {highest}; {int(bad.sum())} rows "
                f"are not, such as {row[name]} for market {row['market_id']}"
            )


def validate_prices(prices: pd.DataFrame) -> None:
    """Raise unless every input price is usable.

    Checking only the finished table is not enough. pandas skips a missing last price
    and uses an older one, and drops rows without a market_id, both silently.
    """
    _check_rows(prices, ["market_id", "observed_at"], {"price": (0, 1)})


def validate_features(table: pd.DataFrame) -> None:
    """Raise unless the table has one complete and possible row per market."""
    check_feature_table(table)
    limits = {
        "last_price": (0, 1),
        "hours_since_last_price": (0, float("inf")),
        "price_points": (1, float("inf")),
        "price_history_days": (0, float("inf")),
    }
    _check_rows(table, ["market_id"], limits)
    if not pd.api.types.is_integer_dtype(table["price_points"]):
        raise InvalidFeatureError(
            f"price_points must hold whole numbers, not {table['price_points'].dtype}"
        )


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Return one row of features per market."""
    prices = prices[INPUT_COLUMNS].sort_values(["market_id", "observed_at"])
    validate_prices(prices)

    # The collector already ensures this. Check again, as mistakes here are costly.
    window_end = prices["observed_at"] + pd.Timedelta(seconds=ASSUMED_BUCKET_SECONDS)
    late = int((window_end > prices["prediction_time"]).sum())
    if late:
        raise LeakageError(f"{late} prices may be from after their prediction time")

    markets = prices.groupby("market_id")
    if (markets[["event_id", "prediction_time"]].nunique() > 1).any(axis=None):
        raise ValueError("a market has more than one event_id or prediction_time")

    table = markets.agg(
        event_id=("event_id", "first"),
        prediction_time=("prediction_time", "first"),
        first_time=("observed_at", "first"),
        last_time=("observed_at", "last"),
        last_price=("price", "last"),
        price_points=("price", "size"),
    ).reset_index()
    since_last = table["prediction_time"] - table["last_time"]
    since_first = table["prediction_time"] - table["first_time"]
    table["hours_since_last_price"] = since_last.dt.total_seconds() / 3600
    table["price_history_days"] = since_first.dt.total_seconds() / 86_400

    table = table.drop(columns=["first_time", "last_time"])
    validate_features(table)
    return table[KEY_COLUMNS + list(FEATURE_COLUMNS)]


def build_from_run(
    run_id: str | None = None, prices_dir: Path = PRICES_DIR, features_dir: Path = FEATURES_DIR
) -> Path:
    """Build the features of a price run (the latest by default) in a new folder.

    Returns the features file. Nothing is written if anything is wrong.
    """
    started = datetime.now(timezone.utc)
    prices_run, prices_manifest = open_run(prices_dir, run_id)
    prices_file = prices_run / "prices.parquet"
    provenance = start_provenance(
        {
            "price_history_run": prices_run.name,
            "horizon_days": prices_manifest.get("horizon_days"),
            "assumed_bucket_seconds": ASSUMED_BUCKET_SECONDS,
            "feature_columns": list(FEATURE_COLUMNS),
        },
        random_seed=None,
    )
    provenance["inputs"] = fingerprint_inputs([prices_file, prices_run / "manifest.json"])

    # Naming the columns means that others are never even loaded.
    table = build_features(pd.read_parquet(prices_file, columns=INPUT_COLUMNS))
    expected = prices_manifest.get("market_status", {}).get("ok", 0)
    if len(table) != expected:
        raise InvalidFeatureError(
            f"the price run has {expected} usable markets, but {len(table)} have features"
        )

    feature_run = new_run_id(started)
    run_dir = create_run_dir(features_dir, feature_run)
    output = run_dir / "features.parquet"
    table.to_parquet(output, index=False)
    provenance["outputs"] = {output.name: fingerprint(output)}
    manifest = {
        "run_id": feature_run,
        "started_at": started.isoformat(),
        "price_history_run": prices_run.name,  # Join with the labels of this run.
        "rows_saved": len(table),
        "events": int(table["event_id"].nunique()),
        "provenance": provenance,
        "complete": True,
        "error": None,
    }
    save_json(manifest, run_dir / "manifest.json")  # Last: it marks the run as finished.
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Build features known at prediction time.")
    parser.add_argument("--run", metavar="RUN_ID", help="price history run (default: latest)")
    args = parser.parse_args()
    try:
        output = build_from_run(args.run)
    except (LeakageError, OSError, ValueError) as error:
        print(f"Building features failed: {error}")
        return 1
    table = pd.read_parquet(output)
    print(f"Saved {len(table)} markets from {table['event_id'].nunique()} events to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
