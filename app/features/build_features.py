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

A price counts only from its available_at, the latest moment at which it could have
been seen. Prices available after prediction time are never used.

A feature that cannot be calculated is left as NaN, never filled in: see
MISSING_REASONS. One bad row stops the build. Dropping it instead would hide a fault in an earlier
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

INPUT_COLUMNS = [
    "market_id", "event_id", "observed_at", "available_at", "price", "prediction_time",
]

# For joining, grouping and splitting. These are not model inputs.
KEY_COLUMNS = ["market_id", "event_id", "prediction_time"]

CHANGE_HOURS = 24
ROLLING_SIZES = (3, 7)

# Prices are normally 12 hours apart, so the newest one at any moment is less than 12
# hours old. An older one means that a price is missing.
MAX_PRICE_AGE = pd.Timedelta(seconds=ASSUMED_BUCKET_SECONDS)

# The model inputs. "Eligible" means that available_at is not after prediction time.
FEATURE_COLUMNS = {
    "last_price": "latest eligible YES price, which must be under 12 hours old",
    "price_change_24h": "last_price minus the price available 24 hours before prediction time",
    "rolling_mean_3": "mean of the latest 3 eligible prices",
    "rolling_mean_7": "mean of the latest 7 eligible prices",
    "rolling_std_3": "sample standard deviation (ddof=1) of the latest 3 eligible prices",
    "rolling_std_7": "sample standard deviation (ddof=1) of the latest 7 eligible prices",
    "price_points": "number of eligible prices",
    "price_history_days": "days from the first to the last eligible price, by observed_at",
}

# The only features that may be NaN, and why. Any other missing value is an error.
MISSING_REASONS = {
    "price_change_24h": (
        "no price became available in the 12 hours up to 24 hours before prediction time"
    ),
    "rolling_mean_3": "fewer than 3 eligible prices",
    "rolling_mean_7": "fewer than 7 eligible prices",
    "rolling_std_3": "fewer than 3 eligible prices",
    "rolling_std_7": "fewer than 7 eligible prices",
}

_AFTER = "recorded when collected, usually after the market ended"
_RESULT = "is the result, or reveals it"
_EDITABLE = "can be edited at any time, and the API gives no history of changes"
_CONSTANT = "was 12 for every market, so it tells a model nothing"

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
    "hours_since_last_price": _CONSTANT,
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


def _check_rows(
    table: pd.DataFrame, key: list[str], limits: dict[str, tuple], may_be_missing: set[str]
) -> None:
    """Raise unless rows are complete and unique, with finite numbers within limits."""
    required = table.drop(columns=list(may_be_missing))
    empty = required.columns[required.isna().any()].tolist()
    if empty:
        raise InvalidFeatureError(f"missing values in: {empty}")
    repeated = int(table.duplicated(key).sum())
    if repeated:
        raise InvalidFeatureError(f"{repeated} duplicate rows with the same {' and '.join(key)}")
    for name, (lowest, highest) in limits.items():
        values = table[name]
        if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            raise InvalidFeatureError(f"{name} must hold numbers, not {values.dtype}")
        bad = values.notna() & ~(np.isfinite(values) & values.between(lowest, highest))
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
    _check_rows(prices, ["market_id", "observed_at"], {"price": (0, 1)}, may_be_missing=set())

    # available_at decides what may be used, so it must not claim to be too early.
    earliest = prices["observed_at"] + pd.Timedelta(seconds=ASSUMED_BUCKET_SECONDS)
    early = int((prices["available_at"] < earliest).sum())
    if early:
        raise LeakageError(f"{early} prices have an available_at before their window ends")


def validate_features(table: pd.DataFrame) -> None:
    """Raise unless the table has one complete and possible row per market."""
    check_feature_table(table)
    limits = {
        "last_price": (0, 1),
        "price_change_24h": (-1, 1),
        **{f"rolling_mean_{size}": (0, 1) for size in ROLLING_SIZES},
        **{f"rolling_std_{size}": (0, 1) for size in ROLLING_SIZES},
        "price_points": (1, float("inf")),
        "price_history_days": (0, float("inf")),
    }
    _check_rows(table, ["market_id"], limits, may_be_missing=set(MISSING_REASONS))
    if not pd.api.types.is_integer_dtype(table["price_points"]):
        raise InvalidFeatureError(
            f"price_points must hold whole numbers, not {table['price_points'].dtype}"
        )
    for size in ROLLING_SIZES:  # NaN must mean "too few prices", and nothing else.
        for name in (f"rolling_mean_{size}", f"rolling_std_{size}"):
            if (table[name].isna() != (table["price_points"] < size)).any():
                raise InvalidFeatureError(
                    f"{name} must be missing exactly when a market has fewer than {size} prices"
                )


def is_eligible(prices: pd.DataFrame) -> pd.Series:
    """True for each price that had become available by its prediction time."""
    return prices["available_at"] <= prices["prediction_time"]


def _price_at(prices: pd.DataFrame, moment: pd.Timestamp) -> float:
    """Return the newest price available at a moment, or NaN if it is missing or old.

    Expects one market's prices, from old to new.
    """
    available = prices[prices["available_at"] <= moment]
    if available.empty or moment - available["available_at"].iloc[-1] >= MAX_PRICE_AGE:
        return float("nan")
    return float(available["price"].iloc[-1])


def _market_features(prices: pd.DataFrame) -> dict[str, float]:
    """Calculate the features of one market from its eligible prices, old to new."""
    prediction_time = prices["prediction_time"].iloc[0]
    values = prices["price"].to_numpy()
    observed = prices["observed_at"]

    current = _price_at(prices, prediction_time)
    if pd.isna(current):
        latest = prices.iloc[-1]
        age_hours = (prediction_time - latest["available_at"]) / pd.Timedelta(hours=1)
        limit_hours = MAX_PRICE_AGE / pd.Timedelta(hours=1)
        raise InvalidFeatureError(
            f"market {latest['market_id']} has no recent price: its latest became available "
            f"{age_hours:g} hours before prediction time, and the limit is under {limit_hours:g}"
        )
    earlier = _price_at(prices, prediction_time - pd.Timedelta(hours=CHANGE_HOURS))
    features = {
        "last_price": current,
        "price_change_24h": current - earlier,
        "price_points": len(values),
        "price_history_days": (observed.iloc[-1] - observed.iloc[0]) / pd.Timedelta(days=1),
    }
    for size in ROLLING_SIZES:
        latest = values[-size:]
        enough = len(latest) == size
        features[f"rolling_mean_{size}"] = latest.mean() if enough else float("nan")
        features[f"rolling_std_{size}"] = latest.std(ddof=1) if enough else float("nan")
    return features


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Return one row of features per market that has an eligible price."""
    prices = prices[INPUT_COLUMNS]
    validate_prices(prices)
    if (prices.groupby("market_id")[["event_id", "prediction_time"]].nunique() > 1).any(axis=None):
        raise ValueError("a market has more than one event_id or prediction_time")

    eligible = prices[is_eligible(prices)].sort_values(["market_id", "available_at", "observed_at"])
    rows = [
        {**market[KEY_COLUMNS].iloc[0], **_market_features(market)}
        for _, market in eligible.groupby("market_id")
    ]
    columns = KEY_COLUMNS + list(FEATURE_COLUMNS)
    types = {name: "float64" for name in FEATURE_COLUMNS} | {"price_points": "int64"}
    # Setting the types matters when there are no rows to take them from.
    table = pd.DataFrame(rows, columns=columns).astype(prices[KEY_COLUMNS].dtypes.to_dict() | types)
    validate_features(table)
    return table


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
            "feature_columns": FEATURE_COLUMNS,
            "max_price_age_seconds": MAX_PRICE_AGE.total_seconds(),
        },
        random_seed=None,
    )
    provenance["inputs"] = fingerprint_inputs([prices_file, prices_run / "manifest.json"])

    # Naming the columns means that others are never even loaded.
    prices = pd.read_parquet(prices_file, columns=INPUT_COLUMNS)
    late = int((~is_eligible(prices)).sum())
    if late:  # build_features() would leave them out, but the collector should have.
        raise LeakageError(f"{late} saved prices were not available by their prediction time")
    table = build_features(prices)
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
        "missing_values": {
            name: {"count": int(table[name].isna().sum()), "reason": reason}
            for name, reason in MISSING_REASONS.items()
        },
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
    missing = table[list(MISSING_REASONS)].isna().sum()
    for name, count in missing[missing > 0].items():
        print(f"Missing {name}: {count} ({MISSING_REASONS[name]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
