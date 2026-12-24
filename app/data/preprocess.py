"""Turn raw Polymarket JSON into one clean table, plus a data quality report.

Reads:   data/raw/markets/*/page_*.json, and data/raw/markets.json if present
Writes:  data/processed/markets.parquet
         data/processed/data_quality_report.json

Raw files are never changed, so the outputs can always be rebuilt. Run from the
project root:

    .\\.venv\\Scripts\\python.exe -m app.data.preprocess
"""

import argparse
import json
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.data.collect_markets import PROJECT_ROOT, extract_market

logger = logging.getLogger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Fields needed here that extract_market() does not return: our name -> API name.
EXTRA_FIELDS = {
    "archived": "archived",
    "resolution_status": "umaResolutionStatus",
    "last_trade_price": "lastTradePrice",
    "best_bid": "bestBid",
    "best_ask": "bestAsk",
}

TEXT_COLUMNS = [
    "market_id", "condition_id", "slug", "question", "description", "category",
    "resolution_status",
]
BOOLEAN_COLUMNS = ["active", "closed", "archived"]
AMOUNT_COLUMNS = ["volume", "liquidity"]  # Must be zero or more.
PRICE_COLUMNS = ["last_trade_price", "best_bid", "best_ask"]  # Must be 0 to 1.
DATE_COLUMNS = [
    "created_at", "start_date", "end_date", "closed_time", "updated_at", "collected_at",
]
TEXT_LIST_COLUMNS = ["outcomes", "token_ids", "tags", "event_ids"]

# extract_market() reports unreadable fields by API name; we report column names.
API_TO_COLUMN = {"outcomePrices": "outcome_prices", "clobTokenIds": "token_ids"}


class PreprocessingError(Exception):
    """There is no usable raw data to process."""


# --- Step 1: read -----------------------------------------------------------


def _read_collected_at(run_dir: Path) -> str | None:
    """Return when a collection run started, or None if it is not recorded."""
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        return manifest.get("started_at")
    except (OSError, ValueError, AttributeError):
        return None


def read_raw_markets(raw_dir: Path) -> tuple[list[tuple[Any, str | None]], dict[str, Any]]:
    """Return (market, collected_at) pairs and a summary of the files read.

    An unusable file is skipped and reported, so it cannot block the others.
    """
    paths = sorted((raw_dir / "markets").glob("*/page_*.json"))
    single_file = raw_dir / "markets.json"  # Written by the first collector.
    if single_file.exists():
        paths.insert(0, single_file)

    markets: list[tuple[Any, str | None]] = []
    skipped = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            skipped.append({"file": path.relative_to(raw_dir).as_posix(), "reason": str(error)})
            continue
        items = data.get("markets") if isinstance(data, dict) else data
        if not isinstance(items, list):
            skipped.append(
                {"file": path.relative_to(raw_dir).as_posix(), "reason": "no list of markets"}
            )
            continue
        collected_at = None if path == single_file else _read_collected_at(path.parent)
        markets.extend((item, collected_at) for item in items)

    return markets, {"files_read": len(paths) - len(skipped), "files_skipped": skipped}


# --- Step 2: normalize ------------------------------------------------------


def normalize_markets(
    markets: list[tuple[Any, str | None]],
) -> tuple[pd.DataFrame, list[str]]:
    """Build a table with the same columns for every market.

    Returns the table and the reasons any records were rejected.
    """
    rows, rejected = [], []
    for market, collected_at in markets:
        try:
            row = extract_market(market)
        except ValueError as error:
            rejected.append(str(error))
            continue
        for column, api_name in EXTRA_FIELDS.items():
            row[column] = market.get(api_name)
        row["collected_at"] = collected_at
        row["invalid_fields"] = [
            API_TO_COLUMN.get(name, name) for name in row.pop("unreadable_fields")
        ]
        rows.append(row)
    return pd.DataFrame(rows, dtype="object"), rejected


# --- Steps 3 and 4: convert types, turning invalid values into missing ones --


def _clean_text(value: Any) -> str | None:
    """Trim text; blank text counts as missing."""
    return (value.strip() or None) if isinstance(value, str) else None


def _clean_text_list(value: Any) -> list[str] | None:
    """Keep a list only if every item is text."""
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return None


def _clean_prices(value: Any) -> list[float] | None:
    """Convert outcome prices to numbers; reject the list if any is not 0 to 1."""
    if not isinstance(value, list) or any(isinstance(item, bool) for item in value):
        return None
    try:
        prices = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    return prices if all(0 <= price <= 1 for price in prices) else None


def _to_number(values: pd.Series, maximum: float) -> pd.Series:
    """Convert to float; anything non-numeric or outside 0..maximum is missing."""
    values = values.mask(values.map(lambda value: not isinstance(value, (int, float, str))))
    values = values.mask(values.map(lambda value: isinstance(value, bool)))
    numbers = pd.to_numeric(values, errors="coerce").astype("float64")
    return numbers.where(np.isfinite(numbers) & numbers.between(0, maximum))


def _to_date(values: pd.Series) -> pd.Series:
    """Convert ISO 8601 text to UTC timestamps; anything else is missing."""
    text = values.map(_clean_text).astype("string")
    return pd.to_datetime(text, format="ISO8601", utc=True, errors="coerce")


def _map_objects(values: pd.Series, function: Callable[[Any], Any]) -> pd.Series:
    """Apply a function and keep plain Python objects, such as lists."""
    return pd.Series([function(value) for value in values], index=values.index, dtype="object")


def _is_present(value: Any) -> bool:
    """True unless a value is None, NaN or blank text."""
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, (list, dict)) or not pd.isna(value)


def convert_types(table: pd.DataFrame) -> pd.DataFrame:
    """Give each column one type. Values that do not fit become missing.

    Each row's 'invalid_fields' lists what was present but unusable, which keeps
    "the API sent something bad" distinct from "the API sent nothing".
    """
    converted: dict[str, pd.Series] = {}
    for column in TEXT_COLUMNS:
        converted[column] = table[column].map(_clean_text).astype("string")
    for column in BOOLEAN_COLUMNS:
        is_bool = table[column].map(lambda value: isinstance(value, bool))
        converted[column] = table[column].where(is_bool, None).astype("boolean")
    for column in AMOUNT_COLUMNS:
        converted[column] = _to_number(table[column], maximum=float("inf"))
    for column in PRICE_COLUMNS:
        converted[column] = _to_number(table[column], maximum=1.0)
    for column in DATE_COLUMNS:
        converted[column] = _to_date(table[column])
    for column in TEXT_LIST_COLUMNS:
        converted[column] = _map_objects(table[column], _clean_text_list)
    converted["outcome_prices"] = _map_objects(table["outcome_prices"], _clean_prices)

    invalid = [list(names) for names in table["invalid_fields"]]
    for column, values in converted.items():
        became_missing = table[column].map(_is_present) & values.isna()
        for position in np.flatnonzero(became_missing):
            invalid[position].append(column)
    converted["invalid_fields"] = pd.Series(invalid, index=table.index, dtype="object")
    return pd.DataFrame(converted)


# --- Step 5: remove duplicates ----------------------------------------------


def remove_duplicates(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the most recently updated record of each market.

    The same market can appear in several runs, for example first as open and
    later as closed. Undated records are kept only if there is nothing better.
    """
    ordered = table.sort_values(
        ["updated_at", "collected_at"], na_position="first", kind="stable"
    )
    latest = ordered.drop_duplicates(subset="market_id", keep="last")
    return latest.sort_index().reset_index(drop=True)


# --- Step 6: status and outcome ---------------------------------------------


def classify_market(
    active: bool | None,
    closed: bool | None,
    archived: bool | None,
    resolution_status: str | None,
    outcomes: list[str] | None,
    prices: list[float] | None,
) -> dict[str, Any]:
    """Decide one market's status and, only if it is proven, its winner.

    market_status:
        active    open for trading
        closed    trading has ended, but no confirmed resolution
        resolved  closed, and the API reports the resolution as final
        inactive  not closed, but switched off or archived
        unknown   the flags needed to decide are missing

    outcome_check explains why a winner was or was not recorded.
    """
    if closed is None:
        status = "unknown"
    elif closed:
        status = "resolved" if resolution_status == "resolved" else "closed"
    elif active is None:
        status = "unknown"
    else:
        status = "active" if active and not archived else "inactive"

    winner = None
    if status != "resolved":
        check = "not_resolved"
        if resolution_status == "resolved":
            check = "conflict_resolved_but_not_closed"
    elif not outcomes or not prices or len(outcomes) != len(prices):
        check = "outcomes_or_prices_unusable"
    elif prices.count(1.0) == 1 and prices.count(0.0) == len(prices) - 1:
        check = "winner_verified"
        winner = outcomes[prices.index(1.0)]
    elif len(prices) > 1 and all(price == 1 / len(prices) for price in prices):
        check = "split_no_winner"  # For example 50/50: every side is paid equally.
    else:
        check = "prices_not_final"

    # A YES/NO label only makes sense if the outcomes really are Yes and No.
    yes_won = None
    if winner is not None and {name.strip().lower() for name in outcomes} == {"yes", "no"}:
        yes_won = winner.strip().lower() == "yes"

    return {
        "market_status": status,
        "outcome_check": check,
        "winning_outcome": winner,
        "yes_won": yes_won,
    }


def add_status(table: pd.DataFrame) -> pd.DataFrame:
    """Add market_status, outcome_check, winning_outcome and yes_won."""
    columns = [
        "active", "closed", "archived", "resolution_status", "outcomes", "outcome_prices",
    ]
    results = []
    for values in zip(*(table[column] for column in columns)):
        # pandas has its own missing value; use None so that plain checks work.
        cleaned = [value if _is_present(value) else None for value in values]
        results.append(classify_market(*cleaned))

    status = pd.DataFrame(results, index=table.index).astype(
        {
            "market_status": "string",
            "outcome_check": "string",
            "winning_outcome": "string",
            "yes_won": "boolean",
        }
    )
    return pd.concat([table, status], axis=1)


# --- Step 7: report, save and run -------------------------------------------


def _counts(values: pd.Series) -> dict[str, int]:
    return {str(name): int(count) for name, count in values.value_counts().items()}


def build_report(
    table: pd.DataFrame,
    files: dict[str, Any],
    records_read: int,
    rejected: list[str],
    duplicates_removed: int,
) -> dict[str, Any]:
    """Summarise what was read, what was changed and how complete the data is."""
    numeric = {}
    for column in AMOUNT_COLUMNS + PRICE_COLUMNS:
        values = table[column].dropna()
        numeric[column] = {
            "count": len(values),
            "zeros": int((values == 0).sum()),
            "min": float(values.min()) if len(values) else None,
            "median": float(values.median()) if len(values) else None,
            "max": float(values.max()) if len(values) else None,
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **files,
        "records_read": records_read,
        "records_rejected": len(rejected),
        "rejection_reasons": _counts(pd.Series(rejected, dtype="object")),
        "duplicates_removed": duplicates_removed,
        "rows_saved": len(table),
        "market_status": _counts(table["market_status"]),
        "outcome_check": _counts(table["outcome_check"]),
        "yes_no_labels": _counts(table["yes_won"].dropna()),
        "missing_values": {
            column: {"count": int(count), "percent": round(100 * count / len(table), 1)}
            for column, count in table.isna().sum().items()
            if count
        },
        "invalid_values": _counts(table["invalid_fields"].explode().dropna()),
        "numeric_summary": numeric,
    }


def preprocess(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Run every step, save the table and the report, and return the report."""
    markets, files = read_raw_markets(raw_dir)
    for item in files["files_skipped"]:
        logger.warning("Skipped %s: %s", item["file"], item["reason"])

    normalized, rejected = normalize_markets(markets)
    if normalized.empty:
        raise PreprocessingError(f"no usable market records found in {raw_dir}")

    converted = convert_types(normalized)
    unique = remove_duplicates(converted)
    table = add_status(unique)
    report = build_report(
        table, files, len(markets), rejected, duplicates_removed=len(converted) - len(unique)
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(processed_dir / "markets.parquet", index=False)
    (processed_dir / "data_quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess raw Polymarket data.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        report = preprocess(args.raw_dir, args.output_dir)
    except (PreprocessingError, OSError) as error:
        logger.error("Preprocessing failed: %s", error)
        return 1

    print(
        f"Read {report['records_read']} records from {report['files_read']} files; "
        f"rejected {report['records_rejected']}, "
        f"removed {report['duplicates_removed']} duplicates, "
        f"saved {report['rows_saved']} markets."
    )
    print(f"Status:           {report['market_status']}")
    print(f"Outcome check:    {report['outcome_check']}")
    print(f"YES won (labels): {report['yes_no_labels'] or 'none'}")
    print(f"Invalid values:   {report['invalid_values'] or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
