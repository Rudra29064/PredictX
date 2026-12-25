"""Turn raw Polymarket JSON into one clean table, plus a data quality report.

Reads:   data/raw/markets/<run_id>/, but only runs whose manifest.json shows that
         they finished without errors. The report lists every decision.
Writes:  data/processed/market_tables/<run_id>/, a new folder every time
             markets.parquet
             data_quality_report.json
             manifest.json      the code, settings, inputs and outputs of this run

Raw files are never changed. An older table can be rebuilt only while the raw runs
it was made from still exist: see app/provenance.py.

markets.parquet describes markets as they were when COLLECTED, usually after they
ended. It is for selecting and labelling markets, never a source of model
features: see app/features/build_features.py.

Run from the project root:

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

from app.data.collect_markets import (
    PROJECT_ROOT,
    APIError,
    check_filters,
    extract_market,
    parse_utc_datetime,
    save_json,
    validate_page,
)
from app.provenance import (
    create_run_dir,
    fingerprint,
    fingerprint_inputs,
    new_run_id,
    start_provenance,
)

logger = logging.getLogger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MARKET_TABLES_DIR = PROJECT_ROOT / "data" / "processed" / "market_tables"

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
TEXT_LIST_COLUMNS = ["outcomes", "token_ids", "tags"]
ID_LIST_COLUMNS = ["event_ids", "series_ids"]

# extract_market() reports unreadable fields by API name; we report column names.
API_TO_COLUMN = {"outcomePrices": "outcome_prices", "clobTokenIds": "token_ids"}


class PreprocessingError(Exception):
    """There is no usable raw data to process."""


# --- Step 1: read -----------------------------------------------------------


MANIFEST_TYPES = {"complete": bool, "closed": bool, "pages": int, "markets_received": int}


def _read_pages(run_dir: Path, manifest: dict[str, Any]) -> list[Any]:
    """Return the markets of a run, or raise APIError if its files are damaged."""
    expected = [f"page_{number:04d}.json" for number in range(1, manifest["pages"] + 1)]
    found = {path.name for path in run_dir.glob("page_*.json")}
    missing = [name for name in expected if name not in found]
    extra = sorted(found - set(expected))
    if not expected or missing or extra:
        raise APIError(
            f"manifest lists {len(expected)} pages; missing: {missing}, unexpected: {extra}"
        )

    markets: list[Any] = []
    for name in expected:
        try:
            page, cursor = validate_page(
                json.loads((run_dir / name).read_text(encoding="utf-8"))
            )
        except (OSError, ValueError, APIError) as error:
            raise APIError(f"unusable page {name}: {error}") from error
        if name == expected[-1] and cursor is not None:
            raise APIError(f"the last page, {name}, points to another page")
        if name != expected[-1] and cursor is None:
            raise APIError(f"{name} says it is the last page, but more follow")
        markets.extend(page)

    if len(markets) != manifest["markets_received"]:
        raise APIError(
            f"manifest lists {manifest['markets_received']} markets but the pages "
            f"hold {len(markets)}"
        )
    return markets


def _load_run(run_dir: Path) -> tuple[list[Any], str | None, str | None]:
    """Return (markets, collected_at, reason to exclude the run or None).

    A run is used only if its manifest proves that it finished without errors, its
    pages agree with the manifest, and its markets match the filters it asked for.
    Otherwise none of its markets are used, even if they look valid: they may be
    the wrong markets, or a one-sided sample.
    """
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], None, "no manifest"
    except (OSError, ValueError) as error:
        return [], None, f"unreadable manifest: {error}"
    if not isinstance(manifest, dict) or "error" not in manifest:
        return [], None, "malformed manifest: no 'error' entry"

    collected_at = manifest.get("started_at")
    if manifest["error"] is not None:
        return [], collected_at, f"run failed: {manifest['error']}"
    wrong = [name for name, kind in MANIFEST_TYPES.items() if type(manifest.get(name)) is not kind]
    if wrong:
        return [], collected_at, f"malformed manifest: missing or invalid {wrong}"
    if not manifest["complete"]:
        return [], collected_at, "run is incomplete: it stopped before the last page"

    try:
        earliest, latest = (
            parse_utc_datetime(manifest[name]) if manifest.get(name) is not None else None
            for name in ("end_date_min", "end_date_max")
        )
    except (TypeError, ValueError) as error:
        return [], collected_at, f"malformed manifest: invalid date range: {error}"
    try:
        markets = _read_pages(run_dir, manifest)
        check_filters(markets, manifest["closed"], earliest, latest)
    except APIError as error:
        return [], collected_at, f"damaged run: {error}"
    return markets, collected_at, None


def read_raw_markets(
    raw_dir: Path,
) -> tuple[list[tuple[Any, str | None]], list[dict[str, Any]]]:
    """Return (market, collected_at) pairs, and the decision made about each run."""
    markets: list[tuple[Any, str | None]] = []
    decisions: list[dict[str, Any]] = []
    for run_dir in sorted(path for path in (raw_dir / "markets").glob("*") if path.is_dir()):
        items, collected_at, reason = _load_run(run_dir)
        markets.extend((item, collected_at) for item in items)
        decisions.append(
            {
                "run": f"markets/{run_dir.name}",
                "included": reason is None,
                "reason": reason or "complete, without errors",
                "records": len(items),
            }
        )
    if (raw_dir / "markets.json").exists():  # Written by the first collector.
        decisions.append(
            {"run": "markets.json", "included": False, "reason": "no manifest", "records": 0}
        )
    return markets, decisions


# --- Step 2: normalize ------------------------------------------------------


def _series_ids(market: dict[str, Any]) -> list[Any] | None:
    """Return the IDs of the recurring series that a market's events belong to."""
    events = market.get("events")
    if not isinstance(events, list):
        return None
    series = [
        item
        for event in events if isinstance(event, dict)
        for item in event.get("series") or [] if isinstance(item, dict)
    ]
    return [item["id"] for item in series if "id" in item]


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
        row["series_ids"] = _series_ids(market)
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


def canonical_id(value: Any) -> str | None:
    """Return one text form for an ID, so that 10, 10.0, "10" and " 10 " are equal.

    Polymarket's APIs are not consistent: Gamma sends event IDs as text, while the
    Data API sends the same IDs as numbers.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int):
        return str(value) if value >= 0 else None
    if isinstance(value, str) and value.strip():
        text = value.strip()
        return str(int(text)) if text.isascii() and text.isdigit() else text
    return None


def _clean_id_list(value: Any) -> list[str] | None:
    """Return the usable IDs in canonical form, in order, without repeats."""
    if not isinstance(value, list):
        return None
    ids = [canonical_id(item) for item in value]
    return list(dict.fromkeys(item for item in ids if item is not None))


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
    for column in ID_LIST_COLUMNS:
        converted[column] = _map_objects(table[column], _clean_id_list)
    converted["outcome_prices"] = _map_objects(table["outcome_prices"], _clean_prices)

    invalid = [list(names) for names in table["invalid_fields"]]
    for column, values in converted.items():
        became_missing = table[column].map(_is_present) & values.isna()
        for position in np.flatnonzero(became_missing):
            invalid[position].append(column)
    for column in ID_LIST_COLUMNS:  # Report a list even if only some IDs are unusable.
        for names, value in zip(invalid, table[column]):
            if isinstance(value, list) and any(canonical_id(item) is None for item in value):
                names.append(column)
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


def add_event_id(table: pd.DataFrame) -> pd.DataFrame:
    """Add event_id: one ID shared by all markets that must stay together.

    Markets of one event share a result (only one candidate wins), so they must
    never be divided between training and test data. Markets linked through
    several events are joined into one group, named after its smallest event ID.
    A market without an event gets a group of its own, so event_id is never empty.
    """
    parent: dict[str, str] = {}

    def find(event: str) -> str:
        while parent.setdefault(event, event) != event:
            event = parent[event]
        return event

    keys = []
    for market_id, events in zip(table["market_id"], table["event_ids"]):
        ids = _clean_id_list(list(events)) if events is not None else None
        keys.append(ids or [f"market-{market_id}"])
    for events in keys:
        for other in events[1:]:
            first, second = sorted((find(events[0]), find(other)), key=lambda e: (len(e), e))
            parent[second] = first
    groups = pd.Series([find(events[0]) for events in keys], index=table.index, dtype="string")
    return table.assign(event_id=groups)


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
    decisions: list[dict[str, Any]],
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
        "runs_included": sum(decision["included"] for decision in decisions),
        "runs_excluded": sum(not decision["included"] for decision in decisions),
        "run_decisions": decisions,
        "records_read": records_read,
        "records_rejected": len(rejected),
        "rejection_reasons": _counts(pd.Series(rejected, dtype="object")),
        "duplicates_removed": duplicates_removed,
        "rows_saved": len(table),
        "events": int(table["event_id"].nunique()),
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


def preprocess(raw_dir: Path = RAW_DIR, tables_dir: Path = MARKET_TABLES_DIR) -> dict[str, Any]:
    """Run every step, save the results in a new folder, and return the report."""
    started = datetime.now(timezone.utc)
    provenance = start_provenance({"raw_dir": str(raw_dir)}, random_seed=None)
    # Excluded runs are inputs too: the report explains why they were left out.
    sources = sorted(path for path in (raw_dir / "markets").glob("*") if path.is_dir())
    if (raw_dir / "markets.json").exists():
        sources.append(raw_dir / "markets.json")
    provenance["inputs"] = fingerprint_inputs(sources)

    markets, decisions = read_raw_markets(raw_dir)
    for decision in decisions:
        if not decision["included"]:
            logger.warning("Left out %s: %s", decision["run"], decision["reason"])

    normalized, rejected = normalize_markets(markets)
    if normalized.empty:
        raise PreprocessingError(f"no usable market records in complete runs in {raw_dir}")

    converted = convert_types(normalized)
    unique = remove_duplicates(converted)
    table = add_status(add_event_id(unique))
    report = build_report(
        table, decisions, len(markets), rejected, duplicates_removed=len(converted) - len(unique)
    )

    run_id = new_run_id(started)
    report = {"run_id": run_id, **report}
    run_dir = create_run_dir(tables_dir, run_id)
    table.to_parquet(run_dir / "markets.parquet", index=False)
    save_json(report, run_dir / "data_quality_report.json")
    provenance["outputs"] = {
        name: fingerprint(run_dir / name)
        for name in ("markets.parquet", "data_quality_report.json")
    }
    manifest = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "rows_saved": len(table),
        "provenance": provenance,
        "complete": True,
        "error": None,
    }
    save_json(manifest, run_dir / "manifest.json")  # Last: it marks the run as finished.
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess raw Polymarket data.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=MARKET_TABLES_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        report = preprocess(args.raw_dir, args.output_dir)
    except (PreprocessingError, OSError) as error:
        logger.error("Preprocessing failed: %s", error)
        return 1

    print(f"Run {report['run_id']}")
    print(
        f"Read {report['records_read']} records from {report['runs_included']} complete runs "
        f"({report['runs_excluded']} left out); "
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
