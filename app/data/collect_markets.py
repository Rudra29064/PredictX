"""Collect prediction market metadata from the public Polymarket Gamma API.

Each run writes to new files and never overwrites an earlier run:

    data/raw/markets/<run_id>/page_0001.json   responses exactly as received
    data/raw/markets/<run_id>/manifest.json    what was requested, and the result
    data/processed/markets/<run_id>.json       the useful fields, one record each

Run from the project root:

    .\\.venv\\Scripts\\python.exe -m app.data.collect_markets --max-pages 5

Add --closed for closed markets, and --end-date-min / --end-date-max to limit the
scheduled end date (UTC, both ends included). A date on its own means midnight at
the START of that day, so "--end-date-max 2025-06-08" leaves out most of 8 June.

app.data.preprocess only uses complete runs, so finish with --all, or with enough
--max-pages to reach the end.
"""

import argparse
import json
import logging
import math
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from app.provenance import (
    PROJECT_ROOT,
    create_run_dir,
    fingerprint,
    new_run_id,
    start_provenance,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://gamma-api.polymarket.com/markets/keyset"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "markets"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "markets"

MAX_PAGE_SIZE = 100  # The API never returns more than this per page.
TIMEOUT = (10, 30)  # Seconds to wait for (a connection, each read of data).
MAX_ATTEMPTS = 4
MAX_WAIT_SECONDS = 60.0
RETRY_STATUSES = {429, 500, 502, 503, 504}  # Temporary problems worth retrying.


class APIError(Exception):
    """An API could not be reached, or returned something unusable."""


GammaAPIError = APIError  # The original name, kept so existing code still works.


# --- Dates ------------------------------------------------------------------


def parse_utc_datetime(text: str) -> datetime:
    """Read an ISO date or timestamp. Without a timezone, UTC is assumed.

    A date on its own means midnight at the start of that day, as in the API.
    """
    return _as_utc(datetime.fromisoformat(text))


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _date_filters(earliest: datetime | None, latest: datetime | None) -> dict[str, str]:
    """Return the API parameters for an end-date range, both ends inclusive."""
    if earliest and latest and earliest >= latest:
        raise ValueError("end_date_min must be earlier than end_date_max")
    limits = {"end_date_min": earliest, "end_date_max": latest}
    return {
        name: moment.isoformat().replace("+00:00", "Z")
        for name, moment in limits.items()
        if moment is not None
    }


def _in_range(market: Any, earliest: datetime | None, latest: datetime | None) -> bool:
    """True if a market's end date is readable and inside the range."""
    try:
        end_date = parse_utc_datetime(market["endDate"])
    except (KeyError, TypeError, ValueError):
        return False
    return (earliest is None or end_date >= earliest) and (latest is None or end_date <= latest)


def check_filters(
    markets: list[Any], closed: bool, earliest: datetime | None, latest: datetime | None
) -> None:
    """Raise if any market does not match the filters we asked for.

    The API ignores parameters it does not recognise, so without this check a
    renamed filter would silently return the wrong markets.
    """
    wrong_state = sum(
        isinstance(market, dict) and market.get("closed") is (not closed) for market in markets
    )
    if wrong_state:
        raise APIError(
            f"{wrong_state} of {len(markets)} markets do not have closed={closed}; "
            "the API may have ignored the filter"
        )
    if earliest is None and latest is None:
        return
    outside = sum(not _in_range(market, earliest, latest) for market in markets)
    if outside:
        raise APIError(
            f"{outside} of {len(markets)} markets are outside the requested end-date "
            "range; the API may have ignored the filter"
        )


# --- Fetching ---------------------------------------------------------------


def _retry_wait(attempt: int, response: requests.Response | None) -> float:
    """Seconds to wait: the server's Retry-After if given, else 1, 2, 4..."""
    wait = 2.0 ** (attempt - 1)
    if response is not None:
        retry_after = response.headers.get("Retry-After", "")
        if retry_after.isdecimal():
            wait = float(retry_after)
    return min(wait, MAX_WAIT_SECONDS)


def fetch_page(
    session: requests.Session, params: dict[str, Any], url: str = BASE_URL
) -> tuple[bytes, Any]:
    """Return one page as (original bytes, decoded JSON).

    Network failures, temporary HTTP errors and broken JSON are retried.
    Other HTTP errors, such as 422, mean the request is wrong, so they fail at once.
    """
    problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = None
        try:
            response = session.get(url, params=params, timeout=TIMEOUT)
            if response.ok:
                return response.content, json.loads(response.content)
            problem = f"HTTP {response.status_code}: {response.text[:200]}"
            if response.status_code not in RETRY_STATUSES:
                raise GammaAPIError(problem)
        except requests.RequestException as error:
            problem = f"network error: {error}"
        except ValueError as error:
            problem = f"response is not valid JSON: {error}"

        if attempt < MAX_ATTEMPTS:
            wait = _retry_wait(attempt, response)
            logger.warning(
                "Attempt %d of %d failed (%s). Retrying in %.0fs.",
                attempt, MAX_ATTEMPTS, problem, wait,
            )
            time.sleep(wait)

    raise GammaAPIError(f"gave up after {MAX_ATTEMPTS} attempts; last problem: {problem}")


def validate_page(payload: Any) -> tuple[list[Any], str | None]:
    """Check the envelope of a page and return (markets, next cursor)."""
    if not isinstance(payload, dict):
        raise GammaAPIError(f"expected a JSON object, got {type(payload).__name__}")
    markets = payload.get("markets")
    if not isinstance(markets, list):
        raise GammaAPIError("response has no 'markets' list")
    cursor = payload.get("next_cursor")
    if cursor is not None and not isinstance(cursor, str):
        raise GammaAPIError("'next_cursor' is not text")
    return markets, cursor or None


def iter_pages(
    session: requests.Session,
    limit: int = MAX_PAGE_SIZE,
    closed: bool = False,
    filters: dict[str, str] | None = None,
) -> Iterator[tuple[bytes, Any]]:
    """Yield pages in order, following next_cursor until the API omits it.

    A page is yielded before it is validated, so the caller can save it even if
    its structure turns out to be wrong.
    """
    params: dict[str, Any] = {
        "limit": limit,
        "closed": str(closed).lower(),
        "include_tag": "true",
        **(filters or {}),
    }
    seen_cursors: set[str] = set()
    while True:
        content, payload = fetch_page(session, params)
        yield content, payload
        _, cursor = validate_page(payload)
        if cursor is None:
            return
        if cursor in seen_cursors:
            raise GammaAPIError("the API repeated a cursor; stopping to avoid a loop")
        seen_cursors.add(cursor)
        params["after_cursor"] = cursor


# --- Extracting -------------------------------------------------------------


def _parse_list(value: Any) -> list[Any] | None:
    """Return a list from a list, or from text containing a JSON list."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, list) else None


def _parse_number(value: Any) -> float | None:
    """Return a finite number from a number or numeric text."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _first_number(market: dict[str, Any], *names: str) -> float | None:
    """Return the first of the named fields that holds a usable number."""
    for name in names:
        number = _parse_number(market.get(name))
        if number is not None:
            return number
    return None


def _pick(items: Any, name: str) -> list[Any] | None:
    """Collect one field from a list of objects; None if there is no list."""
    if not isinstance(items, list):
        return None
    return [item[name] for item in items if isinstance(item, dict) and name in item]


def extract_market(market: Any) -> dict[str, Any]:
    """Return the useful fields of one market.

    Only the ID is required. Anything missing or unreadable becomes None and is
    never guessed. The names of present but unreadable fields are listed in
    'unreadable_fields'; their original values remain in the raw page.
    """
    if not isinstance(market, dict):
        raise ValueError("market is not a JSON object")
    market_id = market.get("id")
    if not isinstance(market_id, str) or not market_id:
        raise ValueError("market has no usable 'id'")

    lists = {
        name: _parse_list(market.get(name))
        for name in ("outcomes", "outcomePrices", "clobTokenIds")
    }
    volume = _first_number(market, "volumeNum", "volume")
    liquidity = _first_number(market, "liquidityNum", "liquidity")

    unreadable = [
        name for name, parsed in lists.items()
        if parsed is None and market.get(name) is not None
    ]
    for name, number in (("volume", volume), ("liquidity", liquidity)):
        present = market.get(name) is not None or market.get(f"{name}Num") is not None
        if number is None and present:
            unreadable.append(name)

    return {
        "market_id": market_id,
        "condition_id": market.get("conditionId"),
        "slug": market.get("slug"),
        "question": market.get("question"),
        "description": market.get("description"),
        "category": market.get("category"),
        "tags": _pick(market.get("tags"), "label"),
        "event_ids": _pick(market.get("events"), "id"),
        "active": market.get("active"),
        "closed": market.get("closed"),
        "outcomes": lists["outcomes"],
        "outcome_prices": lists["outcomePrices"],
        "token_ids": lists["clobTokenIds"],
        "volume": volume,
        "liquidity": liquidity,
        "created_at": market.get("createdAt"),
        "start_date": market.get("startDate"),
        "end_date": market.get("endDate"),
        "closed_time": market.get("closedTime"),
        "updated_at": market.get("updatedAt"),
        "unreadable_fields": unreadable,
    }


# --- Saving and running -----------------------------------------------------


def save_json(data: Any, path: Path) -> None:
    """Write data as readable JSON, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def collect_markets(
    limit: int = MAX_PAGE_SIZE,
    max_pages: int | None = 1,
    closed: bool = False,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    end_date_min: datetime | None = None,
    end_date_max: datetime | None = None,
) -> dict[str, Any]:
    """Collect markets, save raw and extracted data, and return the manifest.

    max_pages=None collects every page. end_date_min and end_date_max limit the
    scheduled end date, which can differ from when a market really closed.

    If a run fails part-way, the pages received so far and a manifest containing
    the error are kept, no extracted file is written, and the error is raised.
    """
    if not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError(f"limit must be between 1 and {MAX_PAGE_SIZE}")
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be at least 1, or None for all pages")
    end_date_min = _as_utc(end_date_min) if end_date_min else None
    end_date_max = _as_utc(end_date_max) if end_date_max else None
    filters = _date_filters(end_date_min, end_date_max)

    started = datetime.now(timezone.utc)
    run_id = new_run_id(started)
    run_dir = create_run_dir(raw_dir, run_id)

    records: dict[str, dict[str, Any]] = {}  # Keyed by ID, so no duplicates.
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "url": BASE_URL,
        "limit": limit,
        "closed": closed,
        "end_date_min": filters.get("end_date_min"),
        "end_date_max": filters.get("end_date_max"),
        "max_pages": max_pages,
        "pages": 0,
        "markets_received": 0,
        "markets_extracted": 0,
        "rejected": [],
        "complete": False,  # True only if the API said there are no more pages.
        "error": None,
    }

    settings = ["url", "limit", "closed", "end_date_min", "end_date_max", "max_pages"]
    manifest["provenance"] = start_provenance(
        {name: manifest[name] for name in settings}, random_seed=None
    )  # It has no inputs: the API's answers cannot be requested again later.

    try:
        with requests.Session() as session:
            for content, payload in iter_pages(session, limit, closed, filters):
                page = manifest["pages"] + 1
                (run_dir / f"page_{page:04d}.json").write_bytes(content)
                manifest["pages"] = page

                markets, cursor = validate_page(payload)
                check_filters(markets, closed, end_date_min, end_date_max)
                manifest["markets_received"] += len(markets)
                for position, market in enumerate(markets):
                    try:
                        record = extract_market(market)
                    except ValueError as error:
                        manifest["rejected"].append(
                            {"page": page, "position": position, "reason": str(error)}
                        )
                        continue
                    records[record["market_id"]] = record

                logger.info("Page %d: %d markets", page, len(markets))
                manifest["complete"] = cursor is None
                if page == max_pages:
                    break

        manifest["markets_extracted"] = len(records)
        save_json(list(records.values()), processed_dir / f"{run_id}.json")
        manifest["provenance"]["outputs"] = {
            path.name: fingerprint(path) for path in sorted(run_dir.glob("page_*.json"))
        }
    except BaseException as error:  # Record everything, even Ctrl+C, then re-raise.
        manifest["complete"] = False
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_json(manifest, run_dir / "manifest.json")

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Polymarket market metadata.")
    parser.add_argument("--limit", type=int, default=MAX_PAGE_SIZE, help="markets per page")
    parser.add_argument("--closed", action="store_true", help="collect closed markets")
    parser.add_argument(
        "--end-date-min", type=parse_utc_datetime, help="earliest end date, such as 2025-06-01"
    )
    parser.add_argument(
        "--end-date-max", type=parse_utc_datetime, help="latest end date, such as 2025-06-08"
    )
    pages = parser.add_mutually_exclusive_group()
    pages.add_argument("--max-pages", type=int, default=1, help="stop after this many pages")
    pages.add_argument("--all", action="store_true", help="collect every page")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        manifest = collect_markets(
            limit=args.limit,
            max_pages=None if args.all else args.max_pages,
            closed=args.closed,
            end_date_min=args.end_date_min,
            end_date_max=args.end_date_max,
        )
    except (GammaAPIError, OSError, ValueError) as error:
        logger.error("Collection failed: %s", error)
        return 1

    print(
        f"Run {manifest['run_id']}: extracted {manifest['markets_extracted']} of "
        f"{manifest['markets_received']} markets from {manifest['pages']} page(s); "
        f"{len(manifest['rejected'])} rejected."
    )
    if not manifest["complete"]:
        print(
            "This run is incomplete, so app.data.preprocess will leave it out. "
            "Use --all, or a higher --max-pages, to collect the remaining markets."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
