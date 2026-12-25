"""Collect historical YES prices, keeping only what was known at prediction time.

Reads markets.parquet from the latest run of app.data.preprocess, or from the one
named with --markets-run. Each run writes to new folders:

    data/raw/price_history/<run_id>/
        tokens/, prices/, as_of/     successful API responses, as received
        index.jsonl                  one line per response: what was asked, and when
        manifest.json                settings, counts and cross-check results
    data/processed/price_history/<run_id>/
        prices.parquet               prices from before each prediction time
        markets.parquet              one row per market: its event, dates and status
        labels.parquet               the results, and the evidence for each one
        manifest.json                a copy, written last, for later steps to check

For each market, prediction time = scheduled end date - horizon. These rules
remove the leaks we know of. They do not prove that no others exist:

1. The market must have been created before prediction time and still open then.
2. The final payout, which the API adds to the end of a resolved market's series
   (even when the requested range ends long before the close), is removed.
3. Every point is assumed to cover ASSUMED_BUCKET_SECONDS from its timestamp, and
   all of that must end by prediction time. See the comment on that constant.

Not resolved: a genuine price of 0 or 1 cannot always be told from a payout. See
filter_points() for what is kept and what is dropped.

Run from the project root, after app.data.preprocess:

    .\\.venv\\Scripts\\python.exe -m app.data.collect_price_history --max-markets 50

Add --rebuild RUN_ID to reprocess a finished run's saved responses, without
downloading anything. It keeps that run's horizon, sample size and seed unless you
give others, and it cannot make cross-checks, which it reports as "not_run".
"""

import argparse
import hashlib
import json
import logging
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from app.data.collect_markets import PROJECT_ROOT, APIError, fetch_page, save_json
from app.data.preprocess import MARKET_TABLES_DIR
from app.provenance import (
    create_run_dir,
    fingerprint,
    fingerprint_inputs,
    new_run_id,
    open_run,
    start_provenance,
)

logger = logging.getLogger(__name__)

PRICES_URL = "https://data-api.polymarket.com/v2/prices-history"
TOKENS_URL = "https://data-api.polymarket.com/v2/tokens"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "price_history"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "price_history"

OUTCOME = "Yes"  # We follow the YES token; yes_won is the matching label.
BUCKET_SECONDS = 10_800  # What we ask for: the finest spacing kept permanently.

# The API labels old points as 3 hours wide, but they arrive 12 hours apart, so
# the label cannot be trusted. Evidence suggests that a timestamp is the moment the
# price was observed (see PROJECT_NOTES.md), but that is not documented. Until it
# is settled, assume a price could have been observed up to 12 hours later.
ASSUMED_BUCKET_SECONDS = 43_200

STALE_AFTER_HOURS = 48  # Older last prices are flagged, not removed.
TOKENS_PER_REQUEST = 50  # The API's limit.
PRICE_TOLERANCE = 0.02  # Largest difference that still counts as a match.
MAX_FAILURES_IN_A_ROW = 5  # Then assume an outage and stop.
DEFAULT_HORIZON_DAYS = 7
DEFAULT_CROSS_CHECKS = 20
SEED = 0  # Makes the random choice of markets repeatable.
SAMPLING_METHOD = "sha256 rank of seed, purpose and market_id"
FAILED_CHECKS = {"differs", "looked_ahead", "failed"}  # These make a run incomplete.

PRICE_COLUMNS = [
    "market_id", "event_id", "token_id", "outcome", "observed_at", "available_at",
    "price", "api_resolution_seconds", "prediction_time",
]

# How a label is verified, in words, for labels.parquet.
VERIFICATION_SOURCE = (
    "Polymarket Data API /v2/tokens: resolved=true and final_price of the YES token"
)

# Results, and evidence that reveals them. Written to labels.parquet only.
RESULT_COLUMNS = [
    "yes_won", "winning_outcome", "winning_token_id", "closed_time", "verification_source",
    "verified_token_id", "verified_final_price", "evidence_file", "evidence_requested_at",
    "gamma_resolution_status", "gamma_winning_outcome",
]
LABEL_COLUMNS = ["market_id", "event_id", "condition_id", *RESULT_COLUMNS]


# --- Step 1: choose markets and match tokens --------------------------------


def match_token(outcomes: Any, token_ids: Any, outcome: str = OUTCOME) -> str | None:
    """Return the token at the same position as the outcome, if unambiguous."""
    if outcomes is None or token_ids is None or len(outcomes) != len(token_ids):
        return None
    if len(set(token_ids)) != len(token_ids):
        return None
    matches = [
        token for name, token in zip(outcomes, token_ids)
        if name.strip().lower() == outcome.lower()
    ]
    return matches[0] if len(matches) == 1 and matches[0].isdecimal() else None


def _selection_status(market: Any, token_id: str | None, prediction_time: Any) -> str:
    """Return 'eligible', or the first reason a market cannot be used."""
    if market.outcome_check != "winner_verified" or pd.isna(market.yes_won):
        return "no_verified_yes_no_outcome"
    if token_id is None or not market.market_id.isalnum():
        return "no_matching_token"
    if pd.isna(prediction_time) or pd.isna(market.closed_time) or pd.isna(market.created_at):
        return "missing_dates"
    if market.created_at >= prediction_time:
        return "created_after_prediction_time"
    if market.closed_time <= prediction_time:
        return "closed_before_prediction_time"
    return "eligible"


def select_markets(markets: pd.DataFrame, horizon: timedelta) -> pd.DataFrame:
    """Return one row per market with its YES token, prediction time and status."""
    if "event_id" not in markets.columns:
        raise ValueError("markets.parquet has no event_id; run app.data.preprocess again")
    rows = []
    for market in markets.itertuples(index=False):
        token_id = match_token(market.outcomes, market.token_ids)
        prediction_time = market.end_date - horizon  # A missing date stays missing.
        rows.append(
            {
                "market_id": market.market_id,
                "event_id": market.event_id,
                "event_ids": market.event_ids,
                "series_ids": market.series_ids,
                "condition_id": market.condition_id,
                "token_id": token_id,
                "no_token_id": match_token(market.outcomes, market.token_ids, "No"),
                "outcome": OUTCOME,
                "created_at": market.created_at,
                "end_date": market.end_date,
                "closed_time": market.closed_time,
                "prediction_time": prediction_time,
                "yes_won": market.yes_won,
                "gamma_resolution_status": market.resolution_status,
                "gamma_winning_outcome": market.winning_outcome,
                "status": _selection_status(market, token_id, prediction_time),
            }
        )
    return pd.DataFrame(rows)


def pick_sample(market_ids: list[str], count: int, seed: int, purpose: str) -> list[str]:
    """Choose markets at random, but always the same ones for the same seed.

    Each market gets a fixed random rank from its own ID, so neither the order of
    the file nor the arrival of other markets changes that rank.
    """
    def rank(market_id: str) -> str:
        return hashlib.sha256(f"{seed}:{purpose}:{market_id}".encode()).hexdigest()

    return sorted(market_ids, key=rank)[:count]


# --- Step 2: request and save -----------------------------------------------


def _token_evidence(payload: Any, file: str, requested_at: str) -> dict[str, dict[str, str]]:
    """Note which saved response each token's record came from."""
    source = {"evidence_file": file, "evidence_requested_at": requested_at}
    data = payload.get("data") if isinstance(payload, dict) else None
    return {
        token["token_id"]: source
        for token in data or [] if isinstance(token, dict) and "token_id" in token
    }


class RunFolder:
    """Saves each successful response of a run, with a line in index.jsonl."""

    def __init__(self, path: Path, session: requests.Session) -> None:
        self.path = path
        self.session = session
        self.responses = 0
        self.evidence: dict[str, dict[str, str]] = {}  # By token ID.
        path.mkdir(parents=True)  # Fails rather than reuse an existing run.

    def request(self, name: str, url: str, params: dict[str, Any], **details: Any) -> Any:
        """Fetch one response, save it unchanged, and return its decoded JSON."""
        requested_at = datetime.now(timezone.utc).isoformat()
        content, payload = fetch_page(self.session, params, url)

        file = self.path / name
        file.parent.mkdir(exist_ok=True)
        with file.open("xb") as output:  # "x" refuses to overwrite.
            output.write(content)
        entry = {
            "file": name, "url": url, "params": params, "requested_at": requested_at, **details,
        }
        with (self.path / "index.jsonl").open("a", encoding="utf-8") as index:
            index.write(json.dumps(entry) + "\n")
        self.responses += 1
        if url == TOKENS_URL:
            source = f"{self.path.name}/{name}"
            self.evidence.update(_token_evidence(payload, source, requested_at))
        return payload


def _original_settings(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return the settings that a run recorded. A missing one stays missing."""
    names = [
        "horizon_days", "max_markets", "seed", "sampling_method", "outcome",
        "requested_bucket_seconds", "assumed_bucket_seconds", "markets_file_sha256",
    ]
    settings = {name: manifest[name] for name in names if name in manifest}
    if "bucket_seconds" in manifest:  # The name used by the first version.
        settings.setdefault("requested_bucket_seconds", manifest["bucket_seconds"])
    return settings


class SavedRun:
    """Answers requests from the saved responses of a finished run, offline."""

    def __init__(self, path: Path) -> None:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("complete") is not True or manifest.get("error") is not None:
            raise ValueError(f"cannot rebuild from {path.name}: that run did not finish cleanly")
        self.settings = _original_settings(manifest)
        for name, needed in (("outcome", OUTCOME), ("requested_bucket_seconds", BUCKET_SECONDS)):
            if self.settings.get(name) != needed:
                raise ValueError(
                    f"cannot rebuild from {path.name}: its {name} is "
                    f"{self.settings.get(name)!r}, but this code needs {needed!r}"
                )
        self.responses = 0
        self.evidence: dict[str, dict[str, str]] = {}
        self.tokens: dict[str, Any] = {}
        self.pages: dict[tuple[str, str | None], Any] = {}
        for line in (path / "index.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry["kind"] == "as_of":
                continue
            payload = json.loads((path / entry["file"]).read_bytes())
            if entry["kind"] == "tokens":
                self.tokens.update({token["token_id"]: token for token in payload["data"]})
                source = f"{path.name}/{entry['file']}"
                self.evidence.update(_token_evidence(payload, source, entry["requested_at"]))
            else:
                params = entry["params"]
                self.pages[params["token_id"], params.get("cursor")] = payload

    def request(self, name: str, url: str, params: dict[str, Any], **details: Any) -> Any:
        """Return the saved response to the same request."""
        if url == TOKENS_URL:
            wanted = params["token_id"].split(",")
            return {"data": [self.tokens[token] for token in wanted if token in self.tokens]}
        key = params["token_id"], params.get("cursor")
        if key not in self.pages:
            raise APIError("the saved run has no such response")
        return self.pages[key]


def _read_data(payload: Any) -> list[Any]:
    """Return the 'data' list that every Data API v2 response should have."""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise APIError("response has no 'data' list")
    return payload["data"]


def check_token(token: dict[str, Any] | None, market: Any) -> str:
    """Compare a market with the API's own record of the token.

    This confirms both tokens, and the label from the on-chain payout, without
    relying on the Gamma data that our own match and label came from.
    """
    if token is None:
        return "token_unknown"
    if token.get("condition_id") != market.condition_id or token.get("outcome") != OUTCOME:
        return "token_mismatch"
    if token.get("opposite_token_id") != market.no_token_id:
        return "token_mismatch"
    if token.get("resolved") is not True:
        return "label_not_confirmed"
    if token.get("final_price") != (1.0 if market.yes_won else 0.0):
        return "label_not_confirmed"
    return "eligible"


def verify_tokens(run: RunFolder | SavedRun, table: pd.DataFrame) -> None:
    """Update the status of eligible markets, using the token lookup."""
    eligible = table.index[table["status"] == "eligible"]
    for start in range(0, len(eligible), TOKENS_PER_REQUEST):
        batch = eligible[start : start + TOKENS_PER_REQUEST]
        payload = run.request(
            f"tokens/batch_{start // TOKENS_PER_REQUEST + 1:04d}.json",
            TOKENS_URL,
            {"token_id": ",".join(table.loc[batch, "token_id"])},
            kind="tokens",
        )
        found = {
            token.get("token_id"): token
            for token in _read_data(payload) if isinstance(token, dict)
        }
        for index in batch:
            market = table.loc[index]
            token = found.get(market.token_id)
            status = check_token(token, market)
            table.loc[index, "status"] = status
            if status == "eligible":
                evidence = {
                    "winning_outcome": "Yes" if market.yes_won else "No",
                    "winning_token_id": market.token_id if market.yes_won else market.no_token_id,
                    "verification_source": VERIFICATION_SOURCE,
                    "verified_token_id": token["token_id"],
                    "verified_final_price": float(token["final_price"]),
                    **run.evidence[market.token_id],
                }
                for column, value in evidence.items():
                    table.loc[index, column] = value


def fetch_history(run: RunFolder | SavedRun, market: Any) -> list[Any]:
    """Return every point of a token's price history, following the cursor."""
    params = {
        "token_id": market.token_id, "interval": "max", "bucket_seconds": BUCKET_SECONDS,
    }
    points: list[Any] = []
    cursors: set[str] = set()
    while True:
        payload = run.request(
            f"prices/{market.market_id}_page_{len(cursors) + 1:04d}.json",
            PRICES_URL,
            dict(params),
            kind="prices",
            market_id=market.market_id,
            token_id=market.token_id,
            outcome=OUTCOME,
        )
        points.extend(_read_data(payload))
        pagination = payload.get("pagination")
        if not isinstance(pagination, dict):
            raise APIError("response has no 'pagination' object")
        cursor = pagination.get("next_cursor")
        if not cursor:
            if pagination.get("has_more"):
                raise APIError("the API reported more pages but gave no cursor")
            return points
        if cursor in cursors:
            raise APIError("the API repeated a cursor; stopping to avoid a loop")
        cursors.add(cursor)
        params["cursor"] = cursor


# --- Step 3: remove leaks ---------------------------------------------------


def is_valid_point(point: Any) -> bool:
    """True if a point has a usable time, width and price."""
    if not isinstance(point, dict):
        return False
    price = point.get("price")
    return (
        type(point.get("timestamp")) is int
        and type(point.get("resolution_seconds")) is int
        and point["resolution_seconds"] >= 0
        and type(price) in (int, float)
        and math.isfinite(price)
        and 0 <= price <= 1
    )


def filter_points(
    points: list[Any], prediction_time: int, payout: float
) -> tuple[list[dict[str, Any]], dict[str, int], str]:
    """Return (points known at prediction time, counts, status).

    payout is the token's confirmed final value, 0 or 1. Each point is counted once:

    invalid     has no usable time, width or price
    payout      the last point, an exact one equal to the payout: the result itself
    ambiguous   might be the result, so it is dropped: an exact point of 0 or 1
                elsewhere, or a last bucket that equals the payout
    too_late    might have been observed after prediction time
    kept        everything else, including buckets priced at 0 or 1

    Missing prices are never filled in: no usable points means no rows.
    """
    counts = dict.fromkeys(["received", "invalid", "payout", "ambiguous", "too_late"], 0)
    counts["received"] = len(points)
    valid = sorted(filter(is_valid_point, points), key=lambda point: point["timestamp"])
    counts["invalid"] = len(points) - len(valid)

    kept: dict[int, dict[str, Any]] = {}
    for position, point in enumerate(valid, start=1):
        exact = point["resolution_seconds"] == 0
        ends_with_payout = position == len(valid) and point["price"] == payout
        width = max(point["resolution_seconds"], ASSUMED_BUCKET_SECONDS)
        if ends_with_payout and exact:
            counts["payout"] += 1
        elif ends_with_payout or (exact and point["price"] in (0, 1)):
            counts["ambiguous"] += 1
        elif point["timestamp"] + width > prediction_time:
            counts["too_late"] += 1
        else:
            kept[point["timestamp"]] = point

    if kept:
        status = "ok"
    else:
        status = "no_points_before_prediction_time" if points else "empty_history"
    counts["kept"] = len(kept)
    counts["kept_0_or_1"] = sum(point["price"] in (0, 1) for point in kept.values())
    return [kept[timestamp] for timestamp in sorted(kept)], counts, status


# --- Step 4: cross-check ----------------------------------------------------


def compare_with_as_of(history: list[Any], observed: list[Any], as_of: int) -> dict[str, Any]:
    """Compare the series with what as_of says was known at prediction time.

    This is a consistency check, not independent evidence: for older markets both
    requests read the same stored series. It can show that a payout slipped in or
    that the two disagree. It cannot show that the prices themselves are right.
    """
    if not observed or not is_valid_point(observed[0]):
        return {"result": "unavailable"}
    found = observed[0]
    if found["timestamp"] + found["resolution_seconds"] > as_of:
        return {"result": "looked_ahead", "as_of_point": found}
    same = [
        point for point in history
        if is_valid_point(point)
        and point["timestamp"] == found["timestamp"]
        and point["resolution_seconds"] == found["resolution_seconds"]
    ]
    if not same:  # Recent markets answer with finer data than our series has.
        return {"result": "not_comparable", "as_of_point": found}
    matches = abs(found["price"] - same[0]["price"]) <= PRICE_TOLERANCE
    return {
        "result": "match" if matches else "differs",
        "series_point": same[0],
        "as_of_point": found,
    }


def cross_check(run: RunFolder | SavedRun, market: Any, history: list[Any]) -> dict[str, Any]:
    """Ask what was known at a market's prediction time, and compare."""
    as_of = int(market.prediction_time.timestamp())
    try:
        payload = run.request(
            f"as_of/{market.market_id}.json",
            PRICES_URL,
            {"token_id": market.token_id, "as_of": as_of},
            kind="as_of",
            market_id=market.market_id,
            token_id=market.token_id,
            outcome=OUTCOME,
        )
        comparison = compare_with_as_of(history, _read_data(payload), as_of)
    except APIError as error:
        comparison = {"result": "failed", "error": str(error)}
    return {"market_id": market.market_id, "as_of": as_of, **comparison}


# --- Running ----------------------------------------------------------------


def _price_rows(market: Any, points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "market_id": market.market_id,
            "event_id": market.event_id,
            "token_id": market.token_id,
            "outcome": OUTCOME,
            "observed_at": point["timestamp"],
            "available_at": point["timestamp"]
            + max(point["resolution_seconds"], ASSUMED_BUCKET_SECONDS),
            "price": float(point["price"]),
            "api_resolution_seconds": point["resolution_seconds"],
            "prediction_time": market.prediction_time,
        }
        for point in points
    ]


def _collect_histories(
    run: RunFolder | SavedRun, table: pd.DataFrame, manifest: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, list[Any]]]:
    """Fetch and filter each eligible market, updating the table.

    Returns the price rows, and the full histories of the usable markets.
    """
    rows: list[dict[str, Any]] = []
    histories: dict[str, list[Any]] = {}
    failures_in_a_row = 0
    eligible = table.index[table["status"] == "eligible"]
    for number, index in enumerate(eligible, start=1):
        market = table.loc[index]
        try:
            history = fetch_history(run, market)
        except APIError as error:
            table.loc[index, "status"] = "failed"
            manifest["failures"].append({"market_id": market.market_id, "error": str(error)})
            failures_in_a_row += 1
            if failures_in_a_row == MAX_FAILURES_IN_A_ROW:
                raise APIError(f"{failures_in_a_row} markets failed in a row: {error}") from error
            continue
        failures_in_a_row = 0

        prediction_time = int(market.prediction_time.timestamp())
        points, counts, status = filter_points(
            history, prediction_time, payout=1.0 if market.yes_won else 0.0
        )
        table.loc[index, "status"] = status
        table.loc[index, "points_kept"] = counts["kept"]
        manifest["points"].update(counts)
        if points:
            age_hours = (prediction_time - points[-1]["timestamp"]) / 3600
            table.loc[index, "hours_since_last_price"] = age_hours
            table.loc[index, "is_stale"] = age_hours > STALE_AFTER_HOURS
            histories[market.market_id] = history
            rows.extend(_price_rows(market, points))
        if number % 25 == 0 or number == len(eligible):
            logger.info("Fetched %d of %d markets", number, len(eligible))
    return rows, histories


def _choose_settings(
    given: dict[str, Any], original: dict[str, Any] | None
) -> tuple[float, int | None, int]:
    """Return (horizon_days, max_markets, seed), and check them.

    A value of None was not given. A new run then uses the default, but a rebuild
    uses what the original run recorded, and refuses to guess if it did not.
    """
    defaults = {"horizon_days": DEFAULT_HORIZON_DAYS, "max_markets": None, "seed": SEED}
    source = defaults if original is None else original
    chosen = {}
    for name in defaults:
        if given[name] is None and name not in source:
            option = "--" + name.replace("_", "-")
            raise ValueError(f"the original run did not record its {name}; give it with {option}")
        chosen[name] = source[name] if given[name] is None else given[name]

    horizon_days, max_markets, seed = chosen.values()
    if type(horizon_days) not in (int, float) or not 0 < horizon_days < float("inf"):
        raise ValueError(f"horizon_days must be a number above 0, not {horizon_days!r}")
    if max_markets is not None and (type(max_markets) is not int or max_markets < 1):
        raise ValueError(f"max_markets must be at least 1, or None for all, not {max_markets!r}")
    if type(seed) is not int:
        raise ValueError(f"seed must be a whole number, not {seed!r}")
    return horizon_days, max_markets, seed


def _choose_markets(
    table: pd.DataFrame, saved: SavedRun | None, max_markets: int | None, seed: int,
    horizon_days: float,
) -> None:
    """Mark the eligible markets that this run will not use."""
    if saved is not None:
        # The saved tokens ARE the original sample, whichever way it was drawn.
        same_sample = max_markets is not None and saved.settings.items() >= {
            "max_markets": max_markets, "horizon_days": horizon_days, "seed": seed,
        }.items()
        missing = (table["status"] == "eligible") & ~table["token_id"].isin(list(saved.tokens))
        table.loc[missing, "status"] = "not_sampled" if same_sample else "not_downloaded"
    if max_markets is not None:
        eligible = table["status"] == "eligible"
        ids = table.loc[eligible, "market_id"].tolist()
        chosen = pick_sample(ids, max_markets, seed, "markets")
        table.loc[eligible & ~table["market_id"].isin(chosen), "status"] = "not_sampled"


def cross_check_status(results: Counter) -> str:
    """Sum up the cross-checks in one word. No checks is never a pass."""
    if not results:
        return "not_run"
    if FAILED_CHECKS & results.keys():
        return "failed"
    return "passed" if results["match"] else "inconclusive"


def build_labels(table: pd.DataFrame) -> pd.DataFrame:
    """Return the labels of the usable markets. Refuse any without evidence."""
    labels = table.loc[table["status"] == "ok", LABEL_COLUMNS]
    unproven = labels.loc[labels.isna().any(axis=1), "market_id"].tolist()
    payout = labels["yes_won"].map({True: 1.0, False: 0.0}).astype("float64")
    wrong = labels.loc[labels["verified_final_price"] != payout, "market_id"].tolist()
    if unproven or wrong:
        raise ValueError(f"labels without matching evidence: {sorted({*unproven, *wrong})}")
    return labels


def _save_outputs(
    output_dir: Path, table: pd.DataFrame, rows: list[dict[str, Any]], manifest: dict[str, Any]
) -> None:
    """Write prices, market details and labels to separate files."""
    prices = pd.DataFrame(rows, columns=PRICE_COLUMNS)
    for column in ("observed_at", "available_at"):
        prices[column] = pd.to_datetime(prices[column], unit="s", utc=True)
    labels = build_labels(table)
    create_run_dir(output_dir.parent, output_dir.name)
    prices.to_parquet(output_dir / "prices.parquet", index=False)
    labels.to_parquet(output_dir / "labels.parquet", index=False)
    details = table.drop(columns=RESULT_COLUMNS)
    details.to_parquet(output_dir / "markets.parquet", index=False)
    manifest["provenance"]["outputs"] = {
        name: fingerprint(output_dir / name)
        for name in ("prices.parquet", "labels.parquet", "markets.parquet")
    }
    save_json(manifest, output_dir / "manifest.json")


def _response_files(raw_run: Path, rebuild: bool) -> list[Path]:
    """Return what a run's outputs were made from, in its raw folder.

    A new run writes its raw manifest last, so only a rebuild has read one.
    """
    names = ["index.jsonl", "tokens", "prices", "manifest.json" if rebuild else "as_of"]
    return [raw_run / name for name in names if (raw_run / name).exists()]


def collect_price_history(
    markets_file: Path,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    horizon_days: float | None = None,
    max_markets: int | None = None,
    cross_checks: int | None = None,
    seed: int | None = None,
    rebuild: str | None = None,
) -> dict[str, Any]:
    """Collect, filter and cross-check price histories, and return the manifest.

    A market that fails is recorded and skipped, and the run is marked incomplete.
    If the whole run fails, the raw responses and a manifest containing the error
    are kept, but nothing processed is written.

    rebuild names an earlier run whose saved responses are used instead of the
    API. Settings that are not given come from that run, and any difference is
    listed in the manifest. A rebuild samples only from the markets that were
    saved, makes no as_of checks, and saves its manifest with the output only.
    """
    if cross_checks is None:
        cross_checks = 0 if rebuild else DEFAULT_CROSS_CHECKS
    if cross_checks < 0:
        raise ValueError("cross_checks cannot be negative")
    if rebuild and cross_checks:
        raise ValueError("a rebuild is offline, so it cannot make cross-checks")
    saved = SavedRun(raw_dir / rebuild) if rebuild else None
    horizon_days, max_markets, seed = _choose_settings(
        {"horizon_days": horizon_days, "max_markets": max_markets, "seed": seed},
        saved.settings if saved else None,
    )

    markets_input = fingerprint_inputs([markets_file])
    table = select_markets(pd.read_parquet(markets_file), timedelta(days=horizon_days))
    table["points_kept"] = 0
    table["hours_since_last_price"] = float("nan")
    table["is_stale"] = False
    table["verified_final_price"] = float("nan")
    for column in RESULT_COLUMNS:
        if column not in table.columns:
            table[column] = pd.Series(None, index=table.index, dtype="object")
    _choose_markets(table, saved, max_markets, seed, horizon_days)

    started = datetime.now(timezone.utc)
    run_id = new_run_id(started)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "rebuilt_from": rebuild,
        "markets_file": str(markets_file),
        "markets_file_sha256": next(iter(markets_input.values())),
        "horizon_days": horizon_days,
        "requested_bucket_seconds": BUCKET_SECONDS,
        "assumed_bucket_seconds": ASSUMED_BUCKET_SECONDS,
        "outcome": OUTCOME,
        "max_markets": max_markets,
        "seed": seed,
        "sampling_method": SAMPLING_METHOD,
        "original_settings": saved.settings if saved else None,
        "settings_changed": [],
        "markets_read": len(table),
        "market_status": {},
        "events_with_prices": 0,
        "stale_markets": 0,
        "points": Counter(),
        "failures": [],
        "cross_checks_requested": cross_checks,
        "cross_check_status": "not_run",
        "cross_check_summary": {},
        "cross_checks": [],
        "responses_saved": 0,
        "labels_saved": 0,
        # True if no market and no cross-check failed. It does not mean that
        # cross-checks were made: see cross_check_status.
        "complete": False,
        "error": None,
    }
    settings = [
        "rebuilt_from", "horizon_days", "max_markets", "sampling_method", "outcome",
        "requested_bucket_seconds", "assumed_bucket_seconds", "cross_checks_requested",
    ]
    manifest["provenance"] = start_provenance(
        {name: manifest[name] for name in settings}, random_seed=seed
    )
    manifest["provenance"]["inputs"] = markets_input
    if saved is not None:
        manifest["settings_changed"] = [
            name for name in _original_settings(manifest)
            if name not in saved.settings or saved.settings[name] != manifest[name]
        ]

    with requests.Session() as session:
        run = saved or RunFolder(raw_dir / run_id, session)
        try:
            verify_tokens(run, table)
            rows, histories = _collect_histories(run, table, manifest)

            if saved is None:
                by_id = table.set_index("market_id", drop=False)
                manifest["cross_checks"] = [
                    cross_check(run, by_id.loc[market_id], histories[market_id])
                    for market_id in pick_sample(list(histories), cross_checks, seed, "as_of")
                ]
            results = Counter(check["result"] for check in manifest["cross_checks"])
            manifest["cross_check_summary"] = dict(results)
            manifest["cross_check_status"] = cross_check_status(results)
            usable = table[table["status"] == "ok"]
            manifest["labels_saved"] = len(usable)
            manifest["events_with_prices"] = int(usable["event_id"].nunique())
            manifest["stale_markets"] = int(usable["is_stale"].sum())
            manifest["market_status"] = dict(Counter(table["status"]))
            manifest["responses_saved"] = run.responses
            manifest["complete"] = not manifest["failures"] and not FAILED_CHECKS & results.keys()
            manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
            raw_run = raw_dir / (rebuild or run_id)
            manifest["provenance"]["inputs"] |= fingerprint_inputs(
                _response_files(raw_run, rebuild is not None)
            )
            _save_outputs(processed_dir / run_id, table, rows, manifest)
        except BaseException as error:  # Record everything, even Ctrl+C, then re-raise.
            manifest["complete"] = False
            manifest["error"] = f"{type(error).__name__}: {error}"
            manifest["market_status"] = dict(Counter(table["status"]))
            manifest["responses_saved"] = run.responses
            manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
            raise
        finally:
            if saved is None:
                save_json(manifest, raw_dir / run_id / "manifest.json")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect prices from before prediction time.")
    parser.add_argument("--horizon-days", type=float, help="days before the end date (default: 7)")
    parser.add_argument("--max-markets", type=int, help="use a random sample of this size")
    parser.add_argument(
        "--cross-checks", type=int, help="markets to check with as_of (default: 20)"
    )
    parser.add_argument("--seed", type=int, help="changes the random sample (default: 0)")
    parser.add_argument(
        "--rebuild",
        metavar="RUN_ID",
        help="reuse a run's saved responses, and its settings unless you give others",
    )
    parser.add_argument(
        "--markets-run",
        metavar="RUN_ID",
        help="which run of app.data.preprocess to read (default: latest)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        table_dir, _ = open_run(MARKET_TABLES_DIR, args.markets_run)
        manifest = collect_price_history(
            table_dir / "markets.parquet",
            horizon_days=args.horizon_days,
            max_markets=args.max_markets,
            cross_checks=args.cross_checks,
            seed=args.seed,
            rebuild=args.rebuild,
        )
    except (APIError, OSError, ValueError) as error:
        logger.error("Collection failed: %s", error)
        return 1

    print(f"Run {manifest['run_id']}")
    print(f"Horizon:      {manifest['horizon_days']} days")
    if manifest["settings_changed"]:
        print(f"Changed from the original run: {', '.join(manifest['settings_changed'])}")
    print(f"Markets:      {manifest['market_status']}")
    print(f"Points:       {dict(manifest['points'])}")
    print(f"Events:       {manifest['events_with_prices']}")
    print(f"Stale:        {manifest['stale_markets']}")
    print(f"Labels:       {manifest['labels_saved']}")
    print(f"Cross-checks: {manifest['cross_check_status']} {manifest['cross_check_summary']}")
    if not manifest["complete"]:
        print("Incomplete: a market or a cross-check failed; see manifest.json.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
