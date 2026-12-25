"""Tests for price history collection. They use a fake API, never the network."""

import hashlib
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from app import provenance
from app.data import collect_markets as cm
from app.data import collect_price_history as ph

LABEL = ph.BUCKET_SECONDS  # The width that the API claims: 3 hours.
STEP = ph.ASSUMED_BUCKET_SECONDS  # The real distance between old points: 12 hours.
END = pd.Timestamp("2025-06-15", tz="UTC")
PREDICTION = int((END - timedelta(days=7)).timestamp())
T1, T2 = PREDICTION - 2 * STEP, PREDICTION - STEP  # T2's window ends exactly on time.


def point(timestamp: Any, price: Any, width: int = LABEL) -> dict[str, Any]:
    return {"timestamp": timestamp, "price": price, "resolution_seconds": width}


def make_market(number: int = 1, **changes: Any) -> dict[str, Any]:
    market = {
        "market_id": str(number),
        "event_id": f"event-{number}",
        "event_ids": [f"event-{number}"],
        "series_ids": [],
        "condition_id": f"0x{number}",
        "outcomes": ["Yes", "No"],
        "token_ids": [f"{number}01", f"{number}02"],
        "created_at": END - timedelta(days=60),
        "end_date": END,
        "closed_time": END + timedelta(hours=2),
        "outcome_check": "winner_verified",
        "resolution_status": "resolved",
        "yes_won": True,
    }
    market |= changes
    market.setdefault("winning_outcome", {True: "Yes", False: "No"}.get(market["yes_won"]))
    return market


def make_table(*markets: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(markets).astype({"yes_won": "boolean"})


def select_status(**changes: Any) -> str:
    table = ph.select_markets(make_table(make_market(**changes)), timedelta(days=7))
    return table.loc[0, "status"]


def make_response(body: Any, status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    return response


class FakeAPI:
    """Answers like the Data API. Histories are lists of pages, by token ID."""

    def __init__(self) -> None:
        self.histories: dict[str, Any] = {}
        self.as_of: dict[str, list[Any]] = {}
        self.token_changes: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any], timeout: Any) -> requests.Response:
        self.calls.append((url, dict(params)))
        if url == ph.TOKENS_URL:
            return make_response({"data": [self.token(t) for t in params["token_id"].split(",")]})
        token_id = params["token_id"]
        if "as_of" in params:
            return self.page(self.as_of.get(token_id, self.known(token_id, params["as_of"])), None)
        pages = self.histories[token_id]
        if isinstance(pages, BaseException):
            raise pages
        if isinstance(pages, requests.Response):
            return pages
        number = int(params.get("cursor", 0))
        return self.page(pages[number], str(number + 1) if number + 1 < len(pages) else None)

    def known(self, token_id: str, as_of: int) -> list[Any]:
        """Like the real API: the last point whose labelled width ends in time."""
        points = [item for page in self.histories[token_id] for item in page]
        return [
            item for item in points
            if item["resolution_seconds"] and item["timestamp"] + LABEL <= as_of
        ][-1:]

    def token(self, token_id: str) -> dict[str, Any]:
        token = {
            "token_id": token_id, "condition_id": f"0x{token_id[:-2]}", "outcome": "Yes",
            "opposite_token_id": f"{token_id[:-2]}02", "resolved": True, "final_price": 1.0,
        }
        return token | self.token_changes.get(token_id, {})

    @staticmethod
    def page(data: list[Any], cursor: str | None) -> requests.Response:
        pagination = {"has_more": cursor is not None, "next_cursor": cursor}
        return make_response({"data": data, "pagination": pagination})


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeAPI:
    fake = FakeAPI()
    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: fake.get(url, **kw))
    monkeypatch.setattr(cm.time, "sleep", lambda seconds: None)
    return fake


def collect(tmp_path: Path, *markets: dict[str, Any], **options: Any) -> dict[str, Any]:
    file = tmp_path / "input.parquet"
    make_table(*markets).to_parquet(file)
    return ph.collect_price_history(file, tmp_path / "raw", tmp_path / "processed", **options)


def read_output(tmp_path: Path, manifest: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = tmp_path / "processed" / manifest["run_id"]
    return (
        pd.read_parquet(folder / "prices.parquet"),
        pd.read_parquet(folder / "markets.parquet").set_index("market_id"),
    )


def read_labels(tmp_path: Path, manifest: dict[str, Any]) -> pd.DataFrame:
    return pd.read_parquet(tmp_path / "processed" / manifest["run_id"] / "labels.parquet")


def read_raw_manifest(tmp_path: Path) -> dict[str, Any]:
    (path,) = (tmp_path / "raw").glob("*/manifest.json")
    return json.loads(path.read_text(encoding="utf-8"))


# --- Choosing markets and tokens ---


@pytest.mark.parametrize(
    ("outcomes", "tokens", "expected"),
    [
        (["Yes", "No"], ["11", "22"], "11"),
        (["No", "Yes"], ["11", "22"], "22"),  # Matched by name, not by position.
        (["Suns", "Pelicans"], ["11", "22"], None),
        (["Yes", "No"], ["11"], None),
        (["Yes", "Yes"], ["11", "22"], None),
        (["Yes", "No"], ["11", "11"], None),
        (["Yes", "No"], ["../x", "22"], None),
        (None, ["11", "22"], None),
    ],
)
def test_token_is_matched_to_its_outcome(outcomes, tokens, expected):
    assert ph.match_token(outcomes, tokens) == expected


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({}, "eligible"),
        ({"outcome_check": "not_resolved", "yes_won": None}, "no_verified_yes_no_outcome"),
        ({"yes_won": None}, "no_verified_yes_no_outcome"),
        ({"token_ids": None}, "no_matching_token"),
        ({"end_date": pd.NaT}, "missing_dates"),
        ({"closed_time": pd.NaT}, "missing_dates"),
        ({"closed_time": END - timedelta(days=7)}, "closed_before_prediction_time"),
        ({"created_at": END - timedelta(days=3)}, "created_after_prediction_time"),
    ],
)
def test_only_usable_markets_are_eligible(changes, status):
    assert select_status(**changes) == status


def test_market_created_exactly_at_prediction_time_is_excluded():
    prediction_time = END - timedelta(days=7)
    assert select_status(created_at=prediction_time) == "created_after_prediction_time"
    assert select_status(created_at=prediction_time - timedelta(seconds=1)) == "eligible"


@pytest.mark.parametrize("days", [1, 7, 30])
def test_horizon_changes_the_prediction_time(days):
    table = ph.select_markets(make_table(make_market()), timedelta(days=days))
    assert table.loc[0, "prediction_time"] == END - timedelta(days=days)


def test_input_without_event_ids_is_refused_with_advice():
    old_file = make_table(make_market()).drop(columns="event_id")
    with pytest.raises(ValueError, match="run app.data.preprocess again"):
        ph.select_markets(old_file, timedelta(days=7))


# --- Verifying tokens and labels ---


@pytest.mark.parametrize(
    ("yes_won", "changes", "status"),
    [
        (True, {"final_price": 1.0}, "eligible"),
        (True, {"final_price": 0.0}, "label_not_confirmed"),
        (False, {"final_price": 0.0}, "eligible"),
        (False, {"final_price": 1.0}, "label_not_confirmed"),
        (False, {"final_price": 0.5}, "label_not_confirmed"),
        (False, {"final_price": None}, "label_not_confirmed"),
        (True, {"resolved": False}, "label_not_confirmed"),
        (True, {"outcome": "No"}, "token_mismatch"),
        (True, {"condition_id": "0xother"}, "token_mismatch"),
        (True, {"opposite_token_id": "999"}, "token_mismatch"),  # The wrong NO token.
    ],
)
def test_label_and_both_tokens_must_be_confirmed(yes_won, changes, status):
    market = pd.Series(make_market(token_id="101", no_token_id="102", yes_won=yes_won))
    assert ph.check_token(FakeAPI().token("101") | changes, market) == status


def test_unknown_token_is_not_accepted():
    assert ph.check_token(None, pd.Series(make_market())) == "token_unknown"


def test_token_batches_respect_the_limit_and_hold_only_their_own_tokens(api, tmp_path):
    markets = [make_market(n) for n in range(1, 121)]
    markets.append(make_market(999, yes_won=None))  # Not eligible, so never sent.
    api.histories = {f"{n}01": [[]] for n in range(1, 121)}
    collect(tmp_path, *markets)
    batches = [
        params["token_id"].split(",") for url, params in api.calls if url == ph.TOKENS_URL
    ]
    assert [len(batch) for batch in batches] == [50, 50, 20]
    assert sorted(sum(batches, [])) == sorted(f"{n}01" for n in range(1, 121))


# --- Which points were known at prediction time ---


@pytest.mark.parametrize(
    ("start", "is_kept"),
    [
        (PREDICTION - 3 * STEP, True),  # Entirely before.
        (PREDICTION - STEP, True),  # Ends exactly at prediction time.
        (PREDICTION - STEP + 1, False),  # Ends one second too late.
        (PREDICTION - LABEL, False),  # On time by the API's 3-hour label, but not by 12.
        (PREDICTION - 60, False),  # Overlaps.
        (PREDICTION, False),
        (PREDICTION + STEP, False),
    ],
)
def test_the_whole_12_hour_window_must_end_by_prediction_time(start, is_kept):
    kept, counts, _ = ph.filter_points([point(start, 0.4)], PREDICTION, payout=1.0)
    assert bool(kept) is is_kept
    assert counts["too_late"] == (not is_kept)


def test_a_width_above_12_hours_is_believed():
    wide = point(PREDICTION - STEP, 0.4, width=2 * STEP)
    assert ph.filter_points([wide], PREDICTION, payout=1.0)[0] == []


@pytest.mark.parametrize("payout", [0.0, 1.0])
def test_payout_is_removed_even_when_it_is_dated_before_the_cutoff(payout):
    points = [point(T1, 0.4), point(T2, 0.45), point(T2, payout, width=0)]
    kept, counts, status = ph.filter_points(points, PREDICTION, payout)
    assert [item["price"] for item in kept] == [0.4, 0.45]
    assert counts["payout"] == 1
    assert status == "ok"


def test_exact_trade_before_the_payout_is_kept():
    points = [point(T1, 0.4), point(T2 - 1, 0.52, width=0), point(T2, 1.0, width=0)]
    kept, counts, _ = ph.filter_points(points, PREDICTION, payout=1.0)
    assert [item["price"] for item in kept] == [0.4, 0.52]
    assert counts["payout"] == 1


@pytest.mark.parametrize("price", [0, 1, 0.0, 1.0])
def test_genuine_bucket_of_0_or_1_is_kept_and_counted(price):
    points = [point(T1, price), point(T2, 0.4), point(PREDICTION, 1.0, width=0)]
    kept, counts, status = ph.filter_points(points, PREDICTION, payout=1.0)
    assert [item["price"] for item in kept] == [price, 0.4]
    assert counts["kept_0_or_1"] == 1
    assert status == "ok"


def test_last_bucket_that_equals_the_payout_is_ambiguous_but_the_market_survives():
    points = [point(T1, 0.4), point(T2, 1.0)]
    kept, counts, status = ph.filter_points(points, PREDICTION, payout=1.0)
    assert [item["price"] for item in kept] == [0.4]
    assert counts["ambiguous"] == 1
    assert status == "ok"


def test_exact_0_or_1_away_from_the_end_is_ambiguous():
    points = [point(T1, 1.0, width=0), point(T2, 0.4)]
    kept, counts, _ = ph.filter_points(points, PREDICTION, payout=1.0)
    assert [item["price"] for item in kept] == [0.4]
    assert counts["ambiguous"] == 1


def test_payout_is_recognised_when_points_arrive_out_of_order():
    points = [point(PREDICTION, 1.0, width=0), point(T2, 0.45), point(T1, 0.4)]
    kept, counts, _ = ph.filter_points(points, PREDICTION, payout=1.0)
    assert [item["price"] for item in kept] == [0.4, 0.45]
    assert counts["payout"] == 1


# --- Empty and invalid histories ---


def test_empty_history_is_reported_and_not_filled():
    kept, counts, status = ph.filter_points([], PREDICTION, payout=1.0)
    assert kept == []
    assert counts["kept"] == 0
    assert status == "empty_history"


def test_history_that_starts_too_late_is_distinct_from_an_empty_one():
    _, _, status = ph.filter_points([point(PREDICTION, 0.4)], PREDICTION, payout=1.0)
    assert status == "no_points_before_prediction_time"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        point(T1, None),
        point(T1, "0.4"),
        point(T1, True),
        point(T1, 1.2),
        point(T1, float("nan")),
        point("yesterday", 0.4),
        point(T1, 0.4, width=-1),
    ],
)
def test_invalid_points_are_dropped_and_never_become_zero(bad):
    kept, counts, _ = ph.filter_points([bad, point(T2, 0.4)], PREDICTION, payout=1.0)
    assert [item["price"] for item in kept] == [0.4]
    assert counts["invalid"] == 1


# --- Cross-check ---


@pytest.mark.parametrize(
    ("observed", "result"),
    [
        ([point(T2, 0.45)], "match"),
        ([point(T2, 0.46)], "match"),
        ([point(T2, 0.50)], "differs"),
        ([point(T2, 1.0)], "differs"),
        ([point(PREDICTION - 300, 0.45, width=300)], "not_comparable"),
        ([point(PREDICTION - 299, 0.45, width=300)], "looked_ahead"),
        ([point(PREDICTION + 1, 0.45, width=0)], "looked_ahead"),
        ([], "unavailable"),
    ],
)
def test_as_of_comparison(observed, result):
    history = [point(T1, 0.40), point(T2, 0.45), point(PREDICTION, 1.0, width=0)]
    assert ph.compare_with_as_of(history, observed, PREDICTION)["result"] == result


def test_as_of_is_requested_at_prediction_time(api, tmp_path):
    api.histories["101"] = [[point(T1, 0.4), point(T2, 0.45)]]
    collect(tmp_path, make_market(), horizon_days=7)
    (as_of,) = [params["as_of"] for _, params in api.calls if "as_of" in params]
    assert as_of == PREDICTION


@pytest.mark.parametrize("answer", [[point(T2, 0.9)], [point(PREDICTION, 0.45)]])
def test_failed_cross_check_makes_the_run_incomplete(api, tmp_path, answer):
    api.histories["101"] = [[point(T1, 0.4), point(T2, 0.45)]]
    api.as_of["101"] = answer
    manifest = collect(tmp_path, make_market())
    assert manifest["complete"] is False
    assert read_raw_manifest(tmp_path)["complete"] is False


# --- Whole runs ---


def test_run_follows_pages_saves_raw_data_and_filters(api, tmp_path):
    api.histories["101"] = [
        [point(T1, 0.4)],
        [point(T2, 0.45), point(PREDICTION, 0.99), point(PREDICTION + STEP, 1.0, width=0)],
    ]

    manifest = collect(tmp_path, make_market())

    prices, markets = read_output(tmp_path, manifest)
    assert prices["price"].tolist() == [0.4, 0.45]
    assert (prices["available_at"] <= prices["prediction_time"]).all()
    first = prices.loc[0, ["market_id", "event_id", "token_id", "outcome"]].tolist()
    assert first == ["1", "event-1", "101", "Yes"]
    assert markets.loc["1", "status"] == "ok"
    assert manifest["complete"] is True
    assert manifest["cross_check_summary"] == {"match": 1}

    run_dir = tmp_path / "raw" / manifest["run_id"]
    second_page = json.loads((run_dir / "prices" / "1_page_0002.json").read_bytes())
    assert second_page["data"][-1]["price"] == 1.0  # The raw file keeps everything.
    index = [json.loads(line) for line in (run_dir / "index.jsonl").read_text().splitlines()]
    assert [entry["kind"] for entry in index] == ["tokens", "prices", "prices", "as_of"]
    assert index[2]["params"] == {
        "token_id": "101", "interval": "max", "bucket_seconds": LABEL, "cursor": "1",
    }
    assert index[1]["market_id"] == "1"
    assert index[1]["outcome"] == "Yes"
    assert index[1]["requested_at"]


def test_empty_history_gives_no_price_rows(api, tmp_path):
    api.histories = {"101": [[]], "201": [[point(T2, 0.3)]]}
    manifest = collect(tmp_path, make_market(1), make_market(2), cross_checks=0)
    prices, markets = read_output(tmp_path, manifest)
    assert prices["market_id"].tolist() == ["2"]
    assert markets.loc["1", "status"] == "empty_history"
    assert manifest["complete"] is True


def test_run_with_no_usable_prices_still_writes_typed_files(api, tmp_path):
    api.histories["101"] = [[]]
    manifest = collect(tmp_path, make_market())
    prices, _ = read_output(tmp_path, manifest)
    assert prices.empty
    assert list(prices.columns) == ph.PRICE_COLUMNS


def test_unconfirmed_label_means_prices_are_never_requested(api, tmp_path):
    api.token_changes["101"] = {"final_price": 0.0}
    manifest = collect(tmp_path, make_market())
    assert manifest["market_status"] == {"label_not_confirmed": 1}
    assert [url for url, _ in api.calls] == [ph.TOKENS_URL]


def test_one_failed_market_does_not_stop_the_others(api, tmp_path):
    api.histories = {
        "101": make_response({"error": "bad request"}, status=400),
        "201": [[point(T2, 0.3)]],
    }
    manifest = collect(tmp_path, make_market(1), make_market(2), cross_checks=0)
    assert manifest["market_status"] == {"failed": 1, "ok": 1}
    assert manifest["complete"] is False
    assert "400" in manifest["failures"][0]["error"]


def test_repeated_failures_stop_the_run_and_keep_the_manifest(api, tmp_path):
    numbers = range(1, ph.MAX_FAILURES_IN_A_ROW + 3)
    api.histories = {f"{n}01": make_response({"error": "down"}, status=503) for n in numbers}
    with pytest.raises(cm.APIError, match="in a row"):
        collect(tmp_path, *(make_market(n) for n in numbers))
    (path,) = (tmp_path / "raw").glob("*/manifest.json")
    assert "in a row" in json.loads(path.read_text(encoding="utf-8"))["error"]
    assert not (tmp_path / "processed").exists()


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"history": []},
        {"data": []},
        {"data": [], "pagination": {"has_more": True, "next_cursor": None}},
    ],
)
def test_unexpected_structure_is_a_failure_not_an_empty_history(api, tmp_path, body):
    api.histories["101"] = make_response(body)
    manifest = collect(tmp_path, make_market())
    assert manifest["market_status"] == {"failed": 1}


def test_repeated_cursor_does_not_loop_forever(api, tmp_path):
    body = {"data": [], "pagination": {"has_more": True, "next_cursor": "same"}}
    api.histories["101"] = make_response(body)
    manifest = collect(tmp_path, make_market())
    assert "repeated a cursor" in manifest["failures"][0]["error"]


def test_failure_counter_resets_after_a_success(api, tmp_path):
    almost = ph.MAX_FAILURES_IN_A_ROW - 1
    good = almost + 1
    numbers = range(1, 2 * almost + 2)
    api.histories = {f"{n}01": make_response({"error": "bad"}, status=400) for n in numbers}
    api.histories[f"{good}01"] = [[point(T2, 0.3)]]
    manifest = collect(tmp_path, *(make_market(n) for n in numbers))
    assert manifest["market_status"] == {"failed": 2 * almost, "ok": 1}


@pytest.mark.parametrize("error", [RuntimeError("surprise"), KeyboardInterrupt("stopped")])
def test_unexpected_errors_are_recorded_and_raised(api, tmp_path, error):
    api.histories["101"] = error
    with pytest.raises(type(error)):
        collect(tmp_path, make_market())
    manifest = read_raw_manifest(tmp_path)
    assert manifest["error"] == f"{type(error).__name__}: {error}"
    assert manifest["complete"] is False
    assert not (tmp_path / "processed").exists()


def test_stale_histories_are_flagged_but_kept(api, tmp_path):
    limit = ph.STALE_AFTER_HOURS * 3600
    api.histories = {
        "101": [[point(PREDICTION - limit, 0.3)]],
        "201": [[point(PREDICTION - limit - 1, 0.3)]],
    }
    manifest = collect(tmp_path, make_market(1), make_market(2))
    prices, markets = read_output(tmp_path, manifest)
    assert markets["is_stale"].to_dict() == {"1": False, "2": True}
    assert markets.loc["1", "hours_since_last_price"] == ph.STALE_AFTER_HOURS
    assert manifest["stale_markets"] == 1
    assert len(prices) == 2


# --- Labels and events ---


def test_labels_are_kept_apart_from_prices_and_market_details(api, tmp_path):
    api.histories = {"101": [[point(T2, 0.3)]], "201": [[]]}
    manifest = collect(tmp_path, make_market(1), make_market(2))
    prices, markets = read_output(tmp_path, manifest)
    labels = read_labels(tmp_path, manifest)
    assert list(labels.columns) == ph.LABEL_COLUMNS
    assert labels[["market_id", "event_id", "yes_won"]].values.tolist() == [["1", "event-1", True]]
    for table in (prices, markets):
        assert not set(ph.RESULT_COLUMNS) & set(table.columns)


def test_market_that_resolved_no_is_labelled_and_its_payout_of_0_removed(api, tmp_path):
    api.token_changes["101"] = {"final_price": 0.0}
    api.histories["101"] = [[point(T1, 0.4), point(T2, 0.3), point(T2, 0.0, width=0)]]
    manifest = collect(tmp_path, make_market(yes_won=False))
    prices, _ = read_output(tmp_path, manifest)
    labels = read_labels(tmp_path, manifest)
    assert prices["price"].tolist() == [0.4, 0.3]
    assert labels["yes_won"].tolist() == [False]
    assert manifest["points"]["payout"] == 1
    assert manifest["points"]["ambiguous"] == 0


def test_event_relationships_reach_the_output(api, tmp_path):
    shared = {"event_id": "50", "event_ids": ["50", "60"], "series_ids": ["7"]}
    api.histories = {"101": [[point(T2, 0.3)]], "201": [[point(T2, 0.6)]]}
    manifest = collect(tmp_path, make_market(1, **shared), make_market(2, **shared))
    prices, markets = read_output(tmp_path, manifest)
    assert prices["event_id"].tolist() == ["50", "50"]
    assert list(markets.loc["1", "event_ids"]) == ["50", "60"]
    assert list(markets.loc["1", "series_ids"]) == ["7"]
    assert manifest["events_with_prices"] == 1


# --- Sampling ---


def test_sample_depends_on_the_seed_but_not_on_the_order():
    ids = [str(n) for n in range(100)]
    chosen = ph.pick_sample(ids, 20, 0, "markets")
    assert ph.pick_sample(ids[::-1], 20, 0, "markets") == chosen
    assert ph.pick_sample(ids, 20, 1, "markets") != chosen


def test_new_markets_only_displace_and_never_reshuffle_a_sample():
    before = ph.pick_sample([str(n) for n in range(100)], 20, 0, "markets")
    after = ph.pick_sample([str(n) for n in range(110)], 20, 0, "markets")
    newcomers = {str(n) for n in range(100, 110)}
    assert set(after) - newcomers <= set(before)


def test_run_records_the_seed_and_input_fingerprint(api, tmp_path):
    api.histories = {f"{n}01": [[point(T2, 0.3)]] for n in range(1, 7)}
    markets = [make_market(n) for n in range(1, 7)]
    chosen = []
    for _ in range(2):
        manifest = collect(tmp_path, *markets, max_markets=2, seed=5)
        assert manifest["market_status"] == {"not_sampled": 4, "ok": 2}
        assert manifest["seed"] == 5
        content = (tmp_path / "input.parquet").read_bytes()
        assert manifest["markets_file_sha256"] == hashlib.sha256(content).hexdigest()
        chosen.append(sorted(read_output(tmp_path, manifest)[0]["market_id"]))
    assert chosen[0] == chosen[1]


# --- Evidence for labels ---


@pytest.mark.parametrize(
    ("yes_won", "price", "outcome", "token"), [(True, 1.0, "Yes", "101"), (False, 0.0, "No", "102")]
)
def test_label_records_its_evidence(api, tmp_path, yes_won, price, outcome, token):
    api.token_changes["101"] = {"final_price": price}
    api.histories["101"] = [[point(T2, 0.3)]]
    manifest = collect(tmp_path, make_market(yes_won=yes_won))
    (label,) = read_labels(tmp_path, manifest).to_dict("records")

    assert label["market_id"] == "1"
    assert label["condition_id"] == "0x1"
    assert label["yes_won"] is yes_won
    assert label["winning_outcome"] == outcome
    assert label["winning_token_id"] == token
    assert "/v2/tokens" in label["verification_source"]
    assert label["verified_token_id"] == "101"
    assert label["verified_final_price"] == price
    assert label["gamma_resolution_status"] == "resolved"
    assert label["gamma_winning_outcome"] == outcome

    # The evidence file must really contain the payout.
    saved = json.loads((tmp_path / "raw" / label["evidence_file"]).read_bytes())
    (record,) = [item for item in saved["data"] if item["token_id"] == "101"]
    assert record["final_price"] == price
    assert record["resolved"] is True
    index = tmp_path / "raw" / manifest["run_id"] / "index.jsonl"
    first = json.loads(index.read_text().splitlines()[0])
    assert label["evidence_requested_at"] == first["requested_at"]


@pytest.mark.parametrize(
    "changes",
    [{"final_price": 0.0}, {"final_price": 0.5}, {"final_price": None}, {"resolved": False}],
)
def test_no_label_without_verified_evidence(api, tmp_path, changes):
    api.token_changes["101"] = changes
    api.histories = {"101": [[point(T2, 0.3)]], "201": [[point(T2, 0.3)]]}
    manifest = collect(tmp_path, make_market(1), make_market(2))
    assert read_labels(tmp_path, manifest)["market_id"].tolist() == ["2"]
    assert manifest["labels_saved"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence_file": None},
        {"verification_source": None},
        {"winning_token_id": None},
        {"verified_final_price": float("nan")},
        {"verified_final_price": 0.0},  # Contradicts yes_won.
    ],
)
def test_label_with_missing_or_contradicting_evidence_stops_the_run(changes):
    label = dict.fromkeys(ph.LABEL_COLUMNS, "x") | {
        "market_id": "7", "yes_won": True, "verified_final_price": 1.0, "status": "ok",
    }
    assert len(ph.build_labels(pd.DataFrame([label]))) == 1
    with pytest.raises(ValueError, match=r"without matching evidence: \['7'\]"):
        ph.build_labels(pd.DataFrame([label | changes]))


# --- Cross-check status ---


@pytest.mark.parametrize(
    ("results", "status"),
    [
        ({}, "not_run"),
        ({"match": 2}, "passed"),
        ({"match": 1, "unavailable": 5}, "passed"),
        ({"unavailable": 1, "not_comparable": 2}, "inconclusive"),
        ({"match": 9, "differs": 1}, "failed"),
        ({"match": 9, "looked_ahead": 1}, "failed"),
        ({"match": 9, "failed": 1}, "failed"),
    ],
)
def test_cross_check_status(results, status):
    assert ph.cross_check_status(Counter(results)) == status


@pytest.mark.parametrize(
    ("options", "answer", "status"),
    [
        ({}, None, "passed"),
        ({}, [point(T2, 0.9)], "failed"),
        ({}, [], "inconclusive"),
        ({"cross_checks": 0}, None, "not_run"),
    ],
)
def test_run_reports_its_cross_check_status(api, tmp_path, options, answer, status):
    api.histories["101"] = [[point(T1, 0.4), point(T2, 0.45)]]
    if answer is not None:
        api.as_of["101"] = answer
    manifest = collect(tmp_path, make_market(), **options)
    assert manifest["cross_check_status"] == status


# --- Rebuilding offline ---


def change_raw_manifest(tmp_path: Path, run_id: str, *remove: str, **changes: Any) -> None:
    path = tmp_path / "raw" / run_id / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) | changes
    kept = {name: value for name, value in manifest.items() if name not in remove}
    path.write_text(json.dumps(kept), encoding="utf-8")


def test_rebuild_uses_saved_responses_only(api, tmp_path):
    early = PREDICTION - 10 * 86_400
    api.histories["101"] = [[point(early, 0.2)], [point(T2, 0.45), point(PREDICTION, 0.6)]]
    first = collect(tmp_path, make_market(1))
    raw_before = {p: p.read_bytes() for p in (tmp_path / "raw").rglob("*") if p.is_file()}
    api.calls.clear()

    again = collect(tmp_path, make_market(1), make_market(2), rebuild=first["run_id"])

    assert api.calls == []
    assert {p: p.read_bytes() for p in (tmp_path / "raw").rglob("*") if p.is_file()} == raw_before
    assert again["rebuilt_from"] == first["run_id"]
    assert again["market_status"] == {"ok": 1, "not_downloaded": 1}
    assert again["settings_changed"] == ["markets_file_sha256"]
    assert read_output(tmp_path, again)[0]["price"].tolist() == [0.2, 0.45]


def test_rebuild_keeps_the_original_settings(api, tmp_path):
    api.histories = {f"{n}01": [[point(PREDICTION - 30 * 86_400, 0.3)]] for n in range(1, 9)}
    markets = [make_market(n) for n in range(1, 9)]
    first = collect(tmp_path, *markets, horizon_days=10, max_markets=3, seed=5)
    again = collect(tmp_path, *markets, rebuild=first["run_id"])

    assert (again["horizon_days"], again["max_markets"], again["seed"]) == (10, 3, 5)
    assert again["settings_changed"] == []
    assert again["original_settings"]["horizon_days"] == 10
    assert again["market_status"] == first["market_status"] == {"ok": 3, "not_sampled": 5}
    for name in ("prices", "labels", "markets"):
        old, new = (
            pd.read_parquet(tmp_path / "processed" / run["run_id"] / f"{name}.parquet")
            for run in (first, again)
        )
        pd.testing.assert_frame_equal(old, new)


def test_rebuild_with_explicit_changes_records_them(api, tmp_path):
    api.histories["101"] = [[point(PREDICTION - 10 * 86_400, 0.2), point(T2, 0.45)]]
    first = collect(tmp_path, make_market())
    longer = collect(tmp_path, make_market(), rebuild=first["run_id"], horizon_days=14)
    assert longer["horizon_days"] == 14
    assert longer["settings_changed"] == ["horizon_days"]
    assert read_output(tmp_path, longer)[0]["price"].tolist() == [0.2]


@pytest.mark.parametrize(
    ("name", "value"), [("horizon_days", 7), ("max_markets", 5), ("seed", 0)]
)
def test_rebuild_refuses_to_guess_a_missing_setting(api, tmp_path, name, value):
    api.histories["101"] = [[point(T2, 0.45)]]
    first = collect(tmp_path, make_market())
    change_raw_manifest(tmp_path, first["run_id"], name)
    option = "--" + name.replace("_", "-")
    with pytest.raises(ValueError, match=f"did not record its {name}; give it with {option}"):
        collect(tmp_path, make_market(), rebuild=first["run_id"])

    again = collect(tmp_path, make_market(), rebuild=first["run_id"], **{name: value})
    assert again[name] == value
    assert name in again["settings_changed"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"horizon_days": "7"}, "horizon_days must be"),
        ({"horizon_days": None}, "horizon_days must be"),
        ({"max_markets": 0}, "max_markets must be"),
        ({"seed": None}, "seed must be"),
        ({"requested_bucket_seconds": 60}, "requested_bucket_seconds is 60"),
        ({"outcome": "No"}, "outcome is 'No'"),
    ],
)
def test_rebuild_refuses_invalid_or_unsupported_settings(api, tmp_path, changes, message):
    api.histories["101"] = [[point(T2, 0.45)]]
    first = collect(tmp_path, make_market())
    change_raw_manifest(tmp_path, first["run_id"], **changes)
    with pytest.raises(ValueError, match=message):
        collect(tmp_path, make_market(), rebuild=first["run_id"])


def test_manifest_from_the_first_version_can_be_rebuilt(api, tmp_path):
    api.histories["101"] = [[point(T2, 0.45)]]
    first = collect(tmp_path, make_market())
    newer = ("requested_bucket_seconds", "assumed_bucket_seconds", "sampling_method")
    change_raw_manifest(tmp_path, first["run_id"], *newer, bucket_seconds=LABEL)
    again = collect(tmp_path, make_market(), rebuild=first["run_id"])
    assert again["settings_changed"] == ["sampling_method", "assumed_bucket_seconds"]


def test_rebuild_never_claims_that_cross_checks_passed(api, tmp_path):
    api.histories["101"] = [[point(T2, 0.45)]]
    first = collect(tmp_path, make_market())
    again = collect(tmp_path, make_market(), rebuild=first["run_id"])
    assert first["cross_check_status"] == "passed"
    assert again["cross_check_status"] == "not_run"
    assert again["cross_checks_requested"] == 0
    assert again["cross_check_summary"] == {}
    with pytest.raises(ValueError, match="offline"):
        collect(tmp_path, make_market(), rebuild=first["run_id"], cross_checks=5)


def test_new_run_and_rebuild_record_the_same_responses(api, tmp_path):
    api.histories["101"] = [[point(T2, 0.45)]]
    first = collect(tmp_path, make_market(), seed=5)
    again = collect(tmp_path, make_market(), rebuild=first["run_id"])

    def inputs(manifest: dict[str, Any]) -> dict[str, str]:
        return {Path(name).name: v for name, v in manifest["provenance"]["inputs"].items()}

    fresh, rebuilt = inputs(first), inputs(again)
    assert fresh.keys() == {"input.parquet", "index.jsonl", "tokens", "prices", "as_of"}
    assert rebuilt.keys() == {"input.parquet", "index.jsonl", "tokens", "prices", "manifest.json"}
    assert all(fresh[name] == rebuilt[name] for name in fresh.keys() & rebuilt.keys())
    assert first["provenance"]["outputs"] == again["provenance"]["outputs"]
    assert first["provenance"]["outputs"].keys() == {
        "prices.parquet", "labels.parquet", "markets.parquet"
    }
    assert again["provenance"]["random_seed"] == 5
    assert again["provenance"]["configuration"]["horizon_days"] == 7
    assert again["provenance"]["configuration"]["rebuilt_from"] == first["run_id"]
    for manifest in (first, again):
        assert provenance.open_run(tmp_path / "processed", manifest["run_id"])


def test_incomplete_run_cannot_be_rebuilt(api, tmp_path):
    api.histories["101"] = make_response({"error": "bad"}, status=400)
    manifest = collect(tmp_path, make_market())
    with pytest.raises(ValueError, match="did not finish cleanly"):
        collect(tmp_path, make_market(), rebuild=manifest["run_id"])


@pytest.mark.parametrize(
    "options",
    [{"horizon_days": 0}, {"horizon_days": -1}, {"max_markets": 0}, {"cross_checks": -1}],
)
def test_invalid_options_are_refused(tmp_path, options):
    with pytest.raises(ValueError):
        collect(tmp_path, make_market(), **options)
    assert not (tmp_path / "raw").exists()
