"""Tests for the preprocessing pipeline, using small made-up markets."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app import provenance
from app.data import collect_markets as cm
from app.data import preprocess as pp


def make_market(**changes: Any) -> dict[str, Any]:
    market = {
        "id": "1",
        "question": " Will it rain? ",
        "active": True,
        "closed": False,
        "archived": False,
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["0.4", "0.6"]',
        "clobTokenIds": '["111", "222"]',
        "volume": "12.5",
        "liquidity": "3",
        "updatedAt": "2026-01-01T00:00:00Z",
    }
    return market | changes


def resolved_market(**changes: Any) -> dict[str, Any]:
    final = {
        "closed": True,
        "umaResolutionStatus": "resolved",
        "outcomePrices": '["1", "0"]',
    }
    return make_market(**(final | changes))


def convert(*markets: Any) -> pd.DataFrame:
    table, _ = pp.normalize_markets([(market, None) for market in markets])
    return pp.convert_types(table)


def classify(market: dict[str, Any]) -> pd.Series:
    return pp.add_status(convert(market)).iloc[0]


def write_run(raw_dir: Path, run_id: str, *pages: list[Any], **changes: Any) -> Path:
    """Save a run like the collector does. Changes are applied to its manifest."""
    run_dir = raw_dir / "markets" / run_id
    run_dir.mkdir(parents=True)
    for number, markets in enumerate(pages, start=1):
        cursor = {"next_cursor": f"after-{number}"} if number < len(pages) else {}
        write_page(run_dir, number, {"markets": markets} | cursor)
    manifest = {
        "started_at": "2026-02-01T00:00:00+00:00",
        "closed": any(market.get("closed") for page in pages for market in page),
        "pages": len(pages),
        "markets_received": sum(len(page) for page in pages),
        "complete": True,
        "error": None,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest | changes))
    return run_dir


def write_page(run_dir: Path, number: int, content: Any) -> None:
    (run_dir / f"page_{number:04d}.json").write_text(json.dumps(content))


def exclusion_reason(raw_dir: Path) -> str:
    """Check that the only run is left out entirely, and return why."""
    markets, (decision,) = pp.read_raw_markets(raw_dir)
    assert markets == []
    assert decision["included"] is False
    assert decision["records"] == 0
    return decision["reason"]


# --- Types, missing and invalid values ---


def test_columns_get_the_right_types():
    table = convert(make_market())
    row = table.iloc[0]
    assert row["question"] == "Will it rain?"
    assert row["volume"] == 12.5
    assert row["outcome_prices"] == [0.4, 0.6]
    assert row["updated_at"] == pd.Timestamp("2026-01-01", tz="UTC")
    assert table["volume"].dtype == "float64"
    assert table["closed"].dtype == "boolean"
    assert row["invalid_fields"] == []


def test_missing_values_stay_missing_and_are_not_called_invalid():
    row = convert({"id": "1", "category": "  "}).iloc[0]
    assert pd.isna(row["volume"])
    assert pd.isna(row["closed"])
    assert pd.isna(row["category"])
    assert row["outcomes"] is None
    assert row["invalid_fields"] == []


@pytest.mark.parametrize(
    ("field", "value", "column"),
    [
        ("volume", "lots", "volume"),
        ("volume", "-5", "volume"),
        ("bestBid", 1.5, "best_bid"),
        ("bestBid", True, "best_bid"),
        ("closed", "false", "closed"),
        ("endDate", "someday", "end_date"),
        ("outcomes", "[broken", "outcomes"),
        ("outcomes", "[1, 2]", "outcomes"),
        ("outcomePrices", '["0.4", "7"]', "outcome_prices"),
        ("outcomePrices", '["NaN", "1"]', "outcome_prices"),
    ],
)
def test_invalid_values_become_missing_and_are_recorded(field, value, column):
    row = convert(make_market(**{field: value})).iloc[0]
    assert row["invalid_fields"] == [column]
    assert row[column] is None or pd.isna(row[column])


def test_both_date_styles_used_by_the_api_are_understood():
    row = convert(make_market(closedTime="2020-11-02 16:31:01+00")).iloc[0]
    assert row["closed_time"] == pd.Timestamp("2020-11-02 16:31:01", tz="UTC")


def test_records_without_an_id_are_rejected():
    table, rejected = pp.normalize_markets([({"question": "?"}, None), (make_market(), None)])
    assert len(table) == 1
    assert len(rejected) == 1


# --- Duplicates ---


@pytest.mark.parametrize("newest_first", [True, False])
def test_most_recently_updated_duplicate_is_kept(newest_first):
    old = make_market(volume="1", updatedAt="2026-01-01T00:00:00Z")
    new = make_market(volume="2", updatedAt="2026-01-02T00:00:00Z")
    undated = make_market(volume="3", updatedAt=None)
    markets = [new, old, undated] if newest_first else [undated, old, new]
    table = pp.remove_duplicates(convert(*markets))
    assert table["volume"].tolist() == [2.0]


# --- Status and outcomes ---


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({}, "active"),
        ({"umaResolutionStatus": "proposed"}, "active"),
        ({"active": False}, "inactive"),
        ({"archived": True}, "inactive"),
        ({"closed": True}, "closed"),
        ({"closed": True, "umaResolutionStatus": "disputed"}, "closed"),
        ({"closed": True, "umaResolutionStatus": "resolved"}, "resolved"),
        ({"closed": None}, "unknown"),
    ],
)
def test_market_status(changes, status):
    assert classify(make_market(**changes))["market_status"] == status


@pytest.mark.parametrize("prices", ['["1", "0"]', '["0.9999", "0.0001"]', '["0", "0"]'])
def test_closed_market_without_confirmed_resolution_gets_no_label(prices):
    row = classify(make_market(closed=True, outcomePrices=prices))
    assert row["outcome_check"] == "not_resolved"
    assert pd.isna(row["winning_outcome"])
    assert pd.isna(row["yes_won"])


@pytest.mark.parametrize(
    ("outcomes", "prices", "winner", "yes_won"),
    [
        ('["Yes", "No"]', '["1", "0"]', "Yes", True),
        ('["Yes", "No"]', '["0", "1"]', "No", False),
        ('["No", "Yes"]', '["0", "1"]', "Yes", True),
    ],
)
def test_verified_yes_no_outcome(outcomes, prices, winner, yes_won):
    row = classify(resolved_market(outcomes=outcomes, outcomePrices=prices))
    assert row["outcome_check"] == "winner_verified"
    assert row["winning_outcome"] == winner
    assert row["yes_won"] == yes_won


def test_other_outcomes_get_a_winner_but_no_yes_no_label():
    row = classify(resolved_market(outcomes='["Suns", "Pelicans"]'))
    assert row["winning_outcome"] == "Suns"
    assert pd.isna(row["yes_won"])


@pytest.mark.parametrize(
    ("changes", "check"),
    [
        ({"outcomePrices": '["0.5", "0.5"]'}, "split_no_winner"),
        ({"outcomePrices": '["0.999", "0.001"]'}, "prices_not_final"),
        ({"outcomePrices": '["0", "0"]'}, "prices_not_final"),
        ({"outcomePrices": '["1", "1"]'}, "prices_not_final"),
        ({"outcomePrices": '["1"]'}, "outcomes_or_prices_unusable"),
        ({"outcomePrices": None}, "outcomes_or_prices_unusable"),
        ({"closed": False}, "conflict_resolved_but_not_closed"),
    ],
)
def test_resolved_status_alone_does_not_create_a_winner(changes, check):
    row = classify(resolved_market(**changes))
    assert row["outcome_check"] == check
    assert pd.isna(row["winning_outcome"])
    assert pd.isna(row["yes_won"])


# --- Which runs are used ---


def test_successful_run_is_used(tmp_path):
    write_run(tmp_path, "good", [make_market()], [make_market(id="2")])
    markets, (decision,) = pp.read_raw_markets(tmp_path)
    assert [market["id"] for market, _ in markets] == ["1", "2"]
    assert decision["included"] is True
    assert decision["records"] == 2


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"error": "APIError: HTTP 500", "complete": False}, "run failed: APIError: HTTP 500"),
        ({"error": "late failure", "complete": True}, "run failed"),
        ({"complete": False}, "incomplete"),
        ({"complete": None}, "invalid ['complete']"),
        ({"complete": "true"}, "invalid ['complete']"),
        ({"pages": 2}, "manifest lists 2 pages; missing: ['page_0002.json']"),
        ({"pages": 0}, "manifest lists 0 pages; missing: [], unexpected: ['page_0001.json']"),
        ({"pages": True}, "invalid ['pages']"),
        ({"closed": None}, "invalid ['closed']"),
        ({"markets_received": "1"}, "invalid ['markets_received']"),
        ({"end_date_min": "someday"}, "invalid date range"),
    ],
)
def test_failed_or_partial_run_is_left_out(tmp_path, changes, reason):
    run_dir = write_run(tmp_path, "bad", [make_market()], **changes)
    files_before = {path: path.read_bytes() for path in run_dir.iterdir()}
    markets, (decision,) = pp.read_raw_markets(tmp_path)
    assert markets == []
    assert decision["included"] is False
    assert reason in decision["reason"]
    assert {path: path.read_bytes() for path in run_dir.iterdir()} == files_before


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "no manifest"),
        ("{broken", "unreadable manifest"),
        ("[]", "malformed manifest"),
        ("{}", "malformed manifest"),
        ('{"complete": true, "pages": 1}', "malformed manifest"),  # "error" is missing.
    ],
)
def test_run_without_a_usable_manifest_is_left_out(tmp_path, content, reason):
    run_dir = write_run(tmp_path, "bad", [make_market()])
    (run_dir / "manifest.json").unlink()
    if content is not None:
        (run_dir / "manifest.json").write_text(content)
    markets, (decision,) = pp.read_raw_markets(tmp_path)
    assert markets == []
    assert reason in decision["reason"]


@pytest.mark.parametrize("page", ["{broken", "[]", '{"unexpected": true}'])
def test_one_bad_page_leaves_out_the_whole_run(tmp_path, page):
    run_dir = write_run(tmp_path, "bad", [make_market()], [make_market(id="2")])
    (run_dir / "page_0002.json").write_text(page)
    markets, (decision,) = pp.read_raw_markets(tmp_path)
    assert markets == []
    assert "page_0002.json" in decision["reason"]


def test_page_rejected_by_the_collector_never_reaches_the_dataset(tmp_path, monkeypatch):
    """Run the real collector: it saves the page, then finds it breaks the filter."""
    wrong = resolved_market(endDate="2020-01-01T00:00:00Z")
    content = json.dumps({"markets": [wrong]}).encode()
    monkeypatch.setattr(cm, "fetch_page", lambda *args: (content, json.loads(content)))
    with pytest.raises(cm.APIError):
        cm.collect_markets(
            closed=True,
            raw_dir=tmp_path / "raw" / "markets",
            processed_dir=tmp_path / "other",
            end_date_min=cm.parse_utc_datetime("2025-06-01"),
        )
    write_run(tmp_path / "raw", "good", [make_market(id="2")])

    report = pp.preprocess(tmp_path / "raw", tmp_path / "out")

    table = pd.read_parquet(tmp_path / "out" / report["run_id"] / "markets.parquet")
    assert table["market_id"].tolist() == ["2"]
    assert report["runs_included"] == 1
    assert report["runs_excluded"] == 1
    assert len(list((tmp_path / "raw" / "markets").glob("*/page_0001.json"))) == 2


# --- Damaged runs ---


def test_gap_in_page_numbers_is_damage_even_if_the_count_is_right(tmp_path):
    run_dir = write_run(tmp_path, "bad", [make_market()], [make_market(id="2")])
    (run_dir / "page_0002.json").rename(run_dir / "page_0003.json")
    reason = exclusion_reason(tmp_path)
    assert "missing: ['page_0002.json'], unexpected: ['page_0003.json']" in reason


def test_extra_page_is_damage(tmp_path):
    run_dir = write_run(tmp_path, "bad", [make_market()])
    write_page(run_dir, 2, {"markets": []})
    assert "unexpected: ['page_0002.json']" in exclusion_reason(tmp_path)


@pytest.mark.parametrize("count", [0, 1, 3])
def test_number_of_markets_must_match_the_manifest(tmp_path, count):
    markets = [make_market(), make_market(id="2")]
    write_run(tmp_path, "bad", markets, markets_received=count)
    assert f"lists {count} markets but the pages hold 2" in exclusion_reason(tmp_path)


def test_last_page_must_not_point_to_another(tmp_path):
    run_dir = write_run(tmp_path, "bad", [make_market()], [make_market(id="2")])
    write_page(run_dir, 2, {"markets": [make_market(id="2")], "next_cursor": "more"})
    assert "the last page, page_0002.json, points to another" in exclusion_reason(tmp_path)


def test_earlier_page_must_point_to_the_next(tmp_path):
    run_dir = write_run(tmp_path, "bad", [make_market()], [make_market(id="2")])
    write_page(run_dir, 1, {"markets": [make_market()]})
    assert "page_0001.json says it is the last page" in exclusion_reason(tmp_path)


@pytest.mark.parametrize("closed", [True, False])
def test_run_must_not_contain_markets_of_the_other_state(tmp_path, closed):
    markets = [make_market(closed=closed), make_market(id="2", closed=not closed)]
    write_run(tmp_path, "bad", markets, closed=closed)
    assert f"1 of 2 markets do not have closed={closed}" in exclusion_reason(tmp_path)


def test_run_must_not_contain_markets_outside_its_date_range(tmp_path):
    market = make_market(endDate="2020-01-01T00:00:00Z")
    write_run(tmp_path, "bad", [market], end_date_min="2025-06-01T00:00:00Z")
    assert "outside the requested end-date range" in exclusion_reason(tmp_path)


def test_damaged_run_is_explained_in_the_report(tmp_path):
    write_run(tmp_path / "raw", "bad", [make_market()], markets_received=5)
    write_run(tmp_path / "raw", "good", [make_market(id="2")])
    run_id = pp.preprocess(tmp_path / "raw", tmp_path / "out")["run_id"]
    report = json.loads((tmp_path / "out" / run_id / "data_quality_report.json").read_text())
    bad, good = report["run_decisions"]
    assert bad["reason"].startswith("damaged run: manifest lists 5 markets")
    assert good["included"] is True


# --- Events ---


@pytest.mark.parametrize("value", [10, 10.0, "10", " 10 ", "010"])
def test_equal_ids_have_one_form(value):
    assert pp.canonical_id(value) == "10"


@pytest.mark.parametrize("value", [None, True, "", "  ", 1.5, float("nan"), -1, [10], {}])
def test_unusable_ids_are_refused(value):
    assert pp.canonical_id(value) is None


def test_very_long_ids_keep_every_digit():
    assert pp.canonical_id("123456789012345678901") == "123456789012345678901"


def test_numeric_and_text_ids_cannot_make_separate_groups():
    ids = [[10], ["10"], [10.0], [9, "10"], ["9"]]
    events = [[{"id": item} for item in items] for items in ids]
    table = convert(*(make_market(id=str(n), events=e) for n, e in enumerate(events)))
    assert pp.add_event_id(table)["event_id"].tolist() == ["9"] * 5
    assert table["event_ids"].tolist() == [["10"], ["10"], ["10"], ["9", "10"], ["9"]]
    assert table["invalid_fields"].tolist() == [[]] * 5


def test_grouping_is_safe_even_without_earlier_conversion():
    assert group([10], ["10"], [9, "10"]) == ["9", "9", "9"]


def test_one_unusable_id_does_not_lose_the_other_links():
    row = convert(make_market(events=[{"id": 10}, {"id": None}, {"id": "11"}])).iloc[0]
    assert row["event_ids"] == ["10", "11"]
    assert row["invalid_fields"] == ["event_ids"]


def test_numeric_series_ids_are_normalized_too():
    row = convert(make_market(events=[{"id": 5, "series": [{"id": 7}, {"id": "7"}]}])).iloc[0]
    assert row["series_ids"] == ["7"]


def group(*event_ids: Any) -> list[str]:
    table = pd.DataFrame(
        {"market_id": [str(n) for n in range(len(event_ids))], "event_ids": event_ids}
    )
    return pp.add_event_id(table)["event_id"].tolist()


def test_markets_of_one_event_share_an_id():
    assert group(["10"], ["10"], ["9"]) == ["10", "10", "9"]


def test_linked_events_become_one_group_in_any_order():
    assert group(["10", "9"], ["10"], ["9"], ["11"]) == ["9", "9", "9", "11"]
    assert group(["3"], ["1"], ["2", "3"], ["1", "2"]) == ["1", "1", "1", "1"]


def test_market_without_an_event_gets_its_own_group():
    assert group(None, [], ["5"]) == ["market-0", "market-1", "5"]


def test_series_ids_are_kept():
    events = [{"id": "5", "series": [{"id": "7"}]}, {"id": "6"}]
    row = convert(make_market(events=events)).iloc[0]
    assert row["event_ids"] == ["5", "6"]
    assert row["series_ids"] == ["7"]


# --- Whole pipeline ---


def test_pipeline_saves_parquet_and_report(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    in_event = {"events": [{"id": "50"}]}
    first = [make_market(**in_event), make_market(id="2", volume="bad", **in_event), {"no": "id"}]
    write_run(raw, "run1", first, [make_market(id="3")])
    write_run(raw, "run2", [resolved_market(updatedAt="2026-01-05T00:00:00Z", **in_event)])
    write_run(raw, "run3", [make_market(id="4")], complete=False)
    (raw / "markets.json").write_text(json.dumps([make_market(id="5")]))  # Has no manifest.

    report = pp.preprocess(raw, out)

    out = out / report["run_id"]
    table = pd.read_parquet(out / "markets.parquet").set_index("market_id")
    assert sorted(table.index) == ["1", "2", "3"]
    assert table.loc["1", "market_status"] == "resolved"
    assert table.loc["1", "yes_won"] == True  # noqa: E712 (may be a NumPy bool)
    assert list(table.loc["1", "outcome_prices"]) == [1.0, 0.0]
    assert table["event_id"].to_dict() == {"1": "50", "2": "50", "3": "market-3"}

    assert report["records_read"] == 5
    assert report["records_rejected"] == 1
    assert report["duplicates_removed"] == 1
    assert report["rows_saved"] == 3
    assert report["market_status"] == {"active": 2, "resolved": 1}
    assert report["yes_no_labels"] == {"True": 1}
    assert report["invalid_values"] == {"volume": 1}
    assert report["events"] == 2
    assert {item["run"]: item["included"] for item in report["run_decisions"]} == {
        "markets/run1": True, "markets/run2": True, "markets/run3": False, "markets.json": False,
    }

    saved = json.loads((out / "data_quality_report.json").read_text(encoding="utf-8"))
    assert saved == report


def test_no_raw_data_is_a_clear_error(tmp_path):
    with pytest.raises(pp.PreprocessingError, match="no usable market records"):
        pp.preprocess(tmp_path / "raw", tmp_path / "processed")
    assert not (tmp_path / "processed").exists()


def test_manifest_records_every_raw_run_and_the_outputs(tmp_path):
    raw = tmp_path / "raw"
    good = write_run(raw, "good", [make_market()])
    bad = write_run(raw, "bad", [make_market()], complete=False)
    run_id = pp.preprocess(raw, tmp_path / "out")["run_id"]
    run_dir, manifest = provenance.open_run(tmp_path / "out")
    assert (run_dir.name, manifest["run_id"]) == (run_id, run_id)
    recorded = manifest["provenance"]
    assert recorded["inputs"] == {
        str(path.resolve()): provenance.fingerprint(path) for path in (bad, good)
    }
    assert recorded["outputs"].keys() == {"markets.parquet", "data_quality_report.json"}
    assert recorded["random_seed"] is None
