"""Tests for the preprocessing pipeline, using small made-up markets."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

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


def write_run(raw_dir: Path, run_id: str, markets: list[Any]) -> None:
    run_dir = raw_dir / "markets" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "page_0001.json").write_text(json.dumps({"markets": markets}), encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps({"started_at": "2026-02-01T00:00:00+00:00"}), encoding="utf-8"
    )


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


# --- Whole pipeline ---


def test_pipeline_saves_parquet_and_report(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    write_run(raw, "run1", [make_market(), make_market(id="2", volume="bad"), {"no": "id"}])
    write_run(raw, "run2", [resolved_market(updatedAt="2026-01-05T00:00:00Z")])
    (raw / "markets.json").write_text(json.dumps([make_market(id="3")]), encoding="utf-8")
    (raw / "markets" / "run2" / "page_0002.json").write_text("{broken", encoding="utf-8")

    report = pp.preprocess(raw, out)

    table = pd.read_parquet(out / "markets.parquet").set_index("market_id")
    assert sorted(table.index) == ["1", "2", "3"]
    assert table.loc["1", "market_status"] == "resolved"
    assert table.loc["1", "yes_won"] == True  # noqa: E712 (may be a NumPy bool)
    assert list(table.loc["1", "outcome_prices"]) == [1.0, 0.0]
    assert pd.isna(table.loc["3", "collected_at"])

    assert report["records_read"] == 5
    assert report["records_rejected"] == 1
    assert report["duplicates_removed"] == 1
    assert report["rows_saved"] == 3
    assert report["market_status"] == {"active": 2, "resolved": 1}
    assert report["yes_no_labels"] == {"True": 1}
    assert report["invalid_values"] == {"volume": 1}
    assert report["files_skipped"][0]["file"] == "markets/run2/page_0002.json"

    saved = json.loads((out / "data_quality_report.json").read_text(encoding="utf-8"))
    assert saved == report


def test_no_raw_data_is_a_clear_error(tmp_path):
    with pytest.raises(pp.PreprocessingError, match="no usable market records"):
        pp.preprocess(tmp_path / "raw", tmp_path / "processed")
