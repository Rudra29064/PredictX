"""Tests that only information known at prediction time can become a feature."""

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app import provenance
from app.data import collect_price_history as ph
from app.data import preprocess as pp
from app.features import build_features as bf

PREDICTION = pd.Timestamp("2025-06-08", tz="UTC")
WINDOW = timedelta(seconds=ph.ASSUMED_BUCKET_SECONDS)


def make_prices(**extra: Any) -> pd.DataFrame:
    """Two prices for market 1, and one for market 2."""
    table = pd.DataFrame(
        {
            "market_id": ["1", "1", "2"],
            "event_id": ["50", "50", "50"],
            "observed_at": [
                PREDICTION - WINDOW, PREDICTION - timedelta(days=3), PREDICTION - timedelta(days=1)
            ],
            "price": [0.6, 0.2, 0.9],
            "prediction_time": [PREDICTION] * 3,
        }
    )
    return table.assign(**extra)


def write_run(prices_dir: Path, run_id: str, prices: pd.DataFrame, **changes: Any) -> None:
    folder = prices_dir / run_id
    folder.mkdir(parents=True)
    prices.to_parquet(folder / "prices.parquet")
    manifest = {
        "complete": True, "error": None, "market_status": {"ok": prices["market_id"].nunique()},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest | changes))


def test_features_are_calculated_from_earlier_prices():
    table = bf.build_features(make_prices()).set_index("market_id")
    assert table.loc["1", "last_price"] == 0.6  # The latest, not the last row.
    assert table.loc["1", "hours_since_last_price"] == 12
    assert table.loc["1", "price_points"] == 2
    assert table.loc["1", "price_history_days"] == 3
    assert table.loc["2", "event_id"] == "50"


def test_output_has_exactly_the_allowed_columns():
    table = bf.build_features(make_prices())
    assert list(table.columns) == bf.KEY_COLUMNS + list(bf.FEATURE_COLUMNS)


@pytest.mark.parametrize("name", [*bf.PROHIBITED_COLUMNS, "a_column_added_next_year"])
def test_extra_input_columns_never_reach_the_output(name):
    assert name not in bf.build_features(make_prices(**{name: 1})).columns


@pytest.mark.parametrize("name", list(bf.PROHIBITED_COLUMNS))
def test_prohibited_column_is_refused(name):
    table = bf.build_features(make_prices()).assign(**{name: 1})
    with pytest.raises(bf.LeakageError, match=f"'{name}' must not be a feature"):
        bf.check_feature_table(table)


@pytest.mark.parametrize("name", ["volume", "yes_won", "closed_time", "description"])
def test_prohibited_column_is_refused_even_if_added_to_the_allowlist(monkeypatch, name):
    monkeypatch.setitem(bf.FEATURE_COLUMNS, name, "added by mistake")
    with pytest.raises(bf.LeakageError, match=name):
        bf.build_features(make_prices())


def test_unknown_new_column_is_refused():
    table = bf.build_features(make_prices()).assign(final_volume_v2=1)
    with pytest.raises(bf.LeakageError, match="not in the allowlist.*final_volume_v2"):
        bf.check_feature_table(table)


def test_missing_column_is_refused():
    with pytest.raises(bf.LeakageError, match="missing.*last_price"):
        bf.check_feature_table(bf.build_features(make_prices()).drop(columns="last_price"))


def test_fields_named_in_the_review_are_prohibited():
    assert {
        "volume", "liquidity", "outcome_prices", "last_trade_price", "best_bid", "best_ask",
        "closed_time", "updated_at", "winning_outcome", "yes_won", "market_status",
    } <= bf.PROHIBITED_COLUMNS.keys()


def test_every_result_and_evidence_column_is_prohibited():
    assert set(ph.RESULT_COLUMNS) <= bf.PROHIBITED_COLUMNS.keys()


def test_every_market_column_is_a_key_or_prohibited_or_harmless():
    """A new column in markets.parquet must be classified here before it can be used."""
    normalized, _ = pp.normalize_markets([({"id": "1"}, None)])
    table = pp.add_status(pp.add_event_id(pp.convert_types(normalized)))
    identifiers = {
        "market_id", "event_id", "condition_id", "outcomes", "token_ids", "event_ids",
        "series_ids", "created_at",
    }
    assert set(table.columns) - bf.PROHIBITED_COLUMNS.keys() == identifiers
    assert not identifiers & bf.FEATURE_COLUMNS.keys()


def test_price_that_may_be_too_late_stops_the_build():
    prices = make_prices()
    prices.loc[0, "observed_at"] += timedelta(seconds=1)
    with pytest.raises(bf.LeakageError, match="1 prices may be from after"):
        bf.build_features(prices)


def test_market_with_two_events_is_refused():
    with pytest.raises(ValueError, match="more than one event_id"):
        bf.build_features(make_prices(event_id=["50", "60", "50"]))


# --- Using a run ---


def test_latest_run_is_built_and_labels_stay_out(tmp_path):
    write_run(tmp_path / "prices", "run1", make_prices(price=0.1))
    write_run(tmp_path / "prices", "run2", make_prices(yes_won=True, volume=9.0))
    output = bf.build_from_run(None, tmp_path / "prices", tmp_path / "features")
    run_dir, manifest = provenance.open_run(tmp_path / "features")
    assert output == run_dir / "features.parquet"
    assert manifest["price_history_run"] == "run2"
    assert (manifest["rows_saved"], manifest["events"]) == (2, 1)
    recorded = manifest["provenance"]
    prices_file = (tmp_path / "prices" / "run2" / "prices.parquet").resolve()
    assert recorded["inputs"][str(prices_file)] == provenance.fingerprint(prices_file)
    assert recorded["outputs"] == {"features.parquet": provenance.fingerprint(output)}
    table = pd.read_parquet(output)
    assert list(table.columns) == bf.KEY_COLUMNS + list(bf.FEATURE_COLUMNS)
    assert table["last_price"].tolist() == [0.6, 0.9]


@pytest.mark.parametrize("changes", [{"complete": False}, {"error": "failed"}])
def test_failed_or_incomplete_run_is_refused(tmp_path, changes):
    write_run(tmp_path / "prices", "run1", make_prices(), **changes)
    with pytest.raises(ValueError, match="incomplete or failed"):
        bf.build_from_run("run1", tmp_path / "prices", tmp_path / "features")
    assert not (tmp_path / "features").exists()


def test_run_with_no_prices_gives_an_empty_table():
    table = bf.build_features(make_prices().iloc[:0])
    assert table.empty
    assert list(table.columns) == bf.KEY_COLUMNS + list(bf.FEATURE_COLUMNS)


# --- Validation ---

INFINITY = float("inf")


def make_table(**changes: Any) -> pd.DataFrame:
    """A valid table of two markets, with some columns replaced."""
    return bf.build_features(make_prices()).assign(**changes)


def test_valid_table_is_accepted_including_the_limits():
    bf.validate_features(make_table())
    bf.validate_features(
        make_table(
            last_price=[0.0, 1.0], hours_since_last_price=[0.0, 0.0],
            price_points=[1, 1], price_history_days=[0.0, 0.0],
        )
    )


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("last_price", -0.01),
        ("last_price", 1.01),
        ("last_price", 7.0),
        ("last_price", INFINITY),
        ("last_price", -INFINITY),
        ("hours_since_last_price", -0.5),
        ("hours_since_last_price", INFINITY),
        ("price_points", 0),
        ("price_points", -3),
        ("price_history_days", -0.5),
        ("price_history_days", INFINITY),
    ],
)
def test_impossible_feature_value_is_refused(name, bad):
    with pytest.raises(bf.InvalidFeatureError, match=f"{name} must be .* for market 2"):
        bf.validate_features(make_table(**{name: [1, bad]}))


@pytest.mark.parametrize("values", [[2.0, 1.0], [2.0, 1.5]])
def test_price_points_must_be_whole_numbers(values):
    with pytest.raises(bf.InvalidFeatureError, match="price_points must hold whole numbers"):
        bf.validate_features(make_table(price_points=values))


@pytest.mark.parametrize("name", list(bf.FEATURE_COLUMNS))
@pytest.mark.parametrize("values", [["1", "1"], [True, True]])
def test_features_must_be_numbers(name, values):
    with pytest.raises(bf.InvalidFeatureError, match=f"{name} must hold numbers"):
        bf.validate_features(make_table(**{name: values}))


@pytest.mark.parametrize("name", bf.KEY_COLUMNS + list(bf.FEATURE_COLUMNS))
def test_missing_value_in_any_column_is_refused(name):
    table = make_table()
    table[name] = table[name].where(table["market_id"] == "1")
    with pytest.raises(bf.InvalidFeatureError, match=f"missing values in.*{name}"):
        bf.validate_features(table)


def test_duplicate_feature_row_is_refused():
    table = make_table()
    with pytest.raises(bf.InvalidFeatureError, match="1 duplicate rows"):
        bf.validate_features(pd.concat([table, table.iloc[:1]]))


@pytest.mark.parametrize("bad", [7.0, -0.1, INFINITY])
@pytest.mark.parametrize("row", [0, 1])  # The last price of market 1, and an earlier one.
def test_impossible_input_price_is_refused(bad, row):
    prices = make_prices()
    prices.loc[row, "price"] = bad
    with pytest.raises(bf.InvalidFeatureError, match="price must be finite"):
        bf.build_features(prices)


@pytest.mark.parametrize("name", bf.INPUT_COLUMNS)
def test_missing_input_value_is_refused_not_skipped(name):
    """pandas would use an older price, or lose the market, without saying so."""
    prices = make_prices()
    prices[name] = prices[name].where(prices.index != 0)
    with pytest.raises(bf.InvalidFeatureError, match=f"missing values in.*{name}"):
        bf.build_features(prices)


def test_two_prices_at_the_same_moment_are_refused():
    prices = make_prices()
    with pytest.raises(bf.InvalidFeatureError, match="duplicate rows.*observed_at"):
        bf.build_features(pd.concat([prices, prices.iloc[:1]]))


@pytest.mark.parametrize(
    ("prices", "changes", "message"),
    [
        (make_prices(price=7.0), {}, "price must be finite"),
        (make_prices(), {"market_status": {"ok": 3}}, "3 usable markets, but 2 have features"),
        (make_prices(), {"market_status": {}}, "0 usable markets, but 2 have features"),
    ],
)
def test_nothing_is_saved_if_a_row_is_invalid_or_missing(tmp_path, prices, changes, message):
    write_run(tmp_path / "prices", "run1", prices, **changes)
    with pytest.raises(bf.InvalidFeatureError, match=message):
        bf.build_from_run("run1", tmp_path / "prices", tmp_path / "features")
    assert not (tmp_path / "features").exists()
