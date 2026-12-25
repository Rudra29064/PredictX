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
                PREDICTION - WINDOW,
                PREDICTION - timedelta(days=3),
                PREDICTION - timedelta(hours=18),
            ],
            "price": [0.6, 0.2, 0.9],
            "prediction_time": [PREDICTION] * 3,
        }
    )
    table["available_at"] = table["observed_at"] + WINDOW
    return table.assign(**extra)


def make_series(*prices: float, hours: list[float] | None = None) -> pd.DataFrame:
    """One market's prices, old to new.

    hours says how long before prediction time each became available. By default they
    are 12 hours apart and the last one becomes available exactly on time.
    """
    hours = hours or [12 * number for number in reversed(range(len(prices)))]
    available = pd.Series([PREDICTION - timedelta(hours=value) for value in hours])
    return pd.DataFrame(
        {
            "market_id": "1", "event_id": "50", "observed_at": available - WINDOW,
            "available_at": available, "price": prices, "prediction_time": PREDICTION,
        }
    )


def features_of(prices: pd.DataFrame) -> pd.Series:
    (_, row), = bf.build_features(prices).iterrows()
    return row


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
    assert table.loc["1", "price_points"] == 2
    assert table.loc["1", "price_history_days"] == 2.5  # First to last price.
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


def test_constant_feature_was_removed_and_cannot_return():
    assert "hours_since_last_price" in bf.PROHIBITED_COLUMNS
    assert "hours_since_last_price" not in bf.build_features(make_prices()).columns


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


def test_saved_price_that_may_be_too_late_stops_the_build(tmp_path):
    """The collector removes these, so finding one means that something is broken."""
    prices = make_prices()
    prices.loc[0, ["observed_at", "available_at"]] += timedelta(seconds=1)
    write_run(tmp_path / "prices", "run1", prices)
    with pytest.raises(bf.LeakageError, match="1 saved prices were not available"):
        bf.build_from_run("run1", tmp_path / "prices", tmp_path / "features")
    assert not (tmp_path / "features").exists()


def test_available_at_that_is_too_early_is_refused():
    prices = make_prices()
    prices.loc[0, "available_at"] -= timedelta(seconds=1)
    with pytest.raises(bf.LeakageError, match="1 prices have an available_at before"):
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
            last_price=[0.0, 1.0], price_change_24h=[-1.0, 1.0],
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
        ("price_change_24h", -1.01),
        ("price_change_24h", 1.01),
        ("price_change_24h", INFINITY),
        *[(f"rolling_{kind}_{size}", bad) for kind in ("mean", "std") for size in (3, 7)
          for bad in (-0.01, 1.01, INFINITY)],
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


@pytest.mark.parametrize(
    "name", [*bf.KEY_COLUMNS, "last_price", "price_points", "price_history_days"]
)
def test_missing_value_in_a_required_column_is_refused(name):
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


# --- Calculations ---


def test_feature_list_is_exactly_the_agreed_one():
    assert list(bf.FEATURE_COLUMNS) == [
        "last_price", "price_change_24h", "rolling_mean_3", "rolling_mean_7", "rolling_std_3",
        "rolling_std_7", "price_points", "price_history_days",
    ]


def test_every_feature_of_a_known_series():
    # The two oldest prices are outside every window except the counts.
    row = features_of(make_series(0.9, 0.9, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7))
    assert row["last_price"] == 0.7
    assert row["price_change_24h"] == pytest.approx(0.7 - 0.5)  # Two steps of 12 hours.
    assert row["rolling_mean_3"] == pytest.approx(0.6)
    assert row["rolling_mean_7"] == pytest.approx(0.4)
    assert row["price_points"] == 9
    assert row["price_history_days"] == 4  # Eight steps of 12 hours.


def test_standard_deviation_is_the_sample_one():
    row = features_of(make_series(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7))
    # By hand: squared distances from the mean add up to 0.02 and 0.28. Divide by n - 1.
    assert row["rolling_std_3"] == pytest.approx((0.02 / 2) ** 0.5)
    assert row["rolling_std_7"] == pytest.approx((0.28 / 6) ** 0.5)


def test_rows_in_any_order_give_the_same_features():
    prices = make_series(0.1, 0.9, 0.3, 0.4, 0.8, 0.6, 0.7, 0.2)
    shuffled = prices.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(bf.build_features(prices), bf.build_features(shuffled))


def test_markets_do_not_mix():
    one = make_series(0.1, 0.2, 0.3)
    other = make_series(0.9, 0.8, 0.7).assign(market_id="2")
    together = bf.build_features(pd.concat([one, other]))
    apart = pd.concat([bf.build_features(one), bf.build_features(other)], ignore_index=True)
    pd.testing.assert_frame_equal(together, apart)


# --- Freshness of the latest price ---


@pytest.mark.parametrize("hours", [12, 12.01, 30, 240])
def test_latest_price_12_hours_old_or_older_is_refused(hours):
    prices = make_series(0.2, 0.5, hours=[hours + 12, hours])
    message = f"market 1 has no recent price.*{hours:g} hours before prediction time"
    with pytest.raises(bf.InvalidFeatureError, match=message):
        bf.build_features(prices)


@pytest.mark.parametrize("hours", [11.999, 6, 0])  # 0 is exactly at prediction time.
def test_latest_price_under_12_hours_old_is_accepted(hours):
    assert features_of(make_series(0.2, 0.5, hours=[24, hours]))["last_price"] == 0.5


def test_late_price_does_not_make_a_stale_market_look_recent():
    with pytest.raises(bf.InvalidFeatureError, match="market 1 has no recent price"):
        bf.build_features(make_series(0.2, 0.5, hours=[12, -1]))


def test_one_stale_market_stops_the_build_and_saves_nothing(tmp_path):
    stale = make_series(0.4, hours=[30]).assign(market_id="2")
    prices = pd.concat([make_series(0.1, 0.2, 0.3), stale], ignore_index=True)
    write_run(tmp_path / "prices", "run1", prices)
    with pytest.raises(bf.InvalidFeatureError, match="market 2 has no recent price"):
        bf.build_from_run("run1", tmp_path / "prices", tmp_path / "features")
    assert not (tmp_path / "features").exists()


# --- Missing history ---


@pytest.mark.parametrize("count", [1, 2, 3, 6, 7])
def test_too_few_prices_give_missing_values_not_partial_ones(count):
    row = features_of(make_series(*[0.1 * number for number in range(1, count + 1)]))
    for size in (3, 7):
        assert pd.isna(row[f"rolling_mean_{size}"]) == (count < size)
        assert pd.isna(row[f"rolling_std_{size}"]) == (count < size)
    assert pd.isna(row["price_change_24h"]) == (count < 3)
    assert row["price_points"] == count


@pytest.mark.parametrize(
    ("hours", "expected"),
    [
        ([24, 0], 0.3),  # Exactly 24 hours before.
        ([24.5, 0], 0.3),  # Slightly older: still the newest price at that moment.
        ([35.9, 0], 0.3),
        ([36, 0], None),  # A price is missing between these two.
        ([240, 0], None),
        ([23.9, 0], None),  # Not yet available 24 hours before.
        ([24, 11.9], 0.3),
    ],
)
def test_24_hour_change_needs_a_recent_price_at_the_lookback(hours, expected):
    change = features_of(make_series(0.2, 0.5, hours=hours))["price_change_24h"]
    if expected is None:
        assert pd.isna(change)
    else:
        assert change == pytest.approx(expected)


def test_24_hour_change_uses_the_newest_price_at_the_lookback():
    row = features_of(make_series(0.1, 0.2, 0.9, 0.5, hours=[30, 25, 23, 0]))
    assert row["price_change_24h"] == pytest.approx(0.5 - 0.2)


@pytest.mark.parametrize("name", ["rolling_mean_3", "rolling_std_3", "rolling_mean_7"])
def test_unexplained_missing_value_is_refused(name):
    table = bf.build_features(make_series(*[0.5] * 7)).assign(**{name: float("nan")})
    with pytest.raises(bf.InvalidFeatureError, match=f"{name} must be missing exactly when"):
        bf.validate_features(table)


def test_value_from_too_few_prices_is_refused():
    table = bf.build_features(make_series(0.5, 0.5)).assign(rolling_mean_3=0.5)
    with pytest.raises(bf.InvalidFeatureError, match="rolling_mean_3 must be missing exactly"):
        bf.validate_features(table)


def test_manifest_counts_missing_values_with_their_reasons(tmp_path):
    write_run(tmp_path / "prices", "run1", make_series(0.1, 0.2, 0.3))
    bf.build_from_run("run1", tmp_path / "prices", tmp_path / "features")
    _, manifest = provenance.open_run(tmp_path / "features")
    counts = {name: item["count"] for name, item in manifest["missing_values"].items()}
    assert counts == {
        "price_change_24h": 0, "rolling_mean_3": 0, "rolling_mean_7": 1, "rolling_std_3": 0,
        "rolling_std_7": 1,
    }
    assert manifest["missing_values"]["rolling_std_7"]["reason"] == "fewer than 7 eligible prices"


# --- Prices from the future ---


@pytest.mark.parametrize(
    "hours",
    [
        [-12.01, -24],  # Observed after prediction time.
        [-0.01, -11.9],  # Observed before it, but perhaps not available until after.
    ],
)
def test_unavailable_prices_change_nothing(hours):
    known = make_series(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    late = make_series(1.0, 0.0, hours=hours)
    pd.testing.assert_frame_equal(
        bf.build_features(pd.concat([known, late])), bf.build_features(known)
    )


def test_price_available_exactly_at_prediction_time_is_used():
    assert features_of(make_series(0.1, 0.8))["last_price"] == 0.8


def test_available_at_decides_even_if_the_window_was_longer():
    prices = make_series(0.1, 0.8, hours=[6, 0])
    prices.loc[1, "available_at"] += timedelta(hours=1)
    row = features_of(prices)
    assert (row["last_price"], row["price_points"]) == (0.1, 1)


def test_market_with_only_unavailable_prices_gets_no_row():
    assert bf.build_features(make_series(0.5, hours=[-1])).empty
