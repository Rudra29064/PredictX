"""Tests for importing prices and model roles. All data and databases here are temporary."""

from collections import Counter
from collections.abc import Callable
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, func, insert, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.api import import_prices as ip
from app.api.database import DATABASE_PATH, Base, SessionLocal, create_tables
from app.api.db_models import Market, MarketFeature, MarketModelRole, MarketPrice

# Market: (partition, number of prices). "t1" is a test market, and not in SQLite.
MARKETS = {"a": ("train", 3), "b": ("train", 1), "c": ("train", 2), "d": ("validation", 2)}
EXPECTED = ip.Expected(markets=4, price_rows=8, training=1, validation=1, unused=2)
ROLES = {"a": "unused", "b": "unused", "c": "training", "d": "validation"}
PREDICTION = pd.Timestamp("2025-05-20T12:00", tz="UTC")
HALF_DAY = pd.Timedelta(hours=12)


def make_prices() -> pd.DataFrame:
    """Like the real file, with columns that must not be imported and a test market."""
    rows = [
        {
            "market_id": market_id, "event_id": "e", "outcome": "Yes",
            "observed_at": PREDICTION - HALF_DAY * (count - n),
            "available_at": PREDICTION - HALF_DAY * (count - n - 1),
            "price": 0.1 * (n + 1),
        }
        for market_id, count in [*((k, v[1]) for k, v in MARKETS.items()), ("t1", 5)]
        for n in range(count)
    ]
    return pd.DataFrame(rows)


class Project:
    """Source files and a database in a temporary folder."""

    def __init__(self, folder: Path) -> None:
        self.sources = ip.Sources(**{
            field.name: folder / f"{field.name}.parquet" for field in fields(ip.Sources)
        })
        self.write("eligible_train", ["a", "b", "c"])
        self.write("eligible_validation", ["d"])
        self.write("model_training", ["c"])
        self.write("model_validation", ["d", "t1"])  # Like the 8 that SQLite does not have.
        self.write_prices(make_prices())

        self.file = folder / "test.db"
        self.engine = create_engine(f"sqlite:///{self.file.as_posix()}")
        self.sessions = sessionmaker(self.engine)
        create_tables(self.engine)
        with self.sessions.begin() as session:
            for market_id, (partition, count) in MARKETS.items():
                session.add(
                    Market(market_id=market_id, event_id="e", question="?", partition=partition)
                )
                session.flush()
                session.add(
                    MarketFeature(
                        market_id=market_id, last_price=0.1 * count, price_points=count,
                        prediction_time=PREDICTION.tz_localize(None).to_pydatetime(),
                    )
                )

    def write(self, name: str, ids: list[Any]) -> None:
        table = pd.DataFrame({"market_id": ids, "target": 1})
        table.to_parquet(getattr(self.sources, name), index=False)

    def write_prices(self, prices: pd.DataFrame) -> None:
        prices.to_parquet(self.sources.prices, index=False)

    def run(self, expected: ip.Expected = EXPECTED) -> dict[str, int]:
        return ip.import_prices(self.sources, expected, self.sessions)

    def rows(self, name: str) -> list[Any]:
        with self.engine.connect() as connection:
            return connection.execute(Base.metadata.tables[name].select()).all()

    def refuses(self, message: str, **options: Any) -> None:
        """Check that an import fails and leaves the database as it was."""
        before = {name: self.rows(name) for name in Base.metadata.tables}
        with pytest.raises(ip.PriceImportError, match=message):
            self.run(**options)
        assert {name: self.rows(name) for name in Base.metadata.tables} == before


@pytest.fixture
def project(tmp_path: Path):
    project = Project(tmp_path)
    yield project
    project.engine.dispose()


# --- A correct import ---


def test_defaults_are_the_agreed_files_counts_and_database():
    processed = DATABASE_PATH.parent
    assert ip.import_prices.__defaults__ == (ip.Sources(), ip.Expected(), SessionLocal)
    assert ip.Expected() == ip.Expected(463, 22_530, 96, 105, 262)
    assert ip.Sources() == ip.Sources(
        processed / "price_history/20261227T194839_109668Z/prices.parquet",
        processed / "datasets/20261227T225756_158877Z/train.parquet",
        processed / "datasets/20261227T225756_158877Z/validation.parquet",
        processed / "datasets/20261225T212308_097985Z/train.parquet",
        processed / "datasets/20261225T212308_097985Z/validation.parquet",
    )


def test_prices_and_roles_are_imported_with_their_counts(project):
    assert project.run() == {
        "markets": 4, "prices": 8, "training": 1, "validation": 1, "unused": 2,
    }
    assert Counter(row.market_id for row in project.rows("market_prices")) == {
        "a": 3, "b": 1, "c": 2, "d": 2,
    }
    assert {row.market_id: row.role for row in project.rows("market_model_roles")} == ROLES


def test_values_are_stored_as_utc_without_a_time_zone(project):
    prices = make_prices()
    for name in ("observed_at", "available_at"):  # The same moments, written differently.
        prices[name] = prices[name].dt.tz_convert("Asia/Tokyo")
    project.write_prices(prices)
    project.run()
    with project.sessions() as session:
        saved = session.scalars(
            select(MarketPrice).where(MarketPrice.market_id == "c").order_by("observed_at")
        ).all()
    assert [(row.observed_at, row.available_at, row.price) for row in saved] == [
        (datetime(2025, 5, 19, 12), datetime(2025, 5, 20, 0), 0.1),
        (datetime(2025, 5, 20, 0), datetime(2025, 5, 20, 12), 0.2),
    ]


def test_only_the_needed_columns_are_stored():
    assert set(MarketPrice.__table__.columns.keys()) == set(ip.PRICE_COLUMNS)
    assert set(MarketModelRole.__table__.columns.keys()) == {"market_id", "role"}


def test_existing_markets_and_features_are_not_changed(project):
    before = project.rows("markets"), project.rows("market_features")
    project.run()
    assert (project.rows("markets"), project.rows("market_features")) == before


# --- Test markets stay out ---


def test_test_market_is_filtered_out_while_reading(project):
    prices = ip.read_prices(project.sources.prices, ip.read_eligible_ids(project.sources))
    assert set(prices["market_id"]) == set(MARKETS)
    assert list(prices.columns) == ip.PRICE_COLUMNS
    project.run()
    for name in ("market_prices", "market_model_roles"):
        assert "t1" not in {row.market_id for row in project.rows(name)}


def test_only_the_listed_files_and_the_id_column_are_opened(project, monkeypatch):
    opened = []
    read_parquet, dataset = pd.read_parquet, ip.ds.dataset

    def spy_read(path: Path, columns: list[str]) -> pd.DataFrame:
        opened.append((path, tuple(columns)))
        return read_parquet(path, columns=columns)

    def spy_dataset(path: Path, **options: Any) -> Any:
        opened.append((path, "prices"))
        return dataset(path, **options)

    monkeypatch.setattr(pd, "read_parquet", spy_read)
    monkeypatch.setattr(ip.ds, "dataset", spy_dataset)
    project.run()
    ids = {
        (getattr(project.sources, field.name), ("market_id",))
        for field in fields(ip.Sources) if field.name != "prices"
    }
    assert set(opened) == ids | {(project.sources.prices, "prices")}
    assert not {path.name for path in vars(ip.Sources()).values()} & {
        "test.parquet", "labels.parquet",
    }


# --- Refused prices ---


def change(column: str, value: Any, row: int = 0) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def apply(prices: pd.DataFrame) -> pd.DataFrame:
        prices[column] = prices[column].astype(object)
        prices.loc[row, column] = value
        return prices.infer_objects()

    return apply


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (change("price", None), "missing values.*price"),
        (change("price", np.nan), "missing values.*price"),
        (change("observed_at", pd.NaT), "missing values.*observed_at"),
        (change("available_at", pd.NaT), "missing values.*available_at"),
        (change("price", 1.01), "from 0 to 1"),
        (change("price", -0.01), "from 0 to 1"),
        (change("price", np.inf), "from 0 to 1"),
        (lambda p: p.assign(price=p["price"].astype(str)), "decimal numbers"),
        (lambda p: p.assign(observed_at=p["observed_at"].dt.tz_localize(None)), "time zone"),
        (lambda p: pd.concat([p, p.iloc[[0]]]), "1 duplicate"),
        (change("available_at", PREDICTION + pd.Timedelta(seconds=1)), "1 prices were not"),
        (change("available_at", PREDICTION - HALF_DAY * 9), "before its observed_at"),
        (lambda p: p.drop(index=0), r"expected number of prices: \['a'\]"),
        (lambda p: p[p["market_id"] != "b"], r"expected number of prices: \['b'\]"),
    ],
)
def test_unusable_prices_are_refused(project, damage, message):
    project.write_prices(damage(make_prices()))
    project.refuses(message)


def test_damaged_prices_of_a_test_market_do_not_matter(project):
    """They are never loaded, so they are not checked either."""
    prices = make_prices()
    prices.loc[prices["market_id"] == "t1", "price"] = 9.0
    project.write_prices(prices)
    project.run()


# --- The latest price must be the stored last_price ---


def test_inverted_prices_are_refused(project, monkeypatch):
    """1 - price keeps every count, time and range valid. Only the values are wrong."""
    prices = make_prices()
    prices["price"] = 1 - prices["price"]
    project.write_prices(prices)
    project.refuses(r"latest price of 4 markets is not their stored last_price")
    assert project.rows("market_prices") == project.rows("market_model_roles") == []

    # Without this one check, the same prices are accepted: nothing else notices them.
    monkeypatch.setattr(ip, "LAST_PRICE_TOLERANCE", float("inf"))
    assert project.run()["prices"] == 8


def test_one_wrong_latest_price_is_enough_to_refuse_everything(project):
    prices = make_prices()
    latest_of_c = prices.index[prices["market_id"] == "c"][-1]
    prices.loc[latest_of_c, "price"] += 1e-6
    project.write_prices(prices)
    project.refuses(r"latest price of 1 markets.*\['c'\]")


def test_rounding_within_the_tolerance_is_accepted(project):
    prices = make_prices()
    prices["price"] += 1e-12
    project.write_prices(prices)
    assert project.run()["prices"] == 8


def test_difference_that_is_not_a_number_is_refused():
    """Calls the check directly, as a full import refuses a missing last_price earlier."""
    prices = make_prices().query("market_id != 't1'")
    stored = pd.DataFrame(
        {
            "prediction_time": PREDICTION.tz_localize(None),
            "price_points": [count for _, count in MARKETS.values()],
            "last_price": [0.1 * count for _, count in MARKETS.values()],
        },
        index=pd.Index(list(MARKETS), name="market_id"),
    )
    ip.check_prices(prices, stored, EXPECTED)  # Valid, until one last_price is unknown.
    stored.loc["c", "last_price"] = np.nan
    with pytest.raises(ip.PriceImportError, match=r"latest price of 1 markets.*\['c'\]"):
        ip.check_prices(prices, stored, EXPECTED)


def test_latest_price_is_found_by_time_and_not_by_file_order(project):
    project.write_prices(make_prices().iloc[::-1])
    assert project.run()["prices"] == 8


# --- Refused markets, counts and roles ---


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"markets": 5}, "4 eligible markets, not 5"),
        ({"price_rows": 9}, "8 prices, but 9"),
        ({"training": 2}, "role counts"),
        ({"validation": 0}, "role counts"),
        ({"unused": 3}, "role counts"),
    ],
)
def test_other_counts_than_expected_are_refused(project, changes, message):
    project.refuses(message, expected=replace(EXPECTED, **changes))


@pytest.mark.parametrize(
    ("name", "ids", "message"),
    [
        ("eligible_validation", ["d", "a"], "in both partitions"),
        ("eligible_validation", ["x"], "only in SQLite or only eligible"),
        ("eligible_validation", ["d", "d"], "missing or duplicate"),
        ("eligible_train", ["a", "b", None], "missing or duplicate"),
        ("model_validation", ["d", "c"], "two roles"),
        ("model_training", ["t2"], "role counts"),
    ],
)
def test_wrong_market_ids_are_refused(project, name, ids, message):
    project.write(name, ids)
    project.refuses(message)


def test_market_without_features_is_refused(project):
    with project.sessions.begin() as session:
        session.delete(session.get(MarketFeature, "a"))
    project.refuses("no feature record")


# --- All or nothing ---


def test_second_import_is_refused_and_changes_nothing(project):
    project.run()
    project.refuses("already has records")


@pytest.mark.parametrize(
    "record",
    [
        MarketPrice(
            market_id="a", observed_at=datetime(2025, 1, 1), available_at=datetime(2025, 1, 2),
            price=0.5,
        ),
        MarketModelRole(market_id="a", role="unused"),
    ],
    ids=["price", "role"],
)
def test_half_filled_tables_are_refused(project, record):
    with Session(project.engine) as session, session.begin():
        session.merge(record)
    project.refuses("already has records")


def test_failure_after_writing_rolls_everything_back(project, monkeypatch):
    def fail(session: Session, *args: Any) -> None:
        for model, count in ((MarketPrice, 8), (MarketModelRole, 4)):  # It was written...
            assert session.scalar(select(func.count()).select_from(model)) == count
        raise ip.PriceImportError("a late failure")

    monkeypatch.setattr(ip, "_check_saved", fail)
    project.refuses("a late failure")  # ...and is gone again.


def test_saved_records_are_compared_before_the_commit(project, monkeypatch):
    check = ip._check_saved

    def lose_a_price(session: Session, *args: Any) -> None:
        session.delete(session.scalars(select(MarketPrice)).first())
        session.flush()
        check(session, *args)

    monkeypatch.setattr(ip, "_check_saved", lose_a_price)
    project.refuses("do not match what was imported")


def test_competing_import_leaves_nothing_of_this_one(project, monkeypatch):
    """Another process saves a price after our check for empty tables, before our insert."""
    other = {
        "market_id": "a", "observed_at": datetime(2025, 5, 20), "price": 0.9,
        "available_at": datetime(2025, 5, 20, 12),
    }
    read_prices = ip.read_prices

    def read_while_another_import_saves(*args: Any) -> pd.DataFrame:
        with project.engine.begin() as connection:  # Its own connection and transaction.
            connection.execute(insert(MarketPrice), [other])
        return read_prices(*args)

    monkeypatch.setattr(ip, "read_prices", read_while_another_import_saves)
    before = project.rows("markets"), project.rows("market_features")
    with pytest.raises(IntegrityError, match="UNIQUE constraint failed: market_prices"):
        project.run()

    assert [row._asdict() for row in project.rows("market_prices")] == [other]
    assert project.rows("market_model_roles") == []
    assert (project.rows("markets"), project.rows("market_features")) == before


def test_missing_tables_are_explained(project):
    MarketPrice.__table__.drop(project.engine)
    with pytest.raises(ip.PriceImportError, match="market_prices does not exist; start the API"):
        project.run()


def test_command_reports_failure_and_success(monkeypatch, capsys):
    def fail() -> None:
        raise ip.PriceImportError("a reason")

    monkeypatch.setattr(ip, "import_prices", fail)
    assert ip.main() == 1
    assert "nothing was saved: a reason" in capsys.readouterr().out
    monkeypatch.setattr(ip, "import_prices", lambda: {"markets": 4})
    assert ip.main() == 0
    assert "completed" in capsys.readouterr().out
