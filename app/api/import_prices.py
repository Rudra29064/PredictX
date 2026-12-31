"""Import historical prices, and how the saved models used each market, into SQLite.

Fills market_prices and market_model_roles for the 463 markets that app.api.import_data
has imported. Those records are only read, never changed.

Prices of test markets are in the same source file. Only the markets on the allowlist,
the training and validation markets of the current dataset, are read from it. No test
partition, label file or test result is opened. This is also why provenance.open_run() is
not used here: it fingerprints every file of a run.

Everything happens in one transaction, and is checked before it is committed. A second
import is refused.

Timestamps are stored as UTC without a time zone, like all others in the database.

Run from the project root, after app.api.import_data. The API creates the tables when it
starts:

    .\\.venv\\Scripts\\python.exe -m app.api.import_prices
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
from sqlalchemy import func, insert, inspect, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.api.database import PROJECT_ROOT, SessionLocal
from app.api.db_models import Market, MarketFeature, MarketModelRole, MarketPrice

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CURRENT_DATASET = PROCESSED_DIR / "datasets" / "20261227T225756_158877Z"
MODEL_DATASET = PROCESSED_DIR / "datasets" / "20261225T212308_097985Z"

PRICE_COLUMNS = ["market_id", "observed_at", "available_at", "price"]

# Both numbers come from the same price, so they should be equal. This only allows for
# rounding in the last digits of a float, and is far smaller than any price step.
LAST_PRICE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Sources:
    """The only files that are read."""

    prices: Path = PROCESSED_DIR / "price_history" / "20261227T194839_109668Z" / "prices.parquet"
    eligible_train: Path = CURRENT_DATASET / "train.parquet"
    eligible_validation: Path = CURRENT_DATASET / "validation.parquet"
    # The older dataset, which all three saved models were trained and validated on.
    model_training: Path = MODEL_DATASET / "train.parquet"
    model_validation: Path = MODEL_DATASET / "validation.parquet"


@dataclass(frozen=True)
class Expected:
    """Counts that the import must match exactly."""

    markets: int = 463
    price_rows: int = 22_530
    training: int = 96
    validation: int = 105
    unused: int = 262


class PriceImportError(ValueError):
    """The import was refused, and nothing was saved."""


# --- Reading ----------------------------------------------------------------


def read_market_ids(path: Path) -> set[str]:
    """Return the market IDs of one partition. No other column is loaded."""
    ids = pd.read_parquet(path, columns=["market_id"])["market_id"]
    if ids.isna().any() or ids.duplicated().any():
        raise PriceImportError(f"{path.name} has missing or duplicate market IDs")
    return set(ids)


def read_eligible_ids(sources: Sources) -> set[str]:
    """Return the allowlist: the current training and validation markets."""
    train = read_market_ids(sources.eligible_train)
    validation = read_market_ids(sources.eligible_validation)
    if train & validation:
        raise PriceImportError(f"{len(train & validation)} markets are in both partitions")
    return train | validation


def read_prices(path: Path, eligible: set[str]) -> pd.DataFrame:
    """Return the prices of the eligible markets only."""
    return ds.dataset(path, format="parquet").to_table(
        columns=PRICE_COLUMNS,
        filter=ds.field("market_id").isin(sorted(eligible)),
    ).to_pandas()


# --- Checking ---------------------------------------------------------------


def check_prices(prices: pd.DataFrame, stored: pd.DataFrame, expected: Expected) -> None:
    """Raise unless the prices are valid and complete.

    stored has the prediction_time, price_points and last_price of each market in SQLite,
    by market_id.
    """
    empty = prices.columns[prices.isna().any()].tolist()
    if empty:
        raise PriceImportError(f"prices have missing values in {empty}")
    for name in ("observed_at", "available_at"):
        if not isinstance(prices[name].dtype, pd.DatetimeTZDtype):
            raise PriceImportError(f"{name} must have a time zone")
    if not pd.api.types.is_float_dtype(prices["price"]):
        raise PriceImportError(f"price must hold decimal numbers, not {prices['price'].dtype}")
    if not prices["price"].between(0, 1).all():
        raise PriceImportError("prices must be from 0 to 1")
    repeated = int(prices.duplicated(["market_id", "observed_at"]).sum())
    if repeated:
        raise PriceImportError(f"{repeated} duplicate prices for the same market and moment")
    if (prices["available_at"] < prices["observed_at"]).any():
        raise PriceImportError("a price has an available_at before its observed_at")

    prediction_time = prices["market_id"].map(stored["prediction_time"].dt.tz_localize("UTC"))
    late = int((prices["available_at"] > prediction_time).sum())
    if late:
        raise PriceImportError(f"{late} prices were not available by their prediction time")

    counts = prices["market_id"].value_counts().reindex(stored.index, fill_value=0)
    wrong = stored.index[counts != stored["price_points"]].tolist()
    if wrong:
        raise PriceImportError(
            f"{len(wrong)} markets do not have their expected number of prices: {wrong[:5]}"
        )
    if len(prices) != expected.price_rows:
        raise PriceImportError(f"{len(prices)} prices, but {expected.price_rows} are expected")

    # Every price is eligible by now, so the latest one must be the stored last_price.
    latest = prices.sort_values("observed_at").groupby("market_id")["price"].last()
    difference = (latest.reindex(stored.index) - stored["last_price"]).abs()
    # Not "difference > tolerance", which is False for NaN and would let it pass.
    different = stored.index[~(difference <= LAST_PRICE_TOLERANCE)].tolist()
    if different:
        raise PriceImportError(
            f"the latest price of {len(different)} markets is not their stored last_price: "
            f"{different[:5]}"
        )


def assign_roles(sources: Sources, market_ids: set[str], expected: Expected) -> dict[str, str]:
    """Return exactly one role for each market."""
    training = read_market_ids(sources.model_training)
    validation = read_market_ids(sources.model_validation)
    if training & validation:
        raise PriceImportError("the saved models have markets with two roles")

    # Some older validation markets are not in SQLite. They get no role, as they are not
    # among market_ids.
    roles = {
        market_id: (
            "training" if market_id in training
            else "validation" if market_id in validation
            else "unused"
        )
        for market_id in sorted(market_ids)
    }
    found = Counter(roles.values())
    wanted = {name: getattr(expected, name) for name in ("training", "validation", "unused")}
    if found != Counter(wanted):
        raise PriceImportError(f"role counts are {dict(found)}, but {wanted} are expected")
    return roles


# --- Importing --------------------------------------------------------------


def _refuse_unless_ready(session: Session) -> None:
    """Raise unless both new tables exist and are empty."""
    database = inspect(session.connection())
    for model in (MarketPrice, MarketModelRole):
        name = model.__tablename__
        if not database.has_table(name):
            raise PriceImportError(f"table {name} does not exist; start the API once to create it")
        if session.scalar(select(func.count()).select_from(model)):
            raise PriceImportError(f"{name} already has records; refusing to import again")


def _read_stored_markets(session: Session) -> pd.DataFrame:
    """Return what SQLite already knows about each market, by market_id."""
    rows = session.execute(
        select(
            Market.market_id,
            MarketFeature.prediction_time,
            MarketFeature.price_points,
            MarketFeature.last_price,
        ).outerjoin(MarketFeature, Market.market_id == MarketFeature.market_id)
    ).all()
    stored = pd.DataFrame(
        rows, columns=["market_id", "prediction_time", "price_points", "last_price"]
    )
    if stored.isna().any(axis=None):
        raise PriceImportError("a market in SQLite has no feature record")
    return stored.astype({"prediction_time": "datetime64[us]"}).set_index("market_id")


def _check_saved(session: Session, market_ids: set[str], expected: Expected) -> None:
    """Compare what the database now holds, before it is committed."""
    rows = session.scalar(select(func.count()).select_from(MarketPrice))
    with_prices = set(session.scalars(select(MarketPrice.market_id).distinct()))
    with_roles = set(session.scalars(select(MarketModelRole.market_id)))
    if rows != expected.price_rows or not with_prices == with_roles == market_ids:
        raise PriceImportError("the saved records do not match what was imported")


def import_prices(
    sources: Sources = Sources(),
    expected: Expected = Expected(),
    sessions: sessionmaker[Session] = SessionLocal,
) -> dict[str, int]:
    """Check and import everything, or nothing, and return the counts."""
    with sessions.begin() as session:  # Any error rolls back all of it.
        _refuse_unless_ready(session)
        stored = _read_stored_markets(session)
        market_ids = set(stored.index)
        eligible = read_eligible_ids(sources)
        if len(eligible) != expected.markets:
            raise PriceImportError(f"{len(eligible)} eligible markets, not {expected.markets}")
        if eligible != market_ids:
            raise PriceImportError(
                f"{len(eligible ^ market_ids)} markets are only in SQLite or only eligible"
            )

        prices = read_prices(sources.prices, eligible)
        check_prices(prices, stored, expected)
        roles = assign_roles(sources, market_ids, expected)

        for name in ("observed_at", "available_at"):
            prices[name] = prices[name].dt.tz_convert("UTC").dt.tz_localize(None)
        session.execute(insert(MarketPrice), prices.to_dict("records"))
        session.execute(
            insert(MarketModelRole),
            [{"market_id": market_id, "role": role} for market_id, role in roles.items()],
        )
        _check_saved(session, market_ids, expected)
    return {"markets": len(market_ids), "prices": len(prices), **Counter(roles.values())}


def main() -> int:
    try:
        counts = import_prices()
    except (OSError, ValueError, SQLAlchemyError) as error:
        print(f"Import failed, and nothing was saved: {error}")
        return 1
    print("Import completed.")
    for name, count in counts.items():
        print(f"{name:<11}{count:>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
