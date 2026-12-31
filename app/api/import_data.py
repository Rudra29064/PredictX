"""Import eligible historical markets into the local SQLite feature store."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.dataset as ds
from sqlalchemy import func, select

from app.api.database import SessionLocal
from app.api.db_models import Market, MarketFeature


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DATASET_DIR = PROCESSED_DIR / "datasets" / "20261227T225756_158877Z"
FEATURES_PATH = (
    PROCESSED_DIR / "features" / "20261227T195449_519021Z" / "features.parquet"
)
METADATA_PATH = (
    PROCESSED_DIR / "market_tables" / "20261227T194610_777434Z" / "markets.parquet"
)

EXPECTED_TRAIN = 358
EXPECTED_VALIDATION = 105
EXPECTED_TOTAL = EXPECTED_TRAIN + EXPECTED_VALIDATION

RAW_FEATURES = [
    "last_price",
    "price_change_24h",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_std_3",
    "rolling_std_7",
    "price_points",
]


def utc_naive(value: Any) -> datetime:
    """Convert a timestamp to UTC-naive datetime for SQLite storage."""
    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):
        raise ValueError("A required timestamp is missing.")

    if timestamp.tzinfo is None:
        raise ValueError(f"Expected a timezone-aware UTC timestamp: {value!r}")

    return timestamp.tz_convert("UTC").to_pydatetime().replace(tzinfo=None)


def optional_text(value: Any) -> str | None:
    """Convert a nullable metadata value into a Python string or None."""
    if value is None or pd.isna(value):
        return None

    if not isinstance(value, str):
        raise ValueError(f"Expected text metadata, got {type(value).__name__}.")

    return value


def serialize_tags(value: Any) -> str:
    """Serialize a Parquet tag array into a JSON string."""
    if value is None:
        return "[]"

    tags = list(value)

    if not all(isinstance(tag, str) for tag in tags):
        raise ValueError("Every market tag must be a string.")

    return json.dumps(tags, ensure_ascii=False)


def optional_number(value: Any, name: str) -> float | None:
    """Convert a nullable numeric feature into a finite float or None."""
    if value is None or pd.isna(value):
        return None

    if isinstance(value, bool):
        raise ValueError(f"{name} cannot be a boolean.")

    number = float(value)

    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")

    if name == "price_change_24h":
        if not -1 <= number <= 1:
            raise ValueError(f"{name} is outside its valid range.")
    elif name in {"rolling_mean_3", "rolling_mean_7", "rolling_std_3", "rolling_std_7"}:
        if not 0 <= number <= 1:
            raise ValueError(f"{name} is outside its valid range.")

    return number


def required_number(value: Any, name: str) -> float:
    """Convert a required numeric feature into a finite float."""
    if value is None or pd.isna(value):
        raise ValueError(f"Required feature {name} is missing.")

    if isinstance(value, bool):
        raise ValueError(f"{name} cannot be a boolean.")

    number = float(value)

    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")

    if name == "last_price" and not 0 <= number <= 1:
        raise ValueError("last_price must be between 0 and 1.")

    return number


def required_price_points(value: Any) -> int:
    """Validate the eligible price-history point count."""
    number = required_number(value, "price_points")

    if number < 1 or not number.is_integer():
        raise ValueError("price_points must be a positive whole number.")

    return int(number)


def load_source_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load only training and validation markets and their matching records."""
    train = pd.read_parquet(
        DATASET_DIR / "train.parquet",
        columns=["market_id", "event_id", "prediction_time"],
    ).assign(partition="train")

    validation = pd.read_parquet(
        DATASET_DIR / "validation.parquet",
        columns=["market_id", "event_id", "prediction_time"],
    ).assign(partition="validation")

    if len(train) != EXPECTED_TRAIN or len(validation) != EXPECTED_VALIDATION:
        raise ValueError("Unexpected training or validation row count.")

    eligible = pd.concat([train, validation], ignore_index=True)

    if eligible["market_id"].duplicated().any():
        raise ValueError("Duplicate market IDs in eligible partitions.")

    eligible_ids = eligible["market_id"].tolist()

    feature_columns = [
        "market_id",
        "event_id",
        "prediction_time",
        *RAW_FEATURES,
    ]

    features = ds.dataset(FEATURES_PATH, format="parquet").to_table(
        columns=feature_columns,
        filter=ds.field("market_id").isin(eligible_ids),
    ).to_pandas()

    metadata_columns = [
        "market_id",
        "event_id",
        "question",
        "slug",
        "description",
        "category",
        "end_date",
        "tags",
    ]

    metadata = ds.dataset(METADATA_PATH, format="parquet").to_table(
        columns=metadata_columns,
        filter=ds.field("market_id").isin(eligible_ids),
    ).to_pandas()

    if len(features) != EXPECTED_TOTAL or len(metadata) != EXPECTED_TOTAL:
        raise ValueError("Feature or metadata source does not contain exactly 463 eligible records.")

    if features["market_id"].duplicated().any():
        raise ValueError("Duplicate feature market IDs.")

    if metadata["market_id"].duplicated().any():
        raise ValueError("Duplicate metadata market IDs.")

    # Join by market ID, then explicitly validate event and prediction time.
    joined = eligible.merge(
        features,
        on="market_id",
        how="left",
        validate="one_to_one",
        suffixes=("_eligible", "_feature"),
        indicator="_feature_merge",
    )

    if not joined["_feature_merge"].eq("both").all():
        raise ValueError("One or more eligible markets have no feature record.")

    if not joined["event_id_eligible"].eq(joined["event_id_feature"]).all():
        raise ValueError("Feature event IDs do not match eligible event IDs.")

    eligible_times = pd.to_datetime(joined["prediction_time_eligible"], utc=True)
    feature_times = pd.to_datetime(joined["prediction_time_feature"], utc=True)

    if not eligible_times.eq(feature_times).all():
        raise ValueError("Feature prediction times do not match eligible prediction times.")

    metadata = metadata.rename(columns={"event_id": "event_id_metadata"})

    joined = joined.merge(
        metadata,
        on="market_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_metadata"),
        indicator="_metadata_merge",
    )

    if not joined["_metadata_merge"].eq("both").all():
        raise ValueError("One or more eligible markets have no metadata record.")

    if not joined["event_id_eligible"].eq(joined["event_id_metadata"]).all():
        raise ValueError("Metadata event IDs do not match eligible event IDs.")

    if joined["question"].isna().any():
        raise ValueError("A market question is missing.")

    return joined, eligible


def build_records(joined: pd.DataFrame) -> tuple[list[Market], list[MarketFeature]]:
    """Convert validated source rows into ORM objects."""
    markets = []
    features = []

    for row in joined.to_dict(orient="records"):
        market_id = str(row["market_id"])
        event_id = str(row["event_id_eligible"])

        markets.append(
            Market(
                market_id=market_id,
                event_id=event_id,
                question=optional_text(row["question"]),
                slug=optional_text(row["slug"]),
                description=optional_text(row["description"]),
                category=optional_text(row["category"]),
                tags=serialize_tags(row["tags"]),
                end_date=utc_naive(row["end_date"]),
                partition=str(row["partition"]),
            )
        )

        features.append(
            MarketFeature(
                market_id=market_id,
                prediction_time=utc_naive(row["prediction_time_eligible"]),
                last_price=required_number(row["last_price"], "last_price"),
                price_change_24h=optional_number(
                    row["price_change_24h"], "price_change_24h"
                ),
                rolling_mean_3=optional_number(
                    row["rolling_mean_3"], "rolling_mean_3"
                ),
                rolling_mean_7=optional_number(
                    row["rolling_mean_7"], "rolling_mean_7"
                ),
                rolling_std_3=optional_number(
                    row["rolling_std_3"], "rolling_std_3"
                ),
                rolling_std_7=optional_number(
                    row["rolling_std_7"], "rolling_std_7"
                ),
                price_points=required_price_points(row["price_points"]),
            )
        )

    return markets, features


def import_data() -> None:
    """Validate, then atomically insert all eligible markets and features."""
    joined, eligible = load_source_data()
    markets, features = build_records(joined)

    train_count = int(eligible["partition"].eq("train").sum())
    validation_count = int(eligible["partition"].eq("validation").sum())

    if train_count != EXPECTED_TRAIN or validation_count != EXPECTED_VALIDATION:
        raise ValueError("Unexpected partition counts.")

    # One transaction: either both tables are populated or neither is.
    with SessionLocal.begin() as session:
        existing_markets = session.scalar(
            select(func.count()).select_from(Market)
        )
        existing_features = session.scalar(
            select(func.count()).select_from(MarketFeature)
        )

        if existing_markets or existing_features:
            raise RuntimeError(
                "Database is not empty. Refusing to overwrite existing records."
            )

        session.add_all(markets)
        session.flush()
        session.add_all(features)

    print("Historical import completed successfully.")
    print(f"Markets imported: {len(markets)}")
    print(f"Features imported: {len(features)}")
    print(f"Training markets: {train_count}")
    print(f"Validation markets: {validation_count}")


if __name__ == "__main__":
    import_data()
