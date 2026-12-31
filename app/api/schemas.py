
"""Pydantic response schemas for the PredictX API."""

from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _as_utc(moment: datetime) -> datetime:
    """Mark a stored time as UTC. The database holds UTC times without a time zone."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


UtcDatetime = Annotated[datetime, AfterValidator(_as_utc)]  # In JSON, it ends in "Z".
Share = Annotated[float, Field(ge=0.0, le=1.0)]
Count = Annotated[int, Field(ge=0)]
Loss = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
Number = Annotated[float, Field(allow_inf_nan=False)]


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unavailable"]
    models_loaded: list[str]
    markets_available: int | None  # None if the database cannot be queried.


class MarketResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    market_id: str
    event_id: str
    question: str
    slug: str | None
    category: str | None
    end_date: datetime | None
    partition: str


class MarketListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    markets: list[MarketResponse]


class PredictionResponse(BaseModel):
    market_id: str
    question: str
    model_name: str
    model_version: str
    probability_yes: float = Field(ge=0.0, le=1.0)
    predicted_yes: bool
    threshold: float = Field(ge=0.0, le=1.0)
    market_implied_probability: float = Field(ge=0.0, le=1.0)
    prediction_time: datetime
    imputed_features: list[str]
    warning: str | None


class MetricValues(BaseModel):
    accuracy: float = Field(ge=0.0, le=1.0)
    brier_score: float = Field(ge=0.0, le=1.0)
    log_loss: float = Field(ge=0.0)
    roc_auc: float = Field(ge=0.0, le=1.0)


class ModelMetrics(MetricValues):
    model_name: str
    model_version: str
    dataset_run: str


class MetricsResponse(BaseModel):
    evaluation_dataset: str
    validation_markets: int
    validation_events: int
    class_distribution: dict[str, int]
    market_price_baseline: MetricValues
    evaluation_caveats: list[str]
    split_warning: str
    models: list[ModelMetrics]


# --- Market details and prices ----------------------------------------------


class MarketFeaturesResponse(BaseModel):
    """What was known at prediction_time. None means that it could not be calculated."""

    model_config = ConfigDict(from_attributes=True)

    prediction_time: UtcDatetime
    last_price: float
    price_change_24h: float | None
    rolling_mean_3: float | None
    rolling_mean_7: float | None
    rolling_std_3: float | None
    rolling_std_7: float | None
    price_points: int


class MarketDetailResponse(BaseModel):
    market_id: str
    event_id: str
    question: str
    slug: str | None
    description: str | None
    tags: list[str]
    end_date: UtcDatetime | None
    # How the saved models used the market. This is not the partition in /markets.
    model_role: Literal["training", "validation", "unused"] | None
    model_role_note: str
    features: MarketFeaturesResponse | None


class PricePoint(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    observed_at: UtcDatetime
    available_at: UtcDatetime
    price: float


class MarketPricesResponse(BaseModel):
    market_id: str
    prediction_time: UtcDatetime | None
    count: int
    points: list[PricePoint]  # From old to new.


# --- Diagnostics ------------------------------------------------------------


class ConfusionMatrix(BaseModel):
    tn: Count
    fp: Count
    fn: Count
    tp: Count


class CalibrationBin(BaseModel):
    lower: Share
    upper: Share
    count: Count
    yes: Count
    average_probability: Share | None  # None if the bin is empty.
    actual_yes_frequency: Share | None


class ApproachDiagnostics(BaseModel):
    """None has two meanings: see unavailable for what was never calculated."""

    name: str
    confusion_matrix: ConfusionMatrix | None
    precision: Share | None
    recall: Share | None
    f1: Share | None
    calibration: list[CalibrationBin] | None
    unavailable: list[str]


class FeatureCoefficient(BaseModel):
    feature: str
    coefficient: Number


class FeatureGain(BaseModel):
    feature: str
    average_gain: Number | None  # None if the model never used the feature.
    splits: Count


class TrainingHistory(BaseModel):
    """Losses after each epoch. The model was kept as it was at best_epoch."""

    hidden_layers: list[int]
    best_epoch: int
    epochs: int
    training_log_loss: list[Loss]
    validation_log_loss: list[Loss]


class DiagnosticsResponse(BaseModel):
    partition: Literal["validation"]
    dataset_run: str
    training_markets: int
    validation_markets: int
    validation_events: int
    class_distribution: dict[str, int]
    threshold: Share
    approaches: list[ApproachDiagnostics]
    logistic_coefficients: list[FeatureCoefficient]
    xgboost_importance: list[FeatureGain]
    pytorch_training: TrainingHistory
    caveats: list[str]
    split_warning: str
