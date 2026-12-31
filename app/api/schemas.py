
"""Pydantic response schemas for the PredictX API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
