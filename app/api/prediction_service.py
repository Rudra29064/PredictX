
"""Prediction service connecting SQLite market features to saved ML models."""

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.db_models import Market, MarketFeature
from app.models.inference import (
    LOADERS,
    MissingFeatureError,
    SavedModel,
    load_saved_model,
    predict,
)


RAW_FEATURES = (
    "last_price",
    "price_change_24h",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_std_3",
    "rolling_std_7",
    "price_points",
)


class PredictionServiceError(Exception):
    """Base error for prediction service failures."""


class MarketNotFoundError(PredictionServiceError):
    """The requested market does not exist."""


class FeatureRecordNotFoundError(PredictionServiceError):
    """The market exists but has no stored feature record."""


class UnsupportedModelError(PredictionServiceError):
    """The requested model is not supported or loaded."""


class InsufficientFeaturesError(PredictionServiceError):
    """The market lacks values that the model needs and cannot replace."""


@dataclass(frozen=True)
class PredictionResult:
    """Prediction details returned by the service."""

    market_id: str
    question: str
    model_name: str
    model_version: str
    probability_yes: float
    predicted_yes: bool
    threshold: float
    market_implied_probability: float
    prediction_time: datetime
    imputed_features: list[str]
    warning: str | None


def load_models() -> dict[str, SavedModel]:
    """Load all saved models once, preferably during API startup."""

    return {
        name: load_saved_model(name)
        for name in LOADERS
    }


def get_prediction(
    db: Session,
    market_id: str,
    model_name: str,
    models: dict[str, SavedModel],
) -> PredictionResult:
    """Generate a prediction for one market using one loaded model."""

    if model_name not in LOADERS:
        raise UnsupportedModelError(
            f"Unsupported model '{model_name}'. Choose from {list(LOADERS)}."
        )

    saved_model = models.get(model_name)

    if saved_model is None:
        raise UnsupportedModelError(
            f"Model '{model_name}' has not been loaded."
        )

    statement = (
        select(Market, MarketFeature)
        .outerjoin(
            MarketFeature,
            Market.market_id == MarketFeature.market_id,
        )
        .where(Market.market_id == market_id)
    )

    record = db.execute(statement).one_or_none()

    if record is None:
        raise MarketNotFoundError(
            f"Market '{market_id}' was not found."
        )

    market, feature = record

    if feature is None:
        raise FeatureRecordNotFoundError(
            f"Market '{market_id}' has no feature record."
        )

    raw_features = {
        name: getattr(feature, name)
        for name in RAW_FEATURES
    }

    try:
        prediction = predict(saved_model, raw_features)
    except MissingFeatureError as exc:
        raise InsufficientFeaturesError(
            f"No prediction is possible for market '{market_id}': {exc}."
        ) from exc

    warning = None

    if prediction.imputed_features:
        warning = (
            "Some features were unavailable and replaced using "
            "the saved model's training medians."
        )

    return PredictionResult(
        market_id=market.market_id,
        question=market.question,
        model_name=prediction.model_name,
        model_version=prediction.run_id,
        probability_yes=prediction.probability_yes,
        predicted_yes=prediction.predicted_yes,
        threshold=prediction.threshold,
        market_implied_probability=feature.last_price,
        prediction_time=feature.prediction_time,
        imputed_features=prediction.imputed_features,
        warning=warning,
    )
