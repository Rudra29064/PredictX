"""FastAPI application entry point for PredictX."""

from contextlib import asynccontextmanager

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
)
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.database import create_tables, get_db
from app.api.db_models import Market
from app.api.metrics_service import (
    MetricsDataError,
    get_validation_metrics,
)
from app.api.prediction_service import (
    FeatureRecordNotFoundError,
    InsufficientFeaturesError,
    MarketNotFoundError,
    UnsupportedModelError,
    get_prediction,
    load_models,
)
from app.api.schemas import (
    HealthResponse,
    MarketListResponse,
    MarketResponse,
    MetricsResponse,
    PredictionResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create missing tables and load the saved models when the API starts."""

    create_tables()
    app.state.models = load_models()

    yield

    app.state.models = {}


app = FastAPI(
    title="PredictX API",
    description=(
        "Historical prediction-market analysis using "
        "logistic regression, XGBoost, and PyTorch models."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Return API status, loaded model names and the number of markets.

    The HTTP status is always 200, so that a client can read what is wrong.
    """

    models = getattr(app.state, "models", {})
    models_ready = all(
        name in models for name in ("logistic_regression", "xgboost", "pytorch")
    )

    try:
        markets = db.scalar(select(func.count()).select_from(Market))
    except SQLAlchemyError:
        markets = None

    if not models_ready or markets is None:
        status = "unavailable"
    elif markets == 0:
        status = "degraded"
    else:
        status = "healthy"

    return HealthResponse(
        status=status,
        models_loaded=list(models.keys()),
        markets_available=markets,
    )


@app.get(
    "/markets",
    response_model=MarketListResponse,
    tags=["Markets"],
)
def list_markets(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> MarketListResponse:
    """Return paginated historical markets."""

    total = db.scalar(
        select(func.count()).select_from(Market)
    ) or 0

    statement = (
        select(Market)
        .order_by(Market.market_id)
        .limit(limit)
        .offset(offset)
    )

    markets = db.scalars(statement).all()

    return MarketListResponse(
        total=total,
        limit=limit,
        offset=offset,
        markets=[
            MarketResponse.model_validate(market)
            for market in markets
        ],
    )


@app.get(
    "/predict/{market_id}",
    response_model=PredictionResponse,
    tags=["Predictions"],
)
def predict_market(
    market_id: str,
    request: Request,
    model: str = Query(default="logistic_regression"),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Generate a historical prediction for a market."""

    models = request.app.state.models

    try:
        result = get_prediction(
            db=db,
            market_id=market_id,
            model_name=model,
            models=models,
        )

    except MarketNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except FeatureRecordNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except (UnsupportedModelError, InsufficientFeaturesError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return PredictionResponse(
        market_id=result.market_id,
        question=result.question,
        model_name=result.model_name,
        model_version=result.model_version,
        probability_yes=result.probability_yes,
        predicted_yes=result.predicted_yes,
        threshold=result.threshold,
        market_implied_probability=result.market_implied_probability,
        prediction_time=result.prediction_time,
        imputed_features=result.imputed_features,
        warning=result.warning,
    )


@app.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["Evaluation"],
)
def model_metrics() -> MetricsResponse:
    """Return saved validation metrics for all models."""

    try:
        return get_validation_metrics()

    except MetricsDataError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc