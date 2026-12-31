"""Look up one market in SQLite: its details, features, model role and prices."""

import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.db_models import Market, MarketFeature, MarketModelRole, MarketPrice
from app.api.prediction_service import MarketNotFoundError
from app.api.schemas import (
    MarketDetailResponse,
    MarketFeaturesResponse,
    MarketPricesResponse,
    PricePoint,
)

ROLE_NOTES = {
    "training": (
        "The saved models learned from this market, so their predictions for it do not show "
        "how well they work on new markets."
    ),
    "validation": (
        "Used to evaluate the saved models, and to select XGBoost and PyTorch, so their "
        "predictions for it may look better than on new markets."
    ),
    "unused": (
        "Not used by the saved models. This does not make it a forward test: its prediction "
        "time is earlier than those of the markets that the models learned from."
    ),
    None: "How the saved models used this market has not been recorded.",
}


class PricesNotImportedError(Exception):
    """The price table is empty, so nothing can be said about any market."""


def _not_found(market_id: str) -> MarketNotFoundError:
    return MarketNotFoundError(f"Market '{market_id}' was not found.")


def get_market_detail(db: Session, market_id: str) -> MarketDetailResponse:
    """Return a market. Features or a role that are not stored are None."""

    record = db.execute(
        select(Market, MarketFeature, MarketModelRole.role)
        .outerjoin(MarketFeature, MarketFeature.market_id == Market.market_id)
        .outerjoin(MarketModelRole, MarketModelRole.market_id == Market.market_id)
        .where(Market.market_id == market_id)
    ).one_or_none()

    if record is None:
        raise _not_found(market_id)

    market, features, role = record

    return MarketDetailResponse(
        market_id=market.market_id,
        event_id=market.event_id,
        question=market.question,
        slug=market.slug,
        description=market.description,
        tags=json.loads(market.tags) if market.tags else [],
        end_date=market.end_date,
        model_role=role,
        model_role_note=ROLE_NOTES[role],
        features=MarketFeaturesResponse.model_validate(features) if features else None,
    )


def get_market_prices(db: Session, market_id: str) -> MarketPricesResponse:
    """Return a market's prices from old to new. A market without prices has no points."""

    record = db.execute(
        select(Market.market_id, MarketFeature.prediction_time)
        .outerjoin(MarketFeature, MarketFeature.market_id == Market.market_id)
        .where(Market.market_id == market_id)
    ).one_or_none()

    if record is None:
        raise _not_found(market_id)

    prices = db.scalars(
        select(MarketPrice)
        .where(MarketPrice.market_id == market_id)
        .order_by(MarketPrice.observed_at)
    ).all()

    if not prices and db.scalar(select(MarketPrice.market_id).limit(1)) is None:
        raise PricesNotImportedError("Historical prices have not been imported.")

    return MarketPricesResponse(
        market_id=record.market_id,
        prediction_time=record.prediction_time,
        count=len(prices),
        points=[PricePoint.model_validate(price) for price in prices],
    )
