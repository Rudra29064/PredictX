"""Tests for looking up markets and prices, with an in-memory database."""

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import market_service as service
from app.api.database import create_tables
from app.api.db_models import Market, MarketFeature, MarketModelRole, MarketPrice
from app.api.prediction_service import MarketNotFoundError

NOON = datetime(2025, 5, 20, 12)


@pytest.fixture
def db():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    create_tables(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def add_market(db: Session, market_id: str = "1", role: str | None = None, **features) -> None:
    """Add a market labelled "train", with features unless none are given."""
    db.add(
        Market(
            market_id=market_id, event_id="e", question="Yes?", partition="train",
            tags='["Sports", "Tennis"]', end_date=datetime(2025, 5, 27, 12),
        )
    )
    db.flush()
    if role:
        db.add(MarketModelRole(market_id=market_id, role=role))
    if features:
        db.add(MarketFeature(market_id=market_id, prediction_time=NOON, **features))
    db.commit()


def add_price(db: Session, market_id: str, day: int, price: float) -> None:
    db.add(
        MarketPrice(
            market_id=market_id, observed_at=datetime(2025, 5, day),
            available_at=datetime(2025, 5, day, 12), price=price,
        )
    )
    db.commit()


# --- Details ---


@pytest.mark.parametrize("role", ["training", "validation", "unused"])
def test_role_is_the_stored_one_and_not_the_partition(db, role):
    add_market(db, role=role)
    result = service.get_market_detail(db, "1")
    assert result.model_role == role
    assert result.model_role_note == service.ROLE_NOTES[role]
    assert "partition" not in result.model_dump()


def test_unknown_role_is_not_called_unused(db):
    add_market(db)
    result = service.get_market_detail(db, "1")
    assert result.model_role is None
    assert "not been recorded" in result.model_role_note


def test_notes_explain_what_each_role_does_not_show():
    assert len(set(service.ROLE_NOTES.values())) == 4
    assert "does not make it a forward test" in service.ROLE_NOTES["unused"]
    assert "learned from this market" in service.ROLE_NOTES["training"]
    assert "select XGBoost and PyTorch" in service.ROLE_NOTES["validation"]


def test_features_keep_their_missing_values(db):
    add_market(db, last_price=0.4, price_points=2)
    features = service.get_market_detail(db, "1").features
    assert features.model_dump() == {
        "prediction_time": NOON.replace(tzinfo=timezone.utc), "last_price": 0.4,
        "price_points": 2, "price_change_24h": None, "rolling_mean_3": None,
        "rolling_mean_7": None, "rolling_std_3": None, "rolling_std_7": None,
    }


def test_market_without_features_is_still_returned(db):
    add_market(db, role="unused")
    result = service.get_market_detail(db, "1")
    assert result.features is None
    assert result.model_role == "unused"


def test_tags_are_a_list(db):
    add_market(db)
    assert service.get_market_detail(db, "1").tags == ["Sports", "Tennis"]
    db.get(Market, "1").tags = None
    db.commit()
    assert service.get_market_detail(db, "1").tags == []


def test_times_are_marked_as_utc_in_json(db):
    add_market(db, last_price=0.4, price_points=1)
    add_price(db, "1", 19, 0.4)
    detail = service.get_market_detail(db, "1").model_dump(mode="json")
    prices = service.get_market_prices(db, "1").model_dump(mode="json")
    assert detail["end_date"] == "2025-05-27T12:00:00Z"
    assert detail["features"]["prediction_time"] == "2025-05-20T12:00:00Z"
    assert prices["prediction_time"] == "2025-05-20T12:00:00Z"
    assert prices["points"][0]["observed_at"] == "2025-05-19T00:00:00Z"
    assert prices["points"][0]["available_at"] == "2025-05-19T12:00:00Z"


# --- Prices ---


def test_prices_are_of_this_market_and_from_old_to_new(db):
    add_market(db, "1", last_price=0.3, price_points=3)
    add_market(db, "2")
    for market_id, day, price in [("1", 12, 0.2), ("2", 11, 0.9), ("1", 13, 0.3), ("1", 10, 0.1)]:
        add_price(db, market_id, day, price)
    result = service.get_market_prices(db, "1")
    assert [(point.observed_at.day, point.price) for point in result.points] == [
        (10, 0.1), (12, 0.2), (13, 0.3),
    ]
    assert result.count == 3


def test_market_without_prices_has_no_points(db):
    add_market(db, "1", last_price=0.3, price_points=3)
    add_market(db, "2")
    add_price(db, "1", 10, 0.1)
    result = service.get_market_prices(db, "2")
    assert (result.count, result.points, result.prediction_time) == (0, [], None)


def test_empty_price_table_is_an_error_and_not_an_empty_answer(db):
    add_market(db)
    with pytest.raises(service.PricesNotImportedError, match="not been imported"):
        service.get_market_prices(db, "1")


@pytest.mark.parametrize("look_up", [service.get_market_detail, service.get_market_prices])
def test_unknown_market_is_not_found(db, look_up):
    add_market(db)
    with pytest.raises(MarketNotFoundError, match="Market 'x' was not found"):
        look_up(db, "x")
