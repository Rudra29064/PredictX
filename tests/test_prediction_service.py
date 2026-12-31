
"""Tests for the SQLite-backed prediction service."""

from datetime import datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.database import Base
from app.api.db_models import Market, MarketFeature
from app.api import prediction_service as service
from app.models.inference import MissingFeatureError


# --- Test database ----------------------------------------------------------


@pytest.fixture
def db():
    """Provide an isolated in-memory SQLite database."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    with Session(engine) as session:
        yield session

    Base.metadata.drop_all(engine)
    engine.dispose()


def add_market(db, market_id="market-1", with_features=True):
    """Insert a market and optionally its feature record."""

    market = Market(
        market_id=market_id,
        event_id="event-1",
        question="Will this market resolve YES?",
        partition="validation",
    )
    db.add(market)

    if with_features:
        db.add(
            MarketFeature(
                market_id=market_id,
                prediction_time=datetime(2025, 5, 27, 12, 0),
                last_price=0.65,
                price_change_24h=0.03,
                rolling_mean_3=0.62,
                rolling_mean_7=0.60,
                rolling_std_3=0.02,
                rolling_std_7=0.04,
                price_points=21,
            )
        )

    db.commit()


def make_saved_model(name="xgboost"):
    """Create a lightweight stand-in for a loaded saved model."""

    return SimpleNamespace(
        name=name,
        run_id="test-run-123",
    )


def make_prediction(imputed_features=None):
    """Create a predictable inference result."""

    return SimpleNamespace(
        model_name="xgboost",
        run_id="test-run-123",
        probability_yes=0.72,
        predicted_yes=True,
        threshold=0.5,
        imputed_features=imputed_features or [],
    )


# --- Successful predictions -------------------------------------------------


def test_successful_prediction_returns_expected_fields(db, monkeypatch):
    add_market(db)

    saved = make_saved_model()
    models = {"xgboost": saved}
    captured = {}

    def fake_predict(model, raw_features):
        captured["model"] = model
        captured["features"] = raw_features
        return make_prediction()

    monkeypatch.setattr(service, "predict", fake_predict)

    result = service.get_prediction(
        db,
        "market-1",
        "xgboost",
        models,
    )

    assert result.market_id == "market-1"
    assert result.question == "Will this market resolve YES?"
    assert result.model_name == "xgboost"
    assert result.model_version == "test-run-123"
    assert result.probability_yes == 0.72
    assert result.predicted_yes is True
    assert result.threshold == 0.5
    assert result.market_implied_probability == 0.65
    assert result.prediction_time == datetime(2025, 5, 27, 12, 0)
    assert result.imputed_features == []
    assert result.warning is None

    assert captured["model"] is saved
    assert captured["features"] == {
        "last_price": 0.65,
        "price_change_24h": 0.03,
        "rolling_mean_3": 0.62,
        "rolling_mean_7": 0.60,
        "rolling_std_3": 0.02,
        "rolling_std_7": 0.04,
        "price_points": 21,
    }


def test_all_supported_models_can_be_selected(db, monkeypatch):
    add_market(db)

    models = {
        name: make_saved_model(name)
        for name in service.LOADERS
    }

    called = []

    def fake_predict(model, raw_features):
        called.append(model.name)
        return make_prediction()

    monkeypatch.setattr(service, "predict", fake_predict)

    for name in service.LOADERS:
        result = service.get_prediction(
            db,
            "market-1",
            name,
            models,
        )
        assert result.probability_yes == 0.72

    assert called == list(service.LOADERS)


# --- Missing data and errors ------------------------------------------------


def test_missing_market_raises_error(db):
    models = {"xgboost": make_saved_model()}

    with pytest.raises(service.MarketNotFoundError):
        service.get_prediction(
            db,
            "does-not-exist",
            "xgboost",
            models,
        )


def test_market_without_features_raises_error(db):
    add_market(db, with_features=False)

    models = {"xgboost": make_saved_model()}

    with pytest.raises(service.FeatureRecordNotFoundError):
        service.get_prediction(
            db,
            "market-1",
            "xgboost",
            models,
        )


def test_unsupported_model_raises_error(db):
    with pytest.raises(service.UnsupportedModelError):
        service.get_prediction(
            db,
            "market-1",
            "unknown-model",
            {},
        )


def test_supported_but_unloaded_model_raises_error(db):
    with pytest.raises(service.UnsupportedModelError):
        service.get_prediction(
            db,
            "market-1",
            "xgboost",
            {},
        )


def test_imputed_features_produce_warning(db, monkeypatch):
    add_market(db)

    saved = make_saved_model()
    models = {"xgboost": saved}

    def fake_predict(model, raw_features):
        return make_prediction(["rolling_mean_7", "rolling_std_7"])

    monkeypatch.setattr(service, "predict", fake_predict)

    result = service.get_prediction(
        db,
        "market-1",
        "xgboost",
        models,
    )

    assert result.imputed_features == [
        "rolling_mean_7",
        "rolling_std_7",
    ]
    assert result.warning is not None
    assert "training medians" in result.warning


def test_missing_features_raise_a_service_error(db, monkeypatch):
    add_market(db)

    def fake_predict(model, raw_features):
        raise MissingFeatureError("['rolling_mean_3'] have no value")

    monkeypatch.setattr(service, "predict", fake_predict)

    with pytest.raises(
        service.InsufficientFeaturesError,
        match="market 'market-1'.*rolling_mean_3",
    ) as caught:
        service.get_prediction(
            db,
            "market-1",
            "xgboost",
            {"xgboost": make_saved_model()},
        )

    assert isinstance(caught.value.__cause__, MissingFeatureError)


# --- Model loading ----------------------------------------------------------


def test_load_models_loads_every_supported_model(monkeypatch):
    loaded = []

    def fake_load(name):
        loaded.append(name)
        return make_saved_model(name)

    monkeypatch.setattr(service, "load_saved_model", fake_load)

    models = service.load_models()

    assert list(models) == list(service.LOADERS)
    assert loaded == list(service.LOADERS)


# --- Database integrity -----------------------------------------------------


def test_prediction_service_does_not_modify_database(db, monkeypatch):
    add_market(db)

    before = db.scalar(
        select(func.count()).select_from(Market)
    )

    monkeypatch.setattr(
        service,
        "predict",
        lambda model, raw: make_prediction(),
    )

    service.get_prediction(
        db,
        "market-1",
        "xgboost",
        {"xgboost": make_saved_model()},
    )

    after = db.scalar(
        select(func.count()).select_from(Market)
    )

    assert before == after == 1
