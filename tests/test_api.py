
"""Tests for the PredictX FastAPI endpoints."""

from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.main as main
from app.api import diagnostics_service
from app.api.database import Base, create_tables, get_db
from app.api.market_service import ROLE_NOTES
from app.api.prediction_service import (
    MarketNotFoundError,
    UnsupportedModelError,
    PredictionResult,
)
from app.api.metrics_service import MetricsDataError
from app.api.db_models import Market, MarketFeature, MarketModelRole, MarketPrice
from app.data.collect_price_history import RESULT_COLUMNS
from app.models.inference import LOADERS, SavedModel
from tests.test_diagnostics_service import write_artifacts


@pytest.fixture
def test_database():
    """Create an isolated in-memory SQLite database."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )

    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()

    db.add_all([
        Market(
            market_id="market-1",
            event_id="event-1",
            question="Will the example event happen?",
            slug="example-event",
            description="A test market.",
            category="Politics",
            tags='["test"]',
            end_date=datetime(2027, 1, 10),
            partition="train",
        ),
        Market(
            market_id="market-2",
            event_id="event-2",
            question="Will another example happen?",
            slug="another-event",
            description=None,
            category="Other",
            tags=None,
            end_date=None,
            partition="validation",
        ),
    ])

    db.add(
        MarketFeature(
            market_id="market-1",
            prediction_time=datetime(2027, 1, 1, 12, 0),
            last_price=0.65,
            price_change_24h=0.05,
            rolling_mean_3=0.62,
            rolling_mean_7=0.60,
            rolling_std_3=0.02,
            rolling_std_7=0.03,
            price_points=10,
        )
    )

    db.commit()
    db.close()

    yield TestingSessionLocal

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def client(test_database, monkeypatch):
    """Create a test client with mocked models and isolated database."""

    monkeypatch.setattr(
        main,
        "load_models",
        lambda: {
            "logistic_regression": object(),
            "xgboost": object(),
            "pytorch": object(),
        },
    )

    # Startup creates tables. It must do so here, and never in the real database.
    monkeypatch.setattr(
        main,
        "create_tables",
        lambda: create_tables(test_database.kw["bind"]),
    )

    def override_get_db():
        db = test_database()
        try:
            yield db
        finally:
            db.close()

    main.app.dependency_overrides[get_db] = override_get_db

    with TestClient(main.app) as test_client:
        yield test_client

    main.app.dependency_overrides.clear()


@pytest.fixture
def sample_prediction():
    """Return a representative prediction result."""

    return PredictionResult(
        market_id="market-1",
        question="Will the example event happen?",
        model_name="logistic_regression",
        model_version="test-run-001",
        probability_yes=0.80,
        predicted_yes=True,
        threshold=0.50,
        market_implied_probability=0.65,
        prediction_time=datetime(2027, 1, 1, 12, 0),
        imputed_features=[],
        warning=None,
    )


def test_health_returns_loaded_models(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "models_loaded": [
            "logistic_regression",
            "xgboost",
            "pytorch",
        ],
        "markets_available": 2,
    }


def test_health_is_degraded_without_markets(client, test_database):
    with test_database.begin() as db:
        db.query(MarketFeature).delete()
        db.query(Market).delete()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["markets_available"] == 0
    assert len(response.json()["models_loaded"]) == 3


def test_health_is_unavailable_if_the_database_cannot_be_queried(client, test_database):
    Base.metadata.drop_all(bind=test_database.kw["bind"])

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["markets_available"] is None


@pytest.mark.parametrize("missing", ["logistic_regression", "xgboost", "pytorch"])
def test_health_is_unavailable_if_a_model_is_missing(client, monkeypatch, missing):
    models = {name: object() for name in LOADERS if name != missing}
    monkeypatch.setattr(main.app.state, "models", models)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "unavailable",
        "models_loaded": list(models),
        "markets_available": 2,
    }


def test_markets_returns_paginated_results(client):
    response = client.get("/markets?limit=1&offset=0")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert data["limit"] == 1
    assert data["offset"] == 0
    assert len(data["markets"]) == 1
    assert data["markets"][0]["market_id"] == "market-1"


def test_markets_returns_empty_page_when_offset_exceeds_total(client):
    response = client.get("/markets?offset=10")

    assert response.status_code == 200
    assert response.json()["total"] == 2
    assert response.json()["markets"] == []


@pytest.mark.parametrize("query", [
    "?limit=0",
    "?limit=101",
    "?offset=-1",
])
def test_markets_rejects_invalid_pagination(client, query):
    response = client.get(f"/markets{query}")

    assert response.status_code == 422


def test_prediction_returns_valid_response(
    client,
    monkeypatch,
    sample_prediction,
):
    monkeypatch.setattr(
        main,
        "get_prediction",
        lambda **kwargs: sample_prediction,
    )

    response = client.get(
        "/predict/market-1?model=logistic_regression"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["market_id"] == "market-1"
    assert data["model_name"] == "logistic_regression"
    assert data["probability_yes"] == 0.80
    assert data["market_implied_probability"] == 0.65
    assert data["predicted_yes"] is True
    assert data["warning"] is None


def test_prediction_supports_all_model_choices(
    client,
    monkeypatch,
    sample_prediction,
):
    def fake_prediction(db, market_id, model_name, models):
        return PredictionResult(
            **{
                **sample_prediction.__dict__,
                "model_name": model_name,
            }
        )

    monkeypatch.setattr(main, "get_prediction", fake_prediction)

    for model_name in ("logistic_regression", "xgboost", "pytorch"):
        response = client.get(
            f"/predict/market-1?model={model_name}"
        )

        assert response.status_code == 200
        assert response.json()["model_name"] == model_name


def test_prediction_returns_404_for_missing_market(
    client,
    monkeypatch,
):
    def fake_prediction(**kwargs):
        raise MarketNotFoundError("Market not found.")

    monkeypatch.setattr(main, "get_prediction", fake_prediction)

    response = client.get("/predict/unknown-market")

    assert response.status_code == 404


def test_prediction_returns_422_for_unsupported_model(
    client,
    monkeypatch,
):
    def fake_prediction(**kwargs):
        raise UnsupportedModelError("Unsupported model.")

    monkeypatch.setattr(main, "get_prediction", fake_prediction)

    response = client.get("/predict/market-1?model=invalid")

    assert response.status_code == 422


def test_prediction_does_not_expose_outcome_labels(
    client,
    monkeypatch,
    sample_prediction,
):
    monkeypatch.setattr(
        main,
        "get_prediction",
        lambda **kwargs: sample_prediction,
    )

    response = client.get("/predict/market-1")

    assert response.status_code == 200

    data = response.json()

    assert "yes_won" not in data
    assert "outcome_prices" not in data
    assert "label" not in data


def test_metrics_returns_validation_results(client, monkeypatch):
    metrics = {
        "evaluation_dataset": "test-dataset",
        "validation_markets": 113,
        "validation_events": 12,
        "class_distribution": {"no": 102, "yes": 11},
        "market_price_baseline": {
            "accuracy": 0.96,
            "brier_score": 0.03,
            "log_loss": 0.09,
            "roc_auc": 0.98,
        },
        "evaluation_caveats": ["Test caveat."],
        "split_warning": "Research split.",
        "models": [
            {
                "model_name": name,
                "model_version": "test-run",
                "dataset_run": "test-dataset",
                "accuracy": 0.90,
                "brier_score": 0.05,
                "log_loss": 0.15,
                "roc_auc": 0.95,
            }
            for name in (
                "logistic_regression",
                "xgboost",
                "pytorch",
            )
        ],
    }

    from app.api.schemas import MetricsResponse

    monkeypatch.setattr(
        main,
        "get_validation_metrics",
        lambda: MetricsResponse(**metrics),
    )

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.json()["validation_markets"] == 113
    assert len(response.json()["models"]) == 3


def test_metrics_returns_503_when_artifacts_are_unavailable(
    client,
    monkeypatch,
):
    def fake_metrics():
        raise MetricsDataError("Validation artifacts unavailable.")

    monkeypatch.setattr(
        main,
        "get_validation_metrics",
        fake_metrics,
    )

    response = client.get("/metrics")

    assert response.status_code == 503


# --- Real prediction service, with made-up models ---------------------------


class FixedModel:
    """Answers every market with the same probability."""

    def predict_proba(self, table):
        return np.array([[0.2, 0.8]])


@pytest.fixture
def real_service(client, monkeypatch):
    """Let the API use the real service and inference code."""

    monkeypatch.setattr(main.app.state, "models", {
        name: SavedModel(
            name=name,
            run_id="test-run-001",
            dataset_run="test-dataset",
            features=[
                "last_price", "price_change_24h", "rolling_mean_3", "rolling_mean_7",
                "rolling_std_3", "rolling_std_7", "price_points",
                "rolling_mean_7_missing", "rolling_std_7_missing",
            ],
            imputation_values={"rolling_mean_7": 0.2, "rolling_std_7": 0.01},
            threshold=0.5,
            model=FixedModel(),
        )
        for name in LOADERS
    })
    return client


def set_features(test_database, **values):
    """Change the stored features of market-1."""

    with test_database.begin() as db:
        feature = db.get(MarketFeature, "market-1")
        for name, value in values.items():
            setattr(feature, name, value)


@pytest.mark.parametrize("model", list(LOADERS))
def test_market_without_needed_features_returns_422(real_service, test_database, model):
    set_features(
        test_database,
        price_change_24h=None,
        rolling_mean_3=None,
        rolling_std_3=None,
        rolling_mean_7=None,
        rolling_std_7=None,
        price_points=1,
    )

    response = real_service.get(f"/predict/market-1?model={model}")

    assert response.status_code == 422
    assert response.json() == {
        "detail": (
            "No prediction is possible for market 'market-1': "
            "['price_change_24h', 'rolling_mean_3', 'rolling_std_3'] have no value, "
            f"and {model} run test-run-001 has no replacement for them."
        )
    }


def test_complete_market_still_gets_a_prediction(real_service):
    response = real_service.get("/predict/market-1?model=xgboost")

    assert response.status_code == 200
    assert response.json() == {
        "market_id": "market-1",
        "question": "Will the example event happen?",
        "model_name": "xgboost",
        "model_version": "test-run-001",
        "probability_yes": 0.8,
        "predicted_yes": True,
        "threshold": 0.5,
        "market_implied_probability": 0.65,
        "prediction_time": "2027-01-01T12:00:00",
        "imputed_features": [],
        "warning": None,
    }


def test_supported_imputation_still_gives_a_prediction_and_warning(
    real_service,
    test_database,
):
    set_features(test_database, rolling_mean_7=None, rolling_std_7=None, price_points=4)

    response = real_service.get("/predict/market-1?model=xgboost")

    assert response.status_code == 200
    assert response.json()["imputed_features"] == ["rolling_mean_7", "rolling_std_7"]
    assert "training medians" in response.json()["warning"]


def test_unexpected_errors_are_not_reported_as_422(client, monkeypatch):
    def broken_prediction(**kwargs):
        raise ValueError("a fault in the code or the data")

    monkeypatch.setattr(main, "get_prediction", broken_prediction)

    with pytest.raises(ValueError, match="a fault"):
        client.get("/predict/market-1")


def test_routes_are_the_agreed_ones():
    assert set(main.app.openapi()["paths"]) == {
        "/health", "/markets", "/predict/{market_id}", "/metrics",
        "/markets/{market_id}", "/markets/{market_id}/prices", "/diagnostics",
    }


def test_market_list_is_unchanged(client):
    """Existing clients see the same fields, and times without a time zone."""

    assert client.get("/markets?limit=1").json()["markets"] == [{
        "market_id": "market-1",
        "event_id": "event-1",
        "question": "Will the example event happen?",
        "slug": "example-event",
        "category": "Politics",
        "end_date": "2027-01-10T00:00:00",
        "partition": "train",
    }]


# --- Market details and prices ----------------------------------------------


def test_market_detail_returns_exactly_the_agreed_fields(client, test_database):
    with test_database.begin() as db:
        db.add(MarketModelRole(market_id="market-1", role="unused"))

    response = client.get("/markets/market-1")

    assert response.status_code == 200
    assert response.json() == {
        "market_id": "market-1",
        "event_id": "event-1",
        "question": "Will the example event happen?",
        "slug": "example-event",
        "description": "A test market.",
        "tags": ["test"],
        "end_date": "2027-01-10T00:00:00Z",
        "model_role": "unused",
        "model_role_note": ROLE_NOTES["unused"],
        "features": {
            "prediction_time": "2027-01-01T12:00:00Z",
            "last_price": 0.65,
            "price_change_24h": 0.05,
            "rolling_mean_3": 0.62,
            "rolling_mean_7": 0.60,
            "rolling_std_3": 0.02,
            "rolling_std_7": 0.03,
            "price_points": 10,
        },
    }


def test_market_prices_returns_exactly_the_agreed_fields(client, test_database):
    with test_database.begin() as db:
        db.add(MarketPrice(
            market_id="market-1",
            observed_at=datetime(2026, 12, 31, 12, 0),
            available_at=datetime(2027, 1, 1, 0, 0),
            price=0.65,
        ))

    response = client.get("/markets/market-1/prices")

    assert response.status_code == 200
    assert response.json() == {
        "market_id": "market-1",
        "prediction_time": "2027-01-01T12:00:00Z",
        "count": 1,
        "points": [{
            "observed_at": "2026-12-31T12:00:00Z",
            "available_at": "2027-01-01T00:00:00Z",
            "price": 0.65,
        }],
    }

    # The other market has neither prices nor features.
    response = client.get("/markets/market-2/prices")

    assert response.status_code == 200
    assert response.json() == {
        "market_id": "market-2",
        "prediction_time": None,
        "count": 0,
        "points": [],
    }


def test_market_prices_returns_503_if_none_were_imported(client):
    response = client.get("/markets/market-1/prices")

    assert response.status_code == 503
    assert response.json() == {"detail": "Historical prices have not been imported."}


@pytest.mark.parametrize("path", ["/markets/unknown", "/markets/unknown/prices"])
def test_unknown_market_returns_404(client, path):
    response = client.get(path)

    assert response.status_code == 404
    assert response.json() == {"detail": "Market 'unknown' was not found."}


# --- Diagnostics ------------------------------------------------------------


def test_diagnostics_are_returned(client, monkeypatch, tmp_path):
    write_artifacts(tmp_path)
    monkeypatch.setattr(diagnostics_service, "ARTIFACTS_DIR", tmp_path)

    response = client.get("/diagnostics")

    assert response.status_code == 200
    assert response.json() == diagnostics_service.get_diagnostics().model_dump(mode="json")
    assert response.json()["partition"] == "validation"


def test_diagnostics_return_503_without_local_paths(client, monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostics_service, "ARTIFACTS_DIR", tmp_path / "secret-folder")

    response = client.get("/diagnostics")

    assert response.status_code == 503
    assert response.json() == {"detail": diagnostics_service.UNUSABLE}
    assert not any(part in response.text for part in ("secret-folder", "json", "\\", "/"))


def test_no_response_has_a_field_for_outcomes():
    """Looks at the declared fields of every endpoint, so at everything it can return."""
    fields = {
        name
        for schema in main.app.openapi()["components"]["schemas"].values()
        for name in schema.get("properties", {})
    }

    assert {"question", "price", "calibration"} <= fields
    assert not fields & (set(RESULT_COLUMNS) | {"outcome", "outcome_prices", "target", "label"})
