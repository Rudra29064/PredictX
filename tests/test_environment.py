"""Check that the development environment works. Contains no application logic."""

import importlib
import sys

import pytest

PACKAGES = [
    "pandas",
    "numpy",
    "requests",
    "sklearn",
    "xgboost",
    "torch",
    "fastapi",
    "uvicorn",
    "streamlit",
    "plotly",
    "sqlalchemy",
    "joblib",
    "dotenv",
    "pydantic",
    "httpx",
]


def test_running_inside_virtual_environment():
    assert sys.prefix != sys.base_prefix, "Run pytest with .venv's Python"


@pytest.mark.parametrize("package", PACKAGES)
def test_package_imports(package):
    importlib.import_module(package)


def test_torch_can_compute():
    import torch

    assert torch.tensor([1.0, 2.0]).sum().item() == 3.0


def test_sqlite_can_run_a_query():
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite:///:memory:")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT 1")).scalar() == 1
    engine.dispose()


def test_fastapi_can_answer_a_request():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"status": "ok"}

    response = TestClient(app).get("/ping")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
