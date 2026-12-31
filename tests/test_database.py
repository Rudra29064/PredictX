"""Tests for creating the SQLite tables. Every database here is a temporary file."""

import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, func, inspect, select
from sqlalchemy.orm import Session

import app.main as main
from app.api import database
from app.api.db_models import Market, MarketFeature

TABLES = {"markets", "market_features"}


@pytest.fixture
def engine(tmp_path: Path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    yield engine
    engine.dispose()


def add_market(engine: Engine) -> None:
    with Session(engine) as session, session.begin():
        session.add(Market(market_id="1", event_id="2", question="Yes?", partition="train"))
        session.flush()
        session.add(
            MarketFeature(
                market_id="1", prediction_time=datetime(2025, 5, 20), last_price=0.4,
                price_points=3,
            )
        )


def file_hash(engine: Engine) -> str:
    return hashlib.sha256(Path(engine.url.database).read_bytes()).hexdigest()


def test_missing_tables_are_created_and_stay_empty(engine):
    assert inspect(engine).get_table_names() == []
    database.create_tables(engine)
    assert set(inspect(engine).get_table_names()) == TABLES
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Market)) == 0


def test_existing_database_is_not_changed_at_all(engine):
    database.create_tables(engine)
    add_market(engine)
    before = file_hash(engine)
    database.create_tables(engine)
    assert file_hash(engine) == before


def test_only_the_absent_table_is_added(engine):
    Market.__table__.create(engine)
    with Session(engine) as session, session.begin():
        session.add(Market(market_id="1", event_id="2", question="Yes?", partition="train"))
    database.create_tables(engine)
    assert set(inspect(engine).get_table_names()) == TABLES
    with Session(engine) as session:
        assert session.get(Market, "1").question == "Yes?"


def test_tables_are_known_without_importing_the_models_first():
    """A fresh process has imported nothing else that could have registered them."""
    code = (
        "from sqlalchemy import create_engine, inspect\n"
        "from app.api.database import create_tables\n"
        "engine = create_engine('sqlite:///:memory:')\n"
        "create_tables(engine)\n"
        "print(sorted(inspect(engine).get_table_names()))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=database.PROJECT_ROOT, capture_output=True, text=True,
        check=True,
    )
    assert result.stdout.strip() == str(sorted(TABLES))


def test_tables_are_created_when_the_api_starts(engine, monkeypatch):
    monkeypatch.setattr(main, "create_tables", lambda: database.create_tables(engine))
    monkeypatch.setattr(main, "load_models", dict)
    assert inspect(engine).get_table_names() == []
    with TestClient(main.app):
        assert set(inspect(engine).get_table_names()) == TABLES


def test_the_api_uses_the_configured_database_by_default():
    assert database.create_tables.__defaults__ == (database.engine,)
    assert Path(database.engine.url.database) == database.DATABASE_PATH
