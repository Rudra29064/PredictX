"""SQLite database configuration for PredictX."""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_DIR = PROJECT_ROOT / "data" / "processed"
DATABASE_PATH = DATABASE_DIR / "predictx.db"

# Ensure the database directory exists.
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

# SQLAlchemy engine
DATABASE_URL = URL.create(
    drivername="sqlite",
    database=str(DATABASE_PATH),
)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

# Session factory
SessionLocal = sessionmaker(
    bind=engine,
    class_=Session,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


# Base class for future database models.
class Base(DeclarativeBase):
    pass


# FastAPI database dependency.
def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables(bind: Engine = engine) -> None:
    """Create the tables that do not exist yet.

    Existing tables and their rows are left alone, and no market data is imported:
    that remains the separate job of app.api.import_data.
    """
    # The tables are registered on Base when this module is imported. It imports Base
    # from here, so it cannot be imported at the top of this file.
    from app.api import db_models  # noqa: F401

    Base.metadata.create_all(bind=bind)
