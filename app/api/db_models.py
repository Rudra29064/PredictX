"""SQLAlchemy table definitions for PredictX."""

from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.api.database import Base


class Market(Base):
    """Descriptive information about a historical prediction market."""

    __tablename__ = "markets"

    market_id: Mapped[str] = mapped_column(String, primary_key=True)
    event_id: Mapped[str] = mapped_column(String, index=True)

    question: Mapped[str] = mapped_column(Text)
    slug: Mapped[str | None] = mapped_column(String, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    category: Mapped[str | None] = mapped_column(String, nullable=True)
    tags: Mapped[str | None] = mapped_column(Text, nullable=True)

    end_date: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=False), nullable=True
    )
    partition: Mapped[str] = mapped_column(String, nullable=False)

    features: Mapped["MarketFeature | None"] = relationship(
        back_populates="market",
        uselist=False,
        cascade="all, delete-orphan",
    )


class MarketFeature(Base):
    """Point-in-time raw features used by saved prediction models."""

    __tablename__ = "market_features"

    market_id: Mapped[str] = mapped_column(
        ForeignKey("markets.market_id", ondelete="CASCADE"),
        primary_key=True,
    )

    # All stored timestamps represent UTC.
    prediction_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False
    )

    last_price: Mapped[float] = mapped_column(Float, nullable=False)
    price_change_24h: Mapped[float | None] = mapped_column(Float, nullable=True)
    rolling_mean_3: Mapped[float | None] = mapped_column(Float, nullable=True)
    rolling_mean_7: Mapped[float | None] = mapped_column(Float, nullable=True)
    rolling_std_3: Mapped[float | None] = mapped_column(Float, nullable=True)
    rolling_std_7: Mapped[float | None] = mapped_column(Float, nullable=True)
    price_points: Mapped[int] = mapped_column(Integer, nullable=False)

    market: Mapped["Market"] = relationship(back_populates="features")


class MarketPrice(Base):
    """One historical YES price, known before the market's prediction time."""

    __tablename__ = "market_prices"
    __table_args__ = (CheckConstraint("price BETWEEN 0 AND 1", name="price_range"),)

    # Together the key: a market has at most one price per moment.
    market_id: Mapped[str] = mapped_column(
        ForeignKey("markets.market_id", ondelete="CASCADE"),
        primary_key=True,
    )

    # Both timestamps are UTC, stored without a time zone like all others here.
    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), primary_key=True
    )
    available_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False
    )

    price: Mapped[float] = mapped_column(Float, nullable=False)


class MarketModelRole(Base):
    """How the saved models used a market. Market.partition does not say this.

    training    the saved models learned from it
    validation  used to evaluate the saved models, and to select XGBoost and PyTorch
    unused      not used by the saved models
    """

    __tablename__ = "market_model_roles"
    __table_args__ = (
        CheckConstraint("role IN ('training', 'validation', 'unused')", name="known_role"),
    )

    market_id: Mapped[str] = mapped_column(
        ForeignKey("markets.market_id", ondelete="CASCADE"),
        primary_key=True,
    )
    role: Mapped[str] = mapped_column(String, nullable=False)
