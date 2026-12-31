"""SQLAlchemy table definitions for PredictX."""

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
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
