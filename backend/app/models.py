"""SQLAlchemy ORM models for persisted sensor observation batches."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


def _utc_now() -> datetime:
    """Return timezone-aware UTC timestamp for created_at defaults."""
    return datetime.now(UTC)


class SensorBatchRecord(Base):
    """Metadata header for a persisted batch of validated sensor observations."""

    __tablename__ = "sensor_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_format: Mapped[str] = mapped_column(String(16), nullable=False)
    label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    case_name: Mapped[str] = mapped_column(String(128), nullable=False)
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    observations: Mapped[list[SensorObservationRow]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
        order_by="SensorObservationRow.row_index",
    )


class SensorObservationRow(Base):
    """Individual sparse sensor observation row stored in canonical SI units."""

    __tablename__ = "sensor_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[int] = mapped_column(
        ForeignKey("sensor_batches.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    row_index: Mapped[int] = mapped_column(Integer, nullable=False)
    x_m: Mapped[float] = mapped_column(Float, nullable=False)
    y_m: Mapped[float] = mapped_column(Float, nullable=False)
    t_s: Mapped[float] = mapped_column(Float, nullable=False)
    temperature_K: Mapped[float] = mapped_column(Float, nullable=False)
    noise_std_K: Mapped[float | None] = mapped_column(Float, nullable=True)

    batch: Mapped[SensorBatchRecord] = relationship(back_populates="observations")
