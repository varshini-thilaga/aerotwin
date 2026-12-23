"""SQLAlchemy ORM models for persisted sensor observation batches."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String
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


class PredictionRunRecord(Base):
    """Metadata and SI temperature summary for a persisted thermal prediction run."""

    __tablename__ = "prediction_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    case_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    is_dummy: Mapped[bool] = mapped_column(Boolean, nullable=False)
    k_W_per_mK: Mapped[float] = mapped_column(Float, nullable=False)
    rho_kg_per_m3: Mapped[float] = mapped_column(Float, nullable=False)
    cp_J_per_kgK: Mapped[float] = mapped_column(Float, nullable=False)
    h_scale: Mapped[float] = mapped_column(Float, nullable=False)
    point_count: Mapped[int] = mapped_column(Integer, nullable=False)
    min_temperature_K: Mapped[float] = mapped_column(Float, nullable=False)
    max_temperature_K: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
