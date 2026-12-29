"""Repository helpers for saving and retrieving validated sensor observations."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.app.models import SensorBatchRecord, SensorObservationRow
from backend.app.repository_utils import normalize_label, validate_pagination
from backend.app.sensor_ingestion import summarize_observation_batch
from backend.inference import INTERFACE_SCHEMA_VERSION, ObservationBatch, ValidationError
from backend.physics import MaterialProperties, ThermalConditions

SUPPORTED_SOURCE_FORMATS = frozenset({"csv", "json"})


def _resolve_row_noise_value(batch: ObservationBatch, index: int) -> float | None:
    if batch.noise_std_K is None:
        return None
    if isinstance(batch.noise_std_K, np.ndarray):
        return float(batch.noise_std_K[index])
    return float(batch.noise_std_K)


def save_observation_batch(
    session: Session,
    batch: ObservationBatch,
    *,
    source_format: str,
    label: str | None = None,
) -> SensorBatchRecord:
    """Persist a validated ObservationBatch and its SI rows inside one transaction."""
    if not isinstance(batch, ObservationBatch):
        raise ValidationError("batch must be an ObservationBatch instance")
    if source_format not in SUPPORTED_SOURCE_FORMATS:
        raise ValidationError(
            f"Unsupported source_format {source_format!r}; expected one of "
            f"{sorted(SUPPORTED_SOURCE_FORMATS)}"
        )

    cleaned_label = normalize_label(label)

    count = int(batch.temperature_K.size)
    rows = [
        SensorObservationRow(
            row_index=idx,
            x_m=float(batch.x_m[idx]),
            y_m=float(batch.y_m[idx]),
            t_s=float(batch.t_s[idx]),
            temperature_K=float(batch.temperature_K[idx]),
            noise_std_K=_resolve_row_noise_value(batch, idx),
        )
        for idx in range(count)
    ]
    record = SensorBatchRecord(
        source_format=source_format,
        label=cleaned_label,
        case_name=batch.conditions.case_name,
        observation_count=count,
        observations=rows,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def get_sensor_batch_record(session: Session, batch_id: int) -> SensorBatchRecord | None:
    """Fetch a persisted SensorBatchRecord and its ordered observation rows by ID."""
    stmt = (
        select(SensorBatchRecord)
        .options(selectinload(SensorBatchRecord.observations))
        .where(SensorBatchRecord.id == batch_id)
    )
    return session.scalar(stmt)


def list_sensor_batch_records(
    session: Session,
    *,
    limit: int = 50,
    offset: int = 0,
    source_format: str | None = None,
) -> list[SensorBatchRecord]:
    """List persisted SensorBatchRecord entries ordered from newest to oldest."""
    validate_pagination(limit, offset)
    if source_format is not None and source_format not in SUPPORTED_SOURCE_FORMATS:
        raise ValidationError(
            f"Unsupported source_format {source_format!r}; expected one of "
            f"{sorted(SUPPORTED_SOURCE_FORMATS)}"
        )
    stmt = select(SensorBatchRecord)
    if source_format is not None:
        stmt = stmt.where(SensorBatchRecord.source_format == source_format)
    stmt = stmt.order_by(SensorBatchRecord.id.desc()).offset(offset).limit(limit)
    return list(session.scalars(stmt).all())


def delete_sensor_batch_record(session: Session, batch_id: int) -> bool:
    """Delete a persisted SensorBatchRecord and cascade-remove its observation rows."""
    record = get_sensor_batch_record(session, batch_id)
    if record is None:
        return False
    session.delete(record)
    session.commit()
    return True


def to_observation_batch(
    record: SensorBatchRecord,
    conditions: ThermalConditions,
    *,
    known_material: MaterialProperties | None = None,
) -> ObservationBatch:
    """Reconstruct a validated ObservationBatch in SI units from a persisted record."""
    ordered = sorted(record.observations, key=lambda row: row.row_index)
    if not ordered:
        raise ValidationError(f"Persisted batch {record.id} has no observation rows")

    noise_values = [row.noise_std_K for row in ordered]
    has_any_noise = any(val is not None for val in noise_values)
    noise_arr: np.ndarray | None = None
    if has_any_noise:
        if any(val is None for val in noise_values):
            raise ValidationError(f"Persisted batch {record.id} has incomplete noise_std_K rows")
        noise_arr = np.asarray(noise_values, dtype=np.float64)

    return ObservationBatch(
        x_m=np.asarray([row.x_m for row in ordered], dtype=np.float64),
        y_m=np.asarray([row.y_m for row in ordered], dtype=np.float64),
        t_s=np.asarray([row.t_s for row in ordered], dtype=np.float64),
        temperature_K=np.asarray([row.temperature_K for row in ordered], dtype=np.float64),
        conditions=conditions,
        known_material=known_material,
        noise_std_K=noise_arr,
    )


def batch_record_to_metadata_dict(record: SensorBatchRecord) -> dict[str, Any]:
    """Serialize batch header metadata without loading or returning observation rows."""
    return {
        "batch_id": record.id,
        "source_format": record.source_format,
        "label": record.label,
        "case_name": record.case_name,
        "observation_count": record.observation_count,
        "created_at": record.created_at.isoformat(),
    }


def batch_record_to_detail_dict(
    record: SensorBatchRecord,
    conditions: ThermalConditions,
) -> dict[str, Any]:
    """Serialize a persisted batch into a full SensorIngestionResponse-compatible dictionary."""
    batch = to_observation_batch(record, conditions)
    summary_payload = summarize_observation_batch(batch)
    return {
        "schema_version": INTERFACE_SCHEMA_VERSION,
        "source_format": record.source_format,
        "batch_id": record.id,
        "label": record.label,
        "created_at": record.created_at.isoformat(),
        **summary_payload,
    }
