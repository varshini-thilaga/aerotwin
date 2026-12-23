"""Repository helpers for saving and querying thermal prediction run history."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models import PredictionRunRecord
from backend.inference import FieldPredictionResult, PredictionResult, ValidationError
from backend.physics import UNITS, MaterialProperties, ThermalConditions

SUPPORTED_RUN_TYPES = frozenset({"field", "pointwise"})
MAX_LABEL_LENGTH = 128


def _normalize_label(label: str | None) -> str | None:
    if label is None:
        return None
    if not isinstance(label, str):
        raise ValidationError("label must be a string or None")
    cleaned = label.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_LABEL_LENGTH:
        raise ValidationError(f"label must not exceed {MAX_LABEL_LENGTH} characters")
    return cleaned


def save_prediction_run(
    session: Session,
    result: PredictionResult | FieldPredictionResult,
    conditions: ThermalConditions,
    material: MaterialProperties,
    *,
    label: str | None = None,
) -> PredictionRunRecord:
    """Persist metadata and SI temperature summary for a prediction run."""
    if isinstance(result, FieldPredictionResult):
        run_type = "field"
    elif isinstance(result, PredictionResult):
        run_type = "pointwise"
    else:
        raise ValidationError("result must be a PredictionResult or FieldPredictionResult instance")

    cleaned_label = _normalize_label(label)
    record = PredictionRunRecord(
        run_type=run_type,
        label=cleaned_label,
        case_name=conditions.case_name,
        model_name=result.metadata.model_name,
        model_version=result.metadata.model_version,
        is_dummy=result.metadata.is_dummy,
        k_W_per_mK=float(material.k_W_per_mK),
        rho_kg_per_m3=float(material.rho_kg_per_m3),
        cp_J_per_kgK=float(material.cp_J_per_kgK),
        h_scale=float(conditions.h_scale),
        point_count=int(result.temperature_K.size),
        min_temperature_K=float(np.min(result.temperature_K)),
        max_temperature_K=float(np.max(result.temperature_K)),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def get_prediction_run(session: Session, run_id: int) -> PredictionRunRecord | None:
    """Fetch a persisted PredictionRunRecord by ID."""
    return session.get(PredictionRunRecord, run_id)


def list_prediction_runs(
    session: Session,
    *,
    limit: int = 50,
    offset: int = 0,
    run_type: str | None = None,
) -> list[PredictionRunRecord]:
    """List persisted prediction runs ordered from newest to oldest."""
    if limit <= 0:
        raise ValidationError("limit must be positive")
    if offset < 0:
        raise ValidationError("offset must be non-negative")
    if run_type is not None and run_type not in SUPPORTED_RUN_TYPES:
        raise ValidationError(
            f"Unsupported run_type {run_type!r}; expected one of {sorted(SUPPORTED_RUN_TYPES)}"
        )

    stmt = select(PredictionRunRecord)
    if run_type is not None:
        stmt = stmt.where(PredictionRunRecord.run_type == run_type)
    stmt = stmt.order_by(PredictionRunRecord.id.desc()).offset(offset).limit(limit)
    return list(session.scalars(stmt).all())


def delete_prediction_run(session: Session, run_id: int) -> bool:
    """Delete a persisted PredictionRunRecord by ID."""
    record = get_prediction_run(session, run_id)
    if record is None:
        return False
    session.delete(record)
    session.commit()
    return True


def run_record_to_dict(record: PredictionRunRecord) -> dict[str, Any]:
    """Serialize a PredictionRunRecord into a JSON-compatible SI dictionary."""
    return {
        "run_id": record.id,
        "run_type": record.run_type,
        "label": record.label,
        "case_name": record.case_name,
        "model_name": record.model_name,
        "model_version": record.model_version,
        "is_dummy": record.is_dummy,
        "material": {
            "k_W_per_mK": record.k_W_per_mK,
            "rho_kg_per_m3": record.rho_kg_per_m3,
            "cp_J_per_kgK": record.cp_J_per_kgK,
        },
        "h_scale": record.h_scale,
        "point_count": record.point_count,
        "min_temperature_K": record.min_temperature_K,
        "max_temperature_K": record.max_temperature_K,
        "units": {
            "k_W_per_mK": UNITS["thermal_conductivity"],
            "rho_kg_per_m3": UNITS["density"],
            "cp_J_per_kgK": UNITS["specific_heat"],
            "min_temperature_K": UNITS["temperature"],
            "max_temperature_K": UNITS["temperature"],
        },
        "created_at": record.created_at.isoformat(),
    }
