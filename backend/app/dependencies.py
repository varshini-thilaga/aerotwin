"""FastAPI dependency providers wrapping AeroTwin scientific engine contracts."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.database import get_session_factory
from backend.inference import DummyThermalEngine, ModelMetadata, ScientificEngine
from backend.physics import MaterialProperties, ReferenceScales, ThermalConditions

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "experiments" / "configurations" / "default_thermal.yaml"


@dataclass(frozen=True)
class ScientificRuntime:
    """Loaded benchmark configuration and active ScientificEngine implementation."""

    engine: ScientificEngine
    metadata: ModelMetadata
    conditions: ThermalConditions
    material: MaterialProperties
    reference_scales: ReferenceScales


@lru_cache(maxsize=1)
def get_scientific_runtime() -> ScientificRuntime:
    """Load default thermal benchmark configuration and initialize DummyThermalEngine."""
    conditions, material, scales = ThermalConditions.from_yaml(DEFAULT_CONFIG_PATH)
    engine = DummyThermalEngine(reference_scales=scales)
    return ScientificRuntime(
        engine=engine,
        metadata=engine.metadata,
        conditions=conditions,
        material=material,
        reference_scales=scales,
    )


def get_db_session() -> Iterator[Session]:
    """Yield a SQLAlchemy database session, rolling back on error before closing."""
    session_factory = get_session_factory()
    session = session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
