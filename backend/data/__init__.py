"""Synthetic and numerical reference dataset generation for AeroTwin Phase 1."""

from __future__ import annotations

from backend.data.generate_reference import (
    REFERENCE_DATASET_SCHEMA_VERSION,
    ReferenceDatasetConfig,
    ReferenceDatasetResult,
    compute_config_hash,
    generate_reference_dataset,
    load_reference_dataset,
)

__all__ = [
    "REFERENCE_DATASET_SCHEMA_VERSION",
    "ReferenceDatasetConfig",
    "ReferenceDatasetResult",
    "compute_config_hash",
    "generate_reference_dataset",
    "load_reference_dataset",
]
