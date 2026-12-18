"""Synthetic/numerical reference datasets, sparse sensors, and deterministic splits."""

from __future__ import annotations

from backend.data.generate_reference import (
    REFERENCE_DATASET_SCHEMA_VERSION,
    ReferenceDatasetConfig,
    ReferenceDatasetResult,
    build_default_reference_suite,
    compute_config_hash,
    generate_reference_dataset,
    generate_reference_suite,
    load_reference_dataset,
)
from backend.data.sensors import (
    SensorLayout,
    SensorObservationDataset,
    load_sensor_observations,
    resolve_sensor_coordinates,
    sample_sensor_observations,
)
from backend.data.splits import (
    NormalizationStats,
    SpatialBlockHoldout,
    SplitSpec,
    create_spatiotemporal_splits,
)

__all__ = [
    "REFERENCE_DATASET_SCHEMA_VERSION",
    "NormalizationStats",
    "ReferenceDatasetConfig",
    "ReferenceDatasetResult",
    "SensorLayout",
    "SensorObservationDataset",
    "SpatialBlockHoldout",
    "SplitSpec",
    "build_default_reference_suite",
    "compute_config_hash",
    "create_spatiotemporal_splits",
    "generate_reference_dataset",
    "generate_reference_suite",
    "load_reference_dataset",
    "load_sensor_observations",
    "resolve_sensor_coordinates",
    "sample_sensor_observations",
]
