"""Shared test fixtures for AeroTwin Phase 1 tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.inference import (
    DummyThermalEngine,
    FieldGridSpec,
    ObservationBatch,
    TrainingConfig,
)
from backend.physics import MaterialProperties, ReferenceScales, ThermalConditions

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "experiments" / "configurations" / "default_thermal.yaml"


@pytest.fixture
def default_problem() -> tuple[ThermalConditions, MaterialProperties, ReferenceScales]:
    """Load the default illustrative benchmark problem from YAML."""
    return ThermalConditions.from_yaml(DEFAULT_CONFIG_PATH)


@pytest.fixture
def dummy_engine(
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> DummyThermalEngine:
    """Instantiate a clearly labeled M1 dummy engine."""
    _, _, scales = default_problem
    return DummyThermalEngine(reference_scales=scales, seed=7)


@pytest.fixture
def sample_grid(
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> FieldGridSpec:
    """Create a small structured SI grid matching default domain bounds."""
    conditions, _, _ = default_problem
    return FieldGridSpec(
        x_m=np.linspace(0.0, conditions.domain.Lx_m, 5),
        y_m=np.linspace(0.0, conditions.domain.Ly_m, 4),
        t_s=np.linspace(0.0, conditions.domain.t_max_s, 3),
        domain=conditions.domain,
    )


@pytest.fixture
def sample_observations(
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
    dummy_engine: DummyThermalEngine,
) -> ObservationBatch:
    """Generate a deterministic ObservationBatch fixture for inverse interface tests."""
    conditions, material, _ = default_problem
    x = np.array([0.005, 0.010, 0.015, 0.010], dtype=np.float64)
    y = np.array([0.002, 0.005, 0.008, 0.009], dtype=np.float64)
    t = np.array([5.0, 10.0, 15.0, 20.0], dtype=np.float64)
    pred = dummy_engine.predict(x, y, t, conditions, material, return_gradients=False)
    return ObservationBatch(
        x_m=x,
        y_m=y,
        t_s=t,
        temperature_K=pred.temperature_K,
        conditions=conditions,
        known_material=material,
        noise_std_K=1.0,
    )


@pytest.fixture
def sample_training_config() -> TrainingConfig:
    """Provide a canonical PINN training configuration fixture."""
    return TrainingConfig(
        seed=42,
        epochs_adam=500,
        epochs_lbfgs=50,
        learning_rate=1e-3,
        hidden_layers=(64, 64, 64, 64),
        activation="tanh",
        loss_weights={"data": 1.0, "physics": 1.0, "boundary": 1.0, "initial": 1.0},
        collocation_points=2048,
        dtype="float32",
        device="cpu",
    )
