"""Unit and contract tests for M1 versioned scientific engine interfaces."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from backend.inference import (
    CHECKPOINT_FORMAT_VERSION,
    EXPORT_FORMAT_VERSION,
    INTERFACE_SCHEMA_VERSION,
    CheckpointPayload,
    ConfigurationError,
    DummyThermalEngine,
    FieldGridSpec,
    ObservationBatch,
    PDEResidualModel,
    SchemaVersionError,
    ScientificEngine,
    ThermalThresholds,
    TrainableThermalModel,
    TrainingConfig,
    ValidationError,
    export_temperature_field_dict,
    load_checkpoint,
    load_temperature_field_json,
    load_training_config,
    save_checkpoint,
    save_temperature_field_json,
)
from backend.physics import (
    UNITS,
    BoundaryConditionType,
    BoundarySpec,
    DomainSpec,
    MaterialProperties,
    ReferenceScales,
    ThermalConditions,
)

pytest_plugins = ["backend.tests.fixtures.interface_fixtures"]


def test_no_fastapi_dependency() -> None:
    """Verify scientific inference interfaces do not import or require FastAPI."""
    assert "fastapi" not in sys.modules


def test_yaml_default_config_values(
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify approved benchmark parameters and fixed reference scales load from YAML."""
    conditions, material, scales = default_problem
    assert conditions.initial_temperature_K == pytest.approx(300.0)
    assert conditions.peak_gas_temperature_K == pytest.approx(1400.0)
    assert conditions.gas_ramp_time_s == pytest.approx(20.0)
    assert conditions.h_scale == pytest.approx(1.0)
    assert conditions.nominal_heat_source_W_per_m3 == pytest.approx(0.0)
    assert conditions.top_outer.bc_type == BoundaryConditionType.ROBIN
    assert conditions.bottom_cooling.bc_type == BoundaryConditionType.ROBIN
    assert conditions.top_outer.ambient_temperature_at(0.0) == pytest.approx(300.0)
    assert conditions.top_outer.ambient_temperature_at(20.0) == pytest.approx(1400.0)
    assert material.alpha_m2_per_s == pytest.approx(20.0 / (8200.0 * 500.0))
    assert scales.T_ref_K == pytest.approx(300.0)
    assert scales.delta_T_K == pytest.approx(1100.0)


def test_dummy_engine_satisfies_protocols(dummy_engine: DummyThermalEngine) -> None:
    """Verify DummyThermalEngine implements all runtime-checkable M1 protocols."""
    assert isinstance(dummy_engine, ScientificEngine)
    assert isinstance(dummy_engine, PDEResidualModel)
    assert isinstance(dummy_engine, TrainableThermalModel)
    assert dummy_engine.metadata.is_dummy is True
    assert dummy_engine.metadata.schema_version == INTERFACE_SCHEMA_VERSION


def test_pointwise_predict_shapes_units_and_gradients(
    dummy_engine: DummyThermalEngine,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify predict() returns (N,) float64 arrays, SI units, and finite-diff-consistent grads."""
    conditions, material, _ = default_problem
    x = np.array([0.004, 0.010, 0.016], dtype=np.float64)
    y = np.array([0.002, 0.005, 0.008], dtype=np.float64)
    t = np.array([4.0, 10.0, 16.0], dtype=np.float64)

    res = dummy_engine.predict(
        x, y, t, conditions, material, return_gradients=True, return_spread=True
    )
    assert res.temperature_K.shape == (3,)
    assert res.temperature_K.dtype == np.float64
    assert res.dT_dx_K_per_m is not None and res.dT_dx_K_per_m.shape == (3,)
    assert res.dT_dy_K_per_m is not None and res.dT_dy_K_per_m.shape == (3,)
    assert res.dT_dt_K_per_s is not None and res.dT_dt_K_per_s.shape == (3,)
    assert res.ensemble_spread_K is not None and res.ensemble_spread_K.shape == (3,)
    assert res.units["temperature_K"] == UNITS["temperature"]
    assert res.units["dT_dx_K_per_m"] == UNITS["temperature_gradient"]
    assert res.units["dT_dt_K_per_s"] == UNITS["temperature_rate"]
    assert res.metadata.is_dummy is True

    eps = 1e-7
    px_hi = dummy_engine.predict(x + eps, y, t, conditions, material, return_gradients=False)
    px_lo = dummy_engine.predict(x - eps, y, t, conditions, material, return_gradients=False)
    fd_dx = (px_hi.temperature_K - px_lo.temperature_K) / (2.0 * eps)
    np.testing.assert_allclose(res.dT_dx_K_per_m, fd_dx, rtol=1e-5, atol=1e-4)

    py_hi = dummy_engine.predict(x, y + eps, t, conditions, material, return_gradients=False)
    py_lo = dummy_engine.predict(x, y - eps, t, conditions, material, return_gradients=False)
    fd_dy = (py_hi.temperature_K - py_lo.temperature_K) / (2.0 * eps)
    np.testing.assert_allclose(res.dT_dy_K_per_m, fd_dy, rtol=1e-5, atol=1e-4)

    pt_hi = dummy_engine.predict(x, y, t + eps, conditions, material, return_gradients=False)
    pt_lo = dummy_engine.predict(x, y, t - eps, conditions, material, return_gradients=False)
    fd_dt = (pt_hi.temperature_K - pt_lo.temperature_K) / (2.0 * eps)
    np.testing.assert_allclose(res.dT_dt_K_per_s, fd_dt, rtol=1e-5, atol=1e-4)


def test_field_prediction_and_json_export_round_trip(
    tmp_path: Path,
    dummy_engine: DummyThermalEngine,
    sample_grid: FieldGridSpec,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify (Nt, Ny, Nx) field prediction and versioned JSON export/import round-trip."""
    conditions, material, _ = default_problem
    field = dummy_engine.predict_field(
        sample_grid, conditions, material, return_gradients=True, return_spread=True
    )
    assert field.temperature_K.shape == (3, 4, 5)
    assert field.temperature_K.dtype == np.float64

    exported = export_temperature_field_dict(field)
    assert exported["export_format_version"] == EXPORT_FORMAT_VERSION
    assert exported["schema_version"] == INTERFACE_SCHEMA_VERSION
    assert exported["shape"] == [3, 4, 5]
    assert exported["metadata"]["is_dummy"] is True

    out_file = save_temperature_field_json(field, tmp_path / "field_export.json")
    loaded = load_temperature_field_json(out_file)
    np.testing.assert_allclose(loaded.temperature_K, field.temperature_K)
    assert loaded.dT_dx_K_per_m is not None and field.dT_dx_K_per_m is not None
    np.testing.assert_allclose(loaded.dT_dx_K_per_m, field.dT_dx_K_per_m)
    assert loaded.metadata == field.metadata


def test_pde_residual_dimensional_and_scaled_consistency(
    dummy_engine: DummyThermalEngine,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify dimensional and dimensionless PDE residuals satisfy r_dim = (dT/t_ref) * r_scaled."""
    conditions, material, scales = default_problem
    x = np.array([0.005, 0.010, 0.015], dtype=np.float64)
    y = np.array([0.002, 0.005, 0.008], dtype=np.float64)
    t = np.array([2.0, 10.0, 18.0], dtype=np.float64)

    res = dummy_engine.compute_pde_residual(x, y, t, conditions, material)
    assert res.residual_K_per_s.shape == (3,)
    assert res.residual_scaled.shape == (3,)
    expected_dim = res.residual_scaled * (scales.delta_T_K / scales.t_ref_s)
    np.testing.assert_allclose(res.residual_K_per_s, expected_dim, rtol=1e-12, atol=1e-12)
    assert res.l2_norm_scaled == pytest.approx(float(np.sqrt(np.mean(res.residual_scaled**2))))
    assert res.max_abs_scaled == pytest.approx(float(np.max(np.abs(res.residual_scaled))))


def test_assess_reliability_flags_out_of_range(
    dummy_engine: DummyThermalEngine,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify out-of-domain and out-of-training-range conditions are flagged cleanly."""
    conditions, material, _ = default_problem
    x = np.array([0.010, 0.025], dtype=np.float64)
    y = np.array([0.005, 0.005], dtype=np.float64)
    t = np.array([10.0, 10.0], dtype=np.float64)

    rel = dummy_engine.assess_reliability(x, y, t, conditions, material)
    assert rel.uncertainty_K.shape == (2,)
    assert rel.reliability_flags["out_of_domain"].tolist() == [False, True]
    assert rel.reliability_flags["out_of_training_range"].tolist() == [False, True]
    assert rel.is_reliable.tolist() == [True, False]

    ood_material = MaterialProperties(k_W_per_mK=5.0, rho_kg_per_m3=8200.0, cp_J_per_kgK=500.0)
    rel_mat = dummy_engine.assess_reliability(
        np.array([0.010]), np.array([0.005]), np.array([10.0]), conditions, ood_material
    )
    assert rel_mat.diagnostics["param_out_of_training_range"] is True
    assert rel_mat.is_reliable.tolist() == [False]


def test_estimate_parameters_and_analyze_thermal(
    dummy_engine: DummyThermalEngine,
    sample_observations: ObservationBatch,
    sample_grid: FieldGridSpec,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify inverse estimation and 4-flag thermal analysis outputs on dummy engine."""
    conditions, material, _ = default_problem
    est = dummy_engine.estimate_parameters(
        sample_observations, estimate_alpha=True, estimate_h=True
    )
    assert "alpha_m2_per_s" in est.estimates
    assert "h_top_W_per_m2K" in est.estimates
    assert est.units["alpha_m2_per_s"] == UNITS["thermal_diffusivity"]
    assert est.units["h_top_W_per_m2K"] == UNITS["heat_transfer_coefficient"]
    assert len(est.identifiability_warnings) >= 2
    assert est.metadata.is_dummy is True

    field = dummy_engine.predict_field(sample_grid, conditions, material, return_spread=True)
    analysis = dummy_engine.analyze_thermal(
        field,
        thresholds=ThermalThresholds(
            max_temperature_K=1000.0,
            max_gradient_K_per_m=10_000.0,
            max_deviation_K=50.0,
            max_uncertainty_K=10.0,
        ),
    )
    assert set(analysis.flags.keys()) == {
        "high_temperature",
        "high_gradient",
        "reference_deviation",
        "high_uncertainty",
    }
    assert analysis.max_temperature_K >= analysis.min_temperature_K
    assert analysis.spatial_variation_K.shape == (3,)
    assert analysis.hotspot_coordinates_m[1] == pytest.approx(conditions.domain.Ly_m)


def test_trainable_parameters_and_checkpoint_round_trip(
    tmp_path: Path,
    dummy_engine: DummyThermalEngine,
    sample_training_config: TrainingConfig,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify TrainableThermalModel state round-trip, TrainingConfig YAML, and checkpoints."""
    conditions, material, scales = default_problem
    params = dummy_engine.trainable_parameters()
    assert len(params) == 2
    assert params[0].name == "dummy_alpha_scale"

    cfg_path = tmp_path / "train_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(sample_training_config.to_dict()), encoding="utf-8")
    loaded_cfg = load_training_config(cfg_path)
    assert loaded_cfg == sample_training_config

    payload = CheckpointPayload(
        format_version=CHECKPOINT_FORMAT_VERSION,
        schema_version=INTERFACE_SCHEMA_VERSION,
        model_metadata=dummy_engine.metadata,
        training_config=loaded_cfg,
        reference_scales=scales,
        material=material,
        conditions=conditions,
        model_state_dict=dummy_engine.get_state_dict(),
        extra_state={"epoch": 0},
    )
    ckpt_file = save_checkpoint(payload, tmp_path / "dummy.ckpt")
    loaded_ckpt = load_checkpoint(ckpt_file)
    assert loaded_ckpt.model_metadata == dummy_engine.metadata
    assert loaded_ckpt.training_config == sample_training_config

    restored = DummyThermalEngine(reference_scales=loaded_ckpt.reference_scales)
    restored.load_state_dict(loaded_ckpt.model_state_dict)
    assert restored.get_state_dict() == dummy_engine.get_state_dict()


def test_validation_and_schema_version_errors(
    tmp_path: Path,
    dummy_engine: DummyThermalEngine,
    sample_grid: FieldGridSpec,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify invalid shapes, out-of-domain coords, invalid configs, and version mismatches fail."""
    conditions, material, _ = default_problem

    with pytest.raises(ValidationError):
        dummy_engine.predict(
            np.array([[0.01]]), np.array([0.005]), np.array([1.0]), conditions, material
        )

    with pytest.raises(ValidationError):
        dummy_engine.predict(
            np.array([np.nan]), np.array([0.005]), np.array([1.0]), conditions, material
        )

    with pytest.raises(ValidationError):
        dummy_engine.predict(
            np.array([0.05]), np.array([0.005]), np.array([1.0]), conditions, material
        )

    with pytest.raises(ValidationError):
        DomainSpec(Lx_m=-0.01, Ly_m=0.01, t_max_s=10.0)

    with pytest.raises(ValidationError):
        BoundarySpec(bc_type=BoundaryConditionType.ROBIN, h_W_per_m2K=-1.0, T_inf_K=300.0)

    with pytest.raises(ConfigurationError):
        ThermalConditions.from_yaml(tmp_path / "missing.yaml")

    bad_export = tmp_path / "bad_export.json"
    field = dummy_engine.predict_field(sample_grid, conditions, material)
    data = export_temperature_field_dict(field)
    data["export_format_version"] = "2.0.0"
    bad_export.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SchemaVersionError):
        load_temperature_field_json(bad_export)
