"""Unit tests for inverse estimation of thermal conductivity (k) and convection (h)."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from discovery import (
    PARAM_UNITS,
    InverseEstimationConfig,
    InverseNoiseSweepResult,
    InverseThermalEstimator,
    ObservationData,
    ThermalProblemSpec,
    analytical_robin_slab_temperature,
    estimate_k_and_h,
    evaluate_inverse_recovery,
    load_observations_from_sensor_archive,
    observations_from_sensor_dataset,
    problem_spec_from_dicts,
    run_inverse_noise_sweep,
)


def _generate_transient_sensor_grid(
    spec: ThermalProblemSpec,
    *,
    noise_std_K: float = 0.0,
    seed: int = 42,
) -> ObservationData:
    y_grid, t_grid = np.meshgrid(
        np.array([0.0005, 0.0025, 0.0050, 0.0075, 0.0095, 0.0100]),
        np.array([0.5, 1.5, 4.0, 8.0, 14.0, 20.0]),
        indexing="ij",
    )
    y_obs = y_grid.ravel()
    t_obs = t_grid.ravel()
    x_obs = np.full_like(y_obs, 0.01)
    T_clean = analytical_robin_slab_temperature(x_obs, y_obs, t_obs, spec)
    if noise_std_K > 0.0:
        rng = np.random.default_rng(seed)
        T_obs = T_clean + rng.normal(0.0, noise_std_K, size=T_clean.size)
        sigma = noise_std_K
    else:
        T_obs = T_clean
        sigma = 1.0
    return ObservationData(x_m=x_obs, y_m=y_obs, t_s=t_obs, temperature_K=T_obs, noise_std_K=sigma)


def test_estimate_k_and_h_recovers_truth_from_clean_and_noisy_data() -> None:
    """Verify estimate_k_and_h accurately recovers (k, h_top) and (k, h_top, h_c)."""
    true_spec = ThermalProblemSpec(k_W_per_mK=24.0, h_top_W_per_m2K=1200.0, h_cool_W_per_m2K=600.0)
    obs_clean = _generate_transient_sensor_grid(true_spec, noise_std_K=0.0)
    init_spec = ThermalProblemSpec(k_W_per_mK=14.0, h_top_W_per_m2K=700.0, h_cool_W_per_m2K=600.0)

    res_2p = estimate_k_and_h(analytical_robin_slab_temperature, obs_clean, init_spec)
    assert res_2p.best.converged is True
    assert res_2p.best.estimates["k_W_per_mK"] == pytest.approx(24.0, rel=1e-4)
    assert res_2p.best.estimates["h_top_W_per_m2K"] == pytest.approx(1200.0, rel=1e-4)
    assert res_2p.best.residual_rms_K < 1e-4
    assert res_2p.wrms_obs < 1e-4

    # Joint 3-parameter estimation with noisy observations (sigma = 1.0 K)
    obs_noisy = _generate_transient_sensor_grid(true_spec, noise_std_K=1.0, seed=7)
    init_3p = ThermalProblemSpec(k_W_per_mK=15.0, h_top_W_per_m2K=800.0, h_cool_W_per_m2K=350.0)
    res_3p = estimate_k_and_h(
        analytical_robin_slab_temperature,
        obs_noisy,
        init_3p,
        param_names=("k_W_per_mK", "h_top_W_per_m2K", "h_cool_W_per_m2K"),
    )
    assert res_3p.best.converged is True
    assert res_3p.best.estimates["k_W_per_mK"] == pytest.approx(24.0, rel=0.08)
    assert res_3p.best.estimates["h_top_W_per_m2K"] == pytest.approx(1200.0, rel=0.08)
    assert res_3p.best.estimates["h_cool_W_per_m2K"] == pytest.approx(600.0, rel=0.12)
    assert res_3p.wrms_obs == pytest.approx(1.0, abs=0.35)


def test_multistart_estimator_selects_lowest_wrms_and_reports_spread() -> None:
    """Verify multi-start estimation converges consistently across restarts."""
    true_spec = ThermalProblemSpec(k_W_per_mK=18.0, h_top_W_per_m2K=900.0)
    obs = _generate_transient_sensor_grid(true_spec, noise_std_K=0.5, seed=11)

    cfg = InverseEstimationConfig(n_restarts=3, seed=99)
    estimator = InverseThermalEstimator(analytical_robin_slab_temperature, config=cfg)
    init_spec = ThermalProblemSpec(k_W_per_mK=35.0, h_top_W_per_m2K=2200.0)

    out = estimator.estimate(obs, init_spec)
    assert len(out.restart_estimates) == 3
    assert len(out.restart_rms_K) == 3
    assert all(out.restart_converged)
    assert out.best.estimates["k_W_per_mK"] == pytest.approx(18.0, rel=0.05)
    assert out.best.estimates["h_top_W_per_m2K"] == pytest.approx(900.0, rel=0.05)
    assert out.parameter_spread_std["k_W_per_mK"] < 0.05
    assert out.parameter_spread_std["h_top_W_per_m2K"] < 0.5

    # Explicit initial guesses override random restarts
    out_explicit = estimator.estimate(
        obs,
        init_spec,
        initial_guesses=[
            {"k_W_per_mK": 10.0, "h_top_W_per_m2K": 500.0},
            {"k_W_per_mK": 30.0, "h_top_W_per_m2K": 1800.0},
        ],
    )
    assert len(out_explicit.restart_estimates) == 2
    assert out_explicit.best.estimates["k_W_per_mK"] == pytest.approx(18.0, rel=0.05)


def test_sensor_dataset_and_npz_archive_adapters_with_time_filter(tmp_path: Path) -> None:
    """Verify loading Person 1 SensorObservationDataset / .npz archives and time filtering."""
    true_spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    t_s = np.array([0.0, 2.0, 6.0, 12.0, 15.0, 20.0], dtype=np.float64)
    sx = np.array([0.005, 0.010, 0.015, 0.010], dtype=np.float64)
    sy = np.array([0.002, 0.005, 0.008, 0.010], dtype=np.float64)

    t_grid, x_grid = np.meshgrid(t_s, sx, indexing="ij")
    _, y_grid = np.meshgrid(t_s, sy, indexing="ij")
    clean = analytical_robin_slab_temperature(
        x_grid.ravel(), y_grid.ravel(), t_grid.ravel(), true_spec
    ).reshape(t_s.size, sx.size)
    rng = np.random.default_rng(123)
    noisy = clean + rng.normal(0.0, 1.0, size=clean.shape)

    conditions_dict = {
        "case_name": "test_slab",
        "initial_temperature_K": 300.0,
        "peak_gas_temperature_K": 1400.0,
        "h_scale": 2.0,
        "nominal_heat_source_W_per_m3": 0.0,
        "domain": {"Lx_m": 0.02, "Ly_m": 0.01, "t_max_s": 20.0, "x_min_m": 0.0, "y_min_m": 0.0},
        "top_outer": {"bc_type": "robin", "h_W_per_m2K": 500.0, "T_inf_K": 1400.0},
        "bottom_cooling": {"bc_type": "robin", "h_W_per_m2K": 500.0, "T_inf_K": 300.0},
    }
    material_dict = {"k_W_per_mK": 20.0, "rho_kg_per_m3": 8200.0, "cp_J_per_kgK": 500.0}

    parsed_spec = problem_spec_from_dicts(conditions_dict, material_dict)
    assert parsed_spec.h_top_W_per_m2K == pytest.approx(1000.0)
    assert parsed_spec.h_cool_W_per_m2K == pytest.approx(500.0)

    dataset = SimpleNamespace(
        t_s=t_s,
        sensor_x_m=sx,
        sensor_y_m=sy,
        clean_temperature_K=clean,
        noisy_temperature_K=noisy,
        noise_std_K=0.0,
        conditions=conditions_dict,
        material=material_dict,
    )
    obs_clean, _ = observations_from_sensor_dataset(
        dataset, use_noisy=False, t_min_s=1.0, t_max_s=15.0
    )
    # 4 timestamps in [1.0, 15.0] x 4 sensors = 16 observations; noise defaults to 1.0 when 0.0
    assert obs_clean.x_m.size == 16
    assert np.all((obs_clean.t_s >= 1.0) & (obs_clean.t_s <= 15.0))
    assert np.all(obs_clean.noise_vector() == 1.0)

    npz_path = tmp_path / "sensors_test.npz"
    np.savez(
        npz_path,
        t_s=t_s,
        sensor_x_m=sx,
        sensor_y_m=sy,
        clean_temperature_K=clean,
        noisy_temperature_K=noisy,
        noise_std_K=np.asarray(1.0, dtype=np.float64),
        conditions_json=np.asarray(json.dumps(conditions_dict)),
        material_json=np.asarray(json.dumps(material_dict)),
    )
    obs_file, spec_file = load_observations_from_sensor_archive(
        npz_path, use_noisy=True, t_min_s=0.5, t_max_s=15.0
    )
    assert obs_file.x_m.size == 16
    init_guess = spec_file.with_parameters({"k_W_per_mK": 12.0, "h_top_W_per_m2K": 1500.0})
    est = estimate_k_and_h(analytical_robin_slab_temperature, obs_file, init_guess)
    assert est.best.converged is True
    assert est.best.estimates["k_W_per_mK"] == pytest.approx(20.0, rel=0.06)
    assert est.best.estimates["h_top_W_per_m2K"] == pytest.approx(1000.0, rel=0.06)


def test_estimate_parameters_contract_integration() -> None:
    """Verify InverseThermalEstimator.estimate_parameters matches ParameterEstimateResult."""

    @dataclass(frozen=True)
    class _FakeModelMetadata:
        model_name: str
        model_version: str
        model_type: str
        is_dummy: bool
        schema_version: str = "1.0.0"
        device: str = "cpu"
        dtype: str = "float64"
        seed: int | None = None
        notes: str = ""

    @dataclass(frozen=True)
    class _FakeParameterEstimateResult:
        estimates: dict[str, float]
        uncertainties: dict[str, float]
        units: dict[str, str]
        sensitivity: dict[str, object]
        identifiability_warnings: list[str]
        converged: bool
        metadata: _FakeModelMetadata
        schema_version: str = "1.0.0"

    fake_contracts = ModuleType("backend.inference.contracts")
    fake_contracts.INTERFACE_SCHEMA_VERSION = "1.0.0"  # type: ignore[attr-defined]
    fake_contracts.ModelMetadata = _FakeModelMetadata  # type: ignore[attr-defined]
    fake_contracts.ParameterEstimateResult = (  # type: ignore[attr-defined]
        _FakeParameterEstimateResult
    )

    @dataclass(frozen=True)
    class _MockDomain:
        Lx_m: float = 0.02
        Ly_m: float = 0.01
        t_max_s: float = 20.0
        x_min_m: float = 0.0
        y_min_m: float = 0.0

    @dataclass(frozen=True)
    class _MockBoundary:
        bc_type: str
        h_W_per_m2K: float | None = None
        T_inf_K: float | None = None

    @dataclass(frozen=True)
    class _MockMaterial:
        k_W_per_mK: float = 15.0
        rho_kg_per_m3: float = 8200.0
        cp_J_per_kgK: float = 500.0

    @dataclass(frozen=True)
    class _MockConditions:
        domain: _MockDomain = field(default_factory=_MockDomain)
        initial_temperature_K: float = 300.0
        peak_gas_temperature_K: float = 1400.0
        h_scale: float = 1.0
        nominal_heat_source_W_per_m3: float = 0.0
        top_outer: _MockBoundary = field(
            default_factory=lambda: _MockBoundary("robin", 1500.0, 1400.0)
        )
        bottom_cooling: _MockBoundary = field(
            default_factory=lambda: _MockBoundary("robin", 500.0, 300.0)
        )

        @property
        def effective_h_top_W_per_m2K(self) -> float | None:
            if self.top_outer.h_W_per_m2K is None:
                return None
            return self.h_scale * self.top_outer.h_W_per_m2K

    true_spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    obs = _generate_transient_sensor_grid(true_spec, noise_std_K=1.0, seed=5)
    batch = SimpleNamespace(
        x_m=obs.x_m,
        y_m=obs.y_m,
        t_s=obs.t_s,
        temperature_K=obs.temperature_K,
        conditions=_MockConditions(),
        known_material=_MockMaterial(),
        noise_std_K=1.0,
    )

    prev = sys.modules.get("backend.inference.contracts")
    sys.modules["backend.inference.contracts"] = fake_contracts
    try:
        estimator = InverseThermalEstimator(analytical_robin_slab_temperature)
        res_kh = estimator.estimate_parameters(
            batch, estimate_alpha=False, estimate_h=True, estimate_k=True
        )
        assert res_kh.converged is True
        assert res_kh.metadata.is_dummy is False
        assert res_kh.estimates["k_W_per_mK"] == pytest.approx(20.0, rel=0.06)
        assert res_kh.estimates["h_top_W_per_m2K"] == pytest.approx(1000.0, rel=0.06)
        assert res_kh.units["k_W_per_mK"] == PARAM_UNITS["k_W_per_mK"]
        assert "fisher_condition_number" in res_kh.sensitivity
        assert "wrms_obs" in res_kh.sensitivity
        assert res_kh.sensitivity["confidence_level"] == pytest.approx(0.95)
        assert "k_W_per_mK" in res_kh.sensitivity["confidence_intervals"]

        # Standard ScientificEngine signature (estimate_alpha=True, estimate_h=True)
        res_ah = estimator.estimate_parameters(batch, estimate_alpha=True, estimate_h=True)
        assert res_ah.converged is True
        assert res_ah.estimates["alpha_m2_per_s"] == pytest.approx(
            true_spec.alpha_m2_per_s, rel=0.06
        )
        assert res_ah.estimates["h_top_W_per_m2K"] == pytest.approx(1000.0, rel=0.06)
    finally:
        if prev is None:
            sys.modules.pop("backend.inference.contracts", None)
        else:
            sys.modules["backend.inference.contracts"] = prev


def test_multiseed_inverse_recovery_metrics_and_crlb_efficiency() -> None:
    """Verify multi-seed recovery metrics, CRLB efficiency, and confidence coverage."""
    true_spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    init_spec = ThermalProblemSpec(k_W_per_mK=14.0, h_top_W_per_m2K=1400.0)
    estimator = InverseThermalEstimator(analytical_robin_slab_temperature)

    runs = [
        estimator.estimate(
            _generate_transient_sensor_grid(true_spec, noise_std_K=1.0, seed=s),
            init_spec,
        )
        for s in range(10)
    ]
    metrics = evaluate_inverse_recovery(runs, true_spec)
    assert metrics.n_runs == 10
    assert metrics.convergence_rate == pytest.approx(1.0)
    assert metrics.relative_error["k_W_per_mK"] < 0.03
    assert metrics.relative_error["h_top_W_per_m2K"] < 0.03
    assert 0.3 <= metrics.crlb_efficiency_ratio["k_W_per_mK"] <= 2.5
    assert 0.3 <= metrics.crlb_efficiency_ratio["h_top_W_per_m2K"] <= 2.5
    assert metrics.coverage_95["k_W_per_mK"] >= 0.7
    assert metrics.coverage_95["h_top_W_per_m2K"] >= 0.7
    assert metrics.mean_wrms_obs == pytest.approx(1.0, abs=0.3)


def test_inverse_validation_errors(tmp_path: Path) -> None:
    """Verify clean ValueError / TypeError / FileNotFoundError on invalid inputs."""
    with pytest.raises(ValueError, match="Cannot jointly estimate"):
        InverseEstimationConfig.from_flags(estimate_k=True, estimate_alpha=True)

    with pytest.raises(ValueError, match="At least one"):
        InverseEstimationConfig.from_flags(
            estimate_k=False, estimate_h_top=False, estimate_h_cool=False, estimate_alpha=False
        )

    with pytest.raises(ValueError, match="Invalid positive bounds"):
        InverseEstimationConfig(
            bounds={"k_W_per_mK": (-1.0, 10.0), "h_top_W_per_m2K": (1.0, 100.0)}
        )

    estimator = InverseThermalEstimator(analytical_robin_slab_temperature)
    obs = _generate_transient_sensor_grid(ThermalProblemSpec(), noise_std_K=0.0)
    with pytest.raises(ValueError, match="initial_guesses"):
        estimator.estimate(obs, initial_guesses=[])

    with pytest.raises(TypeError, match="ObservationData"):
        estimator.estimate({"bad": "type"})

    with pytest.raises(FileNotFoundError):
        load_observations_from_sensor_archive(tmp_path / "missing.npz")

    with pytest.raises(ValueError, match="confidence_level"):
        InverseEstimationConfig(confidence_level=1.2)


def test_confidence_intervals_and_singular_bounds() -> None:
    """Verify exact Wald confidence intervals and (-inf, +inf) handling when singular."""
    true_spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    obs = _generate_transient_sensor_grid(true_spec, noise_std_K=1.0, seed=17)
    init_spec = ThermalProblemSpec(k_W_per_mK=14.0, h_top_W_per_m2K=1400.0)

    res_95 = estimate_k_and_h(
        analytical_robin_slab_temperature, obs, init_spec, confidence_level=0.95
    )
    res_90 = estimate_k_and_h(
        analytical_robin_slab_temperature, obs, init_spec, confidence_level=0.90
    )
    assert res_95.converged is True
    assert res_95.confidence_level == pytest.approx(0.95)
    z_95 = float(norm.ppf(0.975))
    for name in ("k_W_per_mK", "h_top_W_per_m2K"):
        lo_95, hi_95 = res_95.confidence_intervals[name]
        lo_90, hi_90 = res_90.confidence_intervals[name]
        est = res_95.estimates[name]
        std = res_95.uncertainties[name]
        assert lo_95 == pytest.approx(est - z_95 * std, rel=1e-10)
        assert hi_95 == pytest.approx(est + z_95 * std, rel=1e-10)
        assert (hi_90 - lo_90) < (hi_95 - lo_95)

    # At t == 0, temperature is T0 independent of k and h -> singular FIM -> (-inf, +inf) CI
    obs_t0 = ObservationData(
        x_m=np.array([0.005, 0.010, 0.015]),
        y_m=np.array([0.002, 0.005, 0.008]),
        t_s=np.zeros(3, dtype=np.float64),
        temperature_K=np.full(3, 300.0, dtype=np.float64),
        noise_std_K=1.0,
    )
    res_sing = estimate_k_and_h(analytical_robin_slab_temperature, obs_t0, init_spec)
    assert res_sing.best.identifiability.is_identifiable is False
    assert math.isinf(res_sing.confidence_intervals["k_W_per_mK"][0])
    assert math.isinf(res_sing.confidence_intervals["k_W_per_mK"][1])


def test_from_fem_solver_from_model_and_direct_sensor_dataset() -> None:
    """Verify InverseThermalEstimator.from_fem_solver, from_model, and SensorObservationDataset."""

    @dataclass(frozen=True)
    class _MockDomain:
        Lx_m: float = 0.02
        Ly_m: float = 0.01
        t_max_s: float = 20.0
        x_min_m: float = 0.0
        y_min_m: float = 0.0

    @dataclass(frozen=True)
    class _MockBoundary:
        bc_type: str
        h_W_per_m2K: float | None = None
        T_inf_K: float | None = None

    @dataclass(frozen=True)
    class _MockMaterial:
        k_W_per_mK: float
        rho_kg_per_m3: float
        cp_J_per_kgK: float

    @dataclass(frozen=True)
    class _MockConditions:
        domain: _MockDomain = field(default_factory=_MockDomain)
        initial_temperature_K: float = 300.0
        peak_gas_temperature_K: float = 1400.0
        h_scale: float = 1.0
        nominal_heat_source_W_per_m3: float = 0.0
        top_outer: _MockBoundary = field(
            default_factory=lambda: _MockBoundary("robin", 1000.0, 1400.0)
        )
        bottom_cooling: _MockBoundary = field(
            default_factory=lambda: _MockBoundary("robin", 500.0, 300.0)
        )

        @property
        def effective_h_top_W_per_m2K(self) -> float | None:
            if self.top_outer.h_W_per_m2K is None:
                return None
            return self.h_scale * self.top_outer.h_W_per_m2K

    bc_enum = SimpleNamespace(ROBIN="robin", NEUMANN="neumann", DIRICHLET="dirichlet")
    fake_pkg = ModuleType("backend.physics.types")
    fake_pkg.BoundaryConditionType = bc_enum  # type: ignore[attr-defined]
    fake_pkg.MaterialProperties = _MockMaterial  # type: ignore[attr-defined]

    class _FakeFEMSolution:
        def __init__(self, spec: ThermalProblemSpec) -> None:
            self.t_s = np.array([0.0, 1.0, 4.0, 10.0, 20.0], dtype=np.float64)
            self._spec = spec

        def evaluate_at_points(
            self, x_m: np.ndarray, y_m: np.ndarray, time_index: int = -1
        ) -> np.ndarray:
            t_arr = np.full_like(x_m, float(self.t_s[time_index]), dtype=np.float64)
            return analytical_robin_slab_temperature(x_m, y_m, t_arr, self._spec)

    class _FakeFEMHeatSolver:
        def solve(
            self,
            mesh: object,
            material: _MockMaterial,
            conditions: _MockConditions,
            *,
            run_config: object = None,
        ) -> _FakeFEMSolution:
            del mesh, run_config
            return _FakeFEMSolution(ThermalProblemSpec.from_aerotwin_types(conditions, material))

    class _FakeAeroTwinModel:
        def predict(
            self,
            x_m: np.ndarray,
            y_m: np.ndarray,
            t_s: np.ndarray,
            conditions: _MockConditions,
            material: _MockMaterial,
            *,
            return_gradients: bool = True,
            return_spread: bool = False,
        ) -> SimpleNamespace:
            del return_gradients, return_spread
            spec = ThermalProblemSpec.from_aerotwin_types(conditions, material)
            return SimpleNamespace(
                temperature_K=analytical_robin_slab_temperature(x_m, y_m, t_s, spec)
            )

    prev = sys.modules.get("backend.physics.types")
    sys.modules["backend.physics.types"] = fake_pkg
    try:
        base_cond = _MockConditions()
        true_spec = ThermalProblemSpec(k_W_per_mK=22.0, h_top_W_per_m2K=1100.0)
        t_s = np.array([1.0, 4.0, 10.0, 20.0], dtype=np.float64)
        sx = np.array([0.005, 0.010, 0.015, 0.010], dtype=np.float64)
        sy = np.array([0.002, 0.005, 0.008, 0.010], dtype=np.float64)
        t_grid, x_grid = np.meshgrid(t_s, sx, indexing="ij")
        _, y_grid = np.meshgrid(t_s, sy, indexing="ij")
        clean = analytical_robin_slab_temperature(
            x_grid.ravel(), y_grid.ravel(), t_grid.ravel(), true_spec
        ).reshape(t_s.size, sx.size)
        rng = np.random.default_rng(21)
        noisy = clean + rng.normal(0.0, 0.5, size=clean.shape)
        dataset = SimpleNamespace(
            t_s=t_s,
            sensor_x_m=sx,
            sensor_y_m=sy,
            clean_temperature_K=clean,
            noisy_temperature_K=noisy,
            noise_std_K=0.5,
            conditions={
                "initial_temperature_K": 300.0,
                "peak_gas_temperature_K": 1400.0,
                "h_scale": 1.0,
                "nominal_heat_source_W_per_m3": 0.0,
                "domain": {"Lx_m": 0.02, "Ly_m": 0.01, "t_max_s": 20.0},
                "top_outer": {"bc_type": "robin", "h_W_per_m2K": 800.0, "T_inf_K": 1400.0},
                "bottom_cooling": {"bc_type": "robin", "h_W_per_m2K": 500.0, "T_inf_K": 300.0},
            },
            material={"k_W_per_mK": 15.0, "rho_kg_per_m3": 8200.0, "cp_J_per_kgK": 500.0},
        )

        fem_est = InverseThermalEstimator.from_fem_solver(_FakeFEMHeatSolver(), object(), base_cond)
        res_fem = fem_est.estimate(dataset)
        assert res_fem.converged is True
        assert res_fem.estimates["k_W_per_mK"] == pytest.approx(22.0, rel=0.05)
        assert res_fem.estimates["h_top_W_per_m2K"] == pytest.approx(1100.0, rel=0.05)
        assert res_fem.confidence_intervals["k_W_per_mK"][0] < 22.0
        assert res_fem.confidence_intervals["k_W_per_mK"][1] > 22.0

        model_est = InverseThermalEstimator.from_model(_FakeAeroTwinModel(), base_cond)
        res_model = model_est.estimate(dataset)
        assert res_model.converged is True
        assert res_model.estimates["k_W_per_mK"] == pytest.approx(22.0, rel=0.05)
        assert res_model.estimates["h_top_W_per_m2K"] == pytest.approx(1100.0, rel=0.05)
    finally:
        if prev is None:
            sys.modules.pop("backend.physics.types", None)
        else:
            sys.modules["backend.physics.types"] = prev


def test_run_inverse_noise_sweep_and_e6_script(tmp_path: Path) -> None:
    """Verify Experiment E6 noise sweep scales with noise, calibrates CIs, and writes plots."""
    true_spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    init_spec = ThermalProblemSpec(k_W_per_mK=14.0, h_top_W_per_m2K=1400.0)

    y_grid, t_grid = np.meshgrid(
        np.array([0.001, 0.003, 0.006, 0.009, 0.010]),
        np.array([0.5, 2.0, 6.0, 14.0, 20.0]),
        indexing="ij",
    )
    y_obs = y_grid.ravel()
    t_obs = t_grid.ravel()
    x_obs = np.full_like(y_obs, 0.01)

    sweep = run_inverse_noise_sweep(
        x_obs,
        y_obs,
        t_obs,
        true_spec,
        init_spec,
        noise_levels_K=(0.2, 2.0),
        n_trials=8,
        base_seed=123,
    )
    assert isinstance(sweep, InverseNoiseSweepResult)
    by_level = sweep.by_noise_level()
    ev_low = by_level[0.2]
    ev_high = by_level[2.0]

    assert ev_low.recovery.convergence_rate == pytest.approx(1.0)
    assert ev_high.recovery.convergence_rate == pytest.approx(1.0)
    # Parameter RMSE and CI width scale proportionally with sensor noise (10x noise -> ~10x RMSE)
    assert ev_high.recovery.rmse["k_W_per_mK"] > 5.0 * ev_low.recovery.rmse["k_W_per_mK"]
    assert ev_high.recovery.rmse["h_top_W_per_m2K"] > 5.0 * ev_low.recovery.rmse["h_top_W_per_m2K"]
    assert ev_high.mean_ci_width_95["k_W_per_mK"] > 5.0 * ev_low.mean_ci_width_95["k_W_per_mK"]
    assert ev_low.coverage_90["k_W_per_mK"] <= ev_low.recovery.coverage_95["k_W_per_mK"] + 1e-12
    assert ev_high.recovery.coverage_95["k_W_per_mK"] >= 0.6
    assert ev_high.recovery.coverage_95["h_top_W_per_m2K"] >= 0.6

    with pytest.raises(ValueError, match="noise_levels_K"):
        run_inverse_noise_sweep(x_obs, y_obs, t_obs, true_spec, init_spec, ())
    with pytest.raises(ValueError, match="strictly positive"):
        run_inverse_noise_sweep(x_obs, y_obs, t_obs, true_spec, init_spec, (0.0,))

    # Verify Experiment E6 CLI/runner outputs and generated plots cleanly in tmp_path
    import yaml
    from experiments.run_e6_inverse_noise_sweep import load_e6_config, run_e6_experiment

    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "experiments"
        / "configurations"
        / "e6_inverse_noise_sweep.yaml"
    )
    cfg = load_e6_config(cfg_path)
    cfg["experiment"]["noise_levels_K"] = [0.25, 2.0]
    cfg["experiment"]["n_trials"] = 4
    tmp_cfg = tmp_path / "e6_fast.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out = run_e6_experiment(
        config_path=tmp_cfg,
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
        generate_plots=True,
    )
    assert Path(out["summary_csv"]).exists()
    assert Path(out["trials_csv"]).exists()
    assert Path(out["summary_json"]).exists()
    assert len(out["figures"]) == 3
    for p in out["figures"]:
        assert Path(p).exists() and Path(p).stat().st_size > 1000
