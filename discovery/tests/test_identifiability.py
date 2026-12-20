"""Tests for Fisher Information Matrix identifiability analysis of k and h."""

from __future__ import annotations

import math

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from discovery.identifiability import (
    PARAM_UNITS,
    ObservationData,
    ThermalProblemSpec,
    analyze_identifiability,
    analyze_observation_batch,
    analytical_robin_slab_temperature,
    compute_fisher_information,
    compute_sensitivity_matrix,
    estimate_parameters_nls,
    make_fem_solver_forward,
    make_scientific_engine_forward,
)


def _linear_forward(
    x_m: np.ndarray,
    y_m: np.ndarray,
    t_s: np.ndarray,
    spec: ThermalProblemSpec,
) -> np.ndarray:
    """Exact linear forward model T = k * x + h_top * y for closed-form FIM checks."""
    del t_s
    return spec.k_W_per_mK * x_m + spec.h_top_W_per_m2K * y_m


def _pure_diffusivity_forward(
    x_m: np.ndarray,
    y_m: np.ndarray,
    t_s: np.ndarray,
    spec: ThermalProblemSpec,
) -> np.ndarray:
    """1D semi-infinite/decaying mode depending solely on alpha = k / (rho * cp)."""
    del x_m
    return spec.T0_K + 200.0 * np.sin(math.pi * y_m / spec.Ly_m) * np.exp(
        -((math.pi / spec.Ly_m) ** 2) * spec.alpha_m2_per_s * t_s
    )


def test_linear_model_fim_and_crlb_match_closed_form() -> None:
    """Verify sensitivity matrix, FIM, and CRLB match analytical linear-regression math."""
    spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    x = np.array([0.002, 0.008, 0.014, 0.018], dtype=np.float64)
    y = np.array([0.001, 0.006, 0.003, 0.009], dtype=np.float64)
    t = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    sigma = 2.0

    sens = compute_sensitivity_matrix(
        _linear_forward,
        x,
        y,
        t,
        spec,
        param_names=("k_W_per_mK", "h_top_W_per_m2K"),
    )
    expected_S = np.column_stack([x, y])
    np.testing.assert_allclose(sens.jacobian, expected_S, rtol=1e-7, atol=1e-9)

    res = compute_fisher_information(sens, noise_std_K=sigma)
    expected_fim = (expected_S.T @ expected_S) / (sigma**2)
    expected_cov = np.linalg.inv(expected_fim)
    np.testing.assert_allclose(res.fim, expected_fim, rtol=1e-7, atol=1e-10)
    assert res.crlb_covariance is not None
    np.testing.assert_allclose(res.crlb_covariance, expected_cov, rtol=1e-7, atol=1e-10)
    assert res.crlb_std["k_W_per_mK"] == pytest.approx(math.sqrt(expected_cov[0, 0]), rel=1e-7)
    assert res.crlb_std["h_top_W_per_m2K"] == pytest.approx(math.sqrt(expected_cov[1, 1]), rel=1e-7)
    assert res.effective_rank == 2
    assert res.is_identifiable is True


def test_analytical_robin_slab_satisfies_ic_pde_and_robin_bcs() -> None:
    """Verify analytical transient Robin slab satisfies IC, heat equation, and Robin BCs."""
    spec = ThermalProblemSpec()
    # Initial condition t = 0
    x0 = np.full(5, 0.01, dtype=np.float64)
    y0 = np.linspace(0.0, spec.Ly_m, 5)
    t0 = np.zeros(5, dtype=np.float64)
    T_ic = analytical_robin_slab_temperature(x0, y0, t0, spec)
    np.testing.assert_allclose(T_ic, spec.T0_K, rtol=1e-12, atol=1e-12)

    # Interior PDE check: dT/dt == alpha * d2T/dy2
    yc = np.array([0.0025, 0.0050, 0.0075], dtype=np.float64)
    xc = np.full_like(yc, 0.01)
    tc = np.array([2.0, 5.0, 10.0], dtype=np.float64)
    eps_t = 1e-4
    eps_y = 1e-6
    T_mid = analytical_robin_slab_temperature(xc, yc, tc, spec)
    dT_dt = (
        analytical_robin_slab_temperature(xc, yc, tc + eps_t, spec)
        - analytical_robin_slab_temperature(xc, yc, tc - eps_t, spec)
    ) / (2.0 * eps_t)
    d2T_dy2 = (
        analytical_robin_slab_temperature(xc, yc + eps_y, tc, spec)
        - 2.0 * T_mid
        + analytical_robin_slab_temperature(xc, yc - eps_y, tc, spec)
    ) / (eps_y**2)
    np.testing.assert_allclose(dT_dt, spec.alpha_m2_per_s * d2T_dy2, rtol=1e-4, atol=1e-3)

    # Robin BC checks at y = 0 (outward normal -y) and y = Ly (outward normal +y)
    t_bc = np.array([4.0, 12.0], dtype=np.float64)
    x_bc = np.array([0.01, 0.01], dtype=np.float64)
    h_fd = 1e-6
    T_bot = analytical_robin_slab_temperature(x_bc, np.zeros(2), t_bc, spec)
    T_bot_in = analytical_robin_slab_temperature(x_bc, np.full(2, h_fd), t_bc, spec)
    dT_dy_bot = (-3.0 * T_bot + 4.0 * T_bot_in - analytical_robin_slab_temperature(
        x_bc, np.full(2, 2.0 * h_fd), t_bc, spec
    )) / (2.0 * h_fd)
    # Outward flux: -k (-dT/dy) = h_cool (T - T_cool) => k * dT/dy = h_cool * (T - T_cool)
    np.testing.assert_allclose(
        spec.k_W_per_mK * dT_dy_bot,
        spec.h_cool_W_per_m2K * (T_bot - spec.T_cool_K),
        rtol=5e-3,
        atol=5.0,
    )

    T_top = analytical_robin_slab_temperature(x_bc, np.full(2, spec.Ly_m), t_bc, spec)
    T_top_in = analytical_robin_slab_temperature(x_bc, np.full(2, spec.Ly_m - h_fd), t_bc, spec)
    dT_dy_top = (3.0 * T_top - 4.0 * T_top_in + analytical_robin_slab_temperature(
        x_bc, np.full(2, spec.Ly_m - 2.0 * h_fd), t_bc, spec
    )) / (2.0 * h_fd)
    # Outward flux: -k * dT/dy = h_top * (T - T_gas)
    np.testing.assert_allclose(
        -spec.k_W_per_mK * dT_dy_top,
        spec.h_top_W_per_m2K * (T_top - spec.T_gas_K),
        rtol=5e-3,
        atol=5.0,
    )


def test_structural_unidentifiability_k_vs_rho_cp_and_scaling_invariance() -> None:
    """Verify FIM flags rank deficiency when k and rho*cp (or k, rho*cp, h) are collinear."""
    spec = ThermalProblemSpec()
    y = np.array([0.002, 0.005, 0.008, 0.004, 0.007], dtype=np.float64)
    x = np.full_like(y, 0.01)
    t = np.array([1.0, 3.0, 6.0, 10.0, 15.0], dtype=np.float64)

    # Case 1: Pure diffusivity conduction (Q=0, no Robin parameter dependence) -> rank 1
    res_alpha = analyze_identifiability(
        _pure_diffusivity_forward,
        x,
        y,
        t,
        spec,
        param_names=("k_W_per_mK", "rho_cp_J_per_m3K"),
        noise_std_K=1.0,
    )
    assert res_alpha.effective_rank == 1
    assert res_alpha.is_identifiable is False
    assert math.isinf(res_alpha.crlb_std["k_W_per_mK"])
    assert any("cannot uniquely separate k" in w for w in res_alpha.warnings)

    # Case 2: Adiabatic bottom (h_cool=0) and unknown (k, rho*cp, h_top) -> scaling symmetry
    spec_insulated_bot = ThermalProblemSpec(h_cool_W_per_m2K=0.0)
    res_scale = analyze_identifiability(
        analytical_robin_slab_temperature,
        x,
        y,
        t,
        spec_insulated_bot,
        param_names=("k_W_per_mK", "rho_cp_J_per_m3K", "h_top_W_per_m2K"),
        noise_std_K=1.0,
    )
    assert res_scale.effective_rank == 2
    assert res_scale.is_identifiable is False
    assert any("Rank-deficient" in w for w in res_scale.warnings)


def test_transient_data_improves_kh_identifiability_over_late_steady_data() -> None:
    """Transient observations break h/k coupling and outperform near-steady observations."""
    spec = ThermalProblemSpec(t_max_s=200.0, h_cool_W_per_m2K=0.0)
    y_pts = np.linspace(0.001, spec.Ly_m, 5)

    # Late near-steady window (t in [160, 200] s): approaches uniform T_gas
    t_late_grid, y_late_grid = np.meshgrid(np.linspace(160.0, 200.0, 4), y_pts, indexing="ij")
    x_late = np.full(t_late_grid.size, 0.01, dtype=np.float64)
    res_late = analyze_identifiability(
        analytical_robin_slab_temperature,
        x_late,
        y_late_grid.ravel(),
        t_late_grid.ravel(),
        spec,
        param_names=("k_W_per_mK", "h_top_W_per_m2K"),
        noise_std_K=1.0,
    )

    # Transient heating window (t in [0.5, 20] s): diffusion and boundary Biot separate k and h
    t_trans_grid, y_trans_grid = np.meshgrid(
        np.array([0.5, 2.0, 6.0, 20.0]), y_pts, indexing="ij"
    )
    x_trans = np.full(t_trans_grid.size, 0.01, dtype=np.float64)
    res_trans = analyze_identifiability(
        analytical_robin_slab_temperature,
        x_trans,
        y_trans_grid.ravel(),
        t_trans_grid.ravel(),
        spec,
        param_names=("k_W_per_mK", "h_top_W_per_m2K"),
        noise_std_K=1.0,
    )

    assert res_trans.effective_rank == 2
    assert res_trans.is_identifiable is True
    assert res_trans.condition_number < res_late.condition_number
    assert res_late.correlation_matrix is not None and res_trans.correlation_matrix is not None
    assert abs(res_trans.correlation_matrix[0, 1]) < abs(res_late.correlation_matrix[0, 1])
    assert res_trans.crlb_std["k_W_per_mK"] < res_late.crlb_std["k_W_per_mK"]
    assert res_trans.crlb_std["h_top_W_per_m2K"] < res_late.crlb_std["h_top_W_per_m2K"]


def test_estimate_parameters_nls_recovers_k_and_h_with_crlb_bounds() -> None:
    """Estimate (k, h_top) from noisy synthetic observations and compare with CRLB."""
    true_spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    y_grid, t_grid = np.meshgrid(
        np.array([0.001, 0.003, 0.006, 0.0085, 0.010]),
        np.array([0.5, 1.5, 4.0, 8.0, 14.0, 20.0]),
        indexing="ij",
    )
    y_obs = y_grid.ravel()
    t_obs = t_grid.ravel()
    x_obs = np.full_like(y_obs, 0.01)

    rng = np.random.default_rng(42)
    sigma = 1.0
    T_clean = analytical_robin_slab_temperature(x_obs, y_obs, t_obs, true_spec)
    T_noisy = T_clean + rng.normal(0.0, sigma, size=T_clean.size)

    obs = ObservationData(
        x_m=x_obs,
        y_m=y_obs,
        t_s=t_obs,
        temperature_K=T_noisy,
        noise_std_K=sigma,
    )
    init_spec = ThermalProblemSpec(k_W_per_mK=12.0, h_top_W_per_m2K=1500.0)
    out = estimate_parameters_nls(
        analytical_robin_slab_temperature,
        obs,
        init_spec,
        param_names=("k_W_per_mK", "h_top_W_per_m2K"),
    )

    assert out.converged is True
    assert out.units["k_W_per_mK"] == PARAM_UNITS["k_W_per_mK"]
    assert out.units["h_top_W_per_m2K"] == PARAM_UNITS["h_top_W_per_m2K"]
    assert out.residual_rms_K < 2.0 * sigma
    assert out.estimates["k_W_per_mK"] == pytest.approx(20.0, rel=0.05)
    assert out.estimates["h_top_W_per_m2K"] == pytest.approx(1000.0, rel=0.05)

    # Estimation errors should stay within a 4-sigma CRLB envelope for this well-conditioned case.
    assert abs(out.estimates["k_W_per_mK"] - 20.0) <= 4.0 * out.uncertainties["k_W_per_mK"]
    assert abs(out.estimates["h_top_W_per_m2K"] - 1000.0) <= (
        4.0 * out.uncertainties["h_top_W_per_m2K"]
    )
    sens_dict = out.identifiability.to_sensitivity_dict()
    assert sens_dict["observation_count"] == T_clean.size
    assert math.isfinite(sens_dict["fisher_condition_number"])


def test_validation_rejects_invalid_inputs() -> None:
    """Verify clear ValueError messages for invalid parameters, noise, or coordinates."""
    spec = ThermalProblemSpec()
    x = np.array([0.01, 0.01])
    y = np.array([0.002, 0.008])
    t = np.array([1.0, 5.0])

    with pytest.raises(ValueError, match="Unsupported parameter"):
        analyze_identifiability(_linear_forward, x, y, t, spec, param_names=("unknown_param",))

    with pytest.raises(ValueError, match="duplicates"):
        analyze_identifiability(
            _linear_forward, x, y, t, spec, param_names=("k_W_per_mK", "k_W_per_mK")
        )

    with pytest.raises(ValueError, match="noise_std_K"):
        analyze_identifiability(_linear_forward, x, y, t, spec, noise_std_K=-0.5)

    with pytest.raises(ValueError, match="x_m must lie within"):
        analyze_identifiability(_linear_forward, np.array([0.05, 0.01]), y, t, spec)

    with pytest.raises(ValueError, match="strictly positive in Kelvin"):
        ObservationData(x_m=x, y_m=y, t_s=t, temperature_K=np.array([300.0, -5.0]))


def test_fim_eigenvalues_eigenvectors_and_parameter_correlations() -> None:
    """Verify spectral decomposition of raw & normalized FIM and pairwise correlations."""
    spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    y_grid, t_grid = np.meshgrid(
        np.array([0.002, 0.005, 0.008, 0.010]),
        np.array([1.0, 4.0, 10.0, 20.0]),
        indexing="ij",
    )
    y_obs = y_grid.ravel()
    t_obs = t_grid.ravel()
    x_obs = np.full_like(y_obs, 0.01)

    res = analyze_identifiability(
        analytical_robin_slab_temperature,
        x_obs,
        y_obs,
        t_obs,
        spec,
        param_names=("k_W_per_mK", "h_top_W_per_m2K"),
        noise_std_K=1.0,
    )
    # Symmetry and spectral reconstruction F = V diag(lambda) V^T for both raw & normalized FIM
    np.testing.assert_allclose(res.fim, res.fim.T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.normalized_fim, res.normalized_fim.T, rtol=1e-12, atol=1e-12)
    assert np.all(res.raw_eigenvalues >= 0.0)
    assert np.all(res.eigenvalues >= 0.0)
    assert res.min_eigenvalue == pytest.approx(float(res.eigenvalues[0]))
    assert res.max_eigenvalue == pytest.approx(float(res.eigenvalues[-1]))

    recon_norm = (res.eigenvectors * res.eigenvalues[None, :]) @ res.eigenvectors.T
    np.testing.assert_allclose(recon_norm, res.normalized_fim, rtol=1e-10, atol=1e-10)
    recon_raw = (res.raw_eigenvectors * res.raw_eigenvalues[None, :]) @ res.raw_eigenvectors.T
    np.testing.assert_allclose(recon_raw, res.fim, rtol=1e-10, atol=1e-10)

    # Pairwise correlation matrix properties and accessors
    assert res.correlation_matrix is not None
    np.testing.assert_allclose(np.diag(res.correlation_matrix), np.ones(2))
    corr_kh = res.correlation_between("k_W_per_mK", "h_top_W_per_m2K")
    assert corr_kh is not None
    assert -1.0 <= corr_kh <= 1.0
    assert corr_kh == pytest.approx(float(res.correlation_matrix[0, 1]))
    assert res.pairwise_correlations["k_W_per_mK__h_top_W_per_m2K"] == pytest.approx(corr_kh)

    sens_dict = res.to_sensitivity_dict()
    assert len(sens_dict["raw_eigenvalues"]) == 2
    assert len(sens_dict["normalized_eigenvalues"]) == 2
    assert sens_dict["pairwise_correlations"]["k_W_per_mK__h_top_W_per_m2K"] == pytest.approx(
        corr_kh
    )


def test_finite_difference_step_stability_and_zero_boundary_step() -> None:
    """Verify central FD sensitivities converge across step sizes and handle h_top=0."""
    spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    x = np.full(6, 0.01, dtype=np.float64)
    y = np.array([0.002, 0.004, 0.006, 0.008, 0.009, 0.010], dtype=np.float64)
    t = np.array([1.0, 3.0, 6.0, 10.0, 15.0, 20.0], dtype=np.float64)

    s_coarse = compute_sensitivity_matrix(
        analytical_robin_slab_temperature, x, y, t, spec, rel_step=1e-4
    )
    s_fine = compute_sensitivity_matrix(
        analytical_robin_slab_temperature, x, y, t, spec, rel_step=1e-6
    )
    np.testing.assert_allclose(s_coarse.jacobian, s_fine.jacobian, rtol=1e-5, atol=1e-7)

    # Zero convection coefficient triggers one-sided forward difference cleanly
    spec_zero_h = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=0.0, h_cool_W_per_m2K=500.0)
    s_zero = compute_sensitivity_matrix(
        analytical_robin_slab_temperature, x, y, t, spec_zero_h
    )
    assert np.all(np.isfinite(s_zero.jacobian))
    assert np.any(s_zero.jacobian[:, 1] > 0.0)


def test_make_fem_solver_forward_time_interpolation_and_wiring() -> None:
    """Verify make_fem_solver_forward matches Person 1 FEMHeatSolver/FEMSolution API."""

    @dataclass(frozen=True)
    class _MockBoundary:
        bc_type: str
        h_W_per_m2K: float | None = None

    @dataclass(frozen=True)
    class _MockMaterial:
        k_W_per_mK: float
        rho_kg_per_m3: float
        cp_J_per_kgK: float

    @dataclass(frozen=True)
    class _MockConditions:
        h_scale: float
        nominal_heat_source_W_per_m3: float
        top_outer: _MockBoundary
        bottom_cooling: _MockBoundary

    # Stub backend.physics.types locally only if torch prevents importing backend.physics
    import sys
    from types import ModuleType

    bc_enum = SimpleNamespace(ROBIN="robin", NEUMANN="neumann", DIRICHLET="dirichlet")
    fake_pkg = ModuleType("backend.physics.types")
    fake_pkg.BoundaryConditionType = bc_enum  # type: ignore[attr-defined]
    fake_pkg.MaterialProperties = _MockMaterial  # type: ignore[attr-defined]

    class _FakeFEMSolution:
        def __init__(self, k: float, h_top: float) -> None:
            self.t_s = np.array([0.0, 5.0, 10.0], dtype=np.float64)
            self._k = k
            self._h_top = h_top

        def evaluate_at_points(
            self, x_m: np.ndarray, y_m: np.ndarray, time_index: int = -1
        ) -> np.ndarray:
            t_val = float(self.t_s[time_index])
            return 300.0 + t_val * (0.5 * self._k) + 0.02 * (y_m / 0.01) * self._h_top + 10.0 * x_m

    calls: list[tuple[float, float, float]] = []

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
            h_eff = conditions.h_scale * float(conditions.top_outer.h_W_per_m2K or 0.0)
            calls.append((material.k_W_per_mK, h_eff, conditions.h_scale))
            return _FakeFEMSolution(material.k_W_per_mK, h_eff)

    prev_mod = sys.modules.get("backend.physics.types")
    sys.modules["backend.physics.types"] = fake_pkg
    try:
        base_cond = _MockConditions(
            h_scale=2.0,
            nominal_heat_source_W_per_m3=0.0,
            top_outer=_MockBoundary(bc_type="robin", h_W_per_m2K=500.0),
            bottom_cooling=_MockBoundary(bc_type="robin", h_W_per_m2K=500.0),
        )
        fwd = make_fem_solver_forward(_FakeFEMHeatSolver(), object(), base_cond)
        spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
        x = np.array([0.005, 0.005, 0.015, 0.015], dtype=np.float64)
        y = np.array([0.002, 0.008, 0.002, 0.008], dtype=np.float64)
        t = np.array([2.5, 2.5, 7.5, 7.5], dtype=np.float64)

        T_interp = fwd(x, y, t, spec)
        expected_T = 300.0 + t * (0.5 * 20.0) + 0.02 * (y / 0.01) * 1000.0 + 10.0 * x
        np.testing.assert_allclose(T_interp, expected_T, rtol=1e-12, atol=1e-12)

        res = analyze_identifiability(fwd, x, y, t, spec, noise_std_K=1.0)
        # Nominal + central FD perturbations for (k, h_top) => 5 solver calls (+1 from T_interp)
        assert len(calls) == 6
        assert calls[0] == (20.0, 1000.0, 1.0)
        assert res.effective_rank == 2
        assert res.is_identifiable is True
        corr_kh = res.correlation_between("k_W_per_mK", "h_top_W_per_m2K")
        assert corr_kh is not None
        assert abs(corr_kh) < 0.99
    finally:
        if prev_mod is None:
            sys.modules.pop("backend.physics.types", None)
        else:
            sys.modules["backend.physics.types"] = prev_mod


def test_noise_scaling_invariance_and_heteroscedastic_weights() -> None:
    """Verify rank/cond/correlations are invariant to uniform noise scaling, and weights apply."""
    spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0)
    y_grid, t_grid = np.meshgrid(
        np.array([0.002, 0.005, 0.008, 0.010]),
        np.array([1.0, 4.0, 10.0, 20.0]),
        indexing="ij",
    )
    y_obs = y_grid.ravel()
    t_obs = t_grid.ravel()
    x_obs = np.full_like(y_obs, 0.01)

    sens = compute_sensitivity_matrix(analytical_robin_slab_temperature, x_obs, y_obs, t_obs, spec)
    res_unit = compute_fisher_information(sens, noise_std_K=1.0)
    res_huge = compute_fisher_information(sens, noise_std_K=1e8)

    assert res_huge.effective_rank == res_unit.effective_rank == 2
    assert res_huge.condition_number == pytest.approx(res_unit.condition_number, rel=1e-10)
    assert res_huge.correlation_matrix is not None and res_unit.correlation_matrix is not None
    np.testing.assert_allclose(res_huge.correlation_matrix, res_unit.correlation_matrix, rtol=1e-10)
    assert res_huge.crlb_std["k_W_per_mK"] == pytest.approx(
        1e8 * res_unit.crlb_std["k_W_per_mK"], rel=1e-10
    )

    # Heteroscedastic: downweight half the sensors by 10x -> FIM smaller than uniform sigma=1
    sigma_vec = np.where(np.arange(x_obs.size) % 2 == 0, 1.0, 10.0)
    res_het = compute_fisher_information(sens, noise_std_K=sigma_vec)
    assert res_het.crlb_std["k_W_per_mK"] > res_unit.crlb_std["k_W_per_mK"]
    assert res_het.crlb_std["h_top_W_per_m2K"] > res_unit.crlb_std["h_top_W_per_m2K"]


def test_nonzero_domain_origin_and_perturbed_forward_validation() -> None:
    """Verify non-zero [x_min, y_min] bounds and perturbed forward NaN/shape rejection."""
    spec_base = ThermalProblemSpec()
    spec_shifted = ThermalProblemSpec(x_min_m=-0.01, y_min_m=-0.005)
    x = np.array([0.005, 0.015], dtype=np.float64)
    y = np.array([0.002, 0.008], dtype=np.float64)
    t = np.array([2.0, 10.0], dtype=np.float64)

    T_base = analytical_robin_slab_temperature(x, y, t, spec_base)
    T_shifted = analytical_robin_slab_temperature(x - 0.01, y - 0.005, t, spec_shifted)
    np.testing.assert_allclose(T_base, T_shifted, rtol=1e-12, atol=1e-12)

    def _nan_on_perturb(
        xm: np.ndarray, ym: np.ndarray, tm: np.ndarray, cand: ThermalProblemSpec
    ) -> np.ndarray:
        del ym, tm
        if cand.k_W_per_mK != spec_base.k_W_per_mK:
            return np.full_like(xm, np.nan)
        return np.full_like(xm, 350.0)

    with pytest.raises(ValueError, match="finite 1D array"):
        compute_sensitivity_matrix(_nan_on_perturb, x, y, t, spec_base)


def test_alpha_hcool_identifiability_and_aerotwin_batch_engine_adapters() -> None:
    """Verify alpha/h_cool FIM, exact FEM t-bounds check, ObservationBatch, and engine wrapper."""
    import sys
    from types import ModuleType

    spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0, h_cool_W_per_m2K=500.0)
    y_grid, t_grid = np.meshgrid(
        np.array([0.0005, 0.003, 0.006, 0.0095]),
        np.array([1.0, 5.0, 12.0, 20.0]),
        indexing="ij",
    )
    y_obs = y_grid.ravel()
    t_obs = t_grid.ravel()
    x_obs = np.full_like(y_obs, 0.01)

    res_three = analyze_identifiability(
        analytical_robin_slab_temperature,
        x_obs,
        y_obs,
        t_obs,
        spec,
        param_names=("alpha_m2_per_s", "h_top_W_per_m2K", "h_cool_W_per_m2K"),
        noise_std_K=1.0,
    )
    assert res_three.effective_rank == 3
    assert res_three.correlation_matrix is not None
    assert res_three.correlation_matrix.shape == (3, 3)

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
        domain: _MockDomain
        initial_temperature_K: float
        peak_gas_temperature_K: float
        h_scale: float
        nominal_heat_source_W_per_m3: float
        top_outer: _MockBoundary
        bottom_cooling: _MockBoundary

        @property
        def effective_h_top_W_per_m2K(self) -> float | None:
            if self.top_outer.h_W_per_m2K is None:
                return None
            return self.h_scale * self.top_outer.h_W_per_m2K

    bc_enum = SimpleNamespace(ROBIN="robin", NEUMANN="neumann", DIRICHLET="dirichlet")
    fake_pkg = ModuleType("backend.physics.types")
    fake_pkg.BoundaryConditionType = bc_enum  # type: ignore[attr-defined]
    fake_pkg.MaterialProperties = _MockMaterial  # type: ignore[attr-defined]

    class _MockEngine:
        def predict(
            self,
            xm: np.ndarray,
            ym: np.ndarray,
            tm: np.ndarray,
            conditions: _MockConditions,
            material: _MockMaterial,
            *,
            return_gradients: bool = True,
            return_spread: bool = False,
        ) -> SimpleNamespace:
            del return_gradients, return_spread
            cand_spec = ThermalProblemSpec.from_aerotwin_types(conditions, material)
            return SimpleNamespace(
                temperature_K=analytical_robin_slab_temperature(xm, ym, tm, cand_spec)
            )

    prev_mod = sys.modules.get("backend.physics.types")
    sys.modules["backend.physics.types"] = fake_pkg
    try:
        cond = _MockConditions(
            domain=_MockDomain(),
            initial_temperature_K=300.0,
            peak_gas_temperature_K=1400.0,
            h_scale=1.0,
            nominal_heat_source_W_per_m3=0.0,
            top_outer=_MockBoundary(bc_type="robin", h_W_per_m2K=1000.0, T_inf_K=1400.0),
            bottom_cooling=_MockBoundary(bc_type="robin", h_W_per_m2K=500.0, T_inf_K=300.0),
        )
        mat = _MockMaterial(k_W_per_mK=20.0, rho_kg_per_m3=8200.0, cp_J_per_kgK=500.0)
        batch = SimpleNamespace(
            x_m=x_obs,
            y_m=y_obs,
            t_s=t_obs,
            temperature_K=analytical_robin_slab_temperature(x_obs, y_obs, t_obs, spec),
            conditions=cond,
            known_material=mat,
            noise_std_K=1.0,
        )
        eng_fwd = make_scientific_engine_forward(_MockEngine(), cond)
        res_batch = analyze_observation_batch(eng_fwd, batch)
        assert res_batch.effective_rank == 2
        assert res_batch.is_identifiable is True

        # Verify FEM forward adapter rejects timestamps outside FEMSolution.t_s
        short_sol = SimpleNamespace(
            t_s=np.array([0.0, 5.0], dtype=np.float64),
            evaluate_at_points=lambda xm, ym, time_index=-1: np.full_like(xm, 300.0),
        )
        short_solver = SimpleNamespace(solve=lambda *args, **kwargs: short_sol)
        bad_fem_fwd = make_fem_solver_forward(short_solver, object(), cond)
        with pytest.raises(ValueError, match="FEMSolution.t_s"):
            bad_fem_fwd(x_obs[:2], y_obs[:2], np.array([1.0, 10.0]), spec)
    finally:
        if prev_mod is None:
            sys.modules.pop("backend.physics.types", None)
        else:
            sys.modules["backend.physics.types"] = prev_mod


def test_alpha_fd_chain_rule_and_single_and_zero_fim_edge_cases() -> None:
    """Verify small-scale alpha FD matches exact chain rule and handles 1D/zero FIMs."""
    spec = ThermalProblemSpec(k_W_per_mK=20.0, rho_kg_per_m3=8200.0, cp_J_per_kgK=500.0)
    x = np.full(4, 0.01, dtype=np.float64)
    y = np.array([0.002, 0.004, 0.006, 0.008], dtype=np.float64)
    t = np.array([1.0, 4.0, 10.0, 18.0], dtype=np.float64)

    # For pure diffusivity, dT/dalpha must equal (rho * cp) * dT/dk with <1e-5 relative error
    s_k = compute_sensitivity_matrix(
        _pure_diffusivity_forward, x, y, t, spec, param_names=("k_W_per_mK",)
    )
    s_alpha = compute_sensitivity_matrix(
        _pure_diffusivity_forward, x, y, t, spec, param_names=("alpha_m2_per_s",)
    )
    np.testing.assert_allclose(
        s_alpha.jacobian[:, 0],
        spec.rho_cp_J_per_m3K * s_k.jacobian[:, 0],
        rtol=1e-6,
        atol=1e-4,
    )
    np.testing.assert_allclose(s_alpha.normalized_jacobian, s_k.normalized_jacobian, rtol=1e-6)

    # 1x1 identifiable FIM
    res_1d = compute_fisher_information(s_k, noise_std_K=1.0)
    assert res_1d.effective_rank == 1
    assert res_1d.condition_number == pytest.approx(1.0)
    assert res_1d.correlation_matrix is not None
    assert res_1d.correlation_matrix.shape == (1, 1)
    assert res_1d.correlation_matrix[0, 0] == pytest.approx(1.0)
    assert res_1d.pairwise_correlations == {}
    assert res_1d.is_identifiable is True

    # Zero-sensitivity edge case at t == 0 (T = T0 independent of k and h)
    t_zero = np.zeros(4, dtype=np.float64)
    res_zero = analyze_identifiability(
        analytical_robin_slab_temperature,
        x,
        y,
        t_zero,
        spec,
        param_names=("k_W_per_mK", "h_top_W_per_m2K"),
        noise_std_K=1.0,
    )
    assert res_zero.effective_rank == 0
    assert math.isinf(res_zero.condition_number)
    assert res_zero.crlb_covariance is None
    assert res_zero.correlation_matrix is None
    assert res_zero.is_identifiable is False


def test_kh_fd_sensitivities_match_exact_steady_robin_derivatives() -> None:
    """Verify FD sensitivities dT/dk and dT/dh_top match exact steady-state calculus."""
    spec = ThermalProblemSpec(
        t_max_s=2000.0,
        k_W_per_mK=20.0,
        h_top_W_per_m2K=1000.0,
        h_cool_W_per_m2K=500.0,
    )
    y = np.array([0.0, 0.0025, 0.005, 0.0075, 0.01], dtype=np.float64)
    x = np.full_like(y, 0.01)
    t = np.full_like(y, 2000.0)

    sens = compute_sensitivity_matrix(
        analytical_robin_slab_temperature,
        x,
        y,
        t,
        spec,
        param_names=("k_W_per_mK", "h_top_W_per_m2K"),
    )

    # Exact steady thermal-resistance solution T_ss(y) = T_cool + (T_gas - T_cool) * N / R_tot
    dT = spec.T_gas_K - spec.T_cool_K
    N = (1.0 / spec.h_cool_W_per_m2K) + (y / spec.k_W_per_mK)
    R_tot = (1.0 / spec.h_cool_W_per_m2K) + (spec.Ly_m / spec.k_W_per_mK) + (
        1.0 / spec.h_top_W_per_m2K
    )
    T_ss_exact = spec.T_cool_K + dT * (N / R_tot)
    np.testing.assert_allclose(sens.nominal_temperature_K, T_ss_exact, rtol=1e-10, atol=1e-10)

    dN_dk = -y / (spec.k_W_per_mK**2)
    dR_dk = -spec.Ly_m / (spec.k_W_per_mK**2)
    exact_dT_dk = dT * (dN_dk * R_tot - N * dR_dk) / (R_tot**2)

    dR_dh_top = -1.0 / (spec.h_top_W_per_m2K**2)
    exact_dT_dh_top = dT * (-N * dR_dh_top) / (R_tot**2)

    np.testing.assert_allclose(sens.jacobian[:, 0], exact_dT_dk, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(sens.jacobian[:, 1], exact_dT_dh_top, rtol=1e-7, atol=1e-8)

    # Also verify estimate_parameters_nls rejects non-positive initial guess cleanly
    obs = ObservationData(x_m=x, y_m=y, t_s=t, temperature_K=T_ss_exact, noise_std_K=1.0)
    with pytest.raises(ValueError, match="strictly positive"):
        estimate_parameters_nls(
            analytical_robin_slab_temperature,
            obs,
            ThermalProblemSpec(t_max_s=2000.0, h_top_W_per_m2K=0.0),
        )
