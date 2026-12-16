"""Comprehensive verification tests for the Day 4 rectangular P1 FEM heat solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import skfem as sf

from backend.inference import DummyThermalEngine, FieldGridSpec, ValidationError
from backend.numerical import (
    BoundaryConditionSet,
    FEMHeatSolver,
    FEMRunConfig,
    RectangularMeshSpec,
    analytical_1d_dirichlet_slab,
    compute_error_metrics,
    create_rectangular_mesh,
    run_1d_robin_mesh_convergence,
    run_1d_robin_timestep_convergence,
    run_1d_robin_validation,
    run_2d_mms_spatial_convergence,
    run_default_ramped_benchmark,
    summarize_mesh,
    validate_mesh,
)
from backend.physics import (
    BoundaryConditionType,
    BoundarySpec,
    DomainSpec,
    GaussianHeatSourceSpec,
    MaterialProperties,
    ThermalConditions,
)


def test_mesh_generation_and_matrix_dimensions() -> None:
    """Verify rectangular mesh topology, area, boundary facets, and sparse FEM matrix dims."""
    spec = RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=11, ny=6)
    mesh = create_rectangular_mesh(spec)
    info = summarize_mesh(mesh)
    assert info.n_nodes == 66
    assert info.n_elements == 2 * 10 * 5
    assert info.domain_area_m2 == pytest.approx(0.02 * 0.01, rel=1e-12)
    assert set(info.boundary_facet_counts.keys()) == {"left", "right", "bottom", "top"}

    mat = MaterialProperties()
    cond = ThermalConditions()
    bc_set = BoundaryConditionSet.from_thermal_conditions(cond, mesh)
    mats = FEMHeatSolver.assemble_matrices(mesh, mat, bc_set)

    assert mats.M.shape == (66, 66)
    assert mats.K.shape == (66, 66)
    assert mats.H.shape == (66, 66)
    # Integral of M = rho * cp * area
    expected_m_sum = mat.rho_kg_per_m3 * mat.cp_J_per_kgK * info.domain_area_m2
    assert float(mats.M.sum()) == pytest.approx(expected_m_sum, rel=1e-12)
    # Constant vector lies in nullspace of K => 1^T K 1 == 0
    ones = np.ones(66, dtype=np.float64)
    assert abs(float(ones @ (mats.K @ ones))) < 1e-10


def test_constant_temperature_equilibrium_and_initial_condition() -> None:
    """Verify T0=T_gas=T_cool=300 K stays at 300 K and custom initial fields apply cleanly."""
    spec = RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=13, ny=7)
    mesh = create_rectangular_mesh(spec)
    mat = MaterialProperties()
    cond = ThermalConditions(
        initial_temperature_K=300.0,
        peak_gas_temperature_K=300.0,
        top_outer=BoundarySpec(
            bc_type=BoundaryConditionType.ROBIN, h_W_per_m2K=1000.0, T_inf_K=300.0
        ),
        bottom_cooling=BoundarySpec(
            bc_type=BoundaryConditionType.ROBIN, h_W_per_m2K=500.0, T_inf_K=300.0
        ),
    )
    sol = FEMHeatSolver().solve(mesh, mat, cond, run_config=FEMRunConfig(dt_s=0.5, t_max_s=10.0))
    assert sol.temperature_K.dtype == np.float64
    assert np.all(np.isfinite(sol.temperature_K))
    np.testing.assert_allclose(sol.temperature_K, 300.0, atol=1e-11)
    assert sol.energy_balance is not None
    # Relative to stored energy (~2.46e5 J/m), residual ~1.3e-9 J/m is float64 machine precision
    assert sol.energy_balance.max_abs_residual_J_per_m < 1e-8

    # Custom spatially varying initial condition T(x, y, 0) = 300 + 100 * (y / Ly)
    sol_ic = FEMHeatSolver().solve(
        mesh,
        mat,
        cond,
        run_config=FEMRunConfig(dt_s=0.5, t_max_s=1.0),
        initial_temperature=lambda x, y: 300.0 + 100.0 * (y / spec.Ly_m) + 0.0 * x,
    )
    expected_ic = 300.0 + 100.0 * (mesh.p[1] / spec.Ly_m)
    np.testing.assert_allclose(sol_ic.temperature_K[0], expected_ic, atol=1e-12)


def test_fem_vs_1d_analytical_robin_and_temporal_convergence() -> None:
    """Verify FEM vs 1D Fourier-series Robin benchmark and Backward Euler O(dt) convergence."""
    mat = MaterialProperties()
    summary = run_1d_robin_validation(
        mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=21, ny=41),
        run_config=FEMRunConfig(dt_s=0.05, t_max_s=20.0, compute_energy_balance=True),
        material=mat,
    )
    overall = summary["overall_metrics"]
    final_m = summary["final_time_metrics"]
    eb = summary["energy_balance"]

    # Tight quantitative gates (no loose tolerances)
    assert overall["mae_K"] < 0.75
    assert overall["rmse_K"] < 1.25
    assert overall["scaled_relative_l2_error"] < 2.5e-3
    assert final_m["max_abs_error_K"] < 0.5
    assert eb["relative_residual"] < 1e-10

    # Temporal refinement study on fine spatial mesh (ny=61) confirms ~O(dt) Backward Euler order
    dts = [0.4, 0.2, 0.1]
    rmses: list[float] = []
    for dt in dts:
        res = run_1d_robin_validation(
            mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=9, ny=61),
            run_config=FEMRunConfig(dt_s=dt, t_max_s=10.0, compute_energy_balance=False),
            material=mat,
        )
        rmses.append(res["final_time_metrics"]["rmse_K"])
    assert rmses[2] < rmses[1] < rmses[0]
    observed_order = math.log2(rmses[0] / rmses[1])
    assert 0.85 <= observed_order <= 1.25


def test_fem_vs_1d_analytical_dirichlet_and_energy_balance_with_source() -> None:
    """Verify Dirichlet BCs against 1D Dirichlet slab and energy balance with source."""
    spec = RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=11, ny=41)
    mesh = create_rectangular_mesh(spec)
    mat = MaterialProperties()
    cond_dir = ThermalConditions(
        initial_temperature_K=300.0,
        peak_gas_temperature_K=1400.0,
        domain=DomainSpec(Lx_m=spec.Lx_m, Ly_m=spec.Ly_m, t_max_s=10.0),
        top_outer=BoundarySpec(bc_type=BoundaryConditionType.DIRICHLET, temperature_K=1400.0),
        bottom_cooling=BoundarySpec(bc_type=BoundaryConditionType.NEUMANN, q_out_W_per_m2=0.0),
    )
    sol = FEMHeatSolver().solve(
        mesh, mat, cond_dir, run_config=FEMRunConfig(dt_s=0.05, t_max_s=10.0)
    )
    unique_y, inv = np.unique(mesh.p[1], return_inverse=True)
    ana = analytical_1d_dirichlet_slab(
        unique_y,
        sol.t_s,
        Ly_m=spec.Ly_m,
        alpha_m2_per_s=mat.alpha_m2_per_s,
        T_init_K=300.0,
        T_surface_K=1400.0,
    )[:, inv]
    metrics = compute_error_metrics(sol.temperature_K[-1], ana[-1], T_offset_K=300.0)
    assert metrics.scaled_relative_l2_error < 2e-3
    assert sol.energy_balance is not None
    assert sol.energy_balance.relative_residual < 1e-10

    # Active Gaussian heat source with default ramped Robin conditions
    cond_default = ThermalConditions()
    gauss = GaussianHeatSourceSpec(enabled=True, peak_Q_W_per_m3=5e6)
    sol_q = FEMHeatSolver().solve(
        mesh,
        mat,
        cond_default,
        run_config=FEMRunConfig(dt_s=0.25, t_max_s=10.0),
        gaussian_source=gauss,
    )
    assert sol_q.energy_balance is not None
    assert sol_q.energy_balance.cumulative_heat_generated_J_per_m[-1] > 0.0
    assert sol_q.energy_balance.relative_residual < 1e-10


def test_point_interpolation_and_m1_interface_compatibility() -> None:
    """Verify FEMSolution interpolates onto M1 FieldGridSpec and works with analyze_thermal."""
    spec = RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=17, ny=11)
    mesh = create_rectangular_mesh(spec)
    mat = MaterialProperties()
    cond = ThermalConditions()
    sol = FEMHeatSolver().solve(mesh, mat, cond, run_config=FEMRunConfig(dt_s=1.0, t_max_s=20.0))

    grid = FieldGridSpec(
        x_m=np.linspace(0.0, spec.Lx_m, 9),
        y_m=np.linspace(0.0, spec.Ly_m, 6),
        t_s=np.array([0.0, 10.0, 20.0]),
        domain=cond.domain,
    )
    X, Y = np.meshgrid(grid.x_m, grid.y_m, indexing="xy")
    T_grid = np.stack(
        [sol.evaluate_at_points(X, Y, time_index=idx) for idx in (0, 10, 20)],
        axis=0,
    )
    assert T_grid.shape == (3, 6, 9)
    # Compatible with DummyThermalEngine.analyze_thermal output structure
    engine = DummyThermalEngine()
    dummy_field = engine.predict_field(grid, cond, mat)
    assert dummy_field.temperature_K.shape == T_grid.shape


def test_invalid_mesh_and_solver_parameters() -> None:
    """Verify invalid mesh specs, degenerate triangles, and bad run configs raise errors."""
    with pytest.raises(ValidationError):
        RectangularMeshSpec(Lx_m=0.0, Ly_m=0.01, nx=5, ny=5)

    with pytest.raises(ValidationError):
        RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=1, ny=5)

    with pytest.raises(ValidationError):
        FEMRunConfig(dt_s=-0.1)

    with pytest.raises(ValidationError):
        MaterialProperties(k_W_per_mK=-20.0)

    # Zero-area degenerate triangle mesh
    bad_mesh = sf.MeshTri(
        np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        np.array([[0], [1], [2]], dtype=np.intp),
    ).with_boundaries({"all": lambda x: x[0] >= 0.0})
    with pytest.raises(ValidationError):
        validate_mesh(bad_mesh)


def test_2d_mms_spatial_second_order_convergence() -> None:
    """Verify P1 Galerkin FEM achieves O(h^2) spatial convergence on 2D Robin+Neumann MMS."""
    rows = run_2d_mms_spatial_convergence(
        resolutions=((11, 6), (21, 11), (41, 21)),
        dt_s=0.1,
        t_max_s=2.0,
    )
    assert rows[1]["observed_l2_spatial_order"] == pytest.approx(2.0, abs=0.08)
    assert rows[2]["observed_l2_spatial_order"] == pytest.approx(2.0, abs=0.05)
    for row in rows:
        assert row["energy_relative_residual"] < 1e-12


def test_1d_mesh_and_timestep_convergence_studies() -> None:
    """Verify monotonic mesh error reduction and O(dt) Backward Euler temporal order."""
    mesh_rows = run_1d_robin_mesh_convergence(
        resolutions=((11, 11), (21, 21), (41, 41)),
        dt_s=0.05,
        t_max_s=10.0,
    )
    assert (
        mesh_rows[2]["overall_rmse_K"]
        < mesh_rows[1]["overall_rmse_K"]
        < mesh_rows[0]["overall_rmse_K"]
    )
    assert mesh_rows[2]["final_max_abs_error_K"] < mesh_rows[1]["final_max_abs_error_K"]

    dt_rows = run_1d_robin_timestep_convergence(
        dts_s=(0.4, 0.2, 0.1),
        mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=9, ny=61),
        t_max_s=10.0,
    )
    assert 0.85 <= dt_rows[1]["observed_temporal_order"] <= 1.10
    assert 0.85 <= dt_rows[2]["observed_temporal_order"] <= 1.10


def test_default_ramped_benchmark_and_variable_k_neumann_energy_balance() -> None:
    """Verify default YAML ramped case and energy conservation with k(x,y) and q_out != 0."""
    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "experiments"
        / "configurations"
        / "default_thermal.yaml"
    )
    sol, summary = run_default_ramped_benchmark(
        config_path=cfg_path,
        mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=21, ny=21),
        run_config=FEMRunConfig(dt_s=0.2, t_max_s=20.0),
    )
    assert np.all(np.isfinite(sol.temperature_K))
    assert summary["final_temp_max_K"] > summary["final_temp_min_K"] > 300.0
    assert summary["energy_balance"]["relative_residual"] < 1e-10

    # Spatially varying conductivity + non-zero outward Neumann flux
    spec = RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=13, ny=7)
    mesh = create_rectangular_mesh(spec)
    mat = MaterialProperties()
    cond_neu = ThermalConditions(
        right_wall=BoundarySpec(bc_type=BoundaryConditionType.NEUMANN, q_out_W_per_m2=2000.0),
    )
    sol_var = FEMHeatSolver().solve(
        mesh,
        mat,
        cond_neu,
        run_config=FEMRunConfig(dt_s=0.5, t_max_s=10.0),
        k_fn=lambda x, y: mat.k_W_per_mK * (1.0 + 0.5 * x / spec.Lx_m) + 0.0 * y,
    )
    assert sol_var.energy_balance is not None
    assert sol_var.energy_balance.cumulative_conductive_loss_J_per_m[-1] > 0.0
    assert sol_var.energy_balance.relative_residual < 1e-10
