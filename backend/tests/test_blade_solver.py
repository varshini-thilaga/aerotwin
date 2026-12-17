"""Tests for Day 6 multiply-connected blade-section FEM solver and convergence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.inference import SchemaVersionError, ValidationError
from backend.numerical import (
    BoundaryConditionSet,
    FEMHeatSolver,
    FEMRunConfig,
    create_synthetic_holed_mesh_fixture,
    is_cooling_boundary_tag,
    is_outer_boundary_tag,
    load_blade_mesh_npz,
    run_blade_mesh_convergence,
    run_blade_timestep_convergence,
    save_blade_mesh_npz,
)
from backend.physics import MaterialProperties, ThermalConditions


def test_blade_npz_round_trip_preserves_node_order_and_tags(tmp_path: Path) -> None:
    """Verify Person 3 .npz schema round-trip keeps exact node order and boundary tags."""
    _, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=0.0014)
    npz_file = save_blade_mesh_npz(mesh_data, tmp_path / "fixture_blade.npz")
    loaded_mesh, loaded_data = load_blade_mesh_npz(npz_file, is_synthetic_fixture=True)

    # Node order must match raw nodes array (float32 -> float64 cast)
    np.testing.assert_allclose(loaded_mesh.p, loaded_data.nodes.T, rtol=0.0, atol=0.0)
    assert loaded_data.schema_version == "1.0"
    assert loaded_data.triangles.shape[1] == 3
    assert set(loaded_mesh.boundaries.keys()) == {
        "pressure_side",
        "suction_side",
        "leading_edge",
        "trailing_edge",
        "hole_0",
        "hole_1",
    }
    for name in ("pressure_side", "suction_side", "leading_edge", "trailing_edge"):
        assert is_outer_boundary_tag(name)
        assert not is_cooling_boundary_tag(name)
    for name in ("hole_0", "hole_1"):
        assert is_cooling_boundary_tag(name)
        assert not is_outer_boundary_tag(name)


def test_outer_vs_cooling_hole_convection_and_energy_balance() -> None:
    """Verify outer gas heating vs cooling-hole cooling and exact discrete energy balance."""
    mesh, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=0.0012)
    mat = MaterialProperties()
    cond_base = ThermalConditions(h_scale=1.0)
    cond_high_h = ThermalConditions(h_scale=2.0)

    bc_base = BoundaryConditionSet.from_thermal_conditions(cond_base, mesh)
    assert bc_base.boundaries["pressure_side"] == cond_base.top_outer
    assert bc_base.boundaries["hole_0"] == cond_base.bottom_cooling
    assert bc_base.boundaries["hole_1"] == cond_base.bottom_cooling

    solver = FEMHeatSolver()
    sol_base = solver.solve(mesh, mat, cond_base, run_config=FEMRunConfig(dt_s=0.5, t_max_s=20.0))
    sol_high = solver.solve(mesh, mat, cond_high_h, run_config=FEMRunConfig(dt_s=0.5, t_max_s=20.0))

    assert sol_base.temperature_K.shape == (41, mesh_data.nodes.shape[0])
    assert sol_base.temperature_K.dtype == np.float64
    assert np.all(np.isfinite(sol_base.temperature_K))
    np.testing.assert_allclose(sol_base.temperature_K[0], 300.0)

    # Higher outer convection scaling h_scale=2.0 produces higher peak & mean final temperature
    assert np.max(sol_high.temperature_K[-1]) > np.max(sol_base.temperature_K[-1])
    assert np.mean(sol_high.temperature_K[-1]) > np.mean(sol_base.temperature_K[-1])

    # Cooling holes stay cooler than outer surface
    hole_nodes = np.unique(
        mesh_data.boundary_edges[
            np.isin(
                mesh_data.boundary_tags,
                [i for i, n in enumerate(mesh_data.tag_names) if n.startswith("hole_")],
            )
        ]
    )
    outer_nodes = np.unique(
        mesh_data.boundary_edges[
            np.isin(
                mesh_data.boundary_tags,
                [i for i, n in enumerate(mesh_data.tag_names) if is_outer_boundary_tag(n)],
            )
        ]
    )
    assert np.mean(sol_base.temperature_K[-1, hole_nodes]) < np.mean(
        sol_base.temperature_K[-1, outer_nodes]
    )
    assert sol_base.energy_balance is not None
    assert sol_base.energy_balance.relative_residual < 1e-11


def test_blade_mesh_and_timestep_convergence() -> None:
    """Verify monotonic mesh and time-step convergence on multiply-connected domain."""
    cond = ThermalConditions()
    mat = MaterialProperties()
    mesh_rows, sols = run_blade_mesh_convergence(
        conditions=cond,
        material=mat,
        h_targets_m=(0.0018, 0.0011, 0.0007, 0.00045),
        dt_s=0.5,
        t_max_s=20.0,
    )
    rmse_list = [r["vs_reference_metrics"]["rmse_K"] for r in mesh_rows[:-1]]
    assert rmse_list[2] < rmse_list[1] < rmse_list[0]
    for row in mesh_rows:
        assert row["energy_relative_residual"] < 1e-11

    dt_rows = run_blade_timestep_convergence(
        mesh=sols[1][0].mesh,
        conditions=cond,
        material=mat,
        dts_s=(1.0, 0.5, 0.25, 0.05),
        t_max_s=20.0,
    )
    dt_rmses = [r["vs_finest_dt_metrics"]["rmse_K"] for r in dt_rows[:-1]]
    assert dt_rmses[2] < dt_rmses[1] < dt_rmses[0]


def test_invalid_blade_npz_and_parameters(tmp_path: Path) -> None:
    """Verify strict rejection of malformed .npz meshes, missing tags, and NaN coordinates."""
    _, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=0.0016)

    # Missing required key
    bad_missing = tmp_path / "missing_keys.npz"
    np.savez(bad_missing, nodes=mesh_data.nodes)
    with pytest.raises(ValidationError):
        load_blade_mesh_npz(bad_missing)

    # Incompatible schema version
    bad_schema = tmp_path / "bad_schema.npz"
    save_blade_mesh_npz(mesh_data, bad_schema)
    with np.load(bad_schema, allow_pickle=False) as d:
        payload = {k: d[k] for k in d.files}
    payload["schema_version"] = np.asarray("2.0")
    np.savez(bad_schema, **payload)
    with pytest.raises(SchemaVersionError):
        load_blade_mesh_npz(bad_schema)

    # Untagged boundary edges (drop one boundary edge)
    bad_edges = tmp_path / "missing_edge.npz"
    payload["schema_version"] = np.asarray("1.0")
    payload["boundary_edges"] = payload["boundary_edges"][:-1]
    payload["boundary_tags"] = payload["boundary_tags"][:-1]
    np.savez(bad_edges, **payload)
    with pytest.raises(ValidationError):
        load_blade_mesh_npz(bad_edges)

    # NaN node coordinate
    bad_nan = tmp_path / "nan_nodes.npz"
    save_blade_mesh_npz(mesh_data, bad_nan)
    with np.load(bad_nan, allow_pickle=False) as d:
        nan_payload = {k: d[k] for k in d.files}
    nan_nodes = nan_payload["nodes"].copy()
    nan_nodes[0, 0] = np.nan
    nan_payload["nodes"] = nan_nodes
    np.savez(bad_nan, **nan_payload)
    with pytest.raises(ValidationError):
        load_blade_mesh_npz(bad_nan)
