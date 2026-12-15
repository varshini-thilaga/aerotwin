"""Tests for FEM boundary condition assembly and sign conventions."""

from __future__ import annotations

import numpy as np
import pytest
import skfem as sf

from backend.inference.errors import ConfigurationError, ValidationError
from backend.numerical import (
    BoundaryConditionSet,
    RectangularMeshSpec,
    assemble_boundary_contributions,
    create_rectangular_mesh,
)
from backend.physics import (
    BoundaryConditionType,
    BoundarySpec,
    ThermalConditions,
)


def test_robin_matrix_and_forcing_integrals() -> None:
    """Verify assembled Robin matrix H and forcing F_bc integrate boundary measures exactly."""
    spec = RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=11, ny=6)
    mesh = create_rectangular_mesh(spec)
    basis = sf.Basis(mesh, sf.ElementTriP1())
    cond = ThermalConditions(h_scale=1.5)
    bc_set = BoundaryConditionSet.from_thermal_conditions(cond, mesh)

    res_t0 = assemble_boundary_contributions(mesh, basis, bc_set, t_s=0.0)
    res_t20 = assemble_boundary_contributions(mesh, basis, bc_set, t_s=20.0)

    # Top: h_eff = 1000 * 1.5 = 1500 on Lx = 0.02 => 30.0 W/(m*K)
    # Bottom: h_c = 500 on Lx = 0.02 => 10.0 W/(m*K)
    expected_h_integral = (1500.0 + 500.0) * spec.Lx_m
    assert res_t0.H_matrix.shape == (basis.N, basis.N)
    assert float(res_t0.H_matrix.sum()) == pytest.approx(expected_h_integral, rel=1e-12)

    # Symmetry check on H
    diff_sym = res_t0.H_matrix - res_t0.H_matrix.T
    assert float(np.max(np.abs(diff_sym.toarray()))) < 1e-13

    # At t = 0: T_gas(0) = 300 K, T_cool = 300 K => F_bc sum = (30 + 10) * 300 = 12000
    assert float(np.sum(res_t0.forcing_vector)) == pytest.approx(
        expected_h_integral * 300.0, rel=1e-12
    )
    # At t = 20 s: T_gas(20) = 1400 K, T_cool = 300 K => F_bc sum = 30*1400 + 10*300 = 45000
    assert float(np.sum(res_t20.forcing_vector)) == pytest.approx(
        30.0 * 1400.0 + 10.0 * 300.0, rel=1e-12
    )


def test_neumann_flux_sign_and_spatially_varying_hg() -> None:
    """Verify outward Neumann flux enters RHS negatively and spatially varying h_g works."""
    spec = RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=9, ny=5)
    mesh = create_rectangular_mesh(spec)
    basis = sf.Basis(mesh, sf.ElementTriP1())

    q_out_right = 2500.0  # W/m^2 leaving across y-length 0.01 m => -25.0 W/m on RHS
    cond = ThermalConditions(
        h_scale=1.0,
        right_wall=BoundarySpec(bc_type=BoundaryConditionType.NEUMANN, q_out_W_per_m2=q_out_right),
    )
    bc_set = BoundaryConditionSet.from_thermal_conditions(
        cond,
        mesh,
        h_g_profile=lambda x, y: 1000.0 * (1.0 + x / spec.Lx_m) + 0.0 * y,
    )
    res = assemble_boundary_contributions(mesh, basis, bc_set, t_s=20.0)

    # Average of 1000*(1 + x/Lx) over [0, Lx] is 1500 => top H sum = 1500*0.02 = 30.0
    # Bottom H sum = 500*0.02 = 10.0
    assert float(res.H_matrix.sum()) == pytest.approx(40.0, rel=1e-12)
    expected_rhs_sum = 30.0 * 1400.0 + 10.0 * 300.0 - q_out_right * spec.Ly_m
    assert float(np.sum(res.forcing_vector)) == pytest.approx(expected_rhs_sum, rel=1e-12)


def test_cooling_hole_name_compatibility_and_errors() -> None:
    """Verify cooling_hole/outer mesh boundary names map cleanly and invalid BCs raise errors."""
    mesh = sf.MeshTri.init_tensor(np.linspace(0, 0.02, 5), np.linspace(0, 0.01, 5)).with_boundaries(
        {
            "outer": lambda x: np.isclose(x[1], 0.01),
            "cooling_hole": lambda x: np.isclose(x[1], 0.0),
            "left": lambda x: np.isclose(x[0], 0.0),
            "right": lambda x: np.isclose(x[0], 0.02),
        }
    )
    cond = ThermalConditions()
    bc_set = BoundaryConditionSet.from_thermal_conditions(cond, mesh)
    assert set(bc_set.boundaries.keys()) == {"outer", "cooling_hole", "left", "right"}

    unmapped_mesh = sf.MeshTri.init_tensor(
        np.linspace(0, 1, 3), np.linspace(0, 1, 3)
    ).with_boundaries({"unknown_wall": lambda x: np.isclose(x[0], 0.0)})
    with pytest.raises(ConfigurationError):
        BoundaryConditionSet.from_thermal_conditions(cond, unmapped_mesh)

    bad_bc_set = BoundaryConditionSet.from_thermal_conditions(
        cond, mesh, h_g_profile=lambda x, y: np.full_like(x, -10.0)
    )
    basis = sf.Basis(mesh, sf.ElementTriP1())
    with pytest.raises(ValidationError):
        assemble_boundary_contributions(mesh, basis, bad_bc_set, t_s=1.0)
