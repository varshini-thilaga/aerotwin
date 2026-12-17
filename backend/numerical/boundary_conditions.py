"""Boundary condition mapping and weak-form assembly for 2D transient heat FEM."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import skfem as sf
from numpy.typing import NDArray

from backend.inference.errors import ConfigurationError, ValidationError
from backend.numerical.mesh_utils import (
    OUTER_BOUNDARY_TAGS,
    is_cooling_boundary_tag,
    is_outer_boundary_tag,
)
from backend.physics.types import BoundaryConditionType, BoundarySpec, ThermalConditions

SpatialProfileFn = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True)
class BoundaryConditionSet:
    """Mapping from mesh boundary names to physical boundary specifications."""

    boundaries: dict[str, BoundarySpec]
    h_scale_targets: frozenset[str] = OUTER_BOUNDARY_TAGS
    h_scale: float = 1.0
    h_g_profile: SpatialProfileFn | None = None

    def __post_init__(self) -> None:
        if not self.boundaries:
            raise ValidationError("BoundaryConditionSet requires at least one boundary")
        if self.h_scale <= 0.0 or not np.isfinite(self.h_scale):
            raise ValidationError(f"h_scale must be finite and positive, got {self.h_scale}")

    @classmethod
    def from_thermal_conditions(
        cls,
        conditions: ThermalConditions,
        mesh: sf.MeshTri,
        *,
        extra_boundaries: Mapping[str, BoundarySpec] | None = None,
        h_g_profile: SpatialProfileFn | None = None,
    ) -> BoundaryConditionSet:
        """Build boundary mapping matching rectangular or turbine-blade cooling-hole tags."""
        overrides = dict(extra_boundaries) if extra_boundaries else {}
        active: dict[str, BoundarySpec] = {}
        missing: list[str] = []

        for name in sorted(mesh.boundaries.keys()):
            if name in overrides:
                active[name] = overrides[name]
            elif is_outer_boundary_tag(name):
                active[name] = conditions.top_outer
            elif is_cooling_boundary_tag(name):
                active[name] = conditions.bottom_cooling
            elif name == "left":
                active[name] = conditions.left_wall
            elif name == "right":
                active[name] = conditions.right_wall
            else:
                missing.append(name)

        if missing:
            raise ConfigurationError(f"Mesh boundaries {missing} have no assigned BoundarySpec")
        return cls(
            boundaries=active,
            h_scale=float(conditions.h_scale),
            h_g_profile=h_g_profile,
        )


@dataclass(frozen=True)
class BoundaryAssemblyResult:
    """Assembled weak-form boundary matrix H, boundary forcing vector F_bc, and Dirichlet DOFs."""

    H_matrix: sp.csr_matrix
    forcing_vector: NDArray[np.float64]
    dirichlet_dofs: NDArray[np.intp]
    dirichlet_values: NDArray[np.float64]
    boundary_metadata: dict[str, Any]


def _assemble_spatial_robin_matrix(
    fb: sf.FacetBasis,
    profile: SpatialProfileFn,
    scale: float,
) -> sp.csr_matrix:
    @sf.BilinearForm
    def _robin_form(u: Any, v: Any, w: Any) -> Any:
        h_vals = np.asarray(profile(w.x[0], w.x[1]), dtype=np.float64) * scale
        if np.any(h_vals < 0.0) or not np.all(np.isfinite(h_vals)):
            raise ValidationError("Spatially varying h_g must be finite and non-negative")
        return h_vals * u * v

    return _robin_form.assemble(fb).tocsr()


def _assemble_spatial_robin_rhs(
    fb: sf.FacetBasis,
    profile: SpatialProfileFn,
    scale: float,
    T_inf: float,
) -> NDArray[np.float64]:
    @sf.LinearForm
    def _robin_rhs(v: Any, w: Any) -> Any:
        h_vals = np.asarray(profile(w.x[0], w.x[1]), dtype=np.float64) * scale
        return h_vals * T_inf * v

    return np.asarray(_robin_rhs.assemble(fb), dtype=np.float64)


def assemble_robin_matrix(
    mesh: sf.MeshTri,
    basis: sf.Basis,
    bc_set: BoundaryConditionSet,
) -> sp.csr_matrix:
    """Assemble global sparse boundary convection matrix H = sum int_Gamma h_eff phi_i phi_j dG."""
    n_dofs = basis.N
    H_total = sp.csr_matrix((n_dofs, n_dofs), dtype=np.float64)

    for name, spec in bc_set.boundaries.items():
        if spec.bc_type != BoundaryConditionType.ROBIN:
            continue
        if name not in mesh.boundaries:
            raise ConfigurationError(f"Boundary {name!r} not found in mesh")
        facets = mesh.boundaries[name]
        if len(facets) == 0:
            continue

        assert spec.h_W_per_m2K is not None
        scale = bc_set.h_scale if name in bc_set.h_scale_targets else 1.0
        fb = sf.FacetBasis(mesh, basis.elem, facets=facets)

        if name in bc_set.h_scale_targets and bc_set.h_g_profile is not None:
            H_total = H_total + _assemble_spatial_robin_matrix(fb, bc_set.h_g_profile, scale)
        else:
            h_eff = float(spec.h_W_per_m2K) * scale
            H_total = H_total + sf.BilinearForm(lambda u, v, w, _h=h_eff: _h * u * v).assemble(fb)

    return H_total.tocsr()


def assemble_boundary_forcing_components(
    mesh: sf.MeshTri,
    basis: sf.Basis,
    bc_set: BoundaryConditionSet,
    t_s: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.intp],
    NDArray[np.float64],
]:
    """Assemble separate Robin and Neumann forcing vectors plus Dirichlet DOFs at time t_s.

    Weak form sign convention (outward normal n):
      - Robin:   -k dT/dn = h_eff (T - T_inf(t))  => +int h_eff T_inf(t) phi_i dG on RHS
      - Neumann: -k dT/dn = q_out                 => -int q_out phi_i dG on RHS
    """
    n_dofs = basis.N
    f_robin = np.zeros(n_dofs, dtype=np.float64)
    f_neumann = np.zeros(n_dofs, dtype=np.float64)
    dir_dofs_list: list[NDArray[np.intp]] = []
    dir_vals_list: list[NDArray[np.float64]] = []

    for name, spec in bc_set.boundaries.items():
        if name not in mesh.boundaries:
            raise ConfigurationError(f"Boundary {name!r} not found in mesh")
        facets = mesh.boundaries[name]
        if len(facets) == 0:
            continue

        if spec.bc_type == BoundaryConditionType.DIRICHLET:
            assert spec.temperature_K is not None
            dofs = basis.get_dofs(facets=facets).flatten()
            dir_dofs_list.append(dofs)
            dir_vals_list.append(np.full(dofs.shape, float(spec.temperature_K), dtype=np.float64))
            continue

        fb = sf.FacetBasis(mesh, basis.elem, facets=facets)
        if spec.bc_type == BoundaryConditionType.NEUMANN:
            assert spec.q_out_W_per_m2 is not None
            q_out = float(spec.q_out_W_per_m2)
            if q_out != 0.0:
                f_neumann += sf.LinearForm(lambda v, w, _q=q_out: (-_q) * v).assemble(fb)
        elif spec.bc_type == BoundaryConditionType.ROBIN:
            assert spec.h_W_per_m2K is not None
            scale = bc_set.h_scale if name in bc_set.h_scale_targets else 1.0
            T_inf = spec.ambient_temperature_at(t_s)
            if name in bc_set.h_scale_targets and bc_set.h_g_profile is not None:
                f_robin += _assemble_spatial_robin_rhs(fb, bc_set.h_g_profile, scale, T_inf)
            else:
                h_eff = float(spec.h_W_per_m2K) * scale
                f_robin += sf.LinearForm(lambda v, w, _ht=h_eff * T_inf: _ht * v).assemble(fb)

    if dir_dofs_list:
        all_dofs = np.concatenate(dir_dofs_list)
        all_vals = np.concatenate(dir_vals_list)
        unique_dofs, first_idx = np.unique(all_dofs, return_index=True)
        unique_vals = all_vals[first_idx]
    else:
        unique_dofs = np.empty(0, dtype=np.intp)
        unique_vals = np.empty(0, dtype=np.float64)

    return f_robin, f_neumann, unique_dofs, unique_vals


def assemble_boundary_forcing(
    mesh: sf.MeshTri,
    basis: sf.Basis,
    bc_set: BoundaryConditionSet,
    t_s: float,
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.float64]]:
    """Assemble total boundary forcing F_bc(t) = F_robin + F_neumann and Dirichlet DOFs."""
    f_robin, f_neumann, unique_dofs, unique_vals = assemble_boundary_forcing_components(
        mesh, basis, bc_set, t_s
    )
    return f_robin + f_neumann, unique_dofs, unique_vals


def assemble_boundary_contributions(
    mesh: sf.MeshTri,
    basis: sf.Basis,
    bc_set: BoundaryConditionSet,
    t_s: float,
) -> BoundaryAssemblyResult:
    """Assemble both boundary matrix H and forcing vector F_bc at time t_s."""
    H = assemble_robin_matrix(mesh, basis, bc_set)
    f_bc, d_dofs, d_vals = assemble_boundary_forcing(mesh, basis, bc_set, t_s)
    meta = {
        name: {
            "bc_type": spec.bc_type.value,
            "h_eff_W_per_m2K": (
                float(spec.h_W_per_m2K)
                * (bc_set.h_scale if name in bc_set.h_scale_targets else 1.0)
                if spec.h_W_per_m2K is not None
                else None
            ),
            "T_inf_at_t_K": (
                spec.ambient_temperature_at(t_s)
                if spec.bc_type == BoundaryConditionType.ROBIN
                else None
            ),
            "q_out_W_per_m2": spec.q_out_W_per_m2,
            "temperature_K": spec.temperature_K,
        }
        for name, spec in bc_set.boundaries.items()
    }
    return BoundaryAssemblyResult(
        H_matrix=H,
        forcing_vector=f_bc,
        dirichlet_dofs=d_dofs,
        dirichlet_values=d_vals,
        boundary_metadata=meta,
    )
