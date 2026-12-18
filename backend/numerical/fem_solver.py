"""Independent P1 Galerkin Finite Element transient heat-conduction solver."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import skfem as sf
from numpy.typing import NDArray
from skfem.helpers import dot

from backend.inference.errors import ValidationError
from backend.numerical.boundary_conditions import (
    BoundaryConditionSet,
    SpatialProfileFn,
    assemble_boundary_forcing_components,
    assemble_robin_matrix,
)
from backend.numerical.mesh_utils import MeshSummary, evaluate_nodal_field, summarize_mesh
from backend.physics.parameters import GaussianHeatSourceSpec
from backend.physics.types import BoundarySpec, MaterialProperties, ThermalConditions

TimeSpaceFn = Callable[[NDArray[np.float64], NDArray[np.float64], float], NDArray[np.float64]]


@dataclass(frozen=True)
class FEMRunConfig:
    """Configuration for Backward Euler time stepping and energy diagnostics."""

    dt_s: float = 0.25
    t_max_s: float | None = None
    compute_energy_balance: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.dt_s)) or float(self.dt_s) <= 0.0:
            raise ValidationError(f"dt_s must be finite and positive, got {self.dt_s}")
        if self.t_max_s is not None and (
            not math.isfinite(float(self.t_max_s)) or float(self.t_max_s) <= 0.0
        ):
            raise ValidationError(f"t_max_s must be finite and positive, got {self.t_max_s}")


@dataclass(frozen=True)
class FEMSystemMatrices:
    """Assembled global sparse FEM matrices in float64."""

    M: sp.csr_matrix
    K: sp.csr_matrix
    H: sp.csr_matrix
    n_dofs: int


@dataclass(frozen=True)
class EnergyBalanceHistory:
    """Discrete global energy conservation diagnostics across all time steps.

    All integrated quantities are per unit out-of-plane span (J/m or W/m).
    """

    t_s: NDArray[np.float64]
    stored_energy_J_per_m: NDArray[np.float64]
    delta_stored_energy_J_per_m: NDArray[np.float64]
    convective_loss_rate_W_per_m: NDArray[np.float64]
    conductive_boundary_loss_rate_W_per_m: NDArray[np.float64]
    heat_generation_rate_W_per_m: NDArray[np.float64]
    cumulative_convective_loss_J_per_m: NDArray[np.float64]
    cumulative_conductive_loss_J_per_m: NDArray[np.float64]
    cumulative_heat_generated_J_per_m: NDArray[np.float64]
    internal_conduction_conservation_W_per_m: NDArray[np.float64]
    energy_residual_J_per_m: NDArray[np.float64]
    max_abs_residual_J_per_m: float
    relative_residual: float


@dataclass(frozen=True)
class FEMSolution:
    """Complete output from FEMHeatSolver.solve()."""

    t_s: NDArray[np.float64]
    temperature_K: NDArray[np.float64]
    mesh: sf.MeshTri
    mesh_info: MeshSummary
    solver_metadata: dict[str, Any]
    material: MaterialProperties
    conditions: ThermalConditions
    boundary_metadata: dict[str, Any]
    energy_balance: EnergyBalanceHistory | None = None
    units: dict[str, str] = field(
        default_factory=lambda: {
            "t_s": "s",
            "temperature_K": "K",
            "coordinates": "m",
        }
    )

    def evaluate_at_points(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        time_index: int = -1,
    ) -> NDArray[np.float64]:
        """Interpolate P1 FEM nodal solution onto arbitrary (x_m, y_m) points at time_index."""
        x = np.asarray(x_m, dtype=np.float64)
        y = np.asarray(y_m, dtype=np.float64)
        if x.shape != y.shape:
            raise ValidationError(f"x_m and y_m shapes must match: {x.shape} vs {y.shape}")
        basis = sf.Basis(self.mesh, sf.ElementTriP1())
        pts = np.vstack([x.ravel(), y.ravel()])
        interp = basis.interpolator(self.temperature_K[time_index])
        return np.asarray(interp(pts), dtype=np.float64).reshape(x.shape)


def build_time_grid(t_max_s: float, dt_s: float) -> NDArray[np.float64]:
    """Construct non-decreasing float64 time grid ending exactly at t_max_s."""
    ratio = t_max_s / dt_s
    n_rounded = round(ratio)
    if n_rounded >= 1 and abs(ratio - n_rounded) <= 1e-9:
        return np.linspace(0.0, t_max_s, n_rounded + 1, dtype=np.float64)
    n_full = int(math.floor(ratio))
    times = [i * dt_s for i in range(n_full + 1)]
    if t_max_s - times[-1] > 1e-12 * dt_s:
        times.append(t_max_s)
    else:
        times[-1] = t_max_s
    return np.asarray(times, dtype=np.float64)


def _evaluate_source_array(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    t_s: float,
    conditions: ThermalConditions,
    gaussian_source: GaussianHeatSourceSpec | None,
    source_fn: TimeSpaceFn | None,
) -> NDArray[np.float64]:
    Q = np.full_like(x, float(conditions.nominal_heat_source_W_per_m3), dtype=np.float64)
    if gaussian_source is not None and gaussian_source.enabled:
        dx = (x - gaussian_source.center_x_m) / gaussian_source.sigma_x_m
        dy = (y - gaussian_source.center_y_m) / gaussian_source.sigma_y_m
        spatial = np.exp(-0.5 * (dx * dx + dy * dy))
        temporal = 1.0 - math.exp(-max(t_s, 0.0) / gaussian_source.turn_on_time_s)
        Q = Q + gaussian_source.peak_Q_W_per_m3 * spatial * temporal
    if source_fn is not None:
        Q = Q + np.asarray(source_fn(x, y, t_s), dtype=np.float64)
    if not np.all(np.isfinite(Q)):
        raise ValidationError("Evaluated heat source Q contains NaN or Inf")
    return Q


class FEMHeatSolver:
    """2D P1 Galerkin Finite Element solver with Backward Euler time integration."""

    @staticmethod
    def assemble_matrices(
        mesh: sf.MeshTri,
        material: MaterialProperties,
        bc_set: BoundaryConditionSet,
        *,
        k_fn: SpatialProfileFn | None = None,
    ) -> FEMSystemMatrices:
        """Assemble sparse float64 mass M, conductivity K, and Robin boundary H matrices."""
        basis = sf.Basis(mesh, sf.ElementTriP1())
        rho_cp = float(material.rho_kg_per_m3 * material.cp_J_per_kgK)

        M = sf.BilinearForm(lambda u, v, w, _rc=rho_cp: _rc * u * v).assemble(basis).tocsr()

        if k_fn is None:
            k_const = float(material.k_W_per_mK)
            K = (
                sf.BilinearForm(lambda u, v, w, _k=k_const: _k * dot(u.grad, v.grad))
                .assemble(basis)
                .tocsr()
            )
        else:

            @sf.BilinearForm
            def _var_k_form(u: Any, v: Any, w: Any) -> Any:
                k_vals = np.asarray(k_fn(w.x[0], w.x[1]), dtype=np.float64)
                if np.any(k_vals <= 0.0) or not np.all(np.isfinite(k_vals)):
                    raise ValidationError("Spatially varying k(x, y) must be finite and positive")
                return k_vals * dot(u.grad, v.grad)

            K = _var_k_form.assemble(basis).tocsr()

        H = assemble_robin_matrix(mesh, basis, bc_set)
        return FEMSystemMatrices(M=M, K=K, H=H, n_dofs=int(basis.N))

    @staticmethod
    def assemble_source_vector(
        basis: sf.Basis,
        t_s: float,
        conditions: ThermalConditions,
        *,
        gaussian_source: GaussianHeatSourceSpec | None = None,
        source_fn: TimeSpaceFn | None = None,
    ) -> NDArray[np.float64]:
        """Assemble volumetric heat generation load vector F_Q(t) = int_Omega Q phi_i dOmega."""
        has_gauss = gaussian_source is not None and gaussian_source.enabled
        if not has_gauss and source_fn is None:
            q_nom = float(conditions.nominal_heat_source_W_per_m3)
            if q_nom == 0.0:
                return np.zeros(basis.N, dtype=np.float64)
            return np.asarray(
                sf.LinearForm(lambda v, w, _q=q_nom: _q * v).assemble(basis), dtype=np.float64
            )

        @sf.LinearForm
        def _q_form(v: Any, w: Any) -> Any:
            q_vals = _evaluate_source_array(
                w.x[0], w.x[1], t_s, conditions, gaussian_source, source_fn
            )
            return q_vals * v

        return np.asarray(_q_form.assemble(basis), dtype=np.float64)

    def solve(
        self,
        mesh: sf.MeshTri,
        material: MaterialProperties,
        conditions: ThermalConditions,
        *,
        run_config: FEMRunConfig | None = None,
        initial_temperature: float
        | Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]
        | None = None,
        gaussian_source: GaussianHeatSourceSpec | None = None,
        source_fn: TimeSpaceFn | None = None,
        k_fn: SpatialProfileFn | None = None,
        h_g_profile: SpatialProfileFn | None = None,
        extra_boundaries: Mapping[str, BoundarySpec] | None = None,
    ) -> FEMSolution:
        """Solve 2D transient heat conduction using P1 Galerkin FEM and Backward Euler."""
        t_wall_start = time.perf_counter()
        cfg = run_config or FEMRunConfig()
        mesh_info = summarize_mesh(mesh)
        t_max = float(conditions.domain.t_max_s if cfg.t_max_s is None else cfg.t_max_s)
        t_grid = build_time_grid(t_max, float(cfg.dt_s))
        n_steps = int(t_grid.size - 1)

        bc_set = BoundaryConditionSet.from_thermal_conditions(
            conditions,
            mesh,
            extra_boundaries=extra_boundaries,
            h_g_profile=h_g_profile,
        )
        basis = sf.Basis(mesh, sf.ElementTriP1())
        mats = self.assemble_matrices(mesh, material, bc_set, k_fn=k_fn)

        init_eval = (
            float(conditions.initial_temperature_K)
            if initial_temperature is None
            else initial_temperature
        )
        T0_vec = evaluate_nodal_field(mesh, init_eval)
        if np.any(T0_vec <= 0.0):
            raise ValidationError("Initial temperatures in Kelvin must be strictly positive")

        T_history = np.empty((t_grid.size, basis.N), dtype=np.float64)
        T_history[0] = T0_vec

        # Initial boundary forcing at t=0 for initial energy diagnostics
        f_robin_0, f_neu_0, _, _ = assemble_boundary_forcing_components(mesh, basis, bc_set, 0.0)
        f_bc_0 = f_robin_0 + f_neu_0

        A_static = (mats.K + mats.H).tocsc()
        M_csc = mats.M.tocsc()
        cached_dt: float | None = None
        cached_lu: spla.SuperLU | None = None

        ones = np.ones(basis.N, dtype=np.float64)
        stored = np.zeros(t_grid.size, dtype=np.float64)
        conv_rate = np.zeros(t_grid.size, dtype=np.float64)
        cond_bc_rate = np.zeros(t_grid.size, dtype=np.float64)
        gen_rate = np.zeros(t_grid.size, dtype=np.float64)
        internal_k_cons = np.zeros(t_grid.size, dtype=np.float64)
        cum_conv = np.zeros(t_grid.size, dtype=np.float64)
        cum_cond_bc = np.zeros(t_grid.size, dtype=np.float64)
        cum_gen = np.zeros(t_grid.size, dtype=np.float64)

        if cfg.compute_energy_balance:
            stored[0] = float(ones @ (mats.M @ T0_vec))
            f_q0 = self.assemble_source_vector(
                basis,
                0.0,
                conditions,
                gaussian_source=gaussian_source,
                source_fn=source_fn,
            )
            gen_rate[0] = float(ones @ f_q0)
            conv_rate[0] = float(ones @ (mats.H @ T0_vec) - ones @ f_bc_0)
            internal_k_cons[0] = float(ones @ (mats.K @ T0_vec))

        for step_idx in range(n_steps):
            t_next = float(t_grid[step_idx + 1])
            dt_step = t_next - float(t_grid[step_idx])
            T_prev = T_history[step_idx]

            f_q = self.assemble_source_vector(
                basis,
                t_next,
                conditions,
                gaussian_source=gaussian_source,
                source_fn=source_fn,
            )
            f_robin, f_neu, dir_dofs, dir_vals = assemble_boundary_forcing_components(
                mesh, basis, bc_set, t_next
            )
            f_bc = f_robin + f_neu
            rhs = mats.M @ T_prev + dt_step * (f_q + f_bc)

            if dir_dofs.size > 0:
                lhs = (M_csc + dt_step * A_static).tocsr()
                x_dir_full = np.zeros(basis.N, dtype=np.float64)
                x_dir_full[dir_dofs] = dir_vals
                lhs_enf, rhs_enf = sf.enforce(lhs, rhs, D=dir_dofs, x=x_dir_full)
                T_next = np.asarray(spla.spsolve(lhs_enf.tocsc(), rhs_enf), dtype=np.float64)
            else:
                if cached_lu is None or not math.isclose(dt_step, cached_dt or 0.0, rel_tol=1e-12):
                    lhs_csc = (M_csc + dt_step * A_static).tocsc()
                    cached_lu = spla.splu(lhs_csc)
                    cached_dt = dt_step
                T_next = np.asarray(cached_lu.solve(rhs), dtype=np.float64)

            if not np.all(np.isfinite(T_next)):
                raise RuntimeError(f"Non-finite temperature encountered at t={t_next} s")
            if np.any(T_next <= 0.0):
                raise RuntimeError(f"Non-positive Kelvin temperature encountered at t={t_next} s")
            T_history[step_idx + 1] = T_next

            if cfg.compute_energy_balance:
                stored[step_idx + 1] = float(ones @ (mats.M @ T_next))
                gen_rate[step_idx + 1] = float(ones @ f_q)
                internal_k_cons[step_idx + 1] = float(ones @ (mats.K @ T_next))

                # Split boundary forcing into Robin vs Neumann; include Dirichlet reaction if any
                robin_h_t = float(ones @ (mats.H @ T_next))
                conv_loss_step = robin_h_t - float(ones @ f_robin)
                neumann_loss_step = -float(ones @ f_neu)

                dir_loss_step = 0.0
                if dir_dofs.size > 0:
                    weak_res = (
                        mats.M @ ((T_next - T_prev) / dt_step)
                        + (mats.K + mats.H) @ T_next
                        - (f_q + f_bc)
                    )
                    dir_loss_step = -float(np.sum(weak_res[dir_dofs]))

                conv_rate[step_idx + 1] = conv_loss_step
                cond_bc_rate[step_idx + 1] = neumann_loss_step + dir_loss_step
                cum_conv[step_idx + 1] = cum_conv[step_idx] + dt_step * conv_loss_step
                cum_cond_bc[step_idx + 1] = (
                    cum_cond_bc[step_idx] + dt_step * cond_bc_rate[step_idx + 1]
                )
                cum_gen[step_idx + 1] = cum_gen[step_idx] + dt_step * gen_rate[step_idx + 1]

        energy_hist: EnergyBalanceHistory | None = None
        if cfg.compute_energy_balance:
            delta_stored = stored - stored[0]
            residual = delta_stored - (cum_gen - cum_conv - cum_cond_bc)
            scale_denom = max(
                float(np.max(np.abs(delta_stored))),
                float(np.max(np.abs(cum_conv))),
                float(np.max(np.abs(cum_cond_bc))),
                float(np.max(np.abs(cum_gen))),
                1.0,
            )
            max_abs_res = float(np.max(np.abs(residual)))
            energy_hist = EnergyBalanceHistory(
                t_s=t_grid,
                stored_energy_J_per_m=stored,
                delta_stored_energy_J_per_m=delta_stored,
                convective_loss_rate_W_per_m=conv_rate,
                conductive_boundary_loss_rate_W_per_m=cond_bc_rate,
                heat_generation_rate_W_per_m=gen_rate,
                cumulative_convective_loss_J_per_m=cum_conv,
                cumulative_conductive_loss_J_per_m=cum_cond_bc,
                cumulative_heat_generated_J_per_m=cum_gen,
                internal_conduction_conservation_W_per_m=internal_k_cons,
                energy_residual_J_per_m=residual,
                max_abs_residual_J_per_m=max_abs_res,
                relative_residual=max_abs_res / scale_denom,
            )

        mesh_fo = material.alpha_m2_per_s * float(cfg.dt_s) / (mesh_info.h_min_m**2)
        wall_time = time.perf_counter() - t_wall_start
        boundary_meta = {
            name: {
                "bc_type": spec.bc_type.value,
                "h_W_per_m2K": spec.h_W_per_m2K,
                "T_inf_K": spec.T_inf_K,
                "T_inf_peak_K": spec.T_inf_peak_K,
                "q_out_W_per_m2": spec.q_out_W_per_m2,
                "temperature_K": spec.temperature_K,
            }
            for name, spec in bc_set.boundaries.items()
        }
        solver_meta = {
            "method": "P1_Galerkin_FEM_Backward_Euler",
            "dtype": "float64",
            "dt_s": float(cfg.dt_s),
            "t_max_s": t_max,
            "n_steps": n_steps,
            "n_dofs": int(basis.N),
            "preserve_node_order": True,
            "all_finite": bool(np.all(np.isfinite(T_history))),
            "mesh_fourier_number": float(mesh_fo),
            "wall_time_s": float(wall_time),
            "skfem_version": sf.__version__,
            "scipy_version": scipy.__version__,
            "numpy_version": np.__version__,
            "accuracy_note": (
                "Backward Euler is L-stable (unconditionally stable for linear SPD systems) "
                "but first-order accurate O(dt) in time and second-order O(h^2) in L2 space."
            ),
        }
        return FEMSolution(
            t_s=t_grid,
            temperature_K=T_history,
            mesh=mesh,
            mesh_info=mesh_info,
            solver_metadata=solver_meta,
            material=material,
            conditions=conditions,
            boundary_metadata=boundary_meta,
            energy_balance=energy_hist,
        )
