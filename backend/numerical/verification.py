"""Analytical 1D transient conduction benchmarks, error metrics, energy checks, and plots."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import scipy.optimize as opt
import skfem as sf
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402

from backend.inference.errors import ValidationError  # noqa: E402
from backend.numerical.fem_solver import FEMHeatSolver, FEMRunConfig, FEMSolution  # noqa: E402
from backend.numerical.mesh_utils import (  # noqa: E402
    BladeMeshData,
    RectangularMeshSpec,
    create_rectangular_mesh,
    create_synthetic_holed_mesh_fixture,
    is_cooling_boundary_tag,
    is_outer_boundary_tag,
)
from backend.physics.types import (  # noqa: E402
    BoundaryConditionType,
    BoundarySpec,
    DomainSpec,
    MaterialProperties,
    ThermalConditions,
)


@dataclass(frozen=True)
class ThermalErrorMetrics:
    """Standard numerical error metrics comparing FEM predictions against analytical reference."""

    mae_K: float
    rmse_K: float
    max_abs_error_K: float
    relative_l2_error: float
    scaled_relative_l2_error: float

    def to_dict(self) -> dict[str, float]:
        """Serialize error metrics to a plain dictionary."""
        return asdict(self)


def compute_error_metrics(
    T_pred: NDArray[np.float64],
    T_ref: NDArray[np.float64],
    *,
    T_offset_K: float = 300.0,
) -> ThermalErrorMetrics:
    """Compute MAE, RMSE, max absolute error, and raw/scaled relative L2 errors."""
    pred = np.asarray(T_pred, dtype=np.float64)
    ref = np.asarray(T_ref, dtype=np.float64)
    if pred.shape != ref.shape:
        raise ValidationError(f"Shape mismatch in error metrics: {pred.shape} vs {ref.shape}")
    diff = pred - ref
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    max_err = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref))
    diff_norm = float(np.linalg.norm(diff))
    rel_l2 = diff_norm / max(ref_norm, 1e-12)

    ref_shifted = ref - float(T_offset_K)
    shifted_norm = float(np.linalg.norm(ref_shifted))
    scaled_rel_l2 = diff_norm / max(shifted_norm, 1e-12)
    return ThermalErrorMetrics(
        mae_K=mae,
        rmse_K=rmse,
        max_abs_error_K=max_err,
        relative_l2_error=rel_l2,
        scaled_relative_l2_error=scaled_rel_l2,
    )


def robin_slab_eigenvalues(biot: float, n_modes: int = 150) -> NDArray[np.float64]:
    """Solve positive roots zeta_m of zeta * tan(zeta) = Bi to machine precision."""
    if biot <= 0.0 or not math.isfinite(biot):
        raise ValidationError(f"Biot number must be finite and positive, got {biot}")
    if n_modes < 1:
        raise ValidationError("n_modes must be >= 1")
    roots = np.empty(n_modes, dtype=np.float64)
    for m in range(n_modes):
        lo = m * math.pi + 1e-12
        hi = (m + 0.5) * math.pi - 1e-12
        roots[m] = float(
            opt.brentq(lambda z: z * math.tan(z) - biot, lo, hi, xtol=1e-14, rtol=1e-14)
        )
    return roots


def analytical_1d_robin_slab(
    y_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    *,
    Ly_m: float,
    alpha_m2_per_s: float,
    k_W_per_mK: float,
    h_W_per_m2K: float,
    T_init_K: float,
    T_inf_K: float,
    n_modes: int = 150,
) -> NDArray[np.float64]:
    """Evaluate exact 1D Fourier-series solution for a slab with insulated y=0 and Robin y=Ly.

    Returns array of shape (len(t_s), len(y_m)) in Kelvin.
    """
    y = np.asarray(y_m, dtype=np.float64)
    t = np.asarray(t_s, dtype=np.float64)
    if y.ndim != 1 or t.ndim != 1:
        raise ValidationError("y_m and t_s must be 1D arrays")
    if np.any((y < 0.0) | (y > Ly_m + 1e-15)):
        raise ValidationError(f"y_m must lie within [0, {Ly_m}] m")
    if np.any(t < 0.0):
        raise ValidationError("t_s must be non-negative")

    biot = float(h_W_per_m2K) * float(Ly_m) / float(k_W_per_mK)
    zetas = robin_slab_eigenvalues(biot, n_modes=n_modes)
    coeffs = (4.0 * np.sin(zetas)) / (2.0 * zetas + np.sin(2.0 * zetas))

    y_norm = y / float(Ly_m)
    spatial = np.cos(np.outer(zetas, y_norm))  # (M, Ny)
    fo = float(alpha_m2_per_s) * t / (float(Ly_m) ** 2)  # (Nt,)

    out = np.empty((t.size, y.size), dtype=np.float64)
    zero_mask = t <= 0.0
    if np.any(zero_mask):
        out[zero_mask] = float(T_init_K)

    pos_idx = np.where(~zero_mask)[0]
    if pos_idx.size > 0:
        decay = np.exp(-np.outer(fo[pos_idx], zetas**2))  # (Nt_pos, M)
        theta = (decay * coeffs[None, :]) @ spatial  # (Nt_pos, Ny)
        out[pos_idx] = float(T_inf_K) + (float(T_init_K) - float(T_inf_K)) * theta
    return out


def analytical_1d_dirichlet_slab(
    y_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    *,
    Ly_m: float,
    alpha_m2_per_s: float,
    T_init_K: float,
    T_surface_K: float,
    n_modes: int = 150,
) -> NDArray[np.float64]:
    """Evaluate exact 1D Fourier-series solution for insulated y=0 and Dirichlet T(Ly)=T_surface."""
    y = np.asarray(y_m, dtype=np.float64)
    t = np.asarray(t_s, dtype=np.float64)
    modes = np.arange(n_modes, dtype=np.float64)
    zetas = (modes + 0.5) * math.pi
    coeffs = (2.0 * ((-1.0) ** modes)) / zetas
    spatial = np.cos(np.outer(zetas, y / float(Ly_m)))
    fo = float(alpha_m2_per_s) * t / (float(Ly_m) ** 2)

    out = np.empty((t.size, y.size), dtype=np.float64)
    zero_mask = t <= 0.0
    if np.any(zero_mask):
        out[zero_mask] = float(T_init_K)
    pos_idx = np.where(~zero_mask)[0]
    if pos_idx.size > 0:
        decay = np.exp(-np.outer(fo[pos_idx], zetas**2))
        theta = (decay * coeffs[None, :]) @ spatial
        out[pos_idx] = float(T_surface_K) + (float(T_init_K) - float(T_surface_K)) * theta
    return out


def build_1d_robin_validation_conditions(
    *,
    Lx_m: float = 0.02,
    Ly_m: float = 0.01,
    t_max_s: float = 20.0,
    T_init_K: float = 300.0,
    T_gas_K: float = 1400.0,
    h_g_W_per_m2K: float = 1000.0,
) -> ThermalConditions:
    """Create 1D-equivalent rectangular conditions: adiabatic sides/bottom, Robin top."""
    return ThermalConditions(
        case_name="1d_robin_analytical_benchmark",
        is_thermal_shock=True,
        initial_temperature_K=T_init_K,
        peak_gas_temperature_K=T_gas_K,
        gas_ramp_time_s=t_max_s,
        h_scale=1.0,
        nominal_heat_source_W_per_m3=0.0,
        domain=DomainSpec(Lx_m=Lx_m, Ly_m=Ly_m, t_max_s=t_max_s),
        top_outer=BoundarySpec(
            bc_type=BoundaryConditionType.ROBIN,
            h_W_per_m2K=h_g_W_per_m2K,
            T_inf_K=T_gas_K,
            ramp_profile="constant",
        ),
        bottom_cooling=BoundarySpec(
            bc_type=BoundaryConditionType.NEUMANN,
            q_out_W_per_m2=0.0,
        ),
        left_wall=BoundarySpec(bc_type=BoundaryConditionType.NEUMANN, q_out_W_per_m2=0.0),
        right_wall=BoundarySpec(bc_type=BoundaryConditionType.NEUMANN, q_out_W_per_m2=0.0),
    )


def _git_hash() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _triangulation(mesh: sf.MeshTri) -> mtri.Triangulation:
    return mtri.Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)


def generate_validation_plots(
    fem_sol: FEMSolution,
    T_analytical_nodes: NDArray[np.float64],
    output_dir: str | Path,
) -> list[Path]:
    """Generate and save all 6 Day 4 scientific verification plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    tri = _triangulation(fem_sol.mesh)
    x_mm = fem_sol.mesh.p[0] * 1e3
    y_mm = fem_sol.mesh.p[1] * 1e3
    tri_mm = mtri.Triangulation(x_mm, y_mm, fem_sol.mesh.t.T)

    # 1. Rectangular computational mesh
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.triplot(tri_mm, color="steelblue", linewidth=0.6)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(
        f"Rectangular Triangular Mesh ({fem_sol.mesh_info.n_nodes} nodes, "
        f"{fem_sol.mesh_info.n_elements} elements)"
    )
    ax.set_aspect("equal")
    p1 = out / "rectangular_mesh.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Initial temperature field
    fig, ax = plt.subplots(figsize=(7, 3.8))
    tcf = ax.tricontourf(tri_mm, fem_sol.temperature_K[0], levels=20, cmap="inferno")
    fig.colorbar(tcf, ax=ax, label="T (K)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Initial Temperature Field T(x, y, t=0)")
    ax.set_aspect("equal")
    p2 = out / "initial_temperature_field.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Temperature fields at selected times
    idx_times = [
        int(round(0.25 * (fem_sol.t_s.size - 1))),
        int(round(0.50 * (fem_sol.t_s.size - 1))),
        int(fem_sol.t_s.size - 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    vmin = float(np.min(fem_sol.temperature_K))
    vmax = float(np.max(fem_sol.temperature_K))
    levels = np.linspace(vmin, vmax + 1e-6, 25)
    for ax, idx in zip(axes, idx_times, strict=True):
        cf = ax.tricontourf(tri_mm, fem_sol.temperature_K[idx], levels=levels, cmap="inferno")
        ax.set_title(f"t = {fem_sol.t_s[idx]:.2f} s")
        ax.set_xlabel("x (mm)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("y (mm)")
    fig.colorbar(cf, ax=axes, label="T (K)", shrink=0.85)
    p3 = out / "temperature_fields_evolution.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. 1D FEM vs analytical comparison (profile vs y + time series at selected y)
    x_mid = 0.5 * fem_sol.conditions.domain.Lx_m
    mid_mask = np.isclose(fem_sol.mesh.p[0], x_mid, atol=1e-9)
    if not np.any(mid_mask):
        unique_x = np.unique(fem_sol.mesh.p[0])
        nearest_x = unique_x[int(np.argmin(np.abs(unique_x - x_mid)))]
        mid_mask = np.isclose(fem_sol.mesh.p[0], nearest_x, atol=1e-9)
    order = np.argsort(fem_sol.mesh.p[1][mid_mask])
    y_prof_mm = fem_sol.mesh.p[1][mid_mask][order] * 1e3
    fem_prof = fem_sol.temperature_K[:, mid_mask][:, order]
    ana_prof = T_analytical_nodes[:, mid_mask][:, order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for idx, color in zip(idx_times, ("tab:blue", "tab:orange", "tab:red"), strict=True):
        ax1.plot(
            y_prof_mm,
            ana_prof[idx],
            color=color,
            linestyle="-",
            label=f"Analytical t={fem_sol.t_s[idx]:.1f}s",
        )
        ax1.plot(
            y_prof_mm,
            fem_prof[idx],
            color=color,
            linestyle="--",
            marker="o",
            markersize=3,
            markevery=max(1, y_prof_mm.size // 10),
            label=f"FEM t={fem_sol.t_s[idx]:.1f}s",
        )
    ax1.set_xlabel("y (mm)")
    ax1.set_ylabel("Temperature (K)")
    ax1.set_title("1D Profile Along Thickness (x = Lx/2)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)

    for pos_idx, lbl in (
        (0, "y=0 mm (insulated)"),
        (y_prof_mm.size // 2, "y=5 mm (mid)"),
        (-1, "y=10 mm (Robin)"),
    ):
        ax2.plot(fem_sol.t_s, ana_prof[:, pos_idx], "-", label=f"Ana {lbl}")
        ax2.plot(
            fem_sol.t_s,
            fem_prof[:, pos_idx],
            "--",
            label=f"FEM {lbl}",
        )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Temperature (K)")
    ax2.set_title("Temperature Evolution at Selected Positions")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5)
    p4 = out / "fem_vs_analytical_1d.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Error distribution
    abs_err = np.abs(fem_sol.temperature_K - T_analytical_nodes)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.0))
    cf_err = ax1.tricontourf(tri_mm, abs_err[-1], levels=20, cmap="viridis")
    fig.colorbar(cf_err, ax=ax1, label="|T_FEM - T_analytic| (K)")
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.set_title(f"Final Spatial Absolute Error at t={fem_sol.t_s[-1]:.1f} s")
    ax1.set_aspect("equal")

    ax2.plot(fem_sol.t_s, np.max(abs_err, axis=1), label="Max |error| (K)")
    ax2.plot(fem_sol.t_s, np.sqrt(np.mean(abs_err**2, axis=1)), label="RMSE (K)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Error (K)")
    ax2.set_title("Error Evolution vs Time")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    p5 = out / "error_distribution_1d.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Energy balance history
    if fem_sol.energy_balance is not None:
        eb = fem_sol.energy_balance
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.0))
        ax1.plot(eb.t_s, eb.delta_stored_energy_J_per_m / 1e3, label="Stored Energy Change (kJ/m)")
        ax1.plot(
            eb.t_s,
            (eb.cumulative_heat_generated_J_per_m - eb.cumulative_convective_loss_J_per_m) / 1e3,
            "--",
            label="Net Boundary + Source Input (kJ/m)",
        )
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Thermal Energy (kJ/m)")
        ax1.set_title("Cumulative Energy Conservation")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(eb.t_s, eb.energy_residual_J_per_m)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Energy Residual (J/m)")
        ax2.set_title(f"Discrete Energy Residual (rel={eb.relative_residual:.2e})")
        ax2.grid(True, alpha=0.3)
        p6 = out / "energy_balance_history.png"
        fig.tight_layout()
        fig.savefig(p6, dpi=150)
        plt.close(fig)
        saved.append(p6)

    del tri
    return saved


def run_1d_robin_validation(
    *,
    mesh_spec: RectangularMeshSpec | None = None,
    run_config: FEMRunConfig | None = None,
    material: MaterialProperties | None = None,
    figures_dir: str | Path | None = None,
    results_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run FEM vs exact 1D Fourier-series Robin benchmark and optionally save plots/metrics."""
    spec = mesh_spec or RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=41, ny=41)
    cfg = run_config or FEMRunConfig(dt_s=0.1, t_max_s=20.0, compute_energy_balance=True)
    mat = material or MaterialProperties()
    cond = build_1d_robin_validation_conditions(
        Lx_m=spec.Lx_m,
        Ly_m=spec.Ly_m,
        t_max_s=cfg.t_max_s or cond_default_tmax(spec),
        T_init_K=300.0,
        T_gas_K=1400.0,
        h_g_W_per_m2K=1000.0,
    )

    mesh = create_rectangular_mesh(spec)
    solver = FEMHeatSolver()
    fem_sol = solver.solve(mesh, mat, cond, run_config=cfg)

    y_nodes = mesh.p[1]
    unique_y, inv_idx = np.unique(y_nodes, return_inverse=True)
    assert cond.top_outer.h_W_per_m2K is not None and cond.top_outer.T_inf_K is not None
    ana_unique = analytical_1d_robin_slab(
        unique_y,
        fem_sol.t_s,
        Ly_m=spec.Ly_m,
        alpha_m2_per_s=mat.alpha_m2_per_s,
        k_W_per_mK=mat.k_W_per_mK,
        h_W_per_m2K=cond.top_outer.h_W_per_m2K,
        T_init_K=cond.initial_temperature_K,
        T_inf_K=cond.top_outer.T_inf_K,
    )
    ana_nodes = ana_unique[:, inv_idx]

    overall_metrics = compute_error_metrics(
        fem_sol.temperature_K, ana_nodes, T_offset_K=cond.initial_temperature_K
    )
    final_metrics = compute_error_metrics(
        fem_sol.temperature_K[-1], ana_nodes[-1], T_offset_K=cond.initial_temperature_K
    )

    saved_plots: list[str] = []
    if figures_dir is not None:
        paths = generate_validation_plots(fem_sol, ana_nodes, figures_dir)
        saved_plots = [str(p) for p in paths]

    summary: dict[str, Any] = {
        "benchmark": "1d_robin_transient_slab_fourier_series",
        "git_hash": _git_hash(),
        "mesh": fem_sol.mesh_info.to_dict(),
        "solver_metadata": fem_sol.solver_metadata,
        "overall_metrics": overall_metrics.to_dict(),
        "final_time_metrics": final_metrics.to_dict(),
        "energy_balance": {
            "final_stored_energy_change_J_per_m": float(
                fem_sol.energy_balance.delta_stored_energy_J_per_m[-1]
            ),
            "final_cumulative_convective_loss_J_per_m": float(
                fem_sol.energy_balance.cumulative_convective_loss_J_per_m[-1]
            ),
            "max_abs_residual_J_per_m": fem_sol.energy_balance.max_abs_residual_J_per_m,
            "relative_residual": fem_sol.energy_balance.relative_residual,
        }
        if fem_sol.energy_balance is not None
        else None,
        "saved_plots": saved_plots,
    }
    if results_json_path is not None:
        out_json = Path(results_json_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def cond_default_tmax(spec: RectangularMeshSpec) -> float:
    """Return default 20.0 s simulation horizon."""
    del spec
    return 20.0


def compute_fem_l2_error(
    mesh: sf.MeshTri,
    T_pred_nodes: NDArray[np.float64],
    T_ref_nodes: NDArray[np.float64],
    *,
    T_offset_K: float = 300.0,
) -> tuple[float, float]:
    """Compute continuous L2(Omega) error norm (K*m) and relative L2(Omega) error."""
    basis = sf.Basis(mesh, sf.ElementTriP1())
    M_unit = sf.BilinearForm(lambda u, v, w: u * v).assemble(basis).tocsr()
    err = np.asarray(T_pred_nodes - T_ref_nodes, dtype=np.float64)
    ref_shifted = np.asarray(T_ref_nodes - float(T_offset_K), dtype=np.float64)
    l2_err = math.sqrt(max(float(err @ (M_unit @ err)), 0.0))
    l2_ref = math.sqrt(max(float(ref_shifted @ (M_unit @ ref_shifted)), 1e-24))
    return l2_err, l2_err / l2_ref


def _first_robin_eigenvalue(biot: float) -> float:
    return float(robin_slab_eigenvalues(biot, n_modes=1)[0])


def analytical_2d_mms_robin_solution(
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    t_s: float,
    *,
    Lx_m: float,
    Ly_m: float,
    t_max_s: float,
    k_W_per_mK: float,
    h_W_per_m2K: float,
    T0_K: float = 300.0,
    amplitude_K: float = 200.0,
) -> NDArray[np.float64]:
    """Exact 2D manufactured field satisfying adiabatic x=0,Lx,y=0 and Robin y=Ly with T_inf=T0."""
    biot = h_W_per_m2K * Ly_m / k_W_per_mK
    zeta = _first_robin_eigenvalue(biot)
    g_t = t_s / t_max_s
    phi_x = 1.0 + 0.5 * np.cos(math.pi * x_m / Lx_m)
    phi_y = np.cos(zeta * y_m / Ly_m)
    return T0_K + amplitude_K * g_t * phi_x * phi_y


def manufactured_2d_mms_robin_source(
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    t_s: float,
    *,
    Lx_m: float,
    Ly_m: float,
    t_max_s: float,
    material: MaterialProperties,
    h_W_per_m2K: float,
    amplitude_K: float = 200.0,
) -> NDArray[np.float64]:
    """Exact volumetric source Q(x, y, t) [W/m^3] for analytical_2d_mms_robin_solution."""
    k = material.k_W_per_mK
    rho_cp = material.rho_kg_per_m3 * material.cp_J_per_kgK
    biot = h_W_per_m2K * Ly_m / k
    zeta = _first_robin_eigenvalue(biot)

    g_t = t_s / t_max_s
    dg_dt = 1.0 / t_max_s

    kx = math.pi / Lx_m
    ky = zeta / Ly_m
    cos_x = np.cos(kx * x_m)
    phi_x = 1.0 + 0.5 * cos_x
    d2phi_x = -0.5 * (kx**2) * cos_x
    phi_y = np.cos(ky * y_m)
    d2phi_y = -(ky**2) * phi_y

    dT_dt = amplitude_K * dg_dt * phi_x * phi_y
    laplacian_T = amplitude_K * g_t * (d2phi_x * phi_y + phi_x * d2phi_y)
    return np.asarray(rho_cp * dT_dt - k * laplacian_T, dtype=np.float64)


def run_2d_mms_spatial_convergence(
    *,
    resolutions: tuple[tuple[int, int], ...] = ((11, 6), (21, 11), (41, 21), (81, 41)),
    dt_s: float = 0.1,
    t_max_s: float = 2.0,
    material: MaterialProperties | None = None,
) -> list[dict[str, Any]]:
    """Run 2D spatial mesh refinement on smooth Robin+Neumann MMS and compute convergence order."""
    mat = material or MaterialProperties()
    Lx, Ly = 0.02, 0.01
    h_g = 1000.0
    T0 = 300.0
    amp = 200.0
    cond = build_1d_robin_validation_conditions(
        Lx_m=Lx, Ly_m=Ly, t_max_s=t_max_s, T_init_K=T0, T_gas_K=T0, h_g_W_per_m2K=h_g
    )
    solver = FEMHeatSolver()
    rows: list[dict[str, Any]] = []

    for nx, ny in resolutions:
        spec = RectangularMeshSpec(Lx_m=Lx, Ly_m=Ly, nx=nx, ny=ny)
        mesh = create_rectangular_mesh(spec)
        sol = solver.solve(
            mesh,
            mat,
            cond,
            run_config=FEMRunConfig(dt_s=dt_s, t_max_s=t_max_s, compute_energy_balance=True),
            source_fn=lambda x, y, t: manufactured_2d_mms_robin_source(
                x,
                y,
                t,
                Lx_m=Lx,
                Ly_m=Ly,
                t_max_s=t_max_s,
                material=mat,
                h_W_per_m2K=h_g,
                amplitude_K=amp,
            ),
        )
        T_exact_final = analytical_2d_mms_robin_solution(
            mesh.p[0],
            mesh.p[1],
            float(sol.t_s[-1]),
            Lx_m=Lx,
            Ly_m=Ly,
            t_max_s=t_max_s,
            k_W_per_mK=mat.k_W_per_mK,
            h_W_per_m2K=h_g,
            T0_K=T0,
            amplitude_K=amp,
        )
        nodal_metrics = compute_error_metrics(sol.temperature_K[-1], T_exact_final, T_offset_K=T0)
        l2_abs, l2_rel = compute_fem_l2_error(
            mesh, sol.temperature_K[-1], T_exact_final, T_offset_K=T0
        )
        assert sol.energy_balance is not None
        rows.append(
            {
                "nx": nx,
                "ny": ny,
                "n_nodes": sol.mesh_info.n_nodes,
                "n_elements": sol.mesh_info.n_elements,
                "h_max_m": sol.mesh_info.h_max_m,
                "h_min_m": sol.mesh_info.h_min_m,
                "final_mae_K": nodal_metrics.mae_K,
                "final_rmse_K": nodal_metrics.rmse_K,
                "final_max_abs_error_K": nodal_metrics.max_abs_error_K,
                "final_scaled_rel_l2": nodal_metrics.scaled_relative_l2_error,
                "continuous_l2_error_Km": l2_abs,
                "continuous_rel_l2_error": l2_rel,
                "energy_relative_residual": sol.energy_balance.relative_residual,
                "wall_time_s": sol.solver_metadata["wall_time_s"],
            }
        )

    for idx in range(1, len(rows)):
        h_ratio = rows[idx - 1]["h_max_m"] / rows[idx]["h_max_m"]
        err_ratio = rows[idx - 1]["continuous_l2_error_Km"] / rows[idx]["continuous_l2_error_Km"]
        rows[idx]["observed_l2_spatial_order"] = math.log(err_ratio) / math.log(h_ratio)
        rmse_ratio = rows[idx - 1]["final_rmse_K"] / rows[idx]["final_rmse_K"]
        rows[idx]["observed_rmse_spatial_order"] = math.log(rmse_ratio) / math.log(h_ratio)
    return rows


def run_1d_robin_mesh_convergence(
    *,
    resolutions: tuple[tuple[int, int], ...] = ((11, 11), (21, 21), (41, 41), (81, 81)),
    dt_s: float = 0.02,
    t_max_s: float = 20.0,
    material: MaterialProperties | None = None,
) -> list[dict[str, Any]]:
    """Run mesh refinement on the 1D analytical Robin benchmark with fixed small dt."""
    mat = material or MaterialProperties()
    rows: list[dict[str, Any]] = []
    for nx, ny in resolutions:
        res = run_1d_robin_validation(
            mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=nx, ny=ny),
            run_config=FEMRunConfig(dt_s=dt_s, t_max_s=t_max_s, compute_energy_balance=True),
            material=mat,
        )
        rows.append(
            {
                "nx": nx,
                "ny": ny,
                "n_nodes": res["mesh"]["n_nodes"],
                "n_elements": res["mesh"]["n_elements"],
                "h_max_m": res["mesh"]["h_max_m"],
                "overall_mae_K": res["overall_metrics"]["mae_K"],
                "overall_rmse_K": res["overall_metrics"]["rmse_K"],
                "overall_max_abs_error_K": res["overall_metrics"]["max_abs_error_K"],
                "overall_scaled_rel_l2": res["overall_metrics"]["scaled_relative_l2_error"],
                "final_rmse_K": res["final_time_metrics"]["rmse_K"],
                "final_max_abs_error_K": res["final_time_metrics"]["max_abs_error_K"],
                "energy_relative_residual": res["energy_balance"]["relative_residual"],
                "wall_time_s": res["solver_metadata"]["wall_time_s"],
            }
        )
    return rows


def run_1d_robin_timestep_convergence(
    *,
    dts_s: tuple[float, ...] = (0.8, 0.4, 0.2, 0.1, 0.05),
    mesh_spec: RectangularMeshSpec | None = None,
    t_max_s: float = 10.0,
    material: MaterialProperties | None = None,
) -> list[dict[str, Any]]:
    """Run Backward Euler time-step refinement on the 1D analytical Robin benchmark."""
    spec = mesh_spec or RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=11, ny=81)
    mat = material or MaterialProperties()
    rows: list[dict[str, Any]] = []
    for dt in dts_s:
        res = run_1d_robin_validation(
            mesh_spec=spec,
            run_config=FEMRunConfig(dt_s=dt, t_max_s=t_max_s, compute_energy_balance=True),
            material=mat,
        )
        rows.append(
            {
                "dt_s": dt,
                "n_steps": res["solver_metadata"]["n_steps"],
                "mesh_fourier_number": res["solver_metadata"]["mesh_fourier_number"],
                "overall_mae_K": res["overall_metrics"]["mae_K"],
                "overall_rmse_K": res["overall_metrics"]["rmse_K"],
                "overall_scaled_rel_l2": res["overall_metrics"]["scaled_relative_l2_error"],
                "final_mae_K": res["final_time_metrics"]["mae_K"],
                "final_rmse_K": res["final_time_metrics"]["rmse_K"],
                "final_max_abs_error_K": res["final_time_metrics"]["max_abs_error_K"],
                "final_scaled_rel_l2": res["final_time_metrics"]["scaled_relative_l2_error"],
                "energy_relative_residual": res["energy_balance"]["relative_residual"],
                "wall_time_s": res["solver_metadata"]["wall_time_s"],
            }
        )
    for idx in range(1, len(rows)):
        dt_ratio = rows[idx - 1]["dt_s"] / rows[idx]["dt_s"]
        err_ratio = rows[idx - 1]["final_rmse_K"] / rows[idx]["final_rmse_K"]
        rows[idx]["observed_temporal_order"] = math.log(err_ratio) / math.log(dt_ratio)
    return rows


def run_default_ramped_benchmark(
    *,
    config_path: str | Path,
    mesh_spec: RectangularMeshSpec | None = None,
    run_config: FEMRunConfig | None = None,
) -> tuple[FEMSolution, dict[str, Any]]:
    """Solve the approved default ramped outer+cooling benchmark from YAML configuration."""
    conditions, material, _ = ThermalConditions.from_yaml(config_path)
    spec = mesh_spec or RectangularMeshSpec(
        Lx_m=conditions.domain.Lx_m,
        Ly_m=conditions.domain.Ly_m,
        nx=41,
        ny=41,
    )
    cfg = run_config or FEMRunConfig(
        dt_s=0.05, t_max_s=conditions.domain.t_max_s, compute_energy_balance=True
    )
    mesh = create_rectangular_mesh(spec)
    sol = FEMHeatSolver().solve(mesh, material, conditions, run_config=cfg)
    assert sol.energy_balance is not None
    summary = {
        "case_name": conditions.case_name,
        "mesh": sol.mesh_info.to_dict(),
        "solver_metadata": sol.solver_metadata,
        "initial_temp_min_K": float(np.min(sol.temperature_K[0])),
        "initial_temp_max_K": float(np.max(sol.temperature_K[0])),
        "final_temp_min_K": float(np.min(sol.temperature_K[-1])),
        "final_temp_max_K": float(np.max(sol.temperature_K[-1])),
        "final_temp_mean_K": float(np.mean(sol.temperature_K[-1])),
        "energy_balance": {
            "final_stored_energy_change_J_per_m": float(
                sol.energy_balance.delta_stored_energy_J_per_m[-1]
            ),
            "final_cumulative_convective_loss_J_per_m": float(
                sol.energy_balance.cumulative_convective_loss_J_per_m[-1]
            ),
            "max_abs_residual_J_per_m": sol.energy_balance.max_abs_residual_J_per_m,
            "relative_residual": sol.energy_balance.relative_residual,
        },
    }
    return sol, summary


def generate_day5_convergence_plots(
    *,
    mms_rows: list[dict[str, Any]],
    dt_rows: list[dict[str, Any]],
    default_sol: FEMSolution,
    output_dir: str | Path,
) -> list[Path]:
    """Generate Day 5 mesh convergence, timestep convergence, and default-case plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Mesh convergence plot (log-log L2 error vs h_max with O(h^2) slope)
    h_vals = np.array([r["h_max_m"] * 1e3 for r in mms_rows], dtype=np.float64)
    l2_vals = np.array([r["continuous_rel_l2_error"] for r in mms_rows], dtype=np.float64)
    rmse_vals = np.array([r["final_rmse_K"] for r in mms_rows], dtype=np.float64)
    ref_h2 = l2_vals[0] * (h_vals / h_vals[0]) ** 2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.loglog(h_vals, l2_vals, "o-", label="FEM Continuous Rel. L2")
    ax1.loglog(h_vals, ref_h2, "k--", label=r"Reference $O(h^2)$ slope")
    ax1.set_xlabel("Max Element Size h (mm)")
    ax1.set_ylabel("Relative L2 Error")
    ax1.set_title("2D Robin MMS Spatial Mesh Convergence")
    ax1.invert_xaxis()
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.loglog(h_vals, rmse_vals, "s-", color="tab:orange", label="Nodal RMSE (K)")
    ax2.set_xlabel("Max Element Size h (mm)")
    ax2.set_ylabel("Final RMSE (K)")
    ax2.set_title("2D MMS Nodal RMSE vs Mesh Size")
    ax2.invert_xaxis()
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()
    p_mesh = out / "mesh_convergence.png"
    fig.tight_layout()
    fig.savefig(p_mesh, dpi=150)
    plt.close(fig)
    saved.append(p_mesh)

    # 2. Time-step convergence plot (log-log RMSE vs dt with O(dt) reference slope)
    dt_vals = np.array([r["dt_s"] for r in dt_rows], dtype=np.float64)
    dt_rmse = np.array([r["final_rmse_K"] for r in dt_rows], dtype=np.float64)
    dt_l2 = np.array([r["overall_scaled_rel_l2"] for r in dt_rows], dtype=np.float64)
    ref_dt = dt_rmse[0] * (dt_vals / dt_vals[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.loglog(dt_vals, dt_rmse, "o-", label="FEM Final RMSE (K)")
    ax1.loglog(dt_vals, ref_dt, "k--", label=r"Reference $O(\Delta t)$ slope")
    ax1.set_xlabel("Time Step dt (s)")
    ax1.set_ylabel("Final RMSE (K)")
    ax1.set_title("Backward Euler Time-Step Convergence (1D Robin)")
    ax1.invert_xaxis()
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.loglog(dt_vals, dt_l2, "s-", color="tab:green", label="Overall Scaled Rel. L2")
    ax2.set_xlabel("Time Step dt (s)")
    ax2.set_ylabel("Scaled Relative L2 Error")
    ax2.set_title("Space-Time Scaled Rel. L2 vs Time Step")
    ax2.invert_xaxis()
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()
    p_dt = out / "timestep_convergence.png"
    fig.tight_layout()
    fig.savefig(p_dt, dpi=150)
    plt.close(fig)
    saved.append(p_dt)

    # 3. Default ramped turbine-section benchmark temperature & energy distribution
    x_mm = default_sol.mesh.p[0] * 1e3
    y_mm = default_sol.mesh.p[1] * 1e3
    tri_mm = mtri.Triangulation(x_mm, y_mm, default_sol.mesh.t.T)
    idx_list = [
        int(round(0.25 * (default_sol.t_s.size - 1))),
        int(round(0.50 * (default_sol.t_s.size - 1))),
        int(default_sol.t_s.size - 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    vmin = float(np.min(default_sol.temperature_K))
    vmax = float(np.max(default_sol.temperature_K))
    levels = np.linspace(vmin, vmax + 1e-6, 25)
    for ax, idx in zip(axes, idx_list, strict=True):
        cf = ax.tricontourf(tri_mm, default_sol.temperature_K[idx], levels=levels, cmap="inferno")
        ax.set_title(f"Default Benchmark t={default_sol.t_s[idx]:.1f} s")
        ax.set_xlabel("x (mm)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("y (mm)")
    fig.colorbar(cf, ax=axes, label="T (K)", shrink=0.85)
    p_def = out / "default_benchmark_temperature.png"
    fig.savefig(p_def, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_def)

    return saved


def common_interior_points(
    meshes: list[sf.MeshTri],
    *,
    n_grid_x: int = 41,
    n_grid_y: int = 21,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find deterministic Cartesian evaluation points lying strictly inside every mesh."""
    x_min = max(float(np.min(m.p[0])) for m in meshes)
    x_max = min(float(np.max(m.p[0])) for m in meshes)
    y_min = max(float(np.min(m.p[1])) for m in meshes)
    y_max = min(float(np.max(m.p[1])) for m in meshes)

    xs = np.linspace(x_min + 1e-4, x_max - 1e-4, n_grid_x, dtype=np.float64)
    ys = np.linspace(y_min + 1e-4, y_max - 1e-4, n_grid_y, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    cand_x = gx.ravel()
    cand_y = gy.ravel()

    inside = np.ones(cand_x.shape[0], dtype=bool)
    for m in meshes:
        tf = mtri.Triangulation(m.p[0], m.p[1], m.t.T).get_trifinder()
        inside &= tf(cand_x, cand_y) >= 0

    if not np.any(inside):
        raise ValidationError("No shared interior points found across provided meshes")
    return cand_x[inside], cand_y[inside]


def run_blade_mesh_convergence(
    *,
    conditions: ThermalConditions | None = None,
    material: MaterialProperties | None = None,
    h_targets_m: tuple[float, ...] = (0.0016, 0.0010, 0.0006, 0.0004),
    labels: tuple[str, ...] = ("coarse", "medium", "fine", "reference"),
    dt_s: float = 0.25,
    t_max_s: float = 20.0,
) -> tuple[list[dict[str, Any]], list[tuple[FEMSolution, BladeMeshData]]]:
    """Run coarse -> medium -> fine -> reference convergence on synthetic holed blade fixture."""
    cond = conditions or ThermalConditions()
    mat = material or MaterialProperties()
    solver = FEMHeatSolver()

    solutions: list[tuple[FEMSolution, BladeMeshData]] = []
    for h_val in h_targets_m:
        mesh, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=h_val)
        sol = solver.solve(
            mesh,
            mat,
            cond,
            run_config=FEMRunConfig(dt_s=dt_s, t_max_s=t_max_s, compute_energy_balance=True),
        )
        solutions.append((sol, mesh_data))

    eval_x, eval_y = common_interior_points(
        [s.mesh for s, _ in solutions], n_grid_x=51, n_grid_y=25
    )
    ref_sol, _ = solutions[-1]
    T_ref_final = ref_sol.evaluate_at_points(eval_x, eval_y, time_index=-1)
    T_eval_prev: NDArray[np.float64] | None = None

    rows: list[dict[str, Any]] = []
    for idx, ((sol, mesh_data), h_val, lbl) in enumerate(
        zip(solutions, h_targets_m, labels, strict=True)
    ):
        T_eval = sol.evaluate_at_points(eval_x, eval_y, time_index=-1)
        ref_metrics = compute_error_metrics(
            T_eval, T_ref_final, T_offset_K=cond.initial_temperature_K
        )
        diff_prev: dict[str, float] | None = None
        if T_eval_prev is not None:
            diff_metrics = compute_error_metrics(
                T_eval, T_eval_prev, T_offset_K=cond.initial_temperature_K
            )
            diff_prev = diff_metrics.to_dict()
        T_eval_prev = T_eval
        assert sol.energy_balance is not None
        rows.append(
            {
                "label": lbl,
                "h_target_m": float(h_val),
                "n_nodes": sol.mesh_info.n_nodes,
                "n_elements": sol.mesh_info.n_elements,
                "h_min_m": sol.mesh_info.h_min_m,
                "h_max_m": sol.mesh_info.h_max_m,
                "n_eval_points": int(eval_x.size),
                "is_synthetic_fixture": mesh_data.is_synthetic_fixture,
                "final_temp_min_K": float(np.min(sol.temperature_K[-1])),
                "final_temp_max_K": float(np.max(sol.temperature_K[-1])),
                "final_temp_mean_K": float(np.mean(sol.temperature_K[-1])),
                "vs_reference_metrics": ref_metrics.to_dict(),
                "vs_previous_mesh_diff": diff_prev,
                "energy_relative_residual": sol.energy_balance.relative_residual,
                "wall_time_s": sol.solver_metadata["wall_time_s"],
                "is_reference": idx == len(solutions) - 1,
            }
        )
    return rows, solutions


def run_blade_timestep_convergence(
    *,
    mesh: sf.MeshTri | None = None,
    conditions: ThermalConditions | None = None,
    material: MaterialProperties | None = None,
    dts_s: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125, 0.05),
    t_max_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Run Backward Euler time-step convergence on multiply-connected blade/holed mesh."""
    if mesh is None:
        mesh, _ = create_synthetic_holed_mesh_fixture(h_target_m=0.0008)
    cond = conditions or ThermalConditions()
    mat = material or MaterialProperties()
    solver = FEMHeatSolver()

    sols = [
        solver.solve(
            mesh,
            mat,
            cond,
            run_config=FEMRunConfig(dt_s=dt, t_max_s=t_max_s, compute_energy_balance=True),
        )
        for dt in dts_s
    ]
    T_ref_final = sols[-1].temperature_K[-1]
    rows: list[dict[str, Any]] = []
    for idx, (dt, sol) in enumerate(zip(dts_s, sols, strict=True)):
        metrics = compute_error_metrics(
            sol.temperature_K[-1], T_ref_final, T_offset_K=cond.initial_temperature_K
        )
        diff_prev = (
            compute_error_metrics(
                sol.temperature_K[-1],
                sols[idx - 1].temperature_K[-1],
                T_offset_K=cond.initial_temperature_K,
            ).to_dict()
            if idx > 0
            else None
        )
        assert sol.energy_balance is not None
        rows.append(
            {
                "dt_s": float(dt),
                "n_steps": sol.solver_metadata["n_steps"],
                "mesh_fourier_number": sol.solver_metadata["mesh_fourier_number"],
                "vs_finest_dt_metrics": metrics.to_dict(),
                "vs_previous_dt_diff": diff_prev,
                "energy_relative_residual": sol.energy_balance.relative_residual,
                "wall_time_s": sol.solver_metadata["wall_time_s"],
                "is_reference": idx == len(sols) - 1,
            }
        )
    for idx in range(1, len(rows) - 1):
        dt_ratio = rows[idx - 1]["dt_s"] / rows[idx]["dt_s"]
        err_prev = rows[idx - 1]["vs_finest_dt_metrics"]["rmse_K"]
        err_curr = rows[idx]["vs_finest_dt_metrics"]["rmse_K"]
        if err_curr > 0.0:
            rows[idx]["observed_temporal_order"] = math.log(err_prev / err_curr) / math.log(
                dt_ratio
            )
    return rows


def generate_day6_blade_plots(
    *,
    sol: FEMSolution,
    mesh_data: BladeMeshData,
    mesh_conv_rows: list[dict[str, Any]],
    dt_conv_rows: list[dict[str, Any]],
    output_dir: str | Path,
) -> list[Path]:
    """Generate all 8 Day 6 blade-section FEM and convergence visualizations."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    x_mm = sol.mesh.p[0] * 1e3
    y_mm = sol.mesh.p[1] * 1e3
    tri_mm = mtri.Triangulation(x_mm, y_mm, sol.mesh.t.T)

    # 1. Multiply-connected blade/holed mesh
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.triplot(tri_mm, color="steelblue", linewidth=0.55)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(
        f"Multiply-Connected Section Mesh ({sol.mesh_info.n_nodes} nodes, "
        f"{sol.mesh_info.n_elements} elements)"
    )
    ax.set_aspect("equal")
    p1 = out / "blade_mesh.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Mesh with boundary tags
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.triplot(tri_mm, color="lightgray", linewidth=0.4)
    palette = plt.get_cmap("tab10")
    unique_tags = sorted(set(int(t) for t in mesh_data.boundary_tags))
    for c_idx, tag_id in enumerate(unique_tags):
        tag_name = mesh_data.tag_names[tag_id]
        mask = mesh_data.boundary_tags == tag_id
        edges_sub = mesh_data.boundary_edges[mask]
        color = palette(c_idx % 10)
        for edge_i, (u, v) in enumerate(edges_sub):
            ax.plot(
                [x_mm[u], x_mm[v]],
                [y_mm[u], y_mm[v]],
                color=color,
                linewidth=2.2,
                label=tag_name if edge_i == 0 else None,
            )
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Mesh Boundary Tags (Outer Surfaces & Cooling Holes)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    p2 = out / "blade_mesh_boundary_tags.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Cooling-hole boundary identification
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.triplot(tri_mm, color="lightgray", linewidth=0.4)
    outer_labeled = False
    cool_labeled = False
    for (u, v), tag_id in zip(mesh_data.boundary_edges, mesh_data.boundary_tags, strict=True):
        tname = mesh_data.tag_names[int(tag_id)]
        if is_cooling_boundary_tag(tname):
            ax.plot(
                [x_mm[u], x_mm[v]],
                [y_mm[u], y_mm[v]],
                color="tab:blue",
                linewidth=2.5,
                label="Cooling-hole wall (Robin h_c)" if not cool_labeled else None,
            )
            cool_labeled = True
        elif is_outer_boundary_tag(tname):
            ax.plot(
                [x_mm[u], x_mm[v]],
                [y_mm[u], y_mm[v]],
                color="tab:red",
                linewidth=2.0,
                label="Outer gas surface (Robin h_g*h_scale)" if not outer_labeled else None,
            )
            outer_labeled = True
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Identified Outer Gas vs. Cooling-Hole Convective Boundaries")
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    p3 = out / "cooling_hole_boundaries.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Initial temperature distribution
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    cf0 = ax.tricontourf(tri_mm, sol.temperature_K[0], levels=16, cmap="inferno")
    fig.colorbar(cf0, ax=ax, label="T (K)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Initial Temperature Distribution T(x, y, t=0 s)")
    ax.set_aspect("equal")
    p4 = out / "blade_initial_temperature.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Transient temperature heatmaps
    idx_times = [
        int(round(0.25 * (sol.t_s.size - 1))),
        int(round(0.50 * (sol.t_s.size - 1))),
        int(sol.t_s.size - 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.5), sharey=True)
    vmin = float(np.min(sol.temperature_K))
    vmax = float(np.max(sol.temperature_K))
    levels = np.linspace(vmin, vmax + 1e-6, 25)
    for ax, idx in zip(axes, idx_times, strict=True):
        cf = ax.tricontourf(tri_mm, sol.temperature_K[idx], levels=levels, cmap="inferno")
        ax.set_title(f"t = {sol.t_s[idx]:.1f} s")
        ax.set_xlabel("x (mm)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("y (mm)")
    fig.colorbar(cf, ax=axes, label="T (K)", shrink=0.85)
    p5 = out / "blade_temperature_heatmaps.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # 6. Temperature evolution at selected points (outer, mid-solid, near-hole)
    outer_nodes = [
        int(idx)
        for idx, (u, _) in enumerate(mesh_data.boundary_edges)
        if is_outer_boundary_tag(mesh_data.tag_names[int(mesh_data.boundary_tags[idx])])
    ]
    cool_nodes = [
        int(idx)
        for idx, (u, _) in enumerate(mesh_data.boundary_edges)
        if is_cooling_boundary_tag(mesh_data.tag_names[int(mesh_data.boundary_tags[idx])])
    ]
    node_outer = int(mesh_data.boundary_edges[outer_nodes[0], 0]) if outer_nodes else 0
    node_cool = int(mesh_data.boundary_edges[cool_nodes[0], 0]) if cool_nodes else 1
    node_mid = int(np.argmin(np.hypot(x_mm - np.mean(x_mm), y_mm - np.mean(y_mm))))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for n_id, lbl in (
        (node_outer, f"Outer surface ({x_mm[node_outer]:.1f}, {y_mm[node_outer]:.1f} mm)"),
        (node_mid, f"Interior ({x_mm[node_mid]:.1f}, {y_mm[node_mid]:.1f} mm)"),
        (node_cool, f"Cooling-hole wall ({x_mm[node_cool]:.1f}, {y_mm[node_cool]:.1f} mm)"),
    ):
        ax.plot(sol.t_s, sol.temperature_K[:, n_id], label=lbl)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title("Transient Temperature Evolution at Selected Locations")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    p6 = out / "blade_temperature_evolution.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # 7. Mesh convergence plot (excluding self-zero reference row)
    non_ref_m = [r for r in mesh_conv_rows if not r["is_reference"]]
    h_vals = np.array([r["h_max_m"] * 1e3 for r in non_ref_m], dtype=np.float64)
    rmse_m = np.array([r["vs_reference_metrics"]["rmse_K"] for r in non_ref_m], dtype=np.float64)
    l2_m = np.array(
        [r["vs_reference_metrics"]["scaled_relative_l2_error"] for r in non_ref_m],
        dtype=np.float64,
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax1.loglog(h_vals, rmse_m, "o-", label="RMSE vs Reference Mesh (K)")
    ax1.set_xlabel("Max Element Size h (mm)")
    ax1.set_ylabel("RMSE (K)")
    ax1.set_title("Multiply-Connected Section Mesh Convergence")
    ax1.invert_xaxis()
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.loglog(h_vals, l2_m, "s-", color="tab:orange", label="Scaled Rel. L2 vs Reference")
    ax2.set_xlabel("Max Element Size h (mm)")
    ax2.set_ylabel("Scaled Relative L2")
    ax2.set_title("Relative L2 vs Mesh Size")
    ax2.invert_xaxis()
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()
    p7 = out / "blade_mesh_convergence.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7)

    # 8. Time-step convergence plot (excluding self-zero reference row)
    non_ref_dt = [r for r in dt_conv_rows if not r["is_reference"]]
    dt_vals = np.array([r["dt_s"] for r in non_ref_dt], dtype=np.float64)
    rmse_dt = np.array([r["vs_finest_dt_metrics"]["rmse_K"] for r in non_ref_dt], dtype=np.float64)
    ref_slope = rmse_dt[0] * (dt_vals / dt_vals[0])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.loglog(dt_vals, rmse_dt, "o-", label="Final RMSE vs dt_ref=0.05 s")
    ax.loglog(dt_vals, ref_slope, "k--", label=r"Reference $O(\Delta t)$ slope")
    ax.set_xlabel("Time Step dt (s)")
    ax.set_ylabel("Final RMSE (K)")
    ax.set_title("Backward Euler Time-Step Convergence (Blade/Holed Section)")
    ax.invert_xaxis()
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    p8 = out / "blade_timestep_convergence.png"
    fig.tight_layout()
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved.append(p8)

    # 9. Energy-balance plot on multiply-connected blade/holed mesh
    if sol.energy_balance is not None:
        eb = sol.energy_balance
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.0))
        ax1.plot(eb.t_s, eb.delta_stored_energy_J_per_m / 1e3, label="Stored Energy Change (kJ/m)")
        ax1.plot(
            eb.t_s,
            (eb.cumulative_heat_generated_J_per_m - eb.cumulative_convective_loss_J_per_m) / 1e3,
            "--",
            label="Net Convective + Source Input (kJ/m)",
        )
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Thermal Energy (kJ/m)")
        ax1.set_title("Multiply-Connected Section Energy Balance")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(eb.t_s, eb.energy_residual_J_per_m)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Energy Residual (J/m)")
        ax2.set_title(f"Energy Balance Residual (rel={eb.relative_residual:.2e})")
        ax2.grid(True, alpha=0.3)
        p9 = out / "blade_energy_balance.png"
        fig.tight_layout()
        fig.savefig(p9, dpi=150)
        plt.close(fig)
        saved.append(p9)

    return saved


def plot_sensor_observations(
    *,
    nodes: NDArray[np.float64],
    triangles: NDArray[np.int32],
    final_temperature_K: NDArray[np.float64],
    sensor_x_m: NDArray[np.float64],
    sensor_y_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    clean_sensor_K: NDArray[np.float64],
    noisy_sensor_K: NDArray[np.float64],
    noise_std_K: float,
    output_path: str | Path,
) -> Path:
    """Plot sparse sensor locations over final FEM field alongside noisy time series."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tri_mm = mtri.Triangulation(nodes[:, 0] * 1e3, nodes[:, 1] * 1e3, triangles)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.0))
    cf = ax1.tricontourf(tri_mm, final_temperature_K, levels=24, cmap="inferno")
    fig.colorbar(cf, ax=ax1, label="T(t=20 s) (K)")
    ax1.scatter(
        sensor_x_m * 1e3,
        sensor_y_m * 1e3,
        c="cyan",
        edgecolors="black",
        s=45,
        zorder=5,
        label=f"{sensor_x_m.size} Sparse Sensors",
    )
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.set_title("Sparse Sensor Layout on Final Reference Field")
    ax1.set_aspect("equal")
    ax1.legend(loc="upper right", fontsize=8)

    pick_sensors = [0, sensor_x_m.size // 2, sensor_x_m.size - 1]
    for s_idx, col in zip(pick_sensors, ("tab:blue", "tab:orange", "tab:green"), strict=True):
        ax2.plot(t_s, clean_sensor_K[:, s_idx], color=col, label=f"Clean S{s_idx}")
        ax2.scatter(
            t_s[::3],
            noisy_sensor_K[::3, s_idx],
            color=col,
            s=14,
            alpha=0.75,
            label=f"Noisy S{s_idx} (std={noise_std_K:.1f} K)",
        )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Temperature (K)")
    ax2.set_title("Sparse Sensor Observations (Clean vs Gaussian Noise)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file
