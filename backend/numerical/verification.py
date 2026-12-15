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
from backend.numerical.mesh_utils import RectangularMeshSpec, create_rectangular_mesh  # noqa: E402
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
