"""Experiment E5: Closed-loop thermal sensor placement benchmark runner.

Compares greedy covariance-reduction sensor selection (``recommend_sensors``)
against non-covariance-reducing (``top_variance``), geometric space-filling
(``maximin``, ``uniform_grid``), and ``random`` baselines across multi-seed
trials, measuring temperature prediction error before and after adding sensors
and generating summary CSV/JSON artifacts and Matplotlib comparison figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import scipy
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from discovery.identifiability import (  # noqa: E402
    ThermalProblemSpec,
    analytical_robin_slab_temperature,
)
from discovery.sensor_placement import (  # noqa: E402
    CoolingHole,
    ExperimentE5Result,
    run_closed_loop_sensor_experiment,
)

STRATEGY_LABELS: dict[str, str] = {
    "recommended": "Recommended (Var + CovRed)",
    "trace_reduction": "Recommended (Trace CovRed)",
    "top_variance": "Baseline: Top-Var (No CovRed)",
    "maximin": "Baseline: Maximin Geometric",
    "uniform_grid": "Baseline: Uniform Grid",
    "random": "Baseline: Random Feasible",
}

STRATEGY_COLORS: dict[str, str] = {
    "recommended": "#1f77b4",
    "trace_reduction": "#17becf",
    "top_variance": "#ff7f0e",
    "maximin": "#2ca02c",
    "uniform_grid": "#9467bd",
    "random": "#d62728",
}


def _get_git_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def load_e5_config(config_path: Path) -> dict[str, Any]:
    """Load Experiment E5 YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(data).__name__}")
    return data


def build_e5_thermal_ensemble(
    config: dict[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[CoolingHole],
]:
    """Synthesize AeroTwin 2D cooled-section prior ensemble and truth realizations."""
    dom = config["domain"]
    phys = config["physics"]
    exp = config["experiment"]

    gx = np.linspace(0.0, float(dom["Lx_m"]), int(dom["nx"]), dtype=np.float64)
    gy = np.linspace(0.0, float(dom["Ly_m"]), int(dom["ny"]), dtype=np.float64)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    t_eval = float(dom["t_eval_s"])

    holes = [CoolingHole.from_any(h) for h in config["holes"]]

    spec = ThermalProblemSpec(
        Lx_m=float(dom["Lx_m"]),
        Ly_m=float(dom["Ly_m"]),
        k_W_per_mK=float(phys["k_W_per_mK"]),
        rho_kg_per_m3=float(phys["rho_kg_per_m3"]),
        cp_J_per_kgK=float(phys["cp_J_per_kgK"]),
        T0_K=float(phys["T0_K"]),
        T_gas_K=float(phys["T_gas_peak_K"]),
        h_top_W_per_m2K=float(phys["h_top_W_per_m2K"]),
        h_cool_W_per_m2K=float(phys["h_cool_W_per_m2K"]),
        T_cool_K=float(phys["T_cool_K"]),
    )
    base_1d = analytical_robin_slab_temperature(
        xx.ravel(), yy.ravel(), np.full(xx.size, t_eval, dtype=np.float64), spec
    ).reshape(yy.shape)

    # Local cooling dips caused by internal cooling holes on the 2D slab baseline
    for h in holes:
        r_dist = np.hypot(xx - h.x_m, yy - h.y_m)
        hole_cool = 110.0 * np.exp(-(((np.maximum(r_dist - h.radius_m, 0.0)) / 0.0022) ** 2))
        base_1d = base_1d - hole_cool

    # Parametric sensitivities (k and h_top) + localized multi-scale modal uncertainty
    dk = 2.0
    dh = 120.0
    t_arr = np.full(xx.size, t_eval, dtype=np.float64)
    mode_k = (
        analytical_robin_slab_temperature(
            xx.ravel(),
            yy.ravel(),
            t_arr,
            ThermalProblemSpec(**{**spec.__dict__, "k_W_per_mK": spec.k_W_per_mK + dk}),
        )
        - analytical_robin_slab_temperature(
            xx.ravel(),
            yy.ravel(),
            t_arr,
            ThermalProblemSpec(**{**spec.__dict__, "k_W_per_mK": spec.k_W_per_mK - dk}),
        )
    ).reshape(yy.shape) / 2.0
    mode_h = (
        analytical_robin_slab_temperature(
            xx.ravel(),
            yy.ravel(),
            t_arr,
            ThermalProblemSpec(**{**spec.__dict__, "h_top_W_per_m2K": spec.h_top_W_per_m2K + dh}),
        )
        - analytical_robin_slab_temperature(
            xx.ravel(),
            yy.ravel(),
            t_arr,
            ThermalProblemSpec(**{**spec.__dict__, "h_top_W_per_m2K": spec.h_top_W_per_m2K - dh}),
        )
    ).reshape(yy.shape) / 2.0

    # Spatially localized uncertainty modes: gas-side hot streaks, ligament shear, hole-film
    modes = [
        mode_k * 1.4,
        mode_h * 1.6,
        22.0
        * np.exp(-((xx - 0.0030) ** 2 / (2 * 0.0026**2) + (yy - 0.0082) ** 2 / (2 * 0.0018**2))),
        20.0
        * np.exp(-((xx - 0.0170) ** 2 / (2 * 0.0026**2) + (yy - 0.0082) ** 2 / (2 * 0.0018**2))),
        18.0
        * np.exp(-((xx - 0.0100) ** 2 / (2 * 0.0025**2) + (yy - 0.0050) ** 2 / (2 * 0.0020**2))),
        15.0
        * np.exp(-((xx - 0.0100) ** 2 / (2 * 0.0030**2) + (yy - 0.0018) ** 2 / (2 * 0.0015**2))),
        14.0
        * np.exp(-((xx - holes[0].x_m) ** 2 + (yy - holes[0].y_m) ** 2) / (2 * 0.0030**2))
        * np.cos(2.0 * np.pi * (xx - holes[0].x_m) / 0.010),
        14.0
        * np.exp(-((xx - holes[1].x_m) ** 2 + (yy - holes[1].y_m) ** 2) / (2 * 0.0030**2))
        * np.sin(2.0 * np.pi * (yy - holes[1].y_m) / 0.008),
    ]
    mode_stack = np.stack(modes, axis=0)  # (M, Ny, Nx)

    rng = np.random.default_rng(int(config["seed"]))
    n_ens = int(exp["n_ensemble"])
    n_trials = int(exp["n_trials"])
    n_modes = mode_stack.shape[0]

    ens_coeffs = rng.normal(0.0, 1.0, size=(n_ens, n_modes))
    ens_coeffs -= np.mean(ens_coeffs, axis=0, keepdims=True)
    ensemble_fields = base_1d[None, :, :] + np.einsum("km,mij->kij", ens_coeffs, mode_stack)

    truth_coeffs = rng.normal(0.0, 1.0, size=(n_trials, n_modes))
    truth_fields = base_1d[None, :, :] + np.einsum("tm,mij->tij", truth_coeffs, mode_stack)

    return gx, gy, ensemble_fields, truth_fields, holes


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _draw_holes(
    ax: plt.Axes,
    holes: list[CoolingHole],
    hole_clearance_m: float,
    *,
    show_clearance: bool = True,
) -> None:
    for h in holes:
        ax.add_patch(
            Circle(
                (h.x_m * 1e3, h.y_m * 1e3),
                h.radius_m * 1e3,
                facecolor="#d9d9d9",
                edgecolor="#222222",
                linewidth=1.5,
                zorder=5,
            )
        )
        if show_clearance and hole_clearance_m > 0.0:
            ax.add_patch(
                Circle(
                    (h.x_m * 1e3, h.y_m * 1e3),
                    (h.radius_m + hole_clearance_m) * 1e3,
                    facecolor="none",
                    edgecolor="#222222",
                    linestyle="--",
                    linewidth=1.0,
                    zorder=5,
                )
            )


def generate_e5_plots(
    result: ExperimentE5Result,
    gx: np.ndarray,
    gy: np.ndarray,
    holes: list[CoolingHole],
    figures_dir: Path,
) -> list[Path]:
    """Generate publication-quality Matplotlib figures for Experiment E5."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    n_steps = result.n_sensors + 1
    x_steps = np.arange(n_steps)

    # 1. Closed-loop convergence curves (RMSE, Max Error, RMS Posterior Std)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    for strat in result.strategies:
        summary = result.summaries[strat]
        label = STRATEGY_LABELS.get(strat, strat)
        color = STRATEGY_COLORS.get(strat, "#333333")
        lw = 2.5 if strat in {"recommended", "trace_reduction"} else 1.8
        ls = "-" if strat in {"recommended", "trace_reduction"} else "--"

        rmse_m = np.asarray(summary.mean_rmse_trajectory_K)
        rmse_s = np.asarray(summary.std_rmse_trajectory_K)
        axes[0].plot(
            x_steps,
            rmse_m,
            label=label,
            color=color,
            linewidth=lw,
            linestyle=ls,
            marker="o",
            markersize=4,
        )
        axes[0].fill_between(
            x_steps,
            np.maximum(rmse_m - rmse_s, 0.0),
            rmse_m + rmse_s,
            color=color,
            alpha=0.10,
        )

        axes[1].plot(
            x_steps,
            summary.mean_max_error_trajectory_K,
            label=label,
            color=color,
            linewidth=lw,
            linestyle=ls,
            marker="s",
            markersize=4,
        )
        axes[2].plot(
            x_steps,
            summary.mean_rms_std_trajectory_K,
            label=label,
            color=color,
            linewidth=lw,
            linestyle=ls,
            marker="^",
            markersize=4,
        )

    titles = [
        "Field Temperature RMSE vs Added Sensors",
        "Max Absolute Error ($L_\\infty$) vs Added Sensors",
        "Domain RMS Ensemble Uncertainty vs Added Sensors",
    ]
    ylabels = ["RMSE (K)", "Max Absolute Error (K)", "RMS Posterior Std (K)"]
    for ax, title, ylabel in zip(axes, titles, ylabels, strict=True):
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Number of Closed-Loop Sensors ($m$)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(x_steps)
        ax.grid(True, linestyle=":", alpha=0.55)
    axes[0].legend(fontsize=7.8, loc="upper right")
    fig.suptitle(
        f"Experiment E5: Closed-Loop Sensor Placement Convergence ({result.n_trials} trials, "
        f"$\\sigma_{{obs}}$={result.noise_std_K} K)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    p1 = figures_dir / "e5_closed_loop_error_convergence.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Spatial layout comparison over prior std map (2x2 key strategies)
    panel_strategies = [
        s for s in ("recommended", "top_variance", "maximin", "random") if s in result.summaries
    ]
    seed0 = result.trials[0].trial_seed
    first_trials = {tr.strategy: tr for tr in result.trials if tr.trial_seed == seed0}
    xx_mm = gx * 1e3
    yy_mm = gy * 1e3
    prior_std_map = next(iter(first_trials.values())).placement.prior_std_K

    fig, axes2 = plt.subplots(2, 2, figsize=(12.5, 7.2), dpi=160, sharex=True, sharey=True)
    for ax, strat in zip(axes2.ravel(), panel_strategies, strict=False):
        tr = first_trials[strat]
        cf = ax.contourf(xx_mm, yy_mm, prior_std_map, levels=18, cmap="YlOrRd")
        _draw_holes(ax, holes, result.hole_clearance_m)
        ax.scatter(
            tr.placement.x_m * 1e3,
            tr.placement.y_m * 1e3,
            s=70,
            c="#0055aa",
            edgecolors="white",
            linewidths=1.2,
            zorder=7,
        )
        for s_item in tr.placement.sensors:
            ax.text(
                s_item.x_m * 1e3 + 0.25,
                s_item.y_m * 1e3 + 0.20,
                str(s_item.rank),
                color="#002244",
                fontsize=8,
                fontweight="bold",
                zorder=8,
            )
        summary = result.summaries[strat]
        ax.set_title(
            f"{STRATEGY_LABELS.get(strat, strat)}\n"
            f"RMSE: {summary.rmse_before_mean_K:.2f} -> {summary.rmse_after_mean_K:.2f} K "
            f"(-{summary.rmse_reduction_pct_mean:.1f}%)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_aspect("equal")
    for ax in axes2[1, :]:
        ax.set_xlabel("x (mm)", fontsize=9.5)
    for ax in axes2[:, 0]:
        ax.set_ylabel("y (mm)", fontsize=9.5)
    cbar = fig.colorbar(cf, ax=axes2.ravel().tolist(), shrink=0.92, pad=0.02)
    cbar.set_label("Prior Ensemble Std $\\sigma_0$ (K)", fontsize=9.5)
    fig.suptitle(
        "Experiment E5: Sensor Placements vs Prior Uncertainty & Cooling Holes",
        fontsize=12,
        fontweight="bold",
    )
    p2 = figures_dir / "e5_sensor_layouts_and_variance_map.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Before vs After Error Map + Strategy Reduction Bar Chart
    rep_trial = first_trials.get("recommended", result.trials[0])
    # Reconstruct matching truth index from trial 0
    # Wait: compute |prior_mean - truth| vs |post_mean - truth| via stored trial step metrics
    # Let's plot posterior std reduction ratio + before/after bar comparison across all strategies!
    fig, axes3 = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    names = list(result.strategies)
    x_pos = np.arange(len(names))
    before_rmse = [result.summaries[k].rmse_before_mean_K for k in names]
    after_rmse = [result.summaries[k].rmse_after_mean_K for k in names]
    after_err = [result.summaries[k].rmse_after_std_K for k in names]
    width = 0.36
    axes3[0].bar(x_pos - width / 2, before_rmse, width, label="Before ($m=0$)", color="#8c8c8c")
    axes3[0].bar(
        x_pos + width / 2,
        after_rmse,
        width,
        yerr=after_err,
        capsize=4,
        label=f"After ($m={result.n_sensors}$)",
        color=[STRATEGY_COLORS.get(k, "#1f77b4") for k in names],
    )
    axes3[0].set_xticks(x_pos)
    axes3[0].set_xticklabels([k.replace("_", "\n") for k in names], fontsize=8.5)
    axes3[0].set_ylabel("Field Temperature RMSE (K)", fontsize=9.5)
    axes3[0].set_title(
        "Temperature Prediction RMSE Before vs After Sensors",
        fontsize=10.5,
        fontweight="bold",
    )
    axes3[0].legend(fontsize=8.5)
    axes3[0].grid(True, axis="y", linestyle=":", alpha=0.55)

    # Right panel: Posterior std map after recommended sensors (masking interior cooling holes)
    yy_g, xx_g = np.meshgrid(gy, gx, indexing="ij")
    in_solid = np.ones_like(xx_g, dtype=bool)
    for h in holes:
        in_solid &= h.wall_distance(xx_g, yy_g) >= -1e-12
    solid_nan = np.where(in_solid, rep_trial.posterior_std_K, np.nan)
    cf3 = axes3[1].contourf(xx_mm, yy_mm, solid_nan, levels=18, cmap="viridis")
    _draw_holes(axes3[1], holes, result.hole_clearance_m)
    axes3[1].scatter(
        rep_trial.placement.x_m * 1e3,
        rep_trial.placement.y_m * 1e3,
        s=70,
        c="white",
        edgecolors="black",
        linewidths=1.2,
        zorder=7,
        label="Recommended sensors",
    )
    axes3[1].set_title(
        f"Posterior Uncertainty After $m={result.n_sensors}$ Recommended Sensors\n"
        f"(Variance reduction: {100.0 * rep_trial.placement.variance_reduction_ratio:.1f}%)",
        fontsize=10.0,
        fontweight="bold",
    )
    axes3[1].set_xlabel("x (mm)", fontsize=9.5)
    axes3[1].set_ylabel("y (mm)", fontsize=9.5)
    axes3[1].set_aspect("equal")
    cbar3 = fig.colorbar(cf3, ax=axes3[1], shrink=0.92)
    cbar3.set_label("Posterior Std $\\sigma_{post}$ (K)", fontsize=9.5)

    fig.tight_layout()
    p3 = figures_dir / "e5_before_after_error_comparison.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    return saved_paths


def run_e5_experiment(
    *,
    config_path: Path | None = None,
    results_dir: Path | None = None,
    figures_dir: Path | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute Experiment E5 end-to-end and write JSON, CSV, and PNG artifacts."""
    cfg_path = config_path or (
        REPO_ROOT / "experiments" / "configurations" / "e5_sensor_placement.yaml"
    )
    res_dir = results_dir or (REPO_ROOT / "experiments" / "results")
    fig_dir = figures_dir or (REPO_ROOT / "experiments" / "figures")
    res_dir.mkdir(parents=True, exist_ok=True)

    config = load_e5_config(cfg_path)
    gx, gy, ensemble_fields, truth_fields, holes = build_e5_thermal_ensemble(config)

    constraints = config["constraints"]
    exp = config["experiment"]
    e5_result = run_closed_loop_sensor_experiment(
        ensemble_fields,
        truth_fields,
        gx,
        gy,
        strategies=tuple(exp["strategies"]),
        n_sensors=int(exp["n_sensors"]),
        holes=holes,
        hole_clearance_m=float(constraints["hole_clearance_m"]),
        wall_clearance_m=float(constraints["wall_clearance_m"]),
        min_distance_m=float(constraints["min_distance_m"]),
        noise_std_K=float(exp["noise_std_K"]),
        base_seed=int(config["seed"]),
    )

    saved_plots: list[Path] = []
    if generate_plots:
        saved_plots = generate_e5_plots(e5_result, gx, gy, holes, fig_dir)

    comp_rows = e5_result.to_comparison_rows()
    traj_rows = e5_result.to_trajectory_rows()

    comp_csv = res_dir / "e5_strategy_comparison.csv"
    traj_csv = res_dir / "e5_sensor_trajectory.csv"
    summary_json = res_dir / "e5_closed_loop_results.json"

    _write_csv(comp_csv, comp_rows)
    _write_csv(traj_csv, traj_rows)

    payload = {
        "metadata": {
            "experiment_id": str(config.get("experiment_id", "E5")),
            "name": str(config.get("name", "closed_loop_sensor_placement")),
            "seed": int(config["seed"]),
            "git_hash": _get_git_hash(REPO_ROOT),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "matplotlib_version": matplotlib.__version__,
            "device": "cpu",
            "config_path": os.path.relpath(cfg_path, REPO_ROOT).replace("\\", "/"),
        },
        "config": config,
        "results": e5_result.to_dict(),
        "artifacts": {
            "comparison_csv": os.path.relpath(comp_csv, REPO_ROOT).replace("\\", "/"),
            "trajectory_csv": os.path.relpath(traj_csv, REPO_ROOT).replace("\\", "/"),
            "figures": [os.path.relpath(p, REPO_ROOT).replace("\\", "/") for p in saved_plots],
        },
    }
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return {
        "e5_result": e5_result,
        "payload": payload,
        "comparison_csv": comp_csv,
        "trajectory_csv": traj_csv,
        "summary_json": summary_json,
        "figures": saved_plots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AeroTwin Experiment E5 (Closed-Loop Sensor Placement)."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML configuration.")
    parser.add_argument(
        "--results-dir", type=Path, default=None, help="Directory for CSV/JSON outputs."
    )
    parser.add_argument("--figures-dir", type=Path, default=None, help="Directory for PNG figures.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating Matplotlib plots.")
    args = parser.parse_args()

    out = run_e5_experiment(
        config_path=args.config,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        generate_plots=not args.no_plots,
    )
    e5: ExperimentE5Result = out["e5_result"]
    print(
        f"Experiment E5 completed ({e5.n_trials} trials, {e5.n_sensors} sensors, "
        f"noise={e5.noise_std_K} K)"
    )
    header = (
        f"{'Strategy':<18} {'RMSE0(K)':>9} {'RMSE_end(K)':>12} "
        f"{'Red(%)':>8} {'MaxErr_end(K)':>14} {'VarRed(%)':>10}"
    )
    print(header)
    for row in e5.to_comparison_rows():
        print(
            f"{row['strategy']:<18} {row['rmse_before_K']:9.3f} {row['rmse_after_K']:12.3f} "
            f"{row['rmse_reduction_pct']:8.2f} {row['max_error_after_K']:14.3f} "
            f"{row['variance_reduction_pct']:10.2f}"
        )


if __name__ == "__main__":
    main()
