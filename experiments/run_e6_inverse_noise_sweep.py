"""Experiment E6: Inverse parameter estimation noise-sweep benchmark runner.

Evaluates joint estimation of thermal conductivity ``k`` and outer gas-side
convection coefficient ``h_top`` across multiple sensor noise levels, measuring:
- Parameter estimation error (RMSE, relative error %, bias)
- Fisher Information CRLB efficiency ratio
- 90% and 95% confidence interval empirical coverage and interval width

Generates CSV/JSON comparison tables and Matplotlib comparison figures.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from discovery.identifiability import ThermalProblemSpec  # noqa: E402
from discovery.inverse import (  # noqa: E402
    InverseEstimationConfig,
    InverseNoiseSweepResult,
    run_inverse_noise_sweep,
)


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


def load_e6_config(config_path: Path) -> dict[str, Any]:
    """Load Experiment E6 YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(data).__name__}")
    return data


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_e6_plots(
    result: InverseNoiseSweepResult,
    figures_dir: Path,
) -> list[Path]:
    """Generate publication-quality Matplotlib figures for Experiment E6."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    rows = result.to_comparison_rows()
    noise = np.array([r["noise_std_K"] for r in rows], dtype=np.float64)

    k_true = result.true_spec.k_W_per_mK
    h_true = result.true_spec.h_top_W_per_m2K

    k_rmse = np.array([r["k_rmse"] for r in rows], dtype=np.float64)
    k_crlb = np.array([r["k_mean_crlb_std"] for r in rows], dtype=np.float64)
    k_rel_pct = 100.0 * k_rmse / k_true
    k_crlb_pct = 100.0 * k_crlb / k_true

    h_rmse = np.array([r["h_rmse"] for r in rows], dtype=np.float64)
    h_crlb = np.array([r["h_mean_crlb_std"] for r in rows], dtype=np.float64)
    h_rel_pct = 100.0 * h_rmse / h_true
    h_crlb_pct = 100.0 * h_crlb / h_true

    # 1. Estimation RMSE (vs CRLB bound) & Relative RMSE % vs Sensor Noise
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=160)
    axes[0].loglog(noise, k_rmse, "o-", color="#1f77b4", linewidth=2.2, label="Empirical RMSE(k)")
    axes[0].loglog(
        noise, k_crlb, "--", color="#1f77b4", alpha=0.75, linewidth=1.8, label="CRLB 1-sigma(k)"
    )
    ax0_r = axes[0].twinx()
    ax0_r.loglog(noise, h_rmse, "s-", color="#d62728", linewidth=2.2, label="Empirical RMSE(h)")
    ax0_r.loglog(
        noise, h_crlb, "--", color="#d62728", alpha=0.75, linewidth=1.8, label="CRLB 1-sigma(h)"
    )
    axes[0].set_xlabel("Sensor Noise $\\sigma_{obs}$ (K)", fontsize=9.5)
    axes[0].set_ylabel("Conductivity RMSE(k) [W/(m*K)]", color="#1f77b4", fontsize=9.5)
    ax0_r.set_ylabel("Convection RMSE(h) [W/(m^2*K)]", color="#d62728", fontsize=9.5)
    axes[0].set_title("SI Parameter RMSE vs Theoretical CRLB", fontsize=10.5, fontweight="bold")
    axes[0].grid(True, which="both", linestyle=":", alpha=0.55)
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax0_r.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, fontsize=8.0, loc="upper left")

    axes[1].loglog(
        noise, k_rel_pct, "o-", color="#1f77b4", linewidth=2.2, label="Relative RMSE(k) %"
    )
    axes[1].loglog(
        noise, k_crlb_pct, "--", color="#1f77b4", alpha=0.7, linewidth=1.6, label="CRLB %(k)"
    )
    axes[1].loglog(
        noise, h_rel_pct, "s-", color="#d62728", linewidth=2.2, label="Relative RMSE(h) %"
    )
    axes[1].loglog(
        noise, h_crlb_pct, "--", color="#d62728", alpha=0.7, linewidth=1.6, label="CRLB %(h)"
    )
    axes[1].set_xlabel("Sensor Noise $\\sigma_{obs}$ (K)", fontsize=9.5)
    axes[1].set_ylabel("Relative Parameter Error (%)", fontsize=9.5)
    axes[1].set_title(
        "Relative Estimation Error Scaling with Noise", fontsize=10.5, fontweight="bold"
    )
    axes[1].grid(True, which="both", linestyle=":", alpha=0.55)
    axes[1].legend(fontsize=8.2, loc="upper left")

    fig.suptitle(
        f"Experiment E6: Inverse Parameter Error vs Sensor Noise ({result.n_trials} trials/level, "
        f"{result.n_observations} obs/trial)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    p1 = figures_dir / "e6_estimation_error_vs_noise.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Confidence Interval Empirical Coverage & Interval Width vs Noise Level
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=160)
    k_cov95 = 100.0 * np.array([r["k_cov_95"] for r in rows], dtype=np.float64)
    h_cov95 = 100.0 * np.array([r["h_cov_95"] for r in rows], dtype=np.float64)
    k_cov90 = 100.0 * np.array([r["k_cov_90"] for r in rows], dtype=np.float64)
    h_cov90 = 100.0 * np.array([r["h_cov_90"] for r in rows], dtype=np.float64)

    axes2[0].semilogx(noise, k_cov95, "o-", color="#1f77b4", linewidth=2.0, label="k (95% CI)")
    axes2[0].semilogx(noise, h_cov95, "s-", color="#d62728", linewidth=2.0, label="h (95% CI)")
    axes2[0].semilogx(noise, k_cov90, "o--", color="#17becf", linewidth=1.6, label="k (90% CI)")
    axes2[0].semilogx(noise, h_cov90, "s--", color="#ff7f0e", linewidth=1.6, label="h (90% CI)")
    axes2[0].axhline(95.0, color="#222222", linestyle=":", linewidth=1.3, label="Nominal 95%")
    axes2[0].axhline(90.0, color="#666666", linestyle="-.", linewidth=1.3, label="Nominal 90%")
    axes2[0].set_ylim(60.0, 103.0)
    axes2[0].set_xlabel("Sensor Noise $\\sigma_{obs}$ (K)", fontsize=9.5)
    axes2[0].set_ylabel("Empirical Coverage (%)", fontsize=9.5)
    axes2[0].set_title(
        "Confidence Interval Empirical Coverage vs Nominal", fontsize=10.5, fontweight="bold"
    )
    axes2[0].grid(True, which="both", linestyle=":", alpha=0.55)
    axes2[0].legend(fontsize=8.0, loc="lower left", ncol=2)

    k_w95_pct = 100.0 * np.array([r["k_ci_width_95"] for r in rows], dtype=np.float64) / k_true
    h_w95_pct = 100.0 * np.array([r["h_ci_width_95"] for r in rows], dtype=np.float64) / h_true
    axes2[1].loglog(
        noise, k_w95_pct, "o-", color="#1f77b4", linewidth=2.2, label="95% CI Width / k (%)"
    )
    axes2[1].loglog(
        noise, h_w95_pct, "s-", color="#d62728", linewidth=2.2, label="95% CI Width / h (%)"
    )
    axes2[1].set_xlabel("Sensor Noise $\\sigma_{obs}$ (K)", fontsize=9.5)
    axes2[1].set_ylabel("Relative 95% CI Full Width (%)", fontsize=9.5)
    axes2[1].set_title(
        "CRLB 95% Confidence Interval Width vs Noise", fontsize=10.5, fontweight="bold"
    )
    axes2[1].grid(True, which="both", linestyle=":", alpha=0.55)
    axes2[1].legend(fontsize=8.5, loc="upper left")

    fig2.suptitle(
        "Experiment E6: Confidence Interval Calibration & Width Across Noise Levels",
        fontsize=12,
        fontweight="bold",
    )
    fig2.tight_layout()
    p2 = figures_dir / "e6_ci_coverage_and_width_vs_noise.png"
    fig2.savefig(p2, bbox_inches="tight")
    plt.close(fig2)
    saved_paths.append(p2)

    # 3. Joint (k, h) scatter across representative noise levels showing h/k ridge
    fig3, axes3 = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=160)
    rep_levels = [
        result.noise_levels_K[0],
        result.noise_levels_K[len(result.noise_levels_K) // 2],
        result.noise_levels_K[-1],
    ]
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    for sigma, col in zip(rep_levels, colors, strict=True):
        sub = [tr for tr in result.trial_rows if tr["noise_std_K"] == sigma]
        ks = [tr["k_est"] for tr in sub]
        hs = [tr["h_est"] for tr in sub]
        axes3[0].scatter(ks, hs, s=42, alpha=0.75, color=col, label=f"$\\sigma={sigma}$ K")
    axes3[0].axvline(k_true, color="#222222", linestyle="--", linewidth=1.1)
    axes3[0].axhline(h_true, color="#222222", linestyle="--", linewidth=1.1)
    axes3[0].scatter(
        [k_true],
        [h_true],
        marker="*",
        s=180,
        color="gold",
        edgecolors="black",
        zorder=6,
        label="Truth",
    )
    axes3[0].set_xlabel("Estimated $k$ [W/(m*K)]", fontsize=9.5)
    axes3[0].set_ylabel("Estimated $h_{top}$ [W/(m^2*K)]", fontsize=9.5)
    axes3[0].set_title(
        "Joint $(k, h)$ Estimate Spread Across Noise Levels", fontsize=10.5, fontweight="bold"
    )
    axes3[0].grid(True, linestyle=":", alpha=0.55)
    axes3[0].legend(fontsize=8.5, loc="upper left")

    k_eff = [r["k_crlb_eff"] for r in rows]
    h_eff = [r["h_crlb_eff"] for r in rows]
    x_pos = np.arange(len(noise))
    w = 0.36
    axes3[1].bar(x_pos - w / 2, k_eff, w, color="#1f77b4", label="CRLB Eff. (k)")
    axes3[1].bar(x_pos + w / 2, h_eff, w, color="#d62728", label="CRLB Eff. (h)")
    axes3[1].axhline(1.0, color="#222222", linestyle="--", linewidth=1.3, label="Ideal CRLB (1.0)")
    axes3[1].set_xticks(x_pos)
    axes3[1].set_xticklabels([f"{lv:g}" for lv in noise])
    axes3[1].set_xlabel("Sensor Noise $\\sigma_{obs}$ (K)", fontsize=9.5)
    axes3[1].set_ylabel("RMSE / Mean CRLB Std", fontsize=9.5)
    axes3[1].set_title(
        "CRLB Statistical Efficiency Ratio vs Noise", fontsize=10.5, fontweight="bold"
    )
    axes3[1].grid(True, axis="y", linestyle=":", alpha=0.55)
    axes3[1].legend(fontsize=8.5)

    fig3.tight_layout()
    p3 = figures_dir / "e6_parameter_distribution_and_efficiency.png"
    fig3.savefig(p3, bbox_inches="tight")
    plt.close(fig3)
    saved_paths.append(p3)

    return saved_paths


def run_e6_experiment(
    *,
    config_path: Path | None = None,
    results_dir: Path | None = None,
    figures_dir: Path | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute Experiment E6 end-to-end and write CSV, JSON, and PNG outputs."""
    cfg_path = config_path or (
        REPO_ROOT / "experiments" / "configurations" / "e6_inverse_noise_sweep.yaml"
    )
    res_dir = results_dir or (REPO_ROOT / "experiments" / "results")
    fig_dir = figures_dir or (REPO_ROOT / "experiments" / "figures")
    res_dir.mkdir(parents=True, exist_ok=True)

    config = load_e6_config(cfg_path)
    dom = config["domain"]
    phys = config["true_physics"]
    guess = config["initial_guess"]
    sens = config["sensors"]
    exp = config["experiment"]

    true_spec = ThermalProblemSpec(
        Lx_m=float(dom["Lx_m"]),
        Ly_m=float(dom["Ly_m"]),
        t_max_s=float(dom["t_max_s"]),
        k_W_per_mK=float(phys["k_W_per_mK"]),
        rho_kg_per_m3=float(phys["rho_kg_per_m3"]),
        cp_J_per_kgK=float(phys["cp_J_per_kgK"]),
        T0_K=float(phys["T0_K"]),
        T_gas_K=float(phys["T_gas_K"]),
        h_top_W_per_m2K=float(phys["h_top_W_per_m2K"]),
        h_cool_W_per_m2K=float(phys["h_cool_W_per_m2K"]),
        T_cool_K=float(phys["T_cool_K"]),
        Q_W_per_m3=float(phys["Q_W_per_m3"]),
    )
    initial_spec = true_spec.with_parameters(
        {
            "k_W_per_mK": float(guess["k_W_per_mK"]),
            "h_top_W_per_m2K": float(guess["h_top_W_per_m2K"]),
        }
    )

    y_vals = np.asarray(sens["y_positions_m"], dtype=np.float64)
    t_vals = np.asarray(sens["t_samples_s"], dtype=np.float64)
    y_grid, t_grid = np.meshgrid(y_vals, t_vals, indexing="ij")
    y_obs = y_grid.ravel()
    t_obs = t_grid.ravel()
    x_obs = np.full_like(y_obs, float(sens["x_fixed_m"]), dtype=np.float64)

    est_cfg = InverseEstimationConfig(
        param_names=("k_W_per_mK", "h_top_W_per_m2K"),
        max_nfev=int(exp["max_nfev"]),
        condition_threshold=float(exp["condition_threshold"]),
        confidence_level=0.95,
        n_restarts=int(exp["n_restarts"]),
        seed=int(config["seed"]),
    )

    e6_result = run_inverse_noise_sweep(
        x_obs,
        y_obs,
        t_obs,
        true_spec,
        initial_spec,
        exp["noise_levels_K"],
        n_trials=int(exp["n_trials"]),
        config=est_cfg,
        base_seed=int(config["seed"]),
    )

    saved_plots: list[Path] = []
    if generate_plots:
        saved_plots = generate_e6_plots(e6_result, fig_dir)

    summary_csv = res_dir / "e6_inverse_noise_summary.csv"
    trials_csv = res_dir / "e6_inverse_noise_trials.csv"
    summary_json = res_dir / "e6_inverse_noise_results.json"

    _write_csv(summary_csv, e6_result.to_comparison_rows())
    _write_csv(trials_csv, list(e6_result.trial_rows))

    payload = {
        "metadata": {
            "experiment_id": str(config.get("experiment_id", "E6")),
            "name": str(config.get("name", "inverse_parameter_noise_sweep")),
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
        "results": e6_result.to_dict(),
        "artifacts": {
            "summary_csv": os.path.relpath(summary_csv, REPO_ROOT).replace("\\", "/"),
            "trials_csv": os.path.relpath(trials_csv, REPO_ROOT).replace("\\", "/"),
            "figures": [os.path.relpath(p, REPO_ROOT).replace("\\", "/") for p in saved_plots],
        },
    }
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return {
        "e6_result": e6_result,
        "payload": payload,
        "summary_csv": summary_csv,
        "trials_csv": trials_csv,
        "summary_json": summary_json,
        "figures": saved_plots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AeroTwin Experiment E6 (Inverse Estimation Under Sensor Noise)."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML configuration.")
    parser.add_argument(
        "--results-dir", type=Path, default=None, help="Directory for CSV/JSON outputs."
    )
    parser.add_argument("--figures-dir", type=Path, default=None, help="Directory for PNG figures.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating Matplotlib plots.")
    args = parser.parse_args()

    out = run_e6_experiment(
        config_path=args.config,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        generate_plots=not args.no_plots,
    )
    e6: InverseNoiseSweepResult = out["e6_result"]
    print(
        f"Experiment E6 completed ({e6.n_trials} trials/level, "
        f"{e6.n_observations} observations, true k={e6.true_spec.k_W_per_mK}, "
        f"h={e6.true_spec.h_top_W_per_m2K})"
    )
    print(
        f"{'Noise(K)':>9} {'RMSE_k':>8} {'Err_k(%)':>9} {'Cov95_k':>8} "
        f"{'RMSE_h':>8} {'Err_h(%)':>9} {'Cov95_h':>8} {'Conv':>6}"
    )
    for row in e6.to_comparison_rows():
        print(
            f"{row['noise_std_K']:9.2f} {row['k_rmse']:8.3f} {row['k_rel_err_pct']:9.3f} "
            f"{row['k_cov_95']:8.2f} {row['h_rmse']:8.2f} {row['h_rel_err_pct']:9.3f} "
            f"{row['h_cov_95']:8.2f} {row['convergence_rate']:6.2f}"
        )


if __name__ == "__main__":
    main()
