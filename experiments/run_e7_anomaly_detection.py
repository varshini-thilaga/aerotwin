"""Experiment E7: Thermal anomaly detection and fault localization runner.

Evaluates ``NormalEnvelope``, ``AnomalyDetector``, and ``AnomalyLocalizer``
across normal operating conditions and five injected fault regimes
(gradual hotspot, abrupt step hotspot, cooling blockage drop, subtle low-SNR
fault, and dual multi-fault), sweeping detector ``z_threshold`` values over
Monte Carlo trials to measure precision, recall, F1, false-positive rate,
AUROC, detection delay, and spatiotemporal localization accuracy.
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

from discovery.anomaly import (  # noqa: E402
    AnomalyDetector,
    AnomalyLocalizer,
    ExperimentE7Result,
    FaultScenarioSpec,
    NormalEnvelope,
    run_anomaly_detection_experiment,
)
from discovery.identifiability import (  # noqa: E402
    ThermalProblemSpec,
    analytical_robin_slab_temperature,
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


def load_e7_config(config_path: Path) -> dict[str, Any]:
    """Load Experiment E7 YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(data).__name__}")
    return data


def _gaussian_fault(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    t_grid: np.ndarray,
    *,
    amplitude_K: float,
    center_m: tuple[float, float],
    sigma_xy_m: float,
    onset_t_s: float,
    tau_rise_s: float,
) -> np.ndarray:
    cx, cy = center_m
    spatial = np.exp(-((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / (2.0 * sigma_xy_m**2))
    active = t_grid >= onset_t_s
    if tau_rise_s <= 0.0:
        temporal = active.astype(np.float64)
    else:
        temporal = active * (1.0 - np.exp(-np.maximum(t_grid - onset_t_s, 0.0) / tau_rise_s))
    return float(amplitude_K) * spatial * temporal


def build_e7_benchmark(
    config: dict[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[FaultScenarioSpec],
]:
    """Construct spatiotemporal sensor grid, ensemble baseline, and E7 fault scenarios."""
    dom = config["domain"]
    phys = config["physics"]
    exp = config["experiment"]

    xs = np.linspace(0.001, float(dom["Lx_m"]) - 0.001, int(dom["nx"]), dtype=np.float64)
    ys = np.linspace(0.001, float(dom["Ly_m"]) - 0.001, int(dom["ny"]), dtype=np.float64)
    ts = np.linspace(1.0, float(dom["t_max_s"]), int(dom["nt"]), dtype=np.float64)
    t_grid, y_grid, x_grid = np.meshgrid(ts, ys, xs, indexing="ij")

    spec = ThermalProblemSpec(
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
    )
    clean_field = analytical_robin_slab_temperature(
        x_grid.ravel(), y_grid.ravel(), t_grid.ravel(), spec
    ).reshape(t_grid.shape)

    # Synthetic ensemble spread representing parameter/epistemic uncertainty
    ens_sigma = 1.2 + 1.4 * (y_grid / spec.Ly_m)
    rng = np.random.default_rng(int(config["seed"]))
    n_ens = int(exp["n_ensemble"])
    ens_deltas = rng.normal(0.0, 1.0, size=(n_ens, *clean_field.shape)) * ens_sigma[None, ...]
    ens_deltas -= np.mean(ens_deltas, axis=0, keepdims=True)
    ensemble_preds = clean_field[None, ...] + ens_deltas

    shift_zero = np.zeros_like(clean_field)
    shift_gradual = _gaussian_fault(
        x_grid,
        y_grid,
        t_grid,
        amplitude_K=65.0,
        center_m=(0.014, 0.007),
        sigma_xy_m=0.0022,
        onset_t_s=6.0,
        tau_rise_s=2.0,
    )
    shift_step = _gaussian_fault(
        x_grid,
        y_grid,
        t_grid,
        amplitude_K=50.0,
        center_m=(0.005, 0.008),
        sigma_xy_m=0.0022,
        onset_t_s=10.0,
        tau_rise_s=0.0,
    )
    shift_cooling = _gaussian_fault(
        x_grid,
        y_grid,
        t_grid,
        amplitude_K=-55.0,
        center_m=(0.010, 0.002),
        sigma_xy_m=0.0022,
        onset_t_s=8.0,
        tau_rise_s=1.5,
    )
    shift_subtle = _gaussian_fault(
        x_grid,
        y_grid,
        t_grid,
        amplitude_K=22.0,
        center_m=(0.008, 0.006),
        sigma_xy_m=0.0024,
        onset_t_s=7.0,
        tau_rise_s=2.0,
    )
    shift_multi = _gaussian_fault(
        x_grid,
        y_grid,
        t_grid,
        amplitude_K=62.0,
        center_m=(0.015, 0.008),
        sigma_xy_m=0.0018,
        onset_t_s=5.0,
        tau_rise_s=1.0,
    ) + _gaussian_fault(
        x_grid,
        y_grid,
        t_grid,
        amplitude_K=-45.0,
        center_m=(0.005, 0.002),
        sigma_xy_m=0.0018,
        onset_t_s=12.0,
        tau_rise_s=1.0,
    )

    scenarios = [
        FaultScenarioSpec(
            name="normal_nominal",
            fault_type="normal",
            injected_shift_K=shift_zero,
            is_fault_scenario=False,
        ),
        FaultScenarioSpec(
            name="hotspot_gradual",
            fault_type="positive_hotspot_gradual",
            injected_shift_K=shift_gradual,
            is_fault_scenario=True,
            true_center_m=(0.014, 0.007),
            true_onset_t_s=6.0,
            true_peak_t_s=20.0,
            expected_polarity="positive_hotspot",
            expected_n_clusters=1,
        ),
        FaultScenarioSpec(
            name="hotspot_step",
            fault_type="positive_hotspot_step",
            injected_shift_K=shift_step,
            is_fault_scenario=True,
            true_center_m=(0.005, 0.008),
            true_onset_t_s=10.0,
            true_peak_t_s=10.0,
            expected_polarity="positive_hotspot",
            expected_n_clusters=1,
        ),
        FaultScenarioSpec(
            name="cooling_drop",
            fault_type="negative_coldspot_gradual",
            injected_shift_K=shift_cooling,
            is_fault_scenario=True,
            true_center_m=(0.010, 0.002),
            true_onset_t_s=8.0,
            true_peak_t_s=20.0,
            expected_polarity="negative_coldspot",
            expected_n_clusters=1,
        ),
        FaultScenarioSpec(
            name="subtle_fault",
            fault_type="low_snr_hotspot",
            injected_shift_K=shift_subtle,
            is_fault_scenario=True,
            true_center_m=(0.008, 0.006),
            true_onset_t_s=7.0,
            true_peak_t_s=20.0,
            expected_polarity="positive_hotspot",
            expected_n_clusters=1,
        ),
        FaultScenarioSpec(
            name="multi_fault",
            fault_type="dual_hotspot_and_coldspot",
            injected_shift_K=shift_multi,
            is_fault_scenario=True,
            true_center_m=(0.015, 0.008),
            true_onset_t_s=5.0,
            true_peak_t_s=20.0,
            expected_polarity="positive_hotspot",
            expected_n_clusters=2,
        ),
    ]
    return x_grid, y_grid, t_grid, ensemble_preds, clean_field, scenarios


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_e7_plots(
    result: ExperimentE7Result,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    t_grid: np.ndarray,
    ensemble_preds: np.ndarray,
    clean_field: np.ndarray,
    scenarios: list[FaultScenarioSpec],
    *,
    noise_std_K: float,
    default_z: float,
    spatial_radius_m: float,
    time_gap_s: float,
    seed: int,
    figures_dir: Path,
) -> list[Path]:
    """Generate comparison figures for Experiment E7."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    by_st = result.by_scenario_and_threshold()
    z_vals = np.array(result.z_thresholds, dtype=np.float64)

    fault_scens = [s for s in scenarios if s.is_fault_scenario]
    colors = {
        "hotspot_gradual": "#1f77b4",
        "hotspot_step": "#2ca02c",
        "cooling_drop": "#17becf",
        "subtle_fault": "#ff7f0e",
        "multi_fault": "#9467bd",
    }

    # 1. Precision, Recall, F1 Score, and False-Positive Rate vs z_threshold
    fig1, axes1 = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=160, sharex=True)
    for scen in fault_scens:
        col = colors.get(scen.name, "#333333")
        precs = [by_st[(scen.name, z)].mean_precision for z in result.z_thresholds]
        recs = [by_st[(scen.name, z)].mean_recall for z in result.z_thresholds]
        f1s = [by_st[(scen.name, z)].mean_f1_score for z in result.z_thresholds]
        axes1[0, 0].plot(z_vals, precs, "o-", color=col, linewidth=2.0, label=scen.name)
        axes1[0, 1].plot(z_vals, recs, "s-", color=col, linewidth=2.0, label=scen.name)
        axes1[1, 0].plot(z_vals, f1s, "^-", color=col, linewidth=2.0, label=scen.name)

    fpr_normal = [100.0 * by_st[("normal_nominal", z)].mean_fpr for z in result.z_thresholds]
    axes1[1, 1].plot(
        z_vals,
        fpr_normal,
        "D-",
        color="#d62728",
        linewidth=2.2,
        label="normal_nominal (FPR %)",
    )
    for scen in ("hotspot_gradual", "subtle_fault"):
        fpr_s = [100.0 * by_st[(scen, z)].mean_fpr for z in result.z_thresholds]
        axes1[1, 1].plot(
            z_vals,
            fpr_s,
            "o--",
            color=colors[scen],
            linewidth=1.8,
            label=f"{scen} (FPR %)",
        )

    titles = [
        ("Precision vs Threshold", "Precision", (0.4, 1.04)),
        ("Recall vs Threshold", "Recall", (0.0, 1.04)),
        ("F1 Score vs Threshold", "F1 Score", (0.1, 1.04)),
        ("False-Positive Rate vs Threshold", "False-Positive Rate (%)", (0.0, None)),
    ]
    for ax, (title, ylabel, ylim) in zip(axes1.ravel(), titles, strict=True):
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(z_vals)
        if ylim[1] is not None:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0.0)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(fontsize=8.0)
    axes1[1, 0].set_xlabel("Detector Normalized Residual Threshold ($z_{thresh}$)", fontsize=9.5)
    axes1[1, 1].set_xlabel("Detector Normalized Residual Threshold ($z_{thresh}$)", fontsize=9.5)
    fig1.suptitle(
        "Experiment E7: Anomaly Detection Metrics Across Thresholds "
        f"({result.n_trials} trials/cell)",
        fontsize=12,
        fontweight="bold",
    )
    fig1.tight_layout()
    p1 = figures_dir / "e7_precision_recall_fpr_vs_threshold.png"
    fig1.savefig(p1, bbox_inches="tight")
    plt.close(fig1)
    saved_paths.append(p1)

    # 2. Detection Delay & Localization Accuracy across fault scenarios
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    scen_names = [s.name for s in fault_scens]
    x_pos = np.arange(len(scen_names))

    delays_z3 = [by_st[(n, default_z)].mean_detection_delay_s or 0.0 for n in scen_names]
    delay_err = [by_st[(n, default_z)].std_detection_delay_s or 0.0 for n in scen_names]
    axes2[0].bar(
        x_pos,
        delays_z3,
        yerr=delay_err,
        capsize=4,
        color=[colors[n] for n in scen_names],
        alpha=0.9,
    )
    axes2[0].axhline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    axes2[0].set_xticks(x_pos)
    axes2[0].set_xticklabels([n.replace("_", "\n") for n in scen_names], fontsize=8.5)
    axes2[0].set_ylabel("Mean Detection Delay (s)", fontsize=9.5)
    axes2[0].set_title(
        f"Primary Fault Cluster Detection Delay ($z={default_z:g}$)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes2[0].grid(True, axis="y", linestyle=":", alpha=0.55)

    w = 0.36
    clust_err = [
        by_st[(n, default_z)].mean_cluster_localization_error_mm or 0.0 for n in scen_names
    ]
    peak_err = [by_st[(n, default_z)].mean_peak_localization_error_mm or 0.0 for n in scen_names]
    axes2[1].bar(x_pos - w / 2, clust_err, w, color="#1f77b4", label="Primary Cluster Centroid Err")
    axes2[1].bar(x_pos + w / 2, peak_err, w, color="#ff7f0e", label="Peak |z| Coordinate Err")
    axes2[1].set_xticks(x_pos)
    axes2[1].set_xticklabels([n.replace("_", "\n") for n in scen_names], fontsize=8.5)
    axes2[1].set_ylabel("Spatial Localization Error (mm)", fontsize=9.5)
    axes2[1].set_title(
        f"Spatial Fault Localization Error ($z={default_z:g}$)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes2[1].legend(fontsize=8.5)
    axes2[1].grid(True, axis="y", linestyle=":", alpha=0.55)

    fig2.tight_layout()
    p2 = figures_dir / "e7_detection_delay_and_localization.png"
    fig2.savefig(p2, bbox_inches="tight")
    plt.close(fig2)
    saved_paths.append(p2)

    # 3. Representative Spatial |z| Localization Maps (Normal vs Gradual Hotspot vs Multi-Fault)
    rng = np.random.default_rng(int(seed) + 77)
    sample_noise = rng.normal(0.0, float(noise_std_K), size=clean_field.shape)
    env = NormalEnvelope.from_ensemble_predictions(
        ensemble_preds, noise_std_K=noise_std_K, z_threshold=default_z
    )
    detector = AnomalyDetector(z_threshold=default_z)
    localizer = AnomalyLocalizer(detector, spatial_radius_m=spatial_radius_m, time_gap_s=time_gap_s)

    show_names = ("normal_nominal", "hotspot_gradual", "multi_fault")
    scen_map = {s.name: s for s in scenarios}
    xx_mm = x_grid[0] * 1e3
    yy_mm = y_grid[0] * 1e3

    fig3, axes3 = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=160, sharex=True, sharey=True)
    for ax, sname in zip(axes3, show_names, strict=True):
        scen = scen_map[sname]
        obs = clean_field + sample_noise + scen.injected_shift_K
        loc = localizer.localize(x_grid, y_grid, t_grid, obs, env)
        z_final = loc.detection.abs_z_scores[-1]
        cf = ax.contourf(
            xx_mm,
            yy_mm,
            z_final,
            levels=np.linspace(0.0, max(12.0, float(np.max(z_final))), 15),
            cmap="magma",
        )
        if scen.true_center_m is not None:
            ax.scatter(
                [scen.true_center_m[0] * 1e3],
                [scen.true_center_m[1] * 1e3],
                marker="*",
                s=180,
                color="lime",
                edgecolors="black",
                zorder=6,
                label="True fault center",
            )
        for cl in loc.clusters[:2]:
            ax.scatter(
                [cl.center_x_m * 1e3],
                [cl.center_y_m * 1e3],
                marker="o",
                s=75,
                color="cyan",
                edgecolors="black",
                zorder=7,
                label="Localized cluster" if cl.cluster_id == 1 else None,
            )
        ax.set_title(
            f"{sname}\n(anomalies={loc.n_anomalies}, clusters={len(loc.clusters)})",
            fontsize=9.8,
            fontweight="bold",
        )
        ax.set_xlabel("x (mm)", fontsize=9.5)
        ax.set_aspect("equal")
        if sname != "normal_nominal":
            ax.legend(fontsize=7.8, loc="lower left")
    axes3[0].set_ylabel("y (mm)", fontsize=9.5)
    cbar3 = fig3.colorbar(cf, ax=axes3.ravel().tolist(), shrink=0.9, pad=0.02)
    cbar3.set_label("Normalized Residual $|z|$ at $t_{max}$", fontsize=9.5)
    fig3.suptitle(
        f"Experiment E7: Spatial Normalized Residual Maps & Localized Clusters ($z={default_z:g}$)",
        fontsize=12,
        fontweight="bold",
    )
    p3 = figures_dir / "e7_spatial_localization_maps.png"
    fig3.savefig(p3, bbox_inches="tight")
    plt.close(fig3)
    saved_paths.append(p3)

    return saved_paths


def run_e7_experiment(
    *,
    config_path: Path | None = None,
    results_dir: Path | None = None,
    figures_dir: Path | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute Experiment E7 end-to-end and write CSV, JSON, and PNG outputs."""
    cfg_path = config_path or (
        REPO_ROOT / "experiments" / "configurations" / "e7_anomaly_detection.yaml"
    )
    res_dir = results_dir or (REPO_ROOT / "experiments" / "results")
    fig_dir = figures_dir or (REPO_ROOT / "experiments" / "figures")
    res_dir.mkdir(parents=True, exist_ok=True)

    config = load_e7_config(cfg_path)
    x_grid, y_grid, t_grid, ensemble_preds, clean_field, scenarios = build_e7_benchmark(config)
    exp = config["experiment"]

    e7_result = run_anomaly_detection_experiment(
        x_grid,
        y_grid,
        t_grid,
        ensemble_preds,
        clean_field,
        scenarios,
        noise_std_K=float(exp["noise_std_K"]),
        z_thresholds=exp["z_thresholds"],
        n_trials=int(exp["n_trials"]),
        spatial_radius_m=float(exp["spatial_radius_m"]),
        time_gap_s=float(exp["time_gap_s"]),
        base_seed=int(config["seed"]),
    )

    saved_plots: list[Path] = []
    if generate_plots:
        saved_plots = generate_e7_plots(
            e7_result,
            x_grid,
            y_grid,
            t_grid,
            ensemble_preds,
            clean_field,
            scenarios,
            noise_std_K=float(exp["noise_std_K"]),
            default_z=float(exp["default_z_threshold"]),
            spatial_radius_m=float(exp["spatial_radius_m"]),
            time_gap_s=float(exp["time_gap_s"]),
            seed=int(config["seed"]),
            figures_dir=fig_dir,
        )

    default_z = float(exp["default_z_threshold"])
    all_rows = e7_result.to_comparison_rows()
    default_rows = [r for r in all_rows if r["z_threshold"] == default_z]

    summary_csv = res_dir / "e7_anomaly_summary.csv"
    sweep_csv = res_dir / "e7_anomaly_threshold_sweep.csv"
    results_json = res_dir / "e7_anomaly_results.json"

    _write_csv(summary_csv, default_rows if default_rows else all_rows)
    _write_csv(sweep_csv, all_rows)

    payload = {
        "metadata": {
            "experiment_id": str(config.get("experiment_id", "E7")),
            "name": str(config.get("name", "thermal_anomaly_detection")),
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
        "results": e7_result.to_dict(),
        "artifacts": {
            "summary_csv": os.path.relpath(summary_csv, REPO_ROOT).replace("\\", "/"),
            "threshold_sweep_csv": os.path.relpath(sweep_csv, REPO_ROOT).replace("\\", "/"),
            "figures": [os.path.relpath(p, REPO_ROOT).replace("\\", "/") for p in saved_plots],
        },
    }
    with results_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return {
        "e7_result": e7_result,
        "payload": payload,
        "summary_csv": summary_csv,
        "threshold_sweep_csv": sweep_csv,
        "results_json": results_json,
        "figures": saved_plots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AeroTwin Experiment E7 (Thermal Anomaly Detection & Localization)."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML configuration.")
    parser.add_argument(
        "--results-dir", type=Path, default=None, help="Directory for CSV/JSON outputs."
    )
    parser.add_argument("--figures-dir", type=Path, default=None, help="Directory for PNG figures.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating Matplotlib plots.")
    args = parser.parse_args()

    out = run_e7_experiment(
        config_path=args.config,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        generate_plots=not args.no_plots,
    )
    e7: ExperimentE7Result = out["e7_result"]
    print(
        f"Experiment E7 completed ({e7.n_trials} trials/cell, {e7.n_points} pts/trial, "
        f"thresholds={list(e7.z_thresholds)})"
    )
    print(
        f"{'Scenario':<17} {'z':>4} {'Prec':>6} {'Rec':>6} {'F1':>6} "
        f"{'FPR%':>6} {'Delay(s)':>9} {'ClustErr(mm)':>12}"
    )
    for r in e7.to_comparison_rows():
        if r["z_threshold"] != 3.0:
            continue
        delay_s = "-" if r["detection_delay_s"] is None else f"{r['detection_delay_s']:8.2f}"
        cerr_mm = "-" if r["cluster_loc_error_mm"] is None else f"{r['cluster_loc_error_mm']:11.3f}"
        print(
            f"{r['scenario']:<17} {r['z_threshold']:4.1f} {r['precision']:6.3f} "
            f"{r['recall']:6.3f} {r['f1_score']:6.3f} "
            f"{100.0 * r['false_positive_rate']:6.3f} {delay_s:>9} {cerr_mm:>12}"
        )


if __name__ == "__main__":
    main()
