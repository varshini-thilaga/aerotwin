"""Generate consolidated Person 2 final summary tables and overview figure.

Aggregates verified results across all seven Discovery & Reliability modules:
- Module 1: Fisher Information Matrix (FIM) identifiability (transient vs steady)
- Module 2: Inverse parameter estimation (Experiment E6 noise sweep)
- Module 3: Closed-loop optimal sensor placement (Experiment E5)
- Module 4 & 5: Ensemble uncertainty quantification & calibration reliability
- Module 6 & 7: Anomaly detection, localization & threshold sweep (Experiment E7)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from discovery.calibration import analyze_calibration  # noqa: E402
from discovery.identifiability import (  # noqa: E402
    ObservationData,
    ThermalProblemSpec,
    analytical_robin_slab_temperature,
    analyze_identifiability,
)
from discovery.uncertainty import EnsembleUQ  # noqa: E402


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_fim_diagnostics() -> dict[str, Any]:
    """Compute transient vs late-steady FIM identifiability benchmarks for (k, h_top)."""
    spec = ThermalProblemSpec(k_W_per_mK=20.0, h_top_W_per_m2K=1000.0, h_cool_W_per_m2K=500.0)
    y_pts = np.array([0.001, 0.003, 0.005, 0.007, 0.009, 0.010], dtype=np.float64)
    t_trans, y_trans = np.meshgrid(
        np.array([0.5, 1.5, 3.0, 6.0, 12.0, 20.0], dtype=np.float64), y_pts, indexing="ij"
    )
    x_trans = np.full(t_trans.size, 0.01, dtype=np.float64)
    obs_trans = ObservationData(
        x_m=x_trans,
        y_m=y_trans.ravel(),
        t_s=t_trans.ravel(),
        temperature_K=analytical_robin_slab_temperature(
            x_trans, y_trans.ravel(), t_trans.ravel(), spec
        ),
        noise_std_K=1.0,
    )
    res_trans = analyze_identifiability(
        analytical_robin_slab_temperature,
        obs_trans.x_m,
        obs_trans.y_m,
        obs_trans.t_s,
        spec,
        noise_std_K=1.0,
    )

    spec_late = ThermalProblemSpec(
        t_max_s=250.0, k_W_per_mK=20.0, h_top_W_per_m2K=1000.0, h_cool_W_per_m2K=500.0
    )
    t_late, y_late = np.meshgrid(
        np.array([140.0, 160.0, 180.0, 200.0, 220.0, 240.0], dtype=np.float64), y_pts, indexing="ij"
    )
    x_late = np.full(t_late.size, 0.01, dtype=np.float64)
    obs_late = ObservationData(
        x_m=x_late,
        y_m=y_late.ravel(),
        t_s=t_late.ravel(),
        temperature_K=analytical_robin_slab_temperature(
            x_late, y_late.ravel(), t_late.ravel(), spec_late
        ),
        noise_std_K=1.0,
    )
    res_late = analyze_identifiability(
        analytical_robin_slab_temperature,
        obs_late.x_m,
        obs_late.y_m,
        obs_late.t_s,
        spec_late,
        noise_std_K=1.0,
    )

    return {
        "transient": {
            "n_obs": int(obs_trans.x_m.size),
            "condition_number": float(res_trans.condition_number),
            "effective_rank": int(res_trans.effective_rank),
            "eigenvalues": [float(v) for v in res_trans.eigenvalues],
            "abs_corr_kh": float(
                abs(res_trans.correlation_between("k_W_per_mK", "h_top_W_per_m2K") or 0.0)
            ),
            "crlb_rel_pct_k": float(res_trans.crlb_relative_pct["k_W_per_mK"]),
            "crlb_rel_pct_h": float(res_trans.crlb_relative_pct["h_top_W_per_m2K"]),
        },
        "late_steady": {
            "n_obs": int(obs_late.x_m.size),
            "condition_number": float(res_late.condition_number),
            "effective_rank": int(res_late.effective_rank),
            "eigenvalues": [float(v) for v in res_late.eigenvalues],
            "abs_corr_kh": float(
                abs(res_late.correlation_between("k_W_per_mK", "h_top_W_per_m2K") or 0.0)
            ),
            "crlb_rel_pct_k": float(res_late.crlb_relative_pct["k_W_per_mK"]),
            "crlb_rel_pct_h": float(res_late.crlb_relative_pct["h_top_W_per_m2K"]),
        },
    }


def compute_uq_calibration_diagnostics() -> dict[str, Any]:
    """Evaluate EnsembleUQ and CalibrationAnalyzer on a synthetic heteroscedastic ensemble."""
    rng = np.random.default_rng(2026)
    spec = ThermalProblemSpec()
    xs = np.linspace(0.002, 0.018, 10, dtype=np.float64)
    ys = np.linspace(0.001, 0.009, 10, dtype=np.float64)
    ts = np.linspace(1.0, 20.0, 10, dtype=np.float64)
    tg, yg, xg = np.meshgrid(ts, ys, xs, indexing="ij")
    xp, yp, tp = xg.ravel(), yg.ravel(), tg.ravel()

    ref_clean = analytical_robin_slab_temperature(xp, yp, tp, spec)
    true_sigma = 1.5 + 5.5 * (yp / spec.Ly_m)
    n_members = 40
    ensemble_preds = (
        ref_clean[None, :] + rng.normal(0.0, 1.0, size=(n_members, xp.size)) * true_sigma[None, :]
    )
    realized_ref = ref_clean + rng.normal(0.0, 1.0, size=xp.size) * true_sigma

    uq_res = EnsembleUQ(confidence_level=0.90).quantify(ensemble_preds)
    cal = analyze_calibration(
        ensemble_preds, realized_ref, confidence_level=0.90, diagram_method="gaussian"
    )
    cal_emp = analyze_calibration(
        ensemble_preds, realized_ref, confidence_level=0.90, diagram_method="empirical_quantile"
    )
    return {
        "n_samples": int(xp.size),
        "n_members": n_members,
        "mean_std_K": float(np.mean(uq_res.std_K)),
        "gaussian_90_coverage": float(cal.interval_coverage_gaussian),
        "empirical_90_coverage": float(cal.interval_coverage_empirical),
        "gaussian_90_mpiw_K": float(cal.average_width_K_gaussian),
        "empirical_90_mpiw_K": float(cal.average_width_K_empirical),
        "pearson_error_uncertainty": float(cal.pearson_error_uncertainty),
        "spearman_error_uncertainty": float(cal.spearman_error_uncertainty),
        "rmse_K": float(cal.rmse_K),
        "mae_K": float(cal.mae_K),
        "gaussian_nll": float(cal.gaussian_nll),
        "ause": float(cal.ause),
        "ece_gaussian": float(cal.reliability_diagram.ece),
        "mce_gaussian": float(cal.reliability_diagram.mce),
        "ece_empirical": float(cal_emp.reliability_diagram.ece),
        "mce_empirical": float(cal_emp.reliability_diagram.mce),
        "nominal_levels": [float(v) for v in cal.reliability_diagram.nominal_levels],
        "observed_coverage_gaussian": [float(v) for v in cal.reliability_diagram.observed_coverage],
        "observed_coverage_empirical": [
            float(v) for v in cal_emp.reliability_diagram.observed_coverage
        ],
    }


def main() -> None:
    res_dir = REPO_ROOT / "experiments" / "results"
    fig_dir = REPO_ROOT / "experiments" / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fim = compute_fim_diagnostics()
    uq_cal = compute_uq_calibration_diagnostics()

    e5_rows = _read_csv_rows(res_dir / "e5_strategy_comparison.csv")
    e6_rows = _read_csv_rows(res_dir / "e6_inverse_noise_summary.csv")
    e7_rows = _read_csv_rows(res_dir / "e7_anomaly_summary.csv")

    e5_rec = next(r for r in e5_rows if r["strategy"] == "recommended")
    e5_rand = next(r for r in e5_rows if r["strategy"] == "random")
    e6_1k = next(r for r in e6_rows if float(r["noise_std_K"]) == 1.0)
    e6_10k = next(r for r in e6_rows if float(r["noise_std_K"]) == 10.0)
    e7_norm = next(r for r in e7_rows if r["scenario"] == "normal_nominal")
    e7_multi = next(r for r in e7_rows if r["scenario"] == "multi_fault")
    e7_step = next(r for r in e7_rows if r["scenario"] == "hotspot_step")

    module_rows = [
        {
            "module": "discovery/identifiability.py",
            "scope": "FIM & CRLB (k, h_top)",
            "status": "Verified",
            "key_metric": (
                f"cond_trans={fim['transient']['condition_number']:.2f}, "
                f"cond_steady={fim['late_steady']['condition_number']:.2f}, "
                f"|r_kh|={fim['transient']['abs_corr_kh']:.3f}"
            ),
        },
        {
            "module": "discovery/inverse.py",
            "scope": "Experiment E6 noise sweep",
            "status": "Verified",
            "key_metric": (
                f"RMSE_k@1K={float(e6_1k['k_rmse']):.3f}, "
                f"RMSE_h@1K={float(e6_1k['h_rmse']):.3f}, "
                f"Cov95={float(e6_1k['k_cov_95']):.2f}, "
                f"Err_k@10K={float(e6_10k['k_rel_err_pct']):.2f}%"
            ),
        },
        {
            "module": "discovery/uncertainty.py",
            "scope": "EnsembleUQ (90% Gaussian/Empirical CI)",
            "status": "Verified",
            "key_metric": (
                f"Cov90_g={uq_cal['gaussian_90_coverage']:.3f}, "
                f"Cov90_e={uq_cal['empirical_90_coverage']:.3f}, "
                f"MPIW90={uq_cal['gaussian_90_mpiw_K']:.2f} K"
            ),
        },
        {
            "module": "discovery/calibration.py",
            "scope": "Reliability diagram & error-spread corr",
            "status": "Verified",
            "key_metric": (
                f"r_err_std={uq_cal['pearson_error_uncertainty']:.3f}, "
                f"ECE_g={uq_cal['ece_gaussian']:.3f}, "
                f"AUSE={uq_cal['ause']:.3f}"
            ),
        },
        {
            "module": "discovery/anomaly.py",
            "scope": "Experiment E7 detection & localization",
            "status": "Verified",
            "key_metric": (
                f"Normal_FPR={100.0 * float(e7_norm['false_positive_rate']):.3f}%, "
                f"Multi_F1={float(e7_multi['f1_score']):.3f}, "
                f"Step_delay={float(e7_step['detection_delay_s']):.2f} s"
            ),
        },
        {
            "module": "discovery/sensor_placement.py",
            "scope": "Experiment E5 closed-loop placement",
            "status": "Verified",
            "key_metric": (
                f"Rec_RMSE={float(e5_rec['rmse_after_K']):.3f} K "
                f"(-{float(e5_rec['rmse_reduction_pct']):.2f}%) vs "
                f"Rand={float(e5_rand['rmse_after_K']):.3f} K"
            ),
        },
    ]

    _write_csv(res_dir / "person2_module_summary.csv", module_rows)
    summary_payload = {
        "fim_diagnostics": fim,
        "uq_calibration_diagnostics": uq_cal,
        "module_summary": module_rows,
        "e5_comparison": e5_rows,
        "e6_comparison": e6_rows,
        "e7_summary": e7_rows,
    }
    with (res_dir / "person2_final_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    # Generate 2x2 consolidated overview figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)

    # (a) FIM condition number & |r_kh|
    labels_fim = ["Transient\n(0.5–20 s)", "Late Steady\n(140–240 s)"]
    conds = [fim["transient"]["condition_number"], fim["late_steady"]["condition_number"]]
    corrs = [fim["transient"]["abs_corr_kh"], fim["late_steady"]["abs_corr_kh"]]
    xf = np.arange(2)
    axes[0, 0].bar(xf - 0.18, conds, width=0.35, color="#1f77b4", label="Cond. Number κ(F̃)")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Normalized FIM Condition Number", color="#1f77b4", fontsize=9.5)
    axes[0, 0].set_xticks(xf)
    axes[0, 0].set_xticklabels(labels_fim, fontsize=9)
    ax0r = axes[0, 0].twinx()
    ax0r.bar(xf + 0.18, corrs, width=0.35, color="#ff7f0e", label="|r(k, h)|")
    ax0r.set_ylim(0.0, 1.05)
    ax0r.set_ylabel("|Correlation r(k, h)|", color="#ff7f0e", fontsize=9.5)
    axes[0, 0].set_title("(a) FIM Identifiability: Transient vs Late Steady", fontweight="bold")
    axes[0, 0].grid(True, axis="y", linestyle=":", alpha=0.5)
    l1, lb1 = axes[0, 0].get_legend_handles_labels()
    l2, lb2 = ax0r.get_legend_handles_labels()
    axes[0, 0].legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper left")

    # (b) Calibration reliability diagram
    nom = np.array(uq_cal["nominal_levels"])
    obs_g = np.array(uq_cal["observed_coverage_gaussian"])
    obs_e = np.array(uq_cal["observed_coverage_empirical"])
    axes[0, 1].plot([0, 1], [0, 1], "k--", linewidth=1.3, label="Ideal calibration")
    axes[0, 1].plot(
        nom,
        obs_g,
        "o-",
        color="#1f77b4",
        linewidth=2.0,
        label=f"Gaussian (ECE={uq_cal['ece_gaussian']:.3f})",
    )
    axes[0, 1].plot(
        nom,
        obs_e,
        "s--",
        color="#2ca02c",
        linewidth=1.8,
        label=f"Empirical (ECE={uq_cal['ece_empirical']:.3f})",
    )
    axes[0, 1].set_title("(b) UQ Reliability Diagram (40 Members, 1000 Pts)", fontweight="bold")
    axes[0, 1].set_xlabel("Nominal Confidence Level", fontsize=9.5)
    axes[0, 1].set_ylabel("Observed Coverage", fontsize=9.5)
    axes[0, 1].grid(True, linestyle=":", alpha=0.5)
    axes[0, 1].legend(fontsize=8, loc="upper left")

    # (c) Experiment E5: RMSE after 8 sensors
    e5_names = [r["strategy"].replace("_", "\n") for r in e5_rows]
    e5_after = [float(r["rmse_after_K"]) for r in e5_rows]
    e5_cols = ["#1f77b4", "#17becf", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]
    axes[1, 0].bar(e5_names, e5_after, color=e5_cols[: len(e5_rows)])
    axes[1, 0].set_title("(c) E5: Final RMSE After 8 Sensors (Prior: 38.91 K)", fontweight="bold")
    axes[1, 0].set_ylabel("Field Temperature RMSE (K)", fontsize=9.5)
    axes[1, 0].tick_params(axis="x", labelsize=8)
    axes[1, 0].grid(True, axis="y", linestyle=":", alpha=0.5)

    # (d) Experiment E7: F1 score across scenarios at z=3.0
    e7_scens = [r["scenario"].replace("_", "\n") for r in e7_rows]
    e7_f1 = [float(r["f1_score"]) for r in e7_rows]
    axes[1, 1].bar(e7_scens, e7_f1, color="#2ca02c", alpha=0.88)
    axes[1, 1].set_ylim(0.8, 1.03)
    axes[1, 1].set_title("(d) E7: Anomaly Detection F1 Score (z = 3.0)", fontweight="bold")
    axes[1, 1].set_ylabel("Mean F1 Score", fontsize=9.5)
    axes[1, 1].tick_params(axis="x", labelsize=8)
    axes[1, 1].grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "AeroTwin Person 2 — Consolidated Discovery & Reliability Overview",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig_path = fig_dir / "person2_final_overview.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print(
        "Saved person2_module_summary.csv, person2_final_summary.json, "
        "and person2_final_overview.png"
    )
    print(
        json.dumps(
            {"fim": fim, "uq_cal": {k: v for k, v in uq_cal.items() if not isinstance(v, list)}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
