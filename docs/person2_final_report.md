# AeroTwin — Person 2 Final Project Report (Discovery & Reliability)

- **Owner:** Person 2 (`nehamadhushalini`) — Inverse Discovery, Uncertainty, Calibration, Anomaly Detection & Optimal Sensor Placement
- **Branch:** `Namala-Neha-Madhu-Shalini`
- **Test Status:** **`46 passed`** (`python -m pytest aerotwin/discovery/tests -c aerotwin/pyproject.toml -v`, 0 failed, 0 skipped)
- **Lint & Format Status:** **`All checks passed!`** (`ruff check` & `ruff format` clean across `discovery/` and `experiments/`)
- **Consolidated Overview Figure:** [`experiments/figures/person2_final_overview.png`](../experiments/figures/person2_final_overview.png)
- **Consolidated Summary Data:** [`experiments/results/person2_module_summary.csv`](../experiments/results/person2_module_summary.csv) & [`experiments/results/person2_final_summary.json`](../experiments/results/person2_final_summary.json)

---

## 1. Module Inventory & Verification Summary

All six `discovery/` implementation modules plus evaluation metrics specification (`docs/person2_metrics.md`) cover the full seven-module Discovery & Reliability scope:

| Module | File | Scope & Key Capabilities | Unit Tests | Status |
| :--- | :--- | :--- | :---: | :---: |
| **1. Identifiability (FIM)** | [`discovery/identifiability.py`](../discovery/identifiability.py) | Finite-difference sensitivities for $k, h_{\text{top}}, h_{\text{cool}}, \alpha$; normalized FIM eigenvalues, condition number $\kappa(\tilde{F})$, effective rank, CRLB bounds, pairwise correlations, FEM/engine adapters | `14 passed` | Verified |
| **2. Inverse Estimation** | [`discovery/inverse.py`](../discovery/inverse.py) | Multi-start log-space NLS (`InverseThermalEstimator`, `estimate_k_and_h`), confidence intervals, `SensorObservationDataset`/`.npz` adapters, Experiment E6 noise sweep (`run_inverse_noise_sweep`) | `9 passed` | Verified |
| **3. Sensor Placement (E5)** | [`discovery/sensor_placement.py`](../discovery/sensor_placement.py) | Greedy ensemble-variance selection with Schur-complement covariance reduction (`recommend_sensors`), cooling-hole/wall clearances, `min_distance_m`, sequential Kalman assimilation, Experiment E5 runner | `6 passed` | Verified |
| **4. Uncertainty Quantification** | [`discovery/uncertainty.py`](../discovery/uncertainty.py) | `EnsembleUQ` mean, unbiased spread, 90% Gaussian & empirical-quantile confidence intervals, `FieldGridSpec` support, PICP, MPIW, Winkler score, Gaussian NLL, AUSE | `7 passed` | Verified |
| **5. Calibration & Reliability** | [`discovery/calibration.py`](../discovery/calibration.py) | 90% interval coverage & average width, Pearson/Spearman error–uncertainty correlations, binned spread–error diagnostics, multi-level reliability diagram data & plotting (`ECE`, `MCE`) | `4 passed` | Verified |
| **6. Anomaly Detection (E7)** | [`discovery/anomaly.py`](../discovery/anomaly.py) | `NormalEnvelope`, `AnomalyDetector` (normalized residuals + uncertainty spikes), `cKDTree`-backed `AnomalyLocalizer`, detection delay & localization accuracy metrics, Experiment E7 runner | `6 passed` | Verified |
| **7. Metrics Specification** | [`docs/person2_metrics.md`](person2_metrics.md) | Formal formulas, units, and diagnostic definitions for all seven Discovery & Reliability modules | — | Verified |

---

## 2. Module 1: Fisher Information Matrix (FIM) Identifiability

Evaluated on 36 observations ($6$ through-thickness depths $y \in [0.001, 0.010]\text{ m}$ at $x = 0.01\text{ m}$, $\sigma_{\text{obs}} = 1.0\text{ K}$) for true parameters $k = 20.0\text{ W/(m}\cdot\text{K)}$, $h_{\text{top}} = 1000.0\text{ W/(m}^2\cdot\text{K)}$, $h_{\text{cool}} = 500.0\text{ W/(m}^2\cdot\text{K)}$:

| Window | $N_{\text{obs}}$ | $\lambda_{\min}(\tilde{F})$ | $\lambda_{\max}(\tilde{F})$ | $\kappa(\tilde{F})$ | Effective Rank | $|r_{k,h}|$ | CRLB$\%(k)$ | CRLB$\%(h_{\text{top}})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transient (`0.5–20 s`)** | 36 | `76,476` | `849,220` | **`11.10`** | `2 / 2` | `0.288` | `0.360%` | `0.114%` |
| **Late Steady (`140–240 s`)** | 36 | `68,649` | `1,620,929` | `23.61` | `2 / 2` | `0.202` | `0.381%` | `0.080%` |

- Transient sampling cuts the normalized FIM condition number **more than 2×** (`11.10` vs `23.61`) while achieving lower CRLB relative error for thermal conductivity $k$ (`0.360%` vs `0.381%`).
- Structural identifiability tests confirm the exact $k$ vs. $\rho c_p$ nullspace when $Q = 0$ and scaling invariance under heteroscedastic noise.

---

## 3. Module 2: Inverse Parameter Estimation — Experiment E6

Detailed report: [`docs/e6_inverse_noise_report.md`](e6_inverse_noise_report.md)
Data & figures: [`e6_inverse_noise_summary.csv`](../experiments/results/e6_inverse_noise_summary.csv), [`e6_estimation_error_vs_noise.png`](../experiments/figures/e6_estimation_error_vs_noise.png), [`e6_ci_coverage_and_width_vs_noise.png`](../experiments/figures/e6_ci_coverage_and_width_vs_noise.png), [`e6_parameter_distribution_and_efficiency.png`](../experiments/figures/e6_parameter_distribution_and_efficiency.png).

Evaluated across `25` Monte Carlo trials per noise level (`36` obs/trial, perturbed start $k_0 = 14.0$, $h_0 = 1400.0$):

| $\sigma_{\text{obs}}$ (K) | RMSE($k$) | Rel Err($k$) | 95% Cov($k$) | RMSE($h$) | Rel Err($h$) | 95% Cov($h$) | Conv Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.10 | 0.007 | 0.027% | 96.0% | 0.095 | 0.007% | 96.0% | 100% |
| 0.50 | 0.036 | 0.133% | 96.0% | 0.473 | 0.037% | 96.0% | 100% |
| 1.00 | 0.071 | 0.267% | 96.0% | 0.946 | 0.074% | 96.0% | 100% |
| 2.00 | 0.143 | 0.534% | 96.0% | 1.893 | 0.147% | 96.0% | 100% |
| 5.00 | 0.361 | 1.340% | 96.0% | 4.737 | 0.369% | 96.0% | 100% |
| 10.00 | 0.734 | 2.697% | 96.0% | 9.487 | 0.738% | 96.0% | 100% |

- Parameter RMSE and CI widths scale linearly with noise across 2 orders of magnitude while maintaining `100%` convergence, `96.0%` empirical 95% CI coverage, and near-ideal CRLB efficiency ($\eta_{\text{CRLB}}(k) \in [0.989, 1.015]$).

---

## 4. Module 3: Closed-Loop Sensor Placement — Experiment E5

Detailed report: [`docs/e5_sensor_placement_report.md`](e5_sensor_placement_report.md)
Data & figures: [`e5_strategy_comparison.csv`](../experiments/results/e5_strategy_comparison.csv), [`e5_closed_loop_error_convergence.png`](../experiments/figures/e5_closed_loop_error_convergence.png), [`e5_sensor_layouts_and_variance_map.png`](../experiments/figures/e5_sensor_layouts_and_variance_map.png), [`e5_before_after_error_comparison.png`](../experiments/figures/e5_before_after_error_comparison.png).

Evaluated across `12` closed-loop trials on a `41 × 21` 2D cooled turbine-section grid with 2 cooling holes (`hole_clearance_m = 0.8 mm`, `min_distance_m = 3.0 mm`, `n_sensors = 8`, `noise_std_K = 0.5 K`):

| Strategy | RMSE Before (K) | RMSE After (K) | RMSE Reduction | Max Err After (K) | Variance Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`recommended` (Var + CovRed)** | 38.912 | **0.452** | **98.22%** | **1.173** | **99.99%** |
| `trace_reduction` | 38.912 | 0.661 | 97.33% | 1.743 | 99.96% |
| `maximin` | 38.912 | 2.136 | 92.87% | 6.049 | 99.59% |
| `random` | 38.912 | 2.620 | 88.83% | 9.322 | 99.45% |
| `uniform_grid` | 38.912 | 4.067 | 83.04% | 14.625 | 98.19% |
| `top_variance` (no CovRed) | 38.912 | 5.389 | 80.99% | 18.385 | 98.63% |

- Covariance reduction cuts final RMSE to **0.452 K** (below single-sensor noise `0.5 K`), outperforming naive `top_variance` by **11.9×**, `random` by **5.8×**, and `maximin` by **4.7×**.

---

## 5. Modules 4 & 5: Uncertainty Quantification, Calibration & Reliability

Evaluated using `EnsembleUQ` and `CalibrationAnalyzer` on a heteroscedastic `10 × 10 × 10` (`1000` pts) synthetic ensemble (`40` members, spread `1.5–7.0 K` across depth $y$):

| Metric | Gaussian Method | Empirical Quantile Method |
| :--- | :---: | :---: |
| **90% Interval Coverage (PICP)** | **`0.890`** (nominal `0.900`) | `0.858` |
| **90% Avg. Interval Width (MPIW)** | `13.90 K` | `12.99 K` |
| **Reliability Diagram ECE** | **`0.011`** | `0.024` |
| **Reliability Diagram MCE** | `0.021` | `0.045` |
| **Pearson Error–Uncertainty Corr ($r$)** | `0.349` | — |
| **Spearman Rank Corr ($\rho$)** | `0.343` | — |
| **RMSE / MAE** | `4.45 K` / `3.41 K` | — |
| **Gaussian NLL / AUSE** | `2.825` / `1.572` | — |

---

## 6. Modules 6 & 7: Thermal Anomaly Detection & Localization — Experiment E7

Detailed report: [`docs/e7_anomaly_detection_report.md`](e7_anomaly_detection_report.md)
Data & figures: [`e7_anomaly_summary.csv`](../experiments/results/e7_anomaly_summary.csv), [`e7_precision_recall_fpr_vs_threshold.png`](../experiments/figures/e7_precision_recall_fpr_vs_threshold.png), [`e7_detection_delay_and_localization.png`](../experiments/figures/e7_detection_delay_and_localization.png), [`e7_spatial_localization_maps.png`](../experiments/figures/e7_spatial_localization_maps.png).

Evaluated across `20` trials per scenario (`1320` pts/trial, $z_{\text{thresh}} = 3.0$, `spatial_radius_m = 2.5 mm`):

| Scenario | Precision | Recall | F1 Score | FPR (%) | AUROC | Delay (s) | Cluster Err (mm) | Clusters | Polarity Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal_nominal` | 1.000 | 1.000 | 1.000 | **0.000%** | — | — | — | 0.0 | — |
| `hotspot_gradual` | 0.970 | 0.977 | 0.974 | 0.817% | 0.9994 | 1.00 | 0.477 | 1.0 | 100% |
| `hotspot_step` | 0.981 | 0.973 | 0.977 | 0.304% | 0.9997 | **0.00** | 0.730 | 1.0 | 100% |
| `cooling_drop` | 0.999 | 0.977 | 0.988 | 0.018% | 1.0000 | 1.00 | 0.485 | 1.0 | 100% |
| `subtle_fault` | 0.910 | 0.928 | 0.919 | 1.361% | 0.9972 | 1.00 | 0.366 | 1.0 | 100% |
| `multi_fault` | 0.967 | 0.985 | 0.976 | 0.836% | 0.9996 | 1.00 | 0.461 | **2.0** | 100% |

---

## 7. Reproducibility Commands

```powershell
python -m pytest aerotwin/discovery/tests -c aerotwin/pyproject.toml -v
python -m ruff check aerotwin/discovery aerotwin/experiments --config aerotwin/pyproject.toml
python aerotwin/experiments/run_e5_sensor_placement.py
python aerotwin/experiments/run_e6_inverse_noise_sweep.py
python aerotwin/experiments/run_e7_anomaly_detection.py
python aerotwin/experiments/generate_person2_summary.py
```

---

## 8. Cleanup Fixes Applied During Final Review

- Removed a duplicated E7 definition block in [`discovery/anomaly.py`](../discovery/anomaly.py) (`F811` caught by `ruff`).
- Fixed minor lint/format items (`SIM108`, `F401`, `F841`, `I001`) across `discovery/` and `discovery/tests/`.
- All `46` Discovery unit tests and `ruff check` across `discovery/` and `experiments/` now pass cleanly.
