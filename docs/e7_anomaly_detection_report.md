# Experiment E7: Thermal Anomaly Detection & Localization Report

- **Experiment ID:** `E7` (`thermal_anomaly_detection`)
- **Configuration:** [`experiments/configurations/e7_anomaly_detection.yaml`](../experiments/configurations/e7_anomaly_detection.yaml)
- **Runner Script:** [`experiments/run_e7_anomaly_detection.py`](../experiments/run_e7_anomaly_detection.py)
- **Core Module:** [`discovery/anomaly.py`](../discovery/anomaly.py)
- **Unit Tests:** [`discovery/tests/test_anomaly.py`](../discovery/tests/test_anomaly.py)
- **Traceability:** Seed `2026`, Python `3.14.5`, NumPy `2.4.0`, SciPy `1.17.1`, Matplotlib `3.10.8`, device `cpu`

---

## 1. Objective & Experimental Setup

Experiment E7 evaluates normalized-residual and ensemble-uncertainty anomaly detection (`NormalEnvelope`, `AnomalyDetector`) and spatiotemporal fault clustering (`AnomalyLocalizer`) across **1 normal operating baseline** and **5 injected thermal fault scenarios** ($11 \times 6 \times 20 = 1320$ points per trial, $20$ Monte Carlo trials per cell, $z_{\text{thresh}} \in \{2.5, 3.0, 3.5, 4.0\}$):

| Scenario | Fault Type | Onset (s) | Center (mm) | Amplitude / Profile |
| :--- | :--- | :---: | :---: | :--- |
| `normal_nominal` | Normal healthy baseline | — | — | Zero shift, Gaussian noise $\sigma = 1.0\text{ K}$ |
| `hotspot_gradual` | Positive gradual hotspot | 6.0 | `(14.0, 7.0)` | $+65\text{ K}$ Gaussian ($\tau = 2.0\text{ s}$) |
| `hotspot_step` | Positive abrupt spike | 10.0 | `(5.0, 8.0)` | $+50\text{ K}$ step ($\tau = 0.0\text{ s}$) |
| `cooling_drop` | Negative cooling blockage | 8.0 | `(10.0, 2.0)` | $-55\text{ K}$ Gaussian ($\tau = 1.5\text{ s}$) |
| `subtle_fault` | Low-SNR borderline hotspot | 7.0 | `(8.0, 6.0)` | $+22\text{ K}$ Gaussian ($\tau = 2.0\text{ s}$) |
| `multi_fault` | Dual hotspot + coldspot | 5.0 / 12.0 | `(15.0, 8.0)` & `(5.0, 2.0)` | $+62\text{ K}$ hotspot & $-45\text{ K}$ coldspot |

Ensemble spread ranges from `1.2 K` (cooling side) to `2.6 K` (gas side), paired with sensor noise $\sigma_{\text{obs}} = 1.0\text{ K}$ and clustering parameters `spatial_radius_m = 0.0025 m`, `time_gap_s = 2.5 s`.

---

## 2. Quantitative Performance at Nominal $z_{\text{thresh}} = 3.0$ (20 Trials/Scenario)

Saved in [`experiments/results/e7_anomaly_summary.csv`](../experiments/results/e7_anomaly_summary.csv) and [`experiments/results/e7_anomaly_results.json`](../experiments/results/e7_anomaly_results.json):

| Scenario | Detection Rate | Precision | Recall | F1 Score | FPR (%) | AUROC | Delay (s) | Primary Cluster Err (mm) | Peak $|z|$ Err (mm) | Clusters Found | Polarity Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal_nominal` | **0.0%** | 1.000 | 1.000 | 1.000 | **0.000%** | — | — | — | — | 0.0 | — |
| `hotspot_gradual` | **100%** | 0.970 | 0.977 | **0.974** | 0.817% | 0.9994 | 1.00 | **0.477** | 1.265 | 1.0 | 100% |
| `hotspot_step` | **100%** | 0.981 | 0.973 | **0.977** | 0.304% | 0.9997 | **0.00** | 0.730 | 0.721 | 1.0 | 100% |
| `cooling_drop` | **100%** | **0.999** | 0.977 | **0.988** | **0.018%** | 1.0000 | 1.00 | **0.485** | 1.000 | 1.0 | 100% |
| `subtle_fault` | **100%** | 0.910 | 0.928 | **0.919** | 1.361% | 0.9972 | 1.00 | **0.366** | 0.436 | 1.0 | 100% |
| `multi_fault` | **100%** | 0.967 | **0.985** | **0.976** | 0.836% | 0.9996 | 1.00 | **0.461** | 0.721 | **2.0** | 100% |

---

## 3. Threshold Sweep Comparison ($z_{\text{thresh}} \in \{2.5, 3.0, 3.5, 4.0\}$)

Full sweep results are saved in [`experiments/results/e7_anomaly_threshold_sweep.csv`](../experiments/results/e7_anomaly_threshold_sweep.csv):

| Scenario | $z = 2.5$ (Prec / Rec / FPR%) | $z = 3.0$ (Prec / Rec / FPR%) | $z = 3.5$ (Prec / Rec / FPR%) | $z = 4.0$ (Prec / Rec / FPR% / Delay) |
| :--- | :---: | :---: | :---: | :---: |
| `normal_nominal` | 1.000 / 1.000 / **0.000%** | 1.000 / 1.000 / **0.000%** | 1.000 / 1.000 / **0.000%** | 1.000 / 1.000 / **0.000%** / — |
| `hotspot_gradual` | 0.922 / 0.996 / 2.272% | 0.970 / 0.977 / 0.817% | 0.993 / 0.937 / 0.173% | 0.999 / 0.887 / 0.029% / 1.00 s |
| `hotspot_step` | 0.948 / 0.994 / 0.889% | 0.981 / 0.973 / 0.304% | 0.997 / 0.918 / 0.044% | 1.000 / 0.846 / 0.000% / **0.00 s** |
| `cooling_drop` | 0.988 / 0.995 / 0.230% | 0.999 / 0.977 / 0.018% | 1.000 / 0.934 / 0.000% | 1.000 / 0.869 / 0.000% / 1.00 s |
| `subtle_fault` | 0.791 / 0.987 / 3.861% | 0.910 / 0.928 / 1.361% | 0.983 / 0.815 / 0.213% | 0.999 / 0.698 / 0.009% / **1.55 s** |
| `multi_fault` | 0.900 / 0.997 / 2.729% | 0.967 / 0.985 / 0.836% | 0.992 / 0.957 / 0.179% | 1.000 / 0.920 / 0.009% / 1.00 s |

---

## 4. Key Findings

1. **Zero False Alarms Under Normal Conditions & Strong Threshold Trade-Off:**
   - Across `20` healthy baseline trials (`26,400` normal point evaluations per threshold), `normal_nominal` triggers **0.000% false positives** (`detection_rate = 0.0%`) across all thresholds $z \in [2.5, 4.0]$.
   - Threshold **$z = 3.0$** gives the best balanced F1 score (**0.919** on low-SNR `subtle_fault` and **0.974–0.988** on strong faults) with low false-positive rates (`0.018–1.361%`) and **AUROC $\ge 0.9972$**. Raising to $z = 4.0$ pushes precision near `1.000` (`FPR <= 0.03%`) at the expense of lower recall (`0.698`) and increased detection delay (`1.55 s` vs `1.00 s`) on `subtle_fault`.
2. **Fast Detection Delay:**
   - Abrupt fault onset (`hotspot_step` at $t = 10.0\text{ s}$) is detected at the **very first post-onset timestamp (`delay = 0.00 s`)** across all tested thresholds ($2.5 \dots 4.0$).
   - Exponentially ramping faults (`hotspot_gradual`, `cooling_drop`, `subtle_fault`, `multi_fault`) cross the $3\sigma$ normal envelope by the next sample (`delay = 1.00 s`, matching the `1.0 s` sampling step between $t$ frames).
3. **Sub-Millimeter Spatiotemporal Fault Localization & Multi-Cluster Separation:**
   - With `spatial_radius_m = 0.0025 m`, `AnomalyLocalizer` localizes primary fault centroids within **`0.366–0.730 mm`** (well below the `1.8 mm` x-grid spacing) across all five fault scenarios.
   - In `multi_fault`, both simultaneous faults (`+62 K` top-right hotspot and `-45 K` bottom-left cooling drop) are cleanly separated into **`2.0` distinct clusters** (`mean_n_clusters = 2.0`), achieving **`0.461 mm`** primary cluster localization error and **100%** polarity classification accuracy (`positive_hotspot` vs `negative_coldspot`).

### Generated Figures
- [`experiments/figures/e7_precision_recall_fpr_vs_threshold.png`](../experiments/figures/e7_precision_recall_fpr_vs_threshold.png) — Precision, Recall, F1 Score, and False-Positive Rate vs detector $z_{\text{thresh}}$ across scenarios.
- [`experiments/figures/e7_detection_delay_and_localization.png`](../experiments/figures/e7_detection_delay_and_localization.png) — Mean detection delay (s) and spatial localization errors (mm) at $z_{\text{thresh}} = 3.0$.
- [`experiments/figures/e7_spatial_localization_maps.png`](../experiments/figures/e7_spatial_localization_maps.png) — Spatial $|z|$ contour maps and localized clusters vs true fault centers for `normal_nominal`, `hotspot_gradual`, and `multi_fault`.
