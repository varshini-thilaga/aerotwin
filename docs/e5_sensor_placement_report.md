# Experiment E5: Closed-Loop Thermal Sensor Placement Report

- **Experiment ID:** `E5` (`closed_loop_sensor_placement`)
- **Configuration:** [`experiments/configurations/e5_sensor_placement.yaml`](../experiments/configurations/e5_sensor_placement.yaml)
- **Runner Script:** [`experiments/run_e5_sensor_placement.py`](../experiments/run_e5_sensor_placement.py)
- **Core Module:** [`discovery/sensor_placement.py`](../discovery/sensor_placement.py)
- **Unit Tests:** [`discovery/tests/test_sensor_placement.py`](../discovery/tests/test_sensor_placement.py)
- **Traceability:** Seed `2026`, Python `3.14.5`, NumPy `2.4.0`, SciPy `1.17.1`, Matplotlib `3.10.8`, device `cpu`, base commit `1a8c179d42a1afce302560cc70825322e43189a1`

---

## 1. Objective & Experimental Setup

Experiment E5 evaluates closed-loop sensor placement on a 2D cooled turbine-section benchmark ($\Omega = [0, 0.02]\text{ m} \times [0, 0.01]\text{ m}$, $41 \times 21$ grid at $t = 12.0\text{ s}$) with two internal cooling holes:

- **Cooling Holes:** `(0.006 m, 0.0045 m, r = 0.0018 m)` and `(0.014 m, 0.0055 m, r = 0.0018 m)`
- **Physical & Geometric Constraints:**
  - Cooling-hole wall clearance: `hole_clearance_m = 0.0008 m` (`0.8 mm`)
  - Outer domain boundary clearance: `wall_clearance_m = 0.0005 m` (`0.5 mm`)
  - Minimum spacing between sensors: `min_distance_m = 0.0030 m` (`3.0 mm`)
- **Ensemble & Assimilation Protocol (`12` trials, `n_ensemble = 32`, `n_sensors = 8`, `noise_std_K = 0.5 K`):**
  1. Start from the prior ensemble temperature field ($m = 0$ sensors) and measure field temperature RMSE, MAE, Max Error ($L_\infty$), RMS ensemble std, and 90% Gaussian coverage across all solid domain nodes.
  2. Sequentially place $m = 1 \dots 8$ feasible sensors according to each strategy, collect paired noisy readings ($y_m = T_{\text{true}}(s_m) + \varepsilon_m$, $\varepsilon_m \sim \mathcal{N}(0, 0.5^2)\text{ K}$), and update the posterior temperature mean & covariance in closed loop (`assimilate_sensor_observations` / `evaluate_closed_loop_placement`).

### Strategies Compared

| Strategy Key | Description |
| :--- | :--- |
| `recommended` | Greedy ensemble variance selection with Schur-complement covariance reduction (`recommend_sensors`, `criterion="variance"`) |
| `trace_reduction` | Greedy integrated domain-variance reduction with covariance reduction (`criterion="trace_reduction"`) |
| `top_variance` | Baseline picking highest prior ensemble variance subject to geometry/spacing, **without** covariance reduction |
| `maximin` | Geometric space-filling farthest-point baseline independent of temperature variance |
| `uniform_grid` | Lattice-projected uniform spatial baseline snapped to feasible solid points |
| `random` | Random uniform sampling over feasible solid locations obeying hole/spacing constraints |

---

## 2. Quantitative Results (Before vs After $m = 8$ Sensors, 12 Trials)

Saved in [`experiments/results/e5_strategy_comparison.csv`](../experiments/results/e5_strategy_comparison.csv) and [`experiments/results/e5_closed_loop_results.json`](../experiments/results/e5_closed_loop_results.json):

| Strategy | RMSE Before (K) | RMSE After (K) | RMSE Std (K) | RMSE Red. (%) | MAE Before -> After (K) | Max Err Before -> After (K) | RMS Std Before -> After (K) | Var Red. (%) | 90% Coverage After | Min Hole Clear. (mm) | Min Spacing (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`recommended`** | 38.912 | **0.452** | **0.113** | **98.22%** | 35.797 -> **0.367** | 70.516 -> **1.173** | 41.752 -> **0.474** | **99.99%** | 0.914 | 1.028 | 3.202 |
| `trace_reduction` | 38.912 | 0.661 | 0.213 | 97.33% | 35.797 -> 0.522 | 70.516 -> 1.743 | 41.752 -> 0.812 | 99.96% | 0.926 | 0.893 | 3.202 |
| `maximin` | 38.912 | 2.136 | 1.263 | 92.87% | 35.797 -> 1.568 | 70.516 -> 6.049 | 41.752 -> 2.520 | 99.59% | 0.887 | 2.231 | 5.148 |
| `random` | 38.912 | 2.620 | 1.917 | 88.83% | 35.797 -> 1.648 | 70.516 -> 9.322 | 41.752 -> 2.771 | 99.45% | 0.873 | 0.893 | 3.000 |
| `uniform_grid` | 38.912 | 4.067 | 2.527 | 83.04% | 35.797 -> 2.358 | 70.516 -> 14.625 | 41.752 -> 5.461 | 98.19% | 0.927 | 2.323 | 6.000 |
| `top_variance` | 38.912 | 5.389 | 2.653 | 80.99% | 35.797 -> 3.283 | 70.516 -> 18.385 | 41.752 -> 4.769 | 98.63% | 0.850 | 1.402 | 3.000 |

---

## 3. Closed-Loop Error Trajectory ($m = 0 \dots 8$ Sensors)

From [`experiments/results/e5_sensor_trajectory.csv`](../experiments/results/e5_sensor_trajectory.csv), mean field RMSE (K) across active sensor counts:

| Strategy | $m=0$ | $m=1$ | $m=2$ | $m=3$ | $m=4$ | $m=5$ | $m=6$ | $m=7$ | $m=8$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`recommended`** | 38.912 | 13.627 | 10.136 | 8.202 | 7.652 | 6.498 | 5.797 | 3.088 | **0.452** |
| `trace_reduction` | 38.912 | **11.589** | **9.407** | **7.933** | **6.633** | **5.540** | **4.335** | **3.064** | 0.661 |
| `top_variance` | 38.912 | 13.627 | 11.964 | 11.200 | 11.029 | 11.496 | 6.538 | 5.978 | 5.389 |
| `maximin` | 38.912 | 19.960 | 15.491 | 15.129 | 9.169 | 6.334 | 4.672 | 3.785 | 2.136 |
| `uniform_grid` | 38.912 | 15.473 | 13.970 | 14.171 | 13.915 | 8.682 | 7.939 | 4.678 | 4.067 |
| `random` | 38.912 | 17.035 | 12.054 | 11.233 | 8.710 | 7.937 | 5.968 | 2.987 | 2.620 |

---

## 4. Key Findings & Visual Comparisons

1. **Why Covariance Reduction Matters (`recommended` vs `top_variance`):**
   - Without covariance reduction, `top_variance` places 5 of its 8 sensors clustered along the high-variance upper gas boundary (`y = 9.5 mm`) and misses lower thermal modes around the cooling holes, stalling at **5.389 K** RMSE (**18.385 K** max error).
   - With Schur-complement covariance reduction, `recommended` eliminates correlated redundancy immediately after each reading and covers all active physical modes, cutting RMSE from **38.912 K** to **0.452 K** (**98.22% reduction**, below the **0.500 K** single-sensor observation noise std) — **11.9× lower RMSE** than `top_variance`, **5.8× lower** than `random`, and **4.7× lower** than geometric `maximin`.
2. **Comparison Against Geometric & Random Placement (`recommended` vs `maximin`, `uniform_grid`, `random`):**
   - Purely geometric strategies (`maximin`, `uniform_grid`) spread points into low-uncertainty outer corners instead of targeting thermal hotspots and inter-hole ligaments, leaving higher residual max error (**6.049–14.625 K**) compared to **1.173 K** for `recommended`.
   - With 1–6 sensors (`m = 1..6`), `trace_reduction` gives the steepest early RMSE drop (`11.589 K` at $m=1$, `4.335 K` at $m=6$), while `recommended` reaches the lowest final error at full budget (`m = 8`, `0.452 K` RMSE, `1.173 K` max error, `99.99%` variance reduction).
3. **Strict Constraint Satisfaction:**
   - Every selected sensor across all strategies and trials maintains cooling-hole wall clearance `>= 0.893 mm > 0.800 mm` and inter-sensor spacing `>= 3.000 mm`, while accurately reconstructing temperature around hole walls (`solid` evaluation RMSE `0.452 K`).

### Generated Figures
- [`experiments/figures/e5_closed_loop_error_convergence.png`](../experiments/figures/e5_closed_loop_error_convergence.png) — Prediction RMSE, Max Absolute Error, and RMS Posterior Uncertainty vs number of closed-loop sensors ($m = 0 \dots 8$).
- [`experiments/figures/e5_sensor_layouts_and_variance_map.png`](../experiments/figures/e5_sensor_layouts_and_variance_map.png) — Spatial placement comparison overlaid on prior ensemble std ($\sigma_0$) and cooling-hole exclusion rings.
- [`experiments/figures/e5_before_after_error_comparison.png`](../experiments/figures/e5_before_after_error_comparison.png) — Before ($m=0$) vs After ($m=8$) RMSE comparison and posterior uncertainty field after adding recommended sensors.
