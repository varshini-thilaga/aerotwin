# Experiment E6: Inverse Parameter Estimation Under Sensor Noise Report

- **Experiment ID:** `E6` (`inverse_parameter_noise_sweep`)
- **Configuration:** [`experiments/configurations/e6_inverse_noise_sweep.yaml`](../experiments/configurations/e6_inverse_noise_sweep.yaml)
- **Runner Script:** [`experiments/run_e6_inverse_noise_sweep.py`](../experiments/run_e6_inverse_noise_sweep.py)
- **Core Module:** [`discovery/inverse.py`](../discovery/inverse.py)
- **Unit Tests:** [`discovery/tests/test_inverse.py`](../discovery/tests/test_inverse.py)
- **Traceability:** Seed `2026`, Python `3.14.5`, NumPy `2.4.0`, SciPy `1.17.1`, Matplotlib `3.10.8`, device `cpu`

---

## 1. Objective & Experimental Setup

Experiment E6 evaluates joint inverse parameter estimation of **thermal conductivity ($k$)** and **outer gas-side convection coefficient ($h_{\text{top}}$)** from sparse transient thermocouple observations across seven Gaussian sensor noise levels $\sigma_{\text{obs}} \in \{0.10, 0.25, 0.50, 1.00, 2.00, 5.00, 10.00\}\text{ K}$:

- **Physical Reference Domain & Parameters:**
  - 2D transient Robin slab (`Lx = 0.02 m`, `Ly = 0.01 m`, `t_max = 20.0 s`)
  - True targets: $k_{\text{true}} = 20.0\text{ W/(m}\cdot\text{K)}$, $h_{\text{top,true}} = 1000.0\text{ W/(m}^2\cdot\text{K)}$ (with fixed $\rho = 8200.0\text{ kg/m}^3$, $c_p = 500.0\text{ J/(kg}\cdot\text{K)}$, $h_{\text{cool}} = 500.0\text{ W/(m}^2\cdot\text{K)}$, $T_0 = 300.0\text{ K}$, $T_{\text{gas}} = 1400.0\text{ K}$, $Q = 0$)
  - Initial optimization guess: $(k_0, h_{\text{top},0}) = (14.0, 1400.0)$ (deliberately perturbed by $-30\%$ in $k$ and $+40\%$ in $h_{\text{top}}$)
- **Sensor Grid ($N = 36$ observations/trial, $25$ Monte Carlo trials/noise level):**
  - 6 through-thickness depths: $y \in \{0.001, 0.003, 0.005, 0.007, 0.009, 0.010\}\text{ m}$ at $x = 0.01\text{ m}$
  - 6 transient-to-steady timestamps: $t \in \{0.5, 1.5, 3.0, 6.0, 12.0, 20.0\}\text{ s}$
- **Estimator & Uncertainty Method:**
  - Log-space bounded nonlinear least squares (`InverseThermalEstimator` / `run_inverse_noise_sweep`)
  - Per-trial Fisher Information Matrix (FIM) eigen-analysis & Cramér–Rao Lower Bound (CRLB) 1-$\sigma$ standard errors and Wald confidence intervals at 90% and 95% nominal confidence levels.

---

## 2. Quantitative Comparison Table Across Sensor Noise Levels

Saved in [`experiments/results/e6_inverse_noise_summary.csv`](../experiments/results/e6_inverse_noise_summary.csv), [`experiments/results/e6_inverse_noise_trials.csv`](../experiments/results/e6_inverse_noise_trials.csv), and [`experiments/results/e6_inverse_noise_results.json`](../experiments/results/e6_inverse_noise_results.json):

### 2.1 Thermal Conductivity ($k_{\text{true}} = 20.0\text{ W/(m}\cdot\text{K)}$)

| $\sigma_{\text{obs}}$ (K) | Mean Est (W/(m·K)) | Bias | RMSE (W/(m·K)) | Mean Rel Err (%) | Mean CRLB 1-$\sigma$ | CRLB Eff. ($\frac{\text{RMSE}}{\text{CRLB}}$) | 90% CI Cov | 95% CI Cov | 95% CI Width |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.10** | 20.0006 | +0.0006 | 0.0071 | 0.027% | 0.0072 | 0.989 | 92.0% | 96.0% | 0.028 |
| **0.25** | 20.0015 | +0.0015 | 0.0178 | 0.067% | 0.0180 | 0.989 | 92.0% | 96.0% | 0.071 |
| **0.50** | 20.0031 | +0.0031 | 0.0356 | 0.133% | 0.0360 | 0.990 | 92.0% | 96.0% | 0.141 |
| **1.00** | 20.0063 | +0.0063 | 0.0714 | 0.267% | 0.0720 | 0.991 | 92.0% | 96.0% | 0.282 |
| **2.00** | 20.0132 | +0.0132 | 0.1431 | 0.534% | 0.1441 | 0.993 | 92.0% | 96.0% | 0.565 |
| **5.00** | 20.0365 | +0.0365 | 0.3609 | 1.340% | 0.3605 | 1.001 | 92.0% | 96.0% | 1.413 |
| **10.00** | 20.0851 | +0.0851 | 0.7342 | 2.697% | 0.7230 | 1.015 | 92.0% | 96.0% | 2.834 |

### 2.2 Outer Convection Coefficient ($h_{\text{top,true}} = 1000.0\text{ W/(m}^2\cdot\text{K)}$) & Solver Diagnostics

| $\sigma_{\text{obs}}$ (K) | Mean Est ($\text{W/(m}^2\cdot\text{K)}$) | Bias | RMSE | Mean Rel Err (%) | Mean CRLB 1-$\sigma$ | CRLB Eff. | 90% CI Cov | 95% CI Cov | 95% CI Width | Conv Rate | Mean WRMS | Mean $\kappa(\tilde{F})$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.10** | 1000.04 | +0.04 | 0.095 | 0.007% | 0.114 | 0.831 | 96.0% | 96.0% | 0.446 | 100% | 1.003 | 11.10 |
| **0.25** | 1000.09 | +0.09 | 0.237 | 0.018% | 0.285 | 0.831 | 96.0% | 96.0% | 1.116 | 100% | 1.003 | 11.10 |
| **0.50** | 1000.18 | +0.18 | 0.473 | 0.037% | 0.569 | 0.831 | 96.0% | 96.0% | 2.231 | 100% | 1.003 | 11.10 |
| **1.00** | 1000.36 | +0.36 | 0.946 | 0.074% | 1.138 | 0.831 | 96.0% | 96.0% | 4.463 | 100% | 1.003 | 11.11 |
| **2.00** | 1000.72 | +0.72 | 1.893 | 0.147% | 2.277 | 0.831 | 96.0% | 96.0% | 8.926 | 100% | 1.003 | 11.11 |
| **5.00** | 1001.81 | +1.81 | 4.737 | 0.369% | 5.695 | 0.832 | 96.0% | 96.0% | 22.325 | 100% | 1.003 | 11.11 |
| **10.00** | 1003.64 | +3.64 | 9.487 | 0.738% | 11.398 | 0.832 | 96.0% | 96.0% | 44.681 | 100% | 1.003 | 11.13 |

---

## 3. Key Findings

1. **Exact Linear Scaling of Estimation Error & CI Width with Sensor Noise:**
   - Across two orders of magnitude in sensor noise ($\sigma_{\text{obs}}$ from `0.1 K` to `10.0 K`, a `100x` increase), RMSE scales almost exactly linearly with noise: `RMSE(k)` increases from `0.0071` to `0.7342 W/(m*K)` (`~103x`), and `RMSE(h)` increases from `0.095` to `9.487 W/(m^2*K)` (`~100.3x`).
   - Even under severe `10.0 K` sensor noise, relative estimation error remains well bounded at **`2.70%` for $k$** and **`0.74%` for $h_{\text{top}}$**, with **`100%` optimizer convergence** and unit normalized residual fit (`mean_wrms_obs = 1.003`).
2. **Asymptotic CRLB Efficiency:**
   - Log-space NLS achieves nearly ideal Cramér–Rao efficiency across all noise levels: $\eta_{\text{CRLB}}(k) \in [0.989, 1.015]$ and $\eta_{\text{CRLB}}(h_{\text{top}}) \approx 0.831$ across all trials.
3. **Well-Calibrated Confidence Interval Coverage:**
   - Empirical 95% confidence interval coverage holds at **`96.0%`** (`24/25` trials) for both $k$ and $h_{\text{top}}$ across every noise level (matching the nominal `95%` target), while empirical 90% coverage holds at **`92.0%`** (`23/25`) for $k$ and **`96.0%`** for $h_{\text{top}}$.
   - 95% confidence interval full width scales proportionally from `0.028` to `2.834 W/(m*K)` (`0.14% -> 14.2%` of $k$) and from `0.446` to `44.681 W/(m^2*K)` (`0.045% -> 4.47%` of $h_{\text{top}}$).
4. **Transient Multi-Depth Identifiability:**
   - Combining surface sensors ($y = 0.010\text{ m}$) with interior transient depths ($t \in [0.5, 20]\text{ s}$) keeps Fisher conditioning tight ($\kappa(\tilde{F}) \approx 11.1 \ll 10^4$) and decouples $k$ from $h_{\text{top}}$ (`|r_{k,h}| ≈ 0.288`), eliminating ill-conditioned $h/k$ drift.

### Generated Figures
- [`experiments/figures/e6_estimation_error_vs_noise.png`](../experiments/figures/e6_estimation_error_vs_noise.png) — Log-log SI and relative parameter RMSE vs CRLB theoretical lower bounds across sensor noise levels.
- [`experiments/figures/e6_ci_coverage_and_width_vs_noise.png`](../experiments/figures/e6_ci_coverage_and_width_vs_noise.png) — 90% and 95% confidence interval empirical coverage vs nominal levels and relative 95% CI width scaling.
- [`experiments/figures/e6_parameter_distribution_and_efficiency.png`](../experiments/figures/e6_parameter_distribution_and_efficiency.png) — Joint $(k, h_{\text{top}})$ estimate cloud across representative noise levels (`0.1 K`, `1.0 K`, `10.0 K`) and CRLB efficiency ratios.
