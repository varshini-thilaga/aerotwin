# AeroTwin — Person 2 Evaluation Metrics Specification (Discovery & Reliability)

- **Owner:** Person 2 (`nehamadhushalini`) — Inverse Discovery & Reliability Quantification
- **Scope:** Evaluation metrics across all **seven Discovery (Modules 1–3) and Reliability (Modules 4–7) modules**
- **Primary References:**
  - [`docs/scientific_spec.md`](scientific_spec.md)
  - [`docs/interfaces.md`](interfaces.md)
  - [`docs/plan.md`](plan.md)
  - [`docs/person2_identifiability_plan.md`](person2_identifiability_plan.md)
  - [`backend/physics/types.py`](../backend/physics/types.py) & [`backend/inference/contracts.py`](../backend/inference/contracts.py)
  - [`discovery/identifiability.py`](../discovery/identifiability.py)

> **Conventions & Units:** All public AeroTwin interfaces accept and return SI quantities (`m`, `s`, `K`, `W/(m*K)`, `W/(m^2*K)`, `m^2/s`, `J/(m^3*K)`). Dimensionless temperature errors use the fixed reference scaling from `ReferenceScales`:
> $$\theta = \frac{T - T_{\text{ref}}}{\Delta T}, \qquad T_{\text{ref}} = 300.0\text{ K},\ \Delta T = 1100.0\text{ K},\ L_{\text{ref}} = 0.01\text{ m},\ t_{\text{ref}} = \frac{L_{\text{ref}}^2}{\alpha_{\text{ref}}} \approx 20.5\text{ s}.$$
> All benchmark thresholds (e.g., $\tau_{\text{cond}}$, $\tau_{\text{pde}}$, $\tau_{\text{unc}}$) are **configurable diagnostic values**, never certified aerospace safety limits.

---

## Module Overview

| # | Group | Module Name | Primary AeroTwin Target |
| :-: | :--- | :--- | :--- |
| **1** | Discovery | Sensitivity & Fisher Identifiability Analysis | `discovery/identifiability.py` / M7 |
| **2** | Discovery | Inverse Parameter Estimation & Recovery | `ScientificEngine.estimate_parameters` (`ParameterEstimateResult`) / M7 |
| **3** | Discovery | Optimal Sensor Placement & Experimental Design (OED) | `discovery/` sensor & window selection / M7 |
| **4** | Reliability | Ensemble Uncertainty & Interval Calibration | `ScientificEngine.assess_reliability` / M8 |
| **5** | Reliability | Error–Uncertainty Correlation & Error Decomposition | `backend/reliability/` ID & OOD analysis / M8 |
| **6** | Reliability | Physics-Consistency & PDE/BC Residual Diagnostics | `PDEResidualModel.compute_pde_residual` (`high_pde_residual`) / M5–M8 |
| **7** | Reliability | Out-of-Domain (OOD) Gating & Reference Field Accuracy | `ReliabilityAssessment` flags & `is_reliable` / M8–M10 |

---

## Module 1: Sensitivity & Fisher Identifiability Analysis (Discovery)

Evaluates whether thermal parameters $\boldsymbol{\theta} \in \mathbb{R}^p_{>0}$ (such as $k$, $h_{\text{top}}$, $h_{\text{cool}}$, $\alpha$, and $\rho c_p$) are locally or structurally identifiable from $N$ temperature observations $y_i = T(x_i, y_i, t_i; \boldsymbol{\theta}) + \varepsilon_i$, $\varepsilon_i \sim \mathcal{N}(0, \sigma_i^2)$, $\Sigma = \operatorname{diag}(\sigma_1^2, \dots, \sigma_N^2)$.

1. **Raw Sensitivity Matrix (Jacobian) — $S$**
   $$S_{ij} = \frac{\partial T(x_i, y_i, t_i; \boldsymbol{\theta})}{\partial \theta_j}, \qquad S \in \mathbb{R}^{N \times p}$$
   - **Measures:** Local responsiveness of predicted temperature (in $\text{K}$) to unit SI perturbations in parameter $\theta_j$.

2. **Log-Normalized Sensitivity Matrix — $\tilde{S}$**
   $$\tilde{S}_{ij} = \theta_j S_{ij} = \frac{\partial T(x_i, y_i, t_i; \boldsymbol{\theta})}{\partial (\ln \theta_j)}, \qquad \tilde{S} \in \mathbb{R}^{N \times p}$$
   - **Measures:** Temperature change ($\text{K}$) per unit fractional (relative) perturbation in $\theta_j$, removing scale distortion between $k \sim 20\text{ W/(m}\cdot\text{K)}$, $h \sim 1000\text{ W/(m}^2\cdot\text{K)}$, and $\alpha \sim 4.88 \times 10^{-6}\text{ m}^2/\text{s}$.

3. **Raw & Normalized Fisher Information Matrix — $F, \tilde{F}$**
   $$F(\boldsymbol{\theta}) = S^T \Sigma^{-1} S, \qquad \tilde{F}(\boldsymbol{\theta}) = \tilde{S}^T \Sigma^{-1} \tilde{S}$$
   - **Measures:** Total curvature (information content) of the Gaussian log-likelihood in SI ($F$) and relative log-parameter ($\tilde{F}$) coordinates, weighted by inverse sensor noise variance.

4. **Minimum Normalized Eigenvalue — $\lambda_{\min}(\tilde{F})$**
   $$\lambda_{\min}(\tilde{F}) = \min_{m \in \{1,\dots,p\}} \lambda_m(\tilde{F}), \qquad \tilde{F}\mathbf{v}_m = \lambda_m \mathbf{v}_m$$
   - **Measures:** Information along the weakest ("sloppiest") parameter direction $\mathbf{v}_1$; $\lambda_{\min} \approx 0$ indicates an unidentifiable parameter combination (e.g., $k/(\rho c_p)$ when $Q=0$ or $h/k$ near steady state).

5. **Normalized Fisher Condition Number — $\kappa(\tilde{F})$** (`fisher_condition_number`)
   $$\kappa(\tilde{F}) = \begin{cases} \dfrac{\lambda_{\max}(\tilde{F})}{\lambda_{\min}(\tilde{F})}, & \lambda_{\min}(\tilde{F}) > \tau_{\text{tol}} \\ \infty, & \lambda_{\min}(\tilde{F}) \le \tau_{\text{tol}} \end{cases}$$
   - **Measures:** Ratio of best-constrained to worst-constrained relative parameter direction. Large $\kappa(\tilde{F})$ (e.g., $> 10^4$) signals severe ill-conditioning and noise amplification.

6. **Effective Rank — $\operatorname{rank}_{\text{eff}}(\tilde{F})$** (`effective_rank`)
   $$\operatorname{rank}_{\text{eff}}(\tilde{F}) = \sum_{m=1}^{p} \mathbb{I}\!\left(\lambda_m(\tilde{F}) > \tau_{\text{rank}} \max\!\left(\lambda_{\max}(\tilde{F}), 1\right)\right)$$
   - **Measures:** Number of independently identifiable parameter combinations; $\operatorname{rank}_{\text{eff}} < p$ proves structural or local unidentifiability.

7. **Cramér–Rao Lower Bound (CRLB) Standard Error & Relative CRLB — $\sigma_{\theta_j,\text{CRLB}}, \text{CRLB}_{\%}(\theta_j)$** (`crlb_std`, `crlb_relative_pct`)
   $$\sigma_{\theta_j,\text{CRLB}} = \sqrt{(F^{-1})_{jj}} = \theta_j \sqrt{(\tilde{F}^{-1})_{jj}}, \qquad \text{CRLB}_{\%}(\theta_j) = 100\% \cdot \frac{\sigma_{\theta_j,\text{CRLB}}}{\theta_j}$$
   - **Measures:** Information-theoretic minimum achievable 1-$\sigma$ standard error (in SI units and as a percentage of $\theta_j$) for any unbiased estimator.

8. **Pairwise Cramér–Rao Correlation — $r_{ab}$** (`correlation_matrix`)
   $$r_{ab} = \frac{(F^{-1})_{ab}}{\sqrt{(F^{-1})_{aa}\,(F^{-1})_{bb}}} \in [-1, 1]$$
   - **Measures:** Linear statistical coupling between two estimated parameters; $|r_{ab}| \ge 0.95$ indicates a strong ridge (such as $h/k$ Biot coupling).

---

## Module 2: Inverse Parameter Estimation & Recovery (Discovery)

Evaluates the actual accuracy, statistical efficiency, and optimization reliability of inverse estimators (`estimate_parameters` / `estimate_parameters_nls`) against known reference parameters $\boldsymbol{\theta}_{\text{true}}$ across noisy synthetic datasets and multiple random seeds $s = 1, \dots, M$.

1. **Absolute & Relative Parameter Estimation Error — $\text{AbsErr}_\theta, \text{RelErr}_\theta$**
   $$\text{AbsErr}_{\theta_j} = \left|\hat{\theta}_j - \theta_{j,\text{true}}\right|, \qquad \text{RelErr}_{\theta_j} = \frac{\left|\hat{\theta}_j - \theta_{j,\text{true}}\right|}{\theta_{j,\text{true}}}$$
   - **Measures:** Pointwise recovery accuracy of each inferred parameter ($k$, $h_{\text{top}}$, $\alpha$) in SI units and relative fraction.

2. **Multi-Seed Parameter Bias & RMSE — $\text{Bias}_{\theta_j}, \text{RMSE}_{\theta_j}$**
   $$\text{Bias}_{\theta_j} = \frac{1}{M}\sum_{s=1}^{M} \left(\hat{\theta}_j^{(s)} - \theta_{j,\text{true}}\right), \qquad \text{RMSE}_{\theta_j} = \sqrt{\frac{1}{M}\sum_{s=1}^{M} \left(\hat{\theta}_j^{(s)} - \theta_{j,\text{true}}\right)^2}$$
   - **Measures:** Systematic estimator bias and root-mean-square error across repeated noise realizations or initialization seeds.

3. **CRLB Efficiency Ratio — $\eta_{\text{CRLB}}(\theta_j)$**
   $$\eta_{\text{CRLB}}(\theta_j) = \frac{\text{RMSE}_{\theta_j}}{\sigma_{\theta_j,\text{CRLB}}}$$
   - **Measures:** How closely the inverse solver approaches the Cramér–Rao lower bound; $\eta_{\text{CRLB}} \approx 1$ indicates a statistically optimal, unbiased estimator, whereas $\eta_{\text{CRLB}} \gg 1$ indicates optimization suboptimality or model mismatch.

4. **Empirical Parameter Confidence Coverage — $\text{Cov}_{\theta_j, 1-\alpha}$**
   $$\text{Cov}_{\theta_j, 1-\alpha} = \frac{1}{M}\sum_{s=1}^{M} \mathbb{I}\!\left(\left|\hat{\theta}_j^{(s)} - \theta_{j,\text{true}}\right| \le z_{1-\alpha/2}\,\hat{\sigma}_{\theta_j}^{(s)}\right)$$
   - **Measures:** Calibration of reported parameter uncertainties (`ParameterEstimateResult.uncertainties`); at $95\%$ ($z = 1.96$), empirical coverage should match $\approx 0.95$.

5. **Observation Fit RMSE & Weighted Residual RMS — $\text{RMSE}_{\text{obs}}, \text{WRMS}_{\text{obs}}$**
   $$\text{RMSE}_{\text{obs}} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \left(T(x_i,y_i,t_i;\hat{\boldsymbol{\theta}}) - y_i\right)^2}, \qquad \text{WRMS}_{\text{obs}} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \left(\frac{T(x_i,y_i,t_i;\hat{\boldsymbol{\theta}}) - y_i}{\sigma_i}\right)^2}$$
   - **Measures:** Goodness-of-fit to noisy sensor measurements in Kelvin ($\text{RMSE}_{\text{obs}}$) and normalized noise units ($\text{WRMS}_{\text{obs}} \approx 1$ indicates neither underfitting nor overfitting noise).

6. **Optimizer Convergence Rate & Evaluation Budget — $\text{ConvRate}, N_{\text{fev}}$** (`converged`)
   $$\text{ConvRate} = \frac{1}{M}\sum_{s=1}^{M} \mathbb{I}(\text{converged}^{(s)} = \text{True}), \qquad \bar{N}_{\text{fev}} = \frac{1}{M}\sum_{s=1}^{M} N_{\text{fev}}^{(s)}$$
   - **Measures:** Numerical robustness and computational cost of inverse optimization across seeds and initial guesses.

---

## Module 3: Optimal Sensor Placement & Experimental Design (OED) (Discovery)

Evaluates how candidate sensor coordinates $\mathcal{D} = \{(x_i, y_i, t_i)\}_{i=1}^N$ (spatial depth $y$, boundary proximity, and temporal sampling window) maximize identifiability of $k$ and $h$.

1. **D-Optimality Criterion — $\Phi_D(\mathcal{D})$**
   $$\Phi_D(\mathcal{D}) = \ln \det \tilde{F}(\mathcal{D}) = \sum_{m=1}^{p} \ln \lambda_m(\tilde{F})$$
   - **Measures:** Negative log-volume of the joint parameter confidence ellipsoid; maximizing $\Phi_D$ minimizes the joint uncertainty of $(k, h)$.

2. **A-Optimality Criterion — $\Phi_A(\mathcal{D})$**
   $$\Phi_A(\mathcal{D}) = \operatorname{tr}\!\left(\tilde{F}(\mathcal{D})^{-1}\right) = \sum_{j=1}^{p} \frac{\sigma_{\theta_j,\text{CRLB}}^2}{\theta_j^2}$$
   - **Measures:** Sum of normalized CRLB variances (average relative parameter variance); minimizing $\Phi_A$ improves average precision across all target parameters.

3. **E-Optimality Criterion — $\Phi_E(\mathcal{D})$**
   $$\Phi_E(\mathcal{D}) = \lambda_{\min}\!\left(\tilde{F}(\mathcal{D})\right)$$
   - **Measures:** Worst-case Fisher information across all directions in parameter space; maximizing $\Phi_E$ specifically guards against unidentifiable ridges.

4. **Transient Decoupling Gain — $G_{\text{trans}}$**
   $$G_{\text{trans}} = \frac{\kappa(\tilde{F}_{\text{late}})}{\kappa(\tilde{F}_{\text{transient}})}, \qquad \Delta|r_{k,h}| = |r_{k,h}^{\text{late}}| - |r_{k,h}^{\text{transient}}|$$
   - **Measures:** Conditioning and parameter-decorrelation benefit gained by sampling the early transient heating phase ($t \lesssim L_{\text{ref}}^2/\alpha$) compared to late near-steady observations.

5. **Boundary-to-Interior Sensitivity Ratio — $\gamma_{\text{bnd}}(h)$**
   $$\gamma_{\text{bnd}}(\theta_j) = \frac{\|\tilde{S}_{\text{boundary},:,j}\|_2 / \sqrt{N_{\text{bnd}}}}{\|\tilde{S}_{\text{interior},:,j}\|_2 / \sqrt{N_{\text{int}}} + \epsilon}$$
   - **Measures:** Relative information leverage of boundary-adjacent sensors ($y \approx L_y$ or $y \approx 0$) vs. interior sensors for constraining convective coefficients ($h_{\text{top}}, h_{\text{cool}}$) separately from $k$.

---

## Module 4: Ensemble Uncertainty & Interval Calibration (Reliability)

Evaluates predictive uncertainty $\sigma_i$ produced by deep ensembles ($K \ge 5$ independently seeded models) or surrogate predictors (`ensemble_spread_K`, `ReliabilityAssessment.uncertainty_K`) against reference temperatures $T_i^{\text{ref}}$.

1. **Ensemble Mean & Predictive Spread — $\bar{T}_i, \sigma_{\text{ens},i}$** (`ensemble_spread_K`)
   $$\bar{T}_i = \frac{1}{K}\sum_{k=1}^{K} T_i^{(k)}, \qquad \sigma_{\text{ens},i} = \sqrt{\frac{1}{K-1}\sum_{k=1}^{K} \left(T_i^{(k)} - \bar{T}_i\right)^2}$$
   - **Measures:** Central prediction and epistemic disagreement across ensemble members in Kelvin ($\text{K}$).

2. **Prediction Interval Coverage Probability — $\text{PICP}_{1-\alpha}$**
   $$\text{PICP}_{1-\alpha} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left(\left|T_i^{\text{ref}} - \bar{T}_i\right| \le z_{1-\alpha/2}\,\sigma_i\right)$$
   - **Measures:** Fraction of evaluation points whose true/reference temperature falls inside the nominal $(1-\alpha)$ predictive interval (e.g., $z = 1.96$ for $95\%$ coverage).

3. **Mean Prediction Interval Width (Dimensional & Scaled) — $\text{MPIW}, \text{MPIW}_{\text{scaled}}$**
   $$\text{MPIW}_{1-\alpha} = \frac{1}{N}\sum_{i=1}^{N} 2 z_{1-\alpha/2}\,\sigma_i \ (\text{K}), \qquad \text{MPIW}_{\text{scaled}} = \frac{\text{MPIW}_{1-\alpha}}{\Delta T}$$
   - **Measures:** Sharpness of uncertainty bounds; narrower intervals are better *only* when $\text{PICP}_{1-\alpha} \ge 1 - \alpha$.

4. **Calibration Error — $\text{CE}$**
   $$\text{CE} = \frac{1}{B}\sum_{b=1}^{B} \left|\text{PICP}_{p_b} - p_b\right|$$
   - **Measures:** Average discrepancy between empirical coverage and nominal quantile levels $p_b \in (0, 1)$ across $B$ confidence levels.

5. **Interval (Winkler) Score — $\bar{S}_\alpha$**
   $$S_{\alpha,i} = (U_i - L_i) + \frac{2}{\alpha}(L_i - T_i^{\text{ref}})\mathbb{I}(T_i^{\text{ref}} < L_i) + \frac{2}{\alpha}(T_i^{\text{ref}} - U_i)\mathbb{I}(T_i^{\text{ref}} > U_i), \qquad \bar{S}_\alpha = \frac{1}{N}\sum_{i=1}^N S_{\alpha,i}$$
   where $[L_i, U_i] = [\bar{T}_i - z_{1-\alpha/2}\sigma_i,\ \bar{T}_i + z_{1-\alpha/2}\sigma_i]$.
   - **Measures:** Proper scoring rule combining interval sharpness ($U_i - L_i$) and miscoverage penalties in Kelvin (lower is better).

6. **Gaussian Negative Log-Likelihood — $\text{NLL}$**
   $$\text{NLL} = \frac{1}{N}\sum_{i=1}^{N} \left[\frac{1}{2}\ln\!\left(2\pi \sigma_i^2\right) + \frac{(T_i^{\text{ref}} - \bar{T}_i)^2}{2\sigma_i^2}\right]$$
   - **Measures:** Joint calibration and sharpness under a Gaussian predictive error model (lower is better).

---

## Module 5: Error–Uncertainty Correlation & Error Decomposition (Reliability)

Evaluates whether predicted uncertainty $\sigma_i$ reliably ranks true pointwise errors $e_i = |\bar{T}_i - T_i^{\text{ref}}|$ across in-distribution (ID) and out-of-distribution (OOD) test points, and decomposes total error into physical sources (M8).

1. **Pearson Error–Spread Correlation — $r_{\text{err},\sigma}$**
   $$r_{\text{err},\sigma} = \frac{\sum_{i=1}^N (e_i - \bar{e})(\sigma_i - \bar{\sigma})}{\sqrt{\sum_{i=1}^N (e_i - \bar{e})^2 \sum_{i=1}^N (\sigma_i - \bar{\sigma})^2}}$$
   - **Measures:** Linear agreement between predicted uncertainty magnitude and actual error magnitude.

2. **Spearman Rank Error–Spread Correlation — $\rho_{\text{rank}}(e, \sigma)$**
   $$\rho_{\text{rank}}(e, \sigma) = \operatorname{corr}_{\text{Pearson}}\!\left(\operatorname{rank}(e),\, \operatorname{rank}(\sigma)\right)$$
   - **Measures:** Monotonic ordering consistency—whether points flagged with higher uncertainty genuinely exhibit larger errors, robust to outliers and nonlinear scaling.

3. **Area Under Sparsification Error Curve — $\text{AUSE}$**
   $$\text{AUSE} = \int_0^1 \left[\text{RMSE}_{\text{rem}}(\text{by }\sigma, f) - \text{RMSE}_{\text{rem}}(\text{oracle by }e, f)\right] df$$
   where $\text{RMSE}_{\text{rem}}(\cdot, f)$ is the RMSE on the remaining $(1-f)$ fraction of points after removing the top-$f$ most uncertain (or highest-error oracle) points.
   - **Measures:** Practical usefulness of $\sigma_i$ for selective prediction / abstention (0 = ideal uncertainty ranking).

4. **Total MSE Decomposition — $\text{MSE}_{\text{total}}$**
   $$\text{MSE}_{\text{total}} = \underbrace{\frac{1}{N}\sum_{i=1}^N \left(\bar{T}_i - T_i^{\text{ref,fine}}\right)^2}_{\text{Model Bias + Discretization}} \approx \varepsilon_{\text{disc}}^2 + \sigma_{\text{noise}}^2 + \bar{\sigma}_{\text{ens}}^2$$
   Separating:
   - **Discretization floor** $\varepsilon_{\text{disc}} = \|T_{\text{num}}(\Delta x, \Delta t) - T_{\text{num}}(\Delta x/2, \Delta t/2)\|_2 / \sqrt{N}$ ($\text{K}$),
   - **Aleatoric observation noise** $\sigma_{\text{noise}}$ ($\text{K}$),
   - **Epistemic ensemble spread** $\bar{\sigma}_{\text{ens}} = \sqrt{\frac{1}{N}\sum_i \sigma_{\text{ens},i}^2}$ ($\text{K}$).
   - **Measures:** Root cause of prediction error so numerical solver error, sensor noise, and insufficient training/collocation are not conflated.

5. **Epistemic-to-Aleatoric Uncertainty Ratio — $R_{\text{ep/al}}$**
   $$R_{\text{ep/al}} = \frac{\bar{\sigma}_{\text{ens}}}{\sigma_{\text{noise}}}$$
   - **Measures:** Whether model uncertainty dominates sensor noise (typical in data-sparse or OOD regions) or is dominated by irreducible measurement noise.

---

## Module 6: Physics-Consistency & PDE/BC Residual Diagnostics (Reliability)

Evaluates physical law adherence independently of reference data (`PDEResidualModel.compute_pde_residual`, backing `high_pde_residual` in `ReliabilityAssessment`).

1. **Dimensional & Scaled Pointwise PDE Residuals — $r_{\text{dim}}, r_{\text{scaled}}$**
   $$r_{\text{dim}}(\mathbf{x}_i) = \frac{\partial T}{\partial t} - \alpha\left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) - \frac{Q}{\rho c_p}\ (\text{K/s}), \qquad r_{\text{scaled}}(\mathbf{x}_i) = \frac{t_{\text{ref}}}{\Delta T}\, r_{\text{dim}}(\mathbf{x}_i)\ (\text{dimensionless})$$
   - **Measures:** Local violation of energy conservation in dimensional rate units and normalized $O(1)$ PDE scale.

2. **Scaled PDE Residual Norms — $\text{PDE}_{L_2}, \text{PDE}_{\infty}$** (`l2_norm_scaled`, `max_abs_scaled`)
   $$\text{PDE}_{L_2} = \sqrt{\frac{1}{N}\sum_{i=1}^N r_{\text{scaled},i}^2}, \qquad \text{PDE}_{\infty} = \max_{1 \le i \le N} |r_{\text{scaled},i}|$$
   - **Measures:** Average and worst-case dimensionless governing-equation residual across evaluation points.

3. **Scaled Boundary & Initial Condition Residual Norms — $\text{BC}_{\text{RMSE,scaled}}, \text{IC}_{\text{RMSE,scaled}}$**
   $$\text{BC}_{\text{RMSE,scaled}} = \sqrt{\frac{1}{N_{\text{bc}}}\sum_{m=1}^{N_{\text{bc}}} r_{\text{bc,scaled},m}^2}, \qquad \text{IC}_{\text{RMSE,scaled}} = \sqrt{\frac{1}{N_{\text{ic}}}\sum_{r=1}^{N_{\text{ic}}} \left(\theta(\mathbf{x}_r, 0) - \theta_0(\mathbf{x}_r)\right)^2}$$
   where $r_{\text{bc,scaled}} = \frac{\partial \theta}{\partial \hat{n}} + \text{Bi}(\theta - \theta_\infty)$ on Robin walls and $\frac{\partial \theta}{\partial \hat{n}} + \hat{q}_{\text{out}}$ on Neumann walls.
   - **Measures:** Physical consistency on convective/insulated surfaces and at $t = 0$.

4. **Physics Violation Rate — $\text{PVR}$** (drives `high_pde_residual` flag)
   $$\text{PVR} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left(|r_{\text{scaled},i}| > \tau_{\text{pde}}\right)$$
   - **Measures:** Fraction of query points exceeding the dimensionless PDE residual tolerance $\tau_{\text{pde}}$ (e.g., $\tau_{\text{pde}} = 1.0$ in `DummyThermalEngine`).

5. **Global Energy Conservation Relative Discrepancy — $\Delta E_{\text{rel}}$**
   $$\Delta E_{\text{rel}}(t) = \frac{\left|(E_{\text{int}}(t) - E_{\text{int}}(0)) - \int_0^t \left(\int_\Omega Q\,d\Omega - \int_{\partial\Omega} q_{\text{out}}\,d\Gamma\right) d\tau\right|}{\max\!\left(|E_{\text{int}}(t) - E_{\text{int}}(0)|,\, \epsilon\right)}$$
   where $E_{\text{int}}(t) = \int_\Omega \rho c_p T(x, y, t)\,d\Omega$.
   - **Measures:** Integrated thermodynamic energy closure over the whole domain (verifying no artificial energy creation or sink).

---

## Module 7: Out-of-Domain (OOD) Gating & Reference Field Accuracy (Reliability)

Evaluates the four reliability flags in `ReliabilityAssessment` (`out_of_domain`, `out_of_training_range`, `high_uncertainty`, `high_pde_residual`), composite `is_reliable` gating, and generalization accuracy across ID vs. OOD operating conditions.

1. **Normalized Extrapolation Distance — $d_{\text{OOD}}(\mathbf{z})$**
   $$d_{\text{OOD}}(\mathbf{z}) = \max_{m \in \mathcal{I}} \frac{\max\!\left(z_m^{\min} - z_m,\ 0,\ z_m - z_m^{\max}\right)}{z_m^{\max} - z_m^{\min}}$$
   over training-domain coordinates and parameters $\mathcal{I} = \{x, y, t, h_{\text{scale}}, k\}$.
   - **Measures:** How far a query lies outside the model's `training_domain` hyperrectangle ($d_{\text{OOD}} = 0$ inside training bounds; $>0$ triggers `out_of_training_range`).

2. **Flag Activation & Reliable Fraction — $\text{Rate}_{\text{flag}}, \text{RF}$**
   $$\text{Rate}_{\text{flag}} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\text{flag}_i = \text{True}), \qquad \text{RF} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\text{is\_reliable}_i = \text{True})$$
   where `is_reliable = ~(out_of_domain | out_of_training_range | high_uncertainty)` (and optionally `~high_pde_residual`).
   - **Measures:** Diagnostic trigger frequency for each separate failure mode and overall fraction of trusted predictions.

3. **Reliability Gate Precision, Recall, and $F_1$ — $\text{Prec}_{\text{gate}}, \text{Rec}_{\text{gate}}, F_{1,\text{gate}}$**
   Defining ground-truth failure event $Y_i = \mathbb{I}(|T_i - T_i^{\text{ref}}| > \tau_{\text{err}})$ and predicted unreliable alarm $\hat{Y}_i = \neg \text{is\_reliable}_i$:
   $$\text{Prec}_{\text{gate}} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Rec}_{\text{gate}} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_{1,\text{gate}} = \frac{2\,\text{Prec}_{\text{gate}}\,\text{Rec}_{\text{gate}}}{\text{Prec}_{\text{gate}} + \text{Rec}_{\text{gate}}}$$
   - **Measures:** Classification quality of `is_reliable` at catching genuinely inaccurate predictions without excessive false alarms.

4. **False-Confidence Rate — $\text{FCR}$**
   $$\text{FCR} = \frac{\sum_{i=1}^{N} \mathbb{I}\!\left(|T_i - T_i^{\text{ref}}| > \tau_{\text{err}} \ \wedge\ \text{is\_reliable}_i = \text{True}\right)}{\max\!\left(\sum_{i=1}^{N} \mathbb{I}(\text{is\_reliable}_i = \text{True}),\ 1\right)}$$
   - **Measures:** Safety-critical failure rate where the system marks an erroneous prediction as reliable (lower is better; target $\approx 0$).

5. **ID & OOD Reference Temperature Accuracy — $\text{MAE}, \text{RMSE}, E_{L_2,\text{scaled}}, E_\infty$**
   $$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} |T_i - T_i^{\text{ref}}|, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (T_i - T_i^{\text{ref}})^2}$$
   $$E_{L_2,\text{scaled}} = \frac{\|\theta - \theta^{\text{ref}}\|_2}{\|\theta^{\text{ref}}\|_2 + \epsilon}, \qquad E_\infty = \max_{1 \le i \le N} |T_i - T_i^{\text{ref}}|$$
   - **Measures:** Dimensional ($\text{K}$) and offset-free dimensionless field accuracy evaluated separately on in-distribution (ID) points, reliable-gated subsets (`is_reliable == True`), and out-of-distribution (OOD) parameter shifts.

---

## Summary Mapping to AeroTwin Contracts

| Contract Field / Return Type | Backing Module Metrics |
| :--- | :--- |
| `ParameterEstimateResult.estimates` & `.uncertainties` | Module 2 ($\hat{\boldsymbol{\theta}}$) & Module 1 ($\sigma_{\theta,\text{CRLB}}$) |
| `ParameterEstimateResult.sensitivity` | Module 1 ($\kappa(\tilde{F})$, $\operatorname{rank}_{\text{eff}}$, $\lambda_m$, $r_{ab}$, $\text{CRLB}_{\%}$) & Module 3 ($\Phi_D, \Phi_A, \Phi_E$) |
| `ParameterEstimateResult.identifiability_warnings` | Module 1 threshold checks ($\operatorname{rank}_{\text{eff}} < p$, $\kappa > 10^4$, $|r_{ab}| \ge 0.95$, $Q=0$) |
| `ReliabilityAssessment.uncertainty_K` | Module 4 ($\sigma_{\text{ens},i}$) calibrated & validated via Module 5 ($r_{\text{err},\sigma}, \rho_{\text{rank}}, \text{AUSE}$) |
| `ReliabilityAssessment.reliability_flags` & `.is_reliable` | Module 6 (`high_pde_residual`, $\text{PVR}$) & Module 7 (`out_of_domain`, `out_of_training_range`, `high_uncertainty`, $\text{FCR}, F_{1,\text{gate}}$) |
| `PDEResidualResult` | Module 6 ($r_{\text{dim}}$, $r_{\text{scaled}}$, $\text{PDE}_{L_2}$, $\text{PDE}_\infty$) |
