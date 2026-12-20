# AeroTwin — Person 2 Identifiability Analysis Methodology & Plan

- **Owner:** Person 2 (`nehamadhushalini`) — Inverse Estimation & Identifiability Analysis
- **Status:** Core FIM module implemented & verified (`14 passed` in `discovery/tests/test_identifiability.py`); live Person 1 FEM execution pending merge of `origin/varshini-C-R` into `main`
- **Primary References:**
  - [`docs/scientific_spec.md`](scientific_spec.md)
  - [`docs/interfaces.md`](interfaces.md)
  - [`docs/plan.md`](plan.md)
  - [`docs/system_architecture.md`](system_architecture.md)
  - [`experiments/configurations/default_thermal.yaml`](../experiments/configurations/default_thermal.yaml)
  - [`backend/physics/types.py`](../backend/physics/types.py) & [`backend/inference/contracts.py`](../backend/inference/contracts.py)

> **Disclaimer:** All baseline parameters referenced below define an **illustrative synthetic benchmark** on a simplified 2D rectangular metallic section. They are **not** experimentally validated gas-turbine measurements or certified safety limits.

---

## 1. Current Repository Readiness & Dependency Check

Before building solver-coupled inverse estimators, Person 1's interface and solver status was inspected:

1. **Ready (M1 Interface Contracts):**
   - Canonical SI dataclasses (`DomainSpec`, `MaterialProperties`, `ReferenceScales`, `BoundarySpec`, `ThermalConditions`) in `backend/physics/types.py`.
   - Typed inverse contracts (`ObservationBatch`, `ParameterEstimateResult`, `TrainableParameterInfo`, `ScientificEngine.estimate_parameters`) in `backend/inference/contracts.py`.
2. **Person 1 FEM Solver & Reference Data (`origin/varshini-C-R` @ `7b0fe7a`):**
   - Person 1's `FEMHeatSolver` (`backend/numerical/fem_solver.py`), `BoundaryConditionSet` (`backend/numerical/boundary_conditions.py`), shifted `DomainSpec(x_min_m, y_min_m)`, and `SensorObservationDataset.to_observation_batch()` (`backend/data/sensors.py`) are implemented on `origin/varshini-C-R` (pending merge into `main`; `scikit-fem` and `torch` are not yet installed in the local Python 3.14.5 runtime).
   - `DummyThermalEngine` (`backend/inference/dummy.py`, `is_dummy=True`) evaluates a fixed analytical surrogate independent of $k$, $\alpha$, and $h$, and returns `fisher_condition_number = nan` with `converged = False`.

Accordingly, [`discovery/identifiability.py`](../discovery/identifiability.py) is **solver-agnostic**: it runs immediately against the exact analytical transient Robin-slab benchmark (`analytical_robin_slab_temperature`) and plugs directly into Person 1's `FEMHeatSolver` (`make_fem_solver_forward`), `ScientificEngine` (`make_scientific_engine_forward`), and `ObservationBatch` (`analyze_observation_batch`) without inventing new solver interfaces.

---

## 2. How Thermal Conductivity ($k$) and Convection Coefficient ($h$) Govern Temperature

In AeroTwin Phase 1, the 2D solid domain is $\Omega = [0, L_x] \times [0, L_y]$ ($0.02\text{ m} \times 0.01\text{ m}$) over $t \in [0, t_{\max}]$ ($t_{\max} = 20.0\text{ s}$).

### 2.1 Governing Equation & Boundary Conditions

For constant isotropic conductivity $k$ ($\text{W/(m}\cdot\text{K)}$), density $\rho$ ($\text{kg/m}^3$), and specific heat $c_p$ ($\text{J/(kg}\cdot\text{K)}$), the transient heat conduction equation is:

$$\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + \frac{Q(x, y, t)}{\rho c_p}, \qquad \alpha = \frac{k}{\rho c_p}$$

with illustrative default values $k = 20.0\text{ W/(m}\cdot\text{K)}$, $\rho = 8200.0\text{ kg/m}^3$, $c_p = 500.0\text{ J/(kg}\cdot\text{K)}$ ($\alpha \approx 4.878 \times 10^{-6}\text{ m}^2/\text{s}$), and $Q = 0.0\text{ W/m}^3$.

Under the outward unit normal $\mathbf{n}$:
- **Outer gas surface ($y = L_y$):** Robin convection
  $$-k \frac{\partial T}{\partial y} = h_{\text{top}} \left(T - T_{\infty,\text{top}}(t)\right), \qquad h_{\text{top}} = h_{\text{scale}} \cdot h_{\text{gas,base}} = 1000.0\text{ W/(m}^2\cdot\text{K)}$$
- **Cooling-wall proxy ($y = 0$):** Robin convection
  $$+k \frac{\partial T}{\partial y} = h_{\text{cool}} \left(T - T_{\text{cool}}\right), \qquad h_{\text{cool}} = 500.0\text{ W/(m}^2\cdot\text{K)},\ T_{\text{cool}} = 300.0\text{ K}$$
- **Left & Right walls ($x = 0, L_x$):** Adiabatic Neumann ($\frac{\partial T}{\partial x} = 0$).

### 2.2 Dimensionless Groups Controlling $k$ and $h$ Identifiability

Using fixed reference scales ($L_{\text{ref}} = L_y = 0.01\text{ m}$, $t_{\text{ref}} = L_{\text{ref}}^2 / \alpha_{\text{ref}} \approx 20.5\text{ s}$):

1. **Fourier number / diffusivity ratio ($\text{Fo} = \frac{\alpha t}{L_{\text{ref}}^2} = \frac{k t}{\rho c_p L_{\text{ref}}^2}$):**
   Governs the *rate* of internal thermal diffusion across the solid thickness.
2. **Biot numbers ($\text{Bi}_g = \frac{h_{\text{top}} L_{\text{ref}}}{k} = 0.50$, $\text{Bi}_c = \frac{h_{\text{cool}} L_{\text{ref}}}{k} = 0.25$):**
   Govern the ratio of internal conductive resistance ($L_{\text{ref}}/k$) to external convective resistance ($1/h$).

### 2.3 Structural & Practical Coupling Mechanisms

1. **$k$ vs. $\rho c_p$ non-separability when $Q = 0$:**
   - Inside $\Omega$, when $Q = 0$, the PDE depends **only** on the diffusivity $\alpha = k/(\rho c_p)$.
   - Under Dirichlet or adiabatic boundaries, $k$ and $\rho c_p$ cannot be separated from temperature observations alone ($\text{rank} = 1$).
   - Even with a single unknown Robin boundary ($h_{\text{cool}} = 0$), scaling $(k, \rho c_p, h_{\text{top}}) \mapsto c\,(k, \rho c_p, h_{\text{top}})$ preserves both $\alpha$ and $\text{Bi}_g$, yielding an exact 1D nullspace ($\text{rank} = 2 < 3$).
   - **Consequence:** Estimating $k$ requires $\rho c_p$ (or an independent known flux / second known Robin coefficient $h_{\text{cool}}$) to be fixed.
2. **$k$ vs. $h_{\text{top}}$ ($h/k$ ridge) in near-steady vs. transient data:**
   - Near steady state ($\partial T/\partial t \to 0$), temperature profiles depend primarily on Biot ratios ($h_{\text{top}}/k$, $h_{\text{cool}}/k$), and if $h_{\text{cool}} = 0$ the domain approaches uniform $T_{\text{gas}}$, losing sensitivity to both $k$ and $h_{\text{top}}$.
   - During the **transient heating window** ($t \sim 0.5\text{–}20\text{ s}$), $\alpha = k/(\rho c_p)$ sets the thermal wave penetration speed while $\text{Bi}_g = h_{\text{top}} L_{\text{ref}}/k$ sets the surface-to-gas temperature jump. Combining early transient interior points with boundary-adjacent points ($y \approx L_y$) breaks the $h/k$ correlation.

---

## 3. Fisher Information Matrix (FIM) Methodology

### 3.1 Observation & Statistical Model

Given $N$ sparse sensor observations in `ObservationBatch`:

$$y_i = T(x_i, y_i, t_i; \boldsymbol{\theta}) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma_i^2), \quad i = 1, \dots, N$$

where $\Sigma = \text{diag}(\sigma_1^2, \dots, \sigma_N^2)$ comes from `noise_std_K` and $\boldsymbol{\theta} \in \mathbb{R}_{>0}^p$ is the unknown parameter vector (primarily $\boldsymbol{\theta} = [k, h_{\text{top}}]^T$, plus diagnostic cases $[\alpha, h_{\text{top}}]^T$ and $[k, \rho c_p, h_{\text{top}}]^T$).

### 3.2 Raw & Scale-Invariant (Log-Parameter) Sensitivity Matrices

- **Raw Jacobian** $S \in \mathbb{R}^{N \times p}$:
  $$S_{ij} = \frac{\partial T(x_i, y_i, t_i; \boldsymbol{\theta})}{\partial \theta_j}$$
  computed via central finite differences with adaptive relative step $\Delta \theta_j = \max(\epsilon_{\text{rel}} |\theta_j|, \epsilon_{\text{abs}})$ (or exact autodiff when using differentiable PINNs).
- **Normalized (log-parameter) Jacobian** $\tilde{S} \in \mathbb{R}^{N \times p}$:
  $$\tilde{S}_{ij} = \theta_j S_{ij} = \frac{\partial T(x_i, y_i, t_i; \boldsymbol{\theta})}{\partial (\ln \theta_j)}$$
  **Why log-scaling is mandatory:** $k \sim 20\text{ W/(m}\cdot\text{K)}$ and $h_{\text{top}} \sim 1000\text{ W/(m}^2\cdot\text{K)}$ span ~50× in SI units (and $\alpha \sim 10^{-6}$ spans ~$10^8\times$). Without normalization, raw FIM condition numbers reflect unit choices rather than true relative identifiability.

### 3.3 FIM, Eigen-Analysis, and Cramér–Rao Lower Bound (CRLB)

1. **Raw & Normalized FIM:**
   $$F(\boldsymbol{\theta}) = S^T \Sigma^{-1} S, \qquad \tilde{F}(\boldsymbol{\theta}) = \tilde{S}^T \Sigma^{-1} \tilde{S}$$
   Both matrices are symmetric positive semi-definite ($p \times p$).
2. **Spectral & Conditioning Diagnostics on $\tilde{F}$:**
   - Eigenvalues $0 \le \lambda_1 \le \dots \le \lambda_p$ and eigenvectors $\{\mathbf{v}_m\}_{m=1}^p$ of $\tilde{F}$.
   - Effective rank: number of eigenvalues satisfying $\lambda_m > \tau_{\text{rank}} \max(\lambda_p, 1)$.
   - Condition number: $\kappa(\tilde{F}) = \lambda_p / \lambda_1$ ($\infty$ if $\lambda_1 \le \text{tol}$).
   - Eigenvector $\mathbf{v}_1$ associated with $\lambda_1$ identifies the least identifiable (sloppiest) parameter combination.
3. **CRLB Covariance, Standard Errors, and Correlations:**
   When $\tilde{F}$ has full rank $p$:
   $$\text{Cov}(\hat{\boldsymbol{\theta}}) \succeq F^{-1}, \qquad (F^{-1})_{ab} = \theta_a \theta_b \, (\tilde{F}^{-1})_{ab}$$
   - Minimum achievable standard error: $\sigma_{\theta_j, \text{CRLB}} = \sqrt{(F^{-1})_{jj}}$ (and relative $\%$-uncertainty $100\% \cdot \sigma_{\theta_j, \text{CRLB}} / \theta_j$).
   - Pairwise correlation matrix:
     $$r_{ab} = \frac{(F^{-1})_{ab}}{\sqrt{(F^{-1})_{aa}\,(F^{-1})_{bb}}} \in [-1, 1]$$

### 3.4 Automated Identifiability Classification & Warning Rules

| Diagnostic Signal | Condition | Interpretation & Actionable Warning |
| :--- | :--- | :--- |
| **Rank deficiency** | $\text{rank}(\tilde{F}) < p$ | Structurally or locally unidentifiable; report infinite CRLB and exact nullspace parameters |
| **Ill-conditioning** | $\kappa(\tilde{F}) > 10^4$ | High noise amplification along $\mathbf{v}_1$; warn on sensitive estimates |
| **$Q = 0$ capacity coupling** | Both $k$ and $\rho c_p$ free with $Q = 0$ | Temperature without independent flux/reference scale cannot uniquely separate $k$ from $\rho c_p$ |
| **High collinearity** | $|r_{ab}| \ge 0.95$ | Parameters form a strongly coupled ridge (e.g., Biot ratio $h/k$) |

---

## 4. Parameter Estimation & Verification Workflow

1. **Log-Space Nonlinear Least Squares (Benchmark / Solver-Coupled):**
   Minimize $\sum_{i=1}^N \left(\frac{T(x_i, y_i, t_i; e^{\mathbf{u}}) - y_i}{\sigma_i}\right)^2$ over $\mathbf{u} = \ln\boldsymbol{\theta}$ within physical validity bounds from `default_thermal.yaml`, then evaluate $\tilde{F}$ and CRLB at the converged optimum $\hat{\boldsymbol{\theta}}$.
2. **Mapping to AeroTwin `ScientificEngine` Contract:**
   Populate `ParameterEstimateResult` (`backend/inference/contracts.py`) with:
   - `estimates`: `{"k_W_per_mK": ..., "h_top_W_per_m2K": ...}` (or `alpha_m2_per_s`)
   - `uncertainties`: CRLB 1-$\sigma$ standard errors
   - `units`: canonical SI strings from `backend.physics.types.UNITS`
   - `sensitivity`: `fisher_condition_number`, `effective_rank`, `normalized_eigenvalues`, `crlb_relative_pct`, `correlation_matrix`, `observation_count`
   - `identifiability_warnings`: diagnostic strings from Section 3.4
   - `converged`: optimizer convergence flag

---

## 5. Planned Verification & Experiment Suite (Upon M2 Solver Availability)

Once Person 1's M2 2D reference solver lands in `backend/numerical/` (and alongside the analytical Robin-slab benchmark already prototyped in `discovery/identifiability.py`):

1. **Closed-Form Linear Check:** Exact match between computed $F$, $\text{CRLB}$, and $(S^T \Sigma^{-1} S)^{-1}$.
2. **Structural Unidentifiability Demo:** Verify rank-1 FIM for $(k, \rho c_p)$ under pure diffusivity ($Q=0$) and rank-2 FIM for $(k, \rho c_p, h_{\text{top}})$ when $h_{\text{cool}} = 0$.
3. **Sensor Placement Ablation:** Compare $\kappa(\tilde{F})$, $|r_{k,h}|$, and CRLB uncertainties for interior-only sensors vs. boundary-adjacent ($y \approx L_y, y \approx 0$) sensors.
4. **Temporal Window Ablation:** Compare late near-steady observations vs. early transient observations ($t \in [0.5, 20]\text{ s}$) to quantify $h/k$ decoupling.
5. **Noise & Density Sweep (Multi-Seed):** Evaluate empirical recovery errors $|\hat{\theta} - \theta_{\text{true}}|$ across noise levels $\sigma \in \{0.5, 1.0, 2.0, 5.0\}\text{ K}$ and sensor counts $N \in \{5, 15, 30, 60\}$ against predicted CRLB envelopes.
6. **Ramp-Profile Sensitivity Check:** Extend verification from constant step $T_{\text{gas}}$ to the smooth $\sin^2(\frac{\pi}{2}\min(t/\tau_{\text{ramp}}, 1))$ gas ramp using Person 1's M2 solver.

---

## 6. Implementation Details (`discovery/identifiability.py`)

### 6.1 Implemented Components & Numerical Safeguards

- **Problem & Observation Containers:** `ThermalProblemSpec` (supporting shifted domains `[x_min_m, x_max_m] x [y_min_m, y_max_m]` and conversions via `from_aerotwin_types`) and `ObservationData` (supporting scalar or per-sensor `noise_std_K` and `from_observation_batch`).
- **Finite-Difference Sensitivities (`compute_sensitivity_matrix`):**
  - Central finite differences with parameter-scaled step $\Delta \theta_j = \max(\epsilon_{\text{rel}} |\theta_j|, 10^{-15})$ for $\theta_j > 0$ (preserving accuracy for small parameters like $\alpha \sim 4.88 \times 10^{-6}\text{ m}^2/\text{s}$) and one-sided forward step `abs_step = 1e-6` when $\theta_j = 0$ (e.g., $h_{\text{top}} = 0$).
  - Validates shape and finiteness on nominal and perturbed forward evaluations via `_eval_forward`.
- **FIM Spectral Analysis & Correlations (`compute_fisher_information`, `FisherIdentifiabilityResult`):**
  - Builds symmetric raw $F$ and normalized $\tilde{F}$ matrices; computes both `(raw_eigenvalues, raw_eigenvectors)` and `(eigenvalues, eigenvectors)` via `np.linalg.eigh`.
  - Noise-scale-invariant rank tolerance `max(rank_tol * max_eig, 1e-30)`.
  - Inverts $\tilde{F}$ via its positive eigendecomposition $(\mathbf{V}\,\operatorname{diag}(1/\lambda_m)\,\mathbf{V}^T)$ to obtain `crlb_covariance`, `crlb_std`, `crlb_relative_pct`, `correlation_matrix` (clamped to $[-1, 1]$ with unit diagonal), `pairwise_correlations`, and `correlation_between(param_a, param_b)`.
- **Nonlinear Least-Squares Estimator (`estimate_parameters_nls`):**
  - Minimizes weighted residuals in log-parameter space $u_j = \ln\theta_j$ via `scipy.optimize.least_squares(..., method="trf")`, enforcing strictly positive initial guesses and finite predictions, and exports `ParameterEstimateResult` via `to_parameter_estimate_result(metadata)`.
- **Person 1 Solver & Inference Adapters:**
  - `make_fem_solver_forward(solver, mesh, base_conditions, run_config=None)`: matches `FEMHeatSolver.solve(mesh, material, conditions, run_config=...)` and `FEMSolution.evaluate_at_points(x_m, y_m, time_index=...)`, sets `h_scale = 1.0` with updated Robin $h_{\text{top}}, h_{\text{cool}}$, validates observation timestamps against `sol.t_s`, and linearly interpolates between bracketing time indices (short-circuiting exact endpoints).
  - `make_scientific_engine_forward(engine, base_conditions)` and `analyze_observation_batch(forward_fn, batch)`.

---

## 7. Measured Verification & Test Results

### 7.1 Unit Test Suite (`discovery/tests/test_identifiability.py`)

Command: `python -m pytest aerotwin/discovery/tests/test_identifiability.py -c aerotwin/pyproject.toml -v`

- **Result:** **14 passed** (`0 failed`, `0 skipped`).
- **Verified Behaviors:**
  1. Closed-form linear regression FIM and CRLB covariance match $(S^T \Sigma^{-1} S)^{-1}$.
  2. Exact steady-state Robin thermal-resistance sensitivities $\partial T/\partial k$ and $\partial T/\partial h_{\text{top}}$ match central FD to `<1e-7` relative tolerance, and $\partial T/\partial\alpha = (\rho c_p)\,\partial T/\partial k$ holds to `<1e-6` relative tolerance.
  3. `analytical_robin_slab_temperature` satisfies IC ($t=0$), interior PDE ($\partial_t T = \alpha \partial_{yy} T$), and both Robin BCs ($y = y_{\min}, y_{\max}$).
  4. Raw & normalized FIM spectral reconstruction $F = V \Lambda V^T$, `correlation_matrix` bounds, `1x1` FIM, and $t = 0$ zero-sensitivity rank-0 handling.
  5. Uniform noise scaling invariance across $\sigma \in \{1.0, 10^8\}\text{ K}$ and heteroscedastic weighting.
  6. Structural rank deficiency for $(k, \rho c_p)$ when $Q = 0$ (`rank = 1`) and $(k, \rho c_p, h_{\text{top}})$ when $h_{\text{cool}} = 0$ (`rank = 2`).
  7. Shifted domain origins `[x_min_m, x_max_m]`, NaN rejection on perturbed forward evaluations, non-positive NLS initial guess rejection, `ObservationBatch`/`ScientificEngine` wrappers, and mocked `FEMHeatSolver` / `FEMSolution` time-interpolation & bounds validation.

### 7.2 Measured FIM Diagnostics on Analytical Robin-Slab Benchmark

- **30-point transient grid** ($y \in \{1, 3, 6, 8.5, 10\}\text{ mm}$, $t \in \{0.5, 1.5, 4, 8, 14, 20\}\text{ s}$, $\sigma = 1.0\text{ K}$, $k = 20\text{ W/(m}\cdot\text{K)}$, $h_{\text{top}} = 1000\text{ W/(m}^2\cdot\text{K)}$, $h_{\text{cool}} = 500\text{ W/(m}^2\cdot\text{K)}$):
  - Mean sensitivities: $|\partial T/\partial k| \approx 2.064\text{ K/(W/(m}\cdot\text{K))}$ ($|k\,\partial_k T| \approx 41.28\text{ K}$); $|\partial T/\partial h_{\text{top}}| \approx 0.130\text{ K/(W/(m}^2\cdot\text{K))}$ ($|h_{\text{top}}\,\partial_{h_{\text{top}}} T| \approx 130.09\text{ K}$).
  - Normalized FIM eigenvalues: `[74000.17, 788530.97]`, condition number $\kappa(\tilde{F}) = 10.66$, `effective_rank = 2`.
  - Raw FIM eigenvalues: `[0.7321, 199.2602]`.
  - CRLB 1-$\sigma$ standard errors: $\sigma_{k,\text{CRLB}} = 0.0733\text{ W/(m}\cdot\text{K)}$ (`0.366%`), $\sigma_{h_{\text{top}},\text{CRLB}} = 1.169\text{ W/(m}^2\cdot\text{K)}$ (`0.117%`).
  - Parameter correlation: $r_{k,h_{\text{top}}} = +0.2541$.
  - Noisy NLS recovery (seed `42`, initial guess $k = 12, h_{\text{top}} = 1500$): converges within 5% of truth and within 4-$\sigma$ CRLB.
- **Transient vs. Late Near-Steady Comparison ($h_{\text{cool}} = 0$):**
  - Late window ($t \in [160, 200]\text{ s}$): $\kappa(\tilde{F}) = 1396.20$, $r_{k,h_{\text{top}}} = -0.9872$ (strong $h/k$ ridge).
  - Transient window ($t \in [0.5, 20]\text{ s}$): $\kappa(\tilde{F}) = 11.06$, $r_{k,h_{\text{top}}} = +0.0003$ (decoupled).

---

## 8. Deliverables & Guardrails

- **Plan, Methodology & Results:** `docs/person2_identifiability_plan.md` (this document) and `docs/person2_metrics.md`.
- **Implementation & Tests:** `discovery/identifiability.py` and `discovery/tests/test_identifiability.py` (NumPy/SciPy core + adapters to `backend.inference.contracts` and `backend.numerical.FEMHeatSolver`).
- **Next Integration Step:** Once Person 1's `backend/numerical/` is merged into `main` (and `scikit-fem`/`torch` are installed in the runtime environment), run live FEM-backed FIM ablations using `make_fem_solver_forward` without modifying teammates' modules.
