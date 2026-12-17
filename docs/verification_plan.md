# AeroTwin Phase 1: Scientific Verification Plan

- **Current Status:** Physics unit tests, Day 4 1D analytical/energy verification, Day 5 2D MMS spatial/temporal convergence, and Day 6 multiply-connected cooling-hole convergence & Reference Dataset v1 pipeline **Pass**. PINN training remains **`PENDING`** (scheduled M4–M11).
- **Principle:** Numerical reference solutions are compared against analytical benchmarks, manufactured solutions, and conservation laws before generating training datasets. No benchmark results are fabricated prior to running verified code.

---

## 1. Error Metrics

All temperature error metrics are computed in **both** dimensional SI units ($\text{K}$) and **scaled dimensionless form** $\theta = (T - T_{\text{ref}})/\Delta T$ (preventing large Kelvin offsets such as $300\text{ K}$ from making errors appear artificially small):

1. **Mean Absolute Error (MAE):** $\text{MAE} = \frac{1}{N} \sum_{i=1}^N |T_i - T_i^{\text{ref}}|$ ($\text{K}$)
2. **Root Mean Squared Error (RMSE):** $\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (T_i - T_i^{\text{ref}})^2}$ ($\text{K}$)
3. **Scaled Relative $L_2$ Error:**
   $$E_{L_2,\text{scaled}} = \frac{\|\theta - \theta^{\text{ref}}\|_2}{\|\theta^{\text{ref}}\|_2 + \epsilon}$$
4. **Maximum Pointwise Error:** $E_\infty = \max_i |T_i - T_i^{\text{ref}}|$ ($\text{K}$)
5. **Global Energy Balance Discrepancy:**
   $$\Delta E(t) = \left|\left(E_{\text{int}}(t) - E_{\text{int}}(0)\right) - \int_0^t \left(\int_\Omega Q\,d\Omega - \int_{\partial\Omega} q_{\text{out}}\,d\Gamma\right) d\tau\right|$$
   where $E_{\text{int}}(t) = \int_\Omega \rho c_p T(x, y, t)\,d\Omega$.

---

## 2. Planned Verification Suite

| # | Test / Study | Target Milestone | Status | What It Proves | What It Does NOT Prove |
| :-: | :--- | :---: | :---: | :--- | :--- |
| 1 | **1D analytical heat conduction benchmark** (150-mode Fourier Robin slab + 1D Dirichlet slab) | Day 2 (autodiff) / Day 4 (FEM) | **Pass** (`scaled rel. L2 = 8.94e-4`, `RMSE = 0.213 K`) | Exact PDE, Robin assembly, & diffusion rate match analytical Fourier series | Does not test 2D cross-gradients, cooling holes, or non-uniform $k$ |
| 2 | **FEM / reference solver vs. 2D analytical & MMS** (manufactured solutions for Neumann & Robin boundaries) | Day 5 | **Pass** (`81x41` `cont. rel L2 = 4.94e-5`, `RMSE = 0.010 K`) | Correct 2D spatial stiffness/mass/Robin/source assembly on non-1D fields | Does not prove accuracy on real turbine engine operating data |
| 3 | **Mesh refinement study** ($h \to h/2 \to h/4$) | Day 5 | **Pass** (observed $L_2$ orders `1.997`, `1.999`, `2.000`) | Observed spatial convergence rate ($O(h^2)$ for $P_1$ FEM) | Does not prove temporal accuracy or physical validity of simplified 2D assumptions |
| 4 | **Time-step refinement study** ($\Delta t \to \Delta t/2 \to \Delta t/4$) | Days 4–5 (Backward Euler) | **Pass** (orders `0.972`, `0.992`, `0.972`, `0.917` on $\Delta t = 0.8 \to 0.05\text{ s}$) | Observed first-order $O(\Delta t)$ Backward Euler temporal convergence | Does not eliminate spatial discretization floor when $\Delta x$ is coarse |
| 5 | **Global energy conservation check** | Day 4 (FEM) | **Pass** (`max |R| = 5.17e-8 J/m`, `rel = 1.67e-13`) | Discrete heat stored in $\Omega$ balances integrated convective & source fluxes | Does not guarantee pointwise accuracy if errors cancel globally |
| 6 | **PINN autodiff residual verification** | Day 2 (equations) / M5 (PINN) | Equations: **Pass**; PINN: `PENDING` | `torch.autograd.grad` second-order spatial & first-order time operators match exact PDE/variable-$k$ calculus | Does not prove PINN optimization converges on sharp-gradient or sparse-sensor cases |
| 7 | **Boundary-condition residual verification** | Day 2 (equations) / M5 (PINN) | Equations: **Pass**; PINN: `PENDING` | Outward normal signs ($\mathbf{n}$), Biot scaling, $h_g(s) h_{\text{scale}}$, and cooling-wall $h_c$ signs are exact | Does not validate empirical correlations for $h_g$ or $h_c$ |

---

## 3. Reproducibility Standards

- Every verification script will run with a fixed random seed, `float64` precision for numerical solvers, and record YAML config, seed, Git commit hash, compute device, and library versions alongside saved metrics and convergence plots.
- Discontinuous thermal-shock cases will be verified separately from smooth ramped cases so boundary singularities are never conflated with solver discretization order.
