# AeroTwin Phase 1: 2D Rectangular P1 FEM Heat Solver

- **Implementation:** [`backend/numerical/`](../backend/numerical/) (`mesh_utils.py`, `boundary_conditions.py`, `fem_solver.py`, `verification.py`)
- **Reproducible Script:** [`run_day4_fem_validation.py`](../experiments/run_day4_fem_validation.py)
- **Saved Results:** [`day4_fem_validation.json`](../experiments/results/day4_fem_validation.json)
- **Precision & Stack:** `float64`, `scikit-fem==12.0.2`, `scipy==1.18.1`, `numpy==2.5.5`, `matplotlib==3.11.2`.

---

## 1. Weak Formulation and Matrix Assembly

Starting from $\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q$ on $\Omega = [0, L_x] \times [0, L_y]$ with outward unit normal $\mathbf{n}$, multiplying by test function $v \in H^1(\Omega)$ and integrating by parts gives:

$$\int_\Omega \rho c_p \frac{\partial T}{\partial t} v\,d\Omega + \int_\Omega k \nabla T \cdot \nabla v\,d\Omega - \int_{\partial\Omega} k \frac{\partial T}{\partial n} v\,d\Gamma = \int_\Omega Q v\,d\Omega$$

Substituting $-k \frac{\partial T}{\partial n} = h_{\text{eff}}(T - T_\infty(t))$ on Robin edges $\Gamma_{\text{Robin}}$ and $-k \frac{\partial T}{\partial n} = q_{\text{out}}$ on Neumann edges $\Gamma_{\text{Neumann}}$ yields the Galerkin P1 finite-element matrices assembled in `float64`:

- **Thermal mass matrix:** $M_{ij} = \int_\Omega \rho c_p \phi_i \phi_j\,d\Omega$
- **Conductivity matrix:** $K_{ij} = \int_\Omega k(x, y)\nabla\phi_i\cdot\nabla\phi_j\,d\Omega$
- **Robin convection matrix:** $H_{ij} = \sum_{\Gamma_{\text{Robin}}} \int_\Gamma h_{\text{eff}} \phi_i \phi_j\,d\Gamma$
- **Forcing vector:** $F_i(t) = \int_\Omega Q(x, y, t)\phi_i\,d\Omega + \sum_{\Gamma_{\text{Robin}}}\int_\Gamma h_{\text{eff}} T_\infty(t)\phi_i\,d\Gamma - \sum_{\Gamma_{\text{Neumann}}}\int_\Gamma q_{\text{out}}\phi_i\,d\Gamma$
- **Initial condition vector:** Nodal evaluation $T_j^0 = T_0(x_j, y_j)$ (`float64`).

Dirichlet boundaries, when configured, are enforced via `skfem.enforce` on the global linear system at each step.

---

## 2. Backward Euler Time Integration

At each step $t^n \to t^{n+1} = t^n + \Delta t$:

$$\left(M + \Delta t (K + H)\right) \mathbf{T}^{n+1} = M \mathbf{T}^n + \Delta t\,\mathbf{F}(t^{n+1})$$

- For constant-matrix systems (Robin/Neumann), $(M + \Delta t(K + H))$ is factored once via `scipy.sparse.linalg.splu` and reused across uniform time steps.
- **Stability vs. Accuracy:** Backward Euler is L-stable for this symmetric positive-definite linear system (preventing spurious oscillations even at mesh Fourier number $\alpha \Delta t / h_{\min}^2 \approx 3.90$), **but it is only first-order accurate $O(\Delta t)$ in time** and second-order $O(h^2)$ in $L_2(\Omega)$ space. Unconditional stability does not imply unconditional accuracy; $\Delta t$-refinement is always required.

---

## 3. Energy-Balance Verification

Using the constant test function $v \equiv 1 \in V_h$ ($\nabla v = \mathbf{0}$, so $\mathbf{1}^\top K \mathbf{T}^{n+1} = 0$ up to machine precision), the discrete Backward Euler weak form satisfies:

$$E(t^{n+1}) - E(t^n) = \Delta t \left(\dot{Q}_{\text{gen}}^{n+1} - \dot{Q}_{\text{conv}}^{n+1} - \dot{Q}_{\text{cond,bc}}^{n+1}\right)$$

where $E(t^n) = \mathbf{1}^\top M \mathbf{T}^n$ is stored thermal energy ($\text{J/m}$), $\dot{Q}_{\text{conv}}^{n+1} = \mathbf{1}^\top (H\mathbf{T}^{n+1} - \mathbf{F}_{\text{Robin}}^{n+1})$ is convective heat loss rate ($\text{W/m}$), $\dot{Q}_{\text{gen}}^{n+1} = \mathbf{1}^\top \mathbf{F}_Q^{n+1}$ is internal heat generation ($\text{W/m}$), and $\dot{Q}_{\text{cond,bc}}^{n+1}$ captures Neumann and Dirichlet conductive outflow.

---

## 4. Measured 1D Analytical Validation Results

### 4.1 Benchmark Definition
- Domain: $L_x = 0.02\text{ m}$, $L_y = 0.01\text{ m}$, $t \in [0, 20.0\text{ s}]$.
- Material: $k = 20.0\text{ W/(m}\cdot\text{K)}$, $\rho = 8200.0\text{ kg/m}^3$, $c_p = 500.0\text{ J/(kg}\cdot\text{K)}$, $\alpha = 4.87804878\times 10^{-6}\text{ m}^2/\text{s}$.
- BCs: $T_0 = 300.0\text{ K}$, insulated $x=0, L_x$ and $y=0$; top Robin $y=L_y$ with $h_g = 1000.0\text{ W/(m}^2\cdot\text{K)}$, constant $T_\infty = 1400.0\text{ K}$ ($\text{Bi} = 0.50$).
- Independent analytical reference: 150-mode Fourier cosine series with eigenvalues $\zeta_m \tan(\zeta_m) = \text{Bi}$ solved via `scipy.optimize.brentq` (`analytical_1d_robin_slab`).

### 4.2 Primary Run (`41 x 41` nodes, `3200` TriP1 elements, `dt = 0.05 s`, `400` steps)
- **Wall time:** `0.779 s` (CPU)
- **Overall errors (all 401 time steps x 1681 nodes):**
  - MAE: `0.1649 K`
  - RMSE: `0.2129 K`
  - Max absolute error: `4.533 K` (early transient near $t = 0.05\text{ s}$ step impulse)
  - Raw relative $L_2$: `4.102e-4`
  - Scaled relative $L_2$ (relative to $T - 300\text{ K}$): `8.944e-4`
- **Final time ($t = 20.0\text{ s}$):**
  - MAE: `0.1656 K`, RMSE: `0.1665 K`, Max error: `0.2770 K`, Scaled rel. $L_2$: `4.364e-4`
- **Discrete Energy Balance:**
  - Stored energy change: `+309,661.26 J/m`
  - Cumulative convective heat loss: `-309,661.26 J/m`
  - Max absolute energy residual: `5.17e-8 J/m` (`relative_residual = 1.67e-13`)

### 4.3 Temporal Refinement Study (`11 x 61` nodes, $t_{\max} = 10.0\text{ s}$)

| $\Delta t$ (s) | Final RMSE (K) | Final Max Error (K) | Overall Scaled Rel. $L_2$ | Observed Order |
| :---: | :---: | :---: | :---: | :---: |
| `0.4` | `0.8075` | `1.1368` | `1.277e-2` | — |
| `0.2` | `0.4083` | `0.6487` | `6.870e-3` | `0.984` |
| `0.1` | `0.2112` | `0.4107` | `3.623e-3` | `0.951` |
| `0.05` | `0.1162` | `0.3043` | `1.904e-3` | `0.862` |

---

## 5. Saved Plots

Generated under `experiments/figures/day4_fem/`:
- [`rectangular_mesh.png`](../experiments/figures/day4_fem/rectangular_mesh.png)
- [`initial_temperature_field.png`](../experiments/figures/day4_fem/initial_temperature_field.png)
- [`temperature_fields_evolution.png`](../experiments/figures/day4_fem/temperature_fields_evolution.png)
- [`fem_vs_analytical_1d.png`](../experiments/figures/day4_fem/fem_vs_analytical_1d.png)
- [`error_distribution_1d.png`](../experiments/figures/day4_fem/error_distribution_1d.png)
- [`energy_balance_history.png`](../experiments/figures/day4_fem/energy_balance_history.png)

---

## 6. Known Limitations

1. Idealized 2D rectangular domain only today (turbine-blade cooling-hole geometry scheduled Days 6–7).
2. First-order $O(\Delta t)$ Backward Euler time stepping requires small $\Delta t$ for high transient accuracy near sudden boundary steps.
3. Constant isotropic material properties in baseline solver runs (though spatially varying $k(x, y)$ matrix assembly is supported).
