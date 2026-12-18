# AeroTwin Phase 1: 2D Rectangular P1 FEM Heat Solver

- **Implementation:** [`backend/numerical/`](../backend/numerical/) (`mesh_utils.py`, `boundary_conditions.py`, `fem_solver.py`, `verification.py`)
- **Reproducible Scripts:** [`run_day4_fem_validation.py`](../experiments/run_day4_fem_validation.py), [`run_day5_convergence.py`](../experiments/run_day5_convergence.py)
- **Saved Results:** [`day4_fem_validation.json`](../experiments/results/day4_fem_validation.json), [`day5_fem_convergence.json`](../experiments/results/day5_fem_convergence.json)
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

### 4.3 Temporal Refinement Study (`11 x 81` nodes, 1D Robin, $t_{\max} = 10.0\text{ s}$)

From [`day5_fem_convergence.json`](../experiments/results/day5_fem_convergence.json):

| $\Delta t$ (s) | Steps | Mesh $\text{Fo}$ | Final RMSE (K) | Final Max Error (K) | Overall Scaled Rel. $L_2$ | Observed Order |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.8` | `13` | `249.76` | `1.5774` | `2.0787` | `2.201e-2` | — |
| `0.4` | `25` | `124.88` | `0.8042` | `1.0913` | `1.275e-2` | `0.972` |
| `0.2` | `50` | `62.44` | `0.4043` | `0.6035` | `6.848e-3` | `0.992` |
| `0.1` | `100` | `31.22` | `0.2061` | `0.3655` | `3.600e-3` | `0.972` |
| `0.05` | `200` | `15.61` | `0.1092` | `0.2480` | `1.877e-3` | `0.917` |

The observed order matches theoretical first-order $O(\Delta t)$ Backward Euler convergence and remains oscillation-free even at large mesh Fourier numbers ($\text{Fo}_{\Delta x} \approx 250$).

### 4.4 2D Robin + Neumann MMS Spatial Mesh Convergence ($\Delta t = 0.1\text{ s}$, $t_{\max} = 2.0\text{ s}$)

Using an exact-in-time 2D manufactured field $T(x,y,t) = T_0 + A (t/t_{\max})(1 + 0.5\cos(\pi x/L_x))\cos(\zeta_1 y/L_y)$ satisfying adiabatic walls at $x=0, L_x, y=0$ and Robin convection ($h_g = 1000\text{ W/(m}^2\cdot\text{K)}$, $T_\infty = T_0$) at $y=L_y$:

| Resolution ($n_x \times n_y$) | Elements | $h_{\max}$ (mm) | Final RMSE (K) | Continuous Rel. $L_2(\Omega)$ | Observed $L_2$ Order | Energy Rel. Residual |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `11 x 6` | `100` | `2.828` | `0.6977` | `3.160e-3` | — | `1.12e-15` |
| `21 x 11` | `400` | `1.414` | `0.1674` | `7.907e-4` | `1.997` | `1.31e-15` |
| `41 x 21` | `1600` | `0.707` | `0.0406` | `1.977e-4` | `1.999` | `9.15e-15` |
| `81 x 41` | `6400` | `0.354` | `0.0100` | `4.942e-5` | `2.000` | `8.46e-14` |

The observed $L_2(\Omega)$ convergence order is $2.00$, matching theoretical $P_1$ Galerkin FEM accuracy.

### 4.5 1D Robin Benchmark Mesh Refinement ($\Delta t = 0.02\text{ s}$, $t_{\max} = 20.0\text{ s}$)

| Resolution ($n_x \times n_y$) | Elements | $h_{\max}$ (mm) | Overall RMSE (K) | Final Max Error (K) | Overall Scaled Rel. $L_2$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `11 x 11` | `200` | `2.236` | `0.4595` | `1.3221` | `1.907e-3` |
| `21 x 21` | `800` | `1.118` | `0.1489` | `0.4429` | `6.232e-4` |
| `41 x 41` | `3200` | `0.559` | `0.0934` | `0.1764` | `3.925e-4` |
| `81 x 81` | `12800` | `0.280` | `0.0848` | `0.0982` | `3.569e-4` |

As $h \to h/2$, spatial error drops monotonically until reaching the $\sim 0.08\text{ K}$ Backward Euler temporal floor at $\Delta t = 0.02\text{ s}$.

### 4.6 Approved Default Ramped Turbine-Section Benchmark (`41 x 41`, $\Delta t = 0.05\text{ s}$, $t \in [0, 20\text{ s}]$)

Configured by [`default_thermal.yaml`](../experiments/configurations/default_thermal.yaml) ($T_0 = 300\text{ K}$, top gas smoothly ramped to $1400\text{ K}$ with $h_g = 1000\text{ W/(m}^2\cdot\text{K)}$, bottom cooling wall at $T_{\text{cool}} = 300\text{ K}$ with $h_c = 500\text{ W/(m}^2\cdot\text{K)}$, $Q = 0$):
- Final temperature range ($t = 20\text{ s}$): `T_min = 427.37 K` (cooling side), `T_max = 630.80 K` (gas side), `T_mean = 500.15 K`.
- Energy balance: stored energy change `+163,531.71 J/m`, net convective input `+163,531.71 J/m`, max residual `3.94e-8 J/m` (`relative_residual = 2.41e-13`).

---

## 5. Saved Plots

Generated under `experiments/figures/day5_fem/` (and Day 4 plots under `experiments/figures/day4_fem/`):
- [`rectangular_mesh.png`](../experiments/figures/day5_fem/rectangular_mesh.png)
- [`initial_temperature_field.png`](../experiments/figures/day5_fem/initial_temperature_field.png)
- [`temperature_fields_evolution.png`](../experiments/figures/day5_fem/temperature_fields_evolution.png)
- [`default_benchmark_temperature.png`](../experiments/figures/day5_fem/default_benchmark_temperature.png)
- [`fem_vs_analytical_1d.png`](../experiments/figures/day5_fem/fem_vs_analytical_1d.png)
- [`error_distribution_1d.png`](../experiments/figures/day5_fem/error_distribution_1d.png)
- [`mesh_convergence.png`](../experiments/figures/day5_fem/mesh_convergence.png)
- [`timestep_convergence.png`](../experiments/figures/day5_fem/timestep_convergence.png)
- [`energy_balance_history.png`](../experiments/figures/day5_fem/energy_balance_history.png)

---

## 6. Known Limitations

1. Person 3's `data/mesh/blade_v1.npz` is currently published on remote branch `origin/Pasupuleti-Lakshmi-Sowmya-sri` (not yet merged into `main` or `varshini-C-R`); Day 6 verification in `varshini-C-R` therefore uses a clearly labeled synthetic multiply-connected 2-hole fixture in Person 3's exact `.npz` schema, while `load_blade_mesh_npz` was also verified read-only against `blade_v1.npz` (`509` nodes, `765` triangles, 4 cooling holes).
2. First-order $O(\Delta t)$ Backward Euler time stepping requires small $\Delta t$ for high transient accuracy near rapid thermal ramps.
3. Constant isotropic material properties in baseline solver runs (though spatially varying $k(x, y)$ matrix assembly is supported).

---

## 7. Blade-Section Multiply-Connected FEM & Reference Dataset v1 (Day 6)

### 7.1 Person 3 Mesh Contract & Node-Order Preservation
- [`load_blade_mesh_npz`](../backend/numerical/mesh_utils.py) loads `.npz` meshes matching Person 3's schema (`nodes` `[nn, 2]`, `triangles` `[nt, 3]`, `boundary_edges` `[ne, 2]`, `boundary_tags` `[ne]`, `tag_names`, `hole_centers`, `hole_radii`, `schema_version = "1.0"`).
- Original node ordering is strictly preserved (`mesh.p == nodes.T`), ensuring `temperature_K[:, i]` always corresponds to `nodes[i]`.
- [`BoundaryConditionSet`](../backend/numerical/boundary_conditions.py) maps outer tags (`pressure_side`, `suction_side`, `leading_edge`, `trailing_edge`, `outer`) to $-k \partial_n T = h_g(s)\, h_{\text{scale}}(T - T_{\text{gas}}(t))$ and cooling-hole tags (`hole_0 .. hole_N`, `cooling_hole`) to $-k \partial_n T = h_c(T - T_{\text{cool}})$.

### 7.2 Synthetic 2-Hole Fixture Convergence Results ([`day6_blade_validation.json`](../experiments/results/day6_blade_validation.json))
Using `default_thermal.yaml` ($T_0 = 300\text{ K}$, $T_{\text{gas,peak}} = 1400\text{ K}$ over $20\text{ s}$, $h_g = 1000$, $h_c = 500$, $T_{\text{cool}} = 300\text{ K}$, $Q = 0$) evaluated on `1222` shared interior points:

**Mesh convergence ($\Delta t = 0.25\text{ s}$, $t = 20\text{ s}$):**

| Resolution | Nodes | Triangles | $h_{\max}$ (mm) | RMSE vs Reference (K) | Scaled Rel. $L_2$ | Diff vs Prev (K) | Energy Rel. Res. | Wall Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `coarse` | `297` | `494` | `2.408` | `0.5829` | `1.644e-3` | — | `9.11e-15` | `0.347` |
| `medium` | `683` | `1224` | `1.504` | `0.2370` | `6.686e-4` | `0.6005` | `1.43e-14` | `0.387` |
| `fine` | `1838` | `3446` | `1.066` | `0.0934` | `2.635e-4` | `0.2308` | `4.67e-14` | `0.453` |
| `reference` | `3991` | `7638` | `0.676` | `0.0000` | `0.0` | `0.0934` | `6.18e-14` | `0.647` |

**Time-step convergence (`fine` mesh, `1838` nodes, vs $\Delta t_{\text{ref}} = 0.05\text{ s}$):**

| $\Delta t$ (s) | Steps | Final RMSE (K) | Max Error (K) | Scaled Rel. $L_2$ | Observed Order | Wall Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.0` | `20` | `7.5145` | `9.6152` | `2.128e-2` | — | `0.125` |
| `0.5` | `40` | `3.6126` | `4.6264` | `1.023e-2` | `1.057` | `0.226` |
| `0.25` | `80` | `1.6177` | `2.0725` | `4.582e-3` | `1.159` | `0.441` |
| `0.125` | `160` | `0.6089` | `0.7803` | `1.725e-3` | `1.410` | `0.845` |
| `0.05` | `400` | `0.0000` | `0.0000` | `0.0` | — | `2.119` |

*(Note: observed temporal order vs a finite `dt_ref = 0.05 s` exceeds 1.0 as `dt` approaches `dt_ref` because the remaining reference error is `(dt - dt_ref)`, not `dt`.)*

### 7.3 Reference Dataset v1 Format (`data_gen/generate_reference.py`)
- Saves `reference/reference_<case_name>_v1.npz` (git-ignored binary archive) + tracked `reference/reference_<case_name>_v1_manifest.json`.
- Arrays: `t_s` `[nt]`, `temperature_K` `[nt, nn]` (`float64`), `nodes` `[nn, 2]`, `triangles`, `boundary_edges`, `boundary_tags`, `tag_names`, JSON metadata (`material_json`, `conditions_json`, `mesh_metadata_json`, `solver_metadata_json`), SHA-256 `config_hash`, `seed`, `is_numerical_reference=True`, `schema_version="1.0"`.
- Generated default fixture dataset: `201` frames x `1838` nodes, `T in [300.0, 868.08] K`, `energy_balance_relative_residual = 3.77e-14`.
- **Day 7 plots & audit:** 10 plots saved under `experiments/figures/day7_blade/` (including `blade_energy_balance.png` and `blade_sensor_observations.png`); multi-condition dataset details in [`data_methodology.md`](data_methodology.md) and audit in [`day7_completion_report.md`](day7_completion_report.md).
