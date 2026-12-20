# AeroTwin Baseline Neural Network & Physics-Informed Neural Network (Day 9)

**Branch:** `varshini-C-R` | **Device Benchmarked:** CPU (`torch 2.15.0+cpu`, `cuda=False`) | **Seed:** `42`

---

## 1. Architecture Summary

### 1.1 Conventional Baseline Neural Network ([`baseline_nn.py`](file:///E:/AeroTwin/backend/models/baseline_nn.py))
- **Class:** `BaselineThermalMLP`
- **Inputs:** Nondimensionalized $(x^*, y^*, t^*)$ plus optional operating-condition vector $\mathbf{c}^* = (T_{\text{gas,peak}}^*, h_{\text{scale}}, t_{\text{ramp}}^*)$ (`in_dim = 6` for 2D blade comparison).
- **Output:** Nondimensionalized temperature $\theta = (T - T_{\text{ref}}) / \Delta T$.
- **Architecture:** `6` hidden layers $\times$ `96` neurons, `SiLU` activation, Xavier uniform initialization (`47,329` trainable parameters — matched to the 2D PINN for fair comparison).
- **Loss:** Supervised MSE on sparse noisy sensor observations only (`L_data`), trained with Adam (`lr = 1e-3`, `batch_size = 256`, `400` epochs) using **only** training timestamps ($t \le 15\text{ s}$) from [`splits_nominal_v1.json`](file:///E:/AeroTwin/reference/splits_nominal_v1.json).

### 1.2 1D Transient Heat-Conduction PINN ([`pinn.py`](file:///E:/AeroTwin/backend/models/pinn.py))
- **Class:** `ThermalPINN1D`
- **Architecture:** `4` hidden layers $\times$ `64` neurons, `tanh` activation, hard initial condition $\theta(x^*, t^*) = \theta_0 + t^* \cdot \text{NN}(x^*, t^*)$.
- **Governing Equation:** $\frac{\partial \theta}{\partial t^*} - \alpha^* \frac{\partial^2 \theta}{\partial x^{*2}} - Q^* = 0$.
- **Boundaries:** Insulated left wall $\frac{\partial \theta}{\partial x^*}(0, t^*) = 0$ and convective Robin right wall $\frac{\partial \theta}{\partial x^*}(L^*, t^*) + \text{Bi}(\theta(L^*, t^*) - \theta_\infty) = 0$.
- **Optimizer:** `800` Adam iterations (`lr = 1e-3`) + `100` L-BFGS fine-tuning steps on `1024` interior collocation points and `128` boundary points (`lambda_data = 0.0`, pure physics solve).

### 1.3 2D Turbine-Blade PINN Prototype ([`pinn.py`](file:///E:/AeroTwin/backend/models/pinn.py))
- **Class:** `ThermalPINN2D`
- **Architecture:** `6` hidden layers $\times$ `96` neurons, `SiLU` activation (`47,329` parameters), optional random Fourier features (`use_fourier_features=False` by default), hard initial condition $\theta = \theta_0 + t^* \cdot \text{NN}(x^*, y^*, t^*, \mathbf{c}^*)$.
- **Loss ([`losses.py`](file:///E:/AeroTwin/backend/models/losses.py)):**
  $$L = \lambda_{\text{data}} L_{\text{data}} + \lambda_{\text{phys}} L_{\text{phys}} + \lambda_{\text{bc}} L_{\text{bc}} + \lambda_{\text{ic}} L_{\text{ic}}$$
  with $\lambda_{\text{data}} = 10.0, \lambda_{\text{phys}} = 1.0, \lambda_{\text{bc}} = 1.0, \lambda_{\text{ic}} = 0.0$ (hard IC).
- **Boundary Normals:** `extract_boundary_geometry` computes exact outward unit normals $(n_x, n_y)$ from the 2D triangulation (oriented away from each boundary edge's opposite interior vertex), separating outer gas-exposed edges from internal cooling-hole edges (`hole_0`, `hole_1`, `hole_2`).

---

## 2. Measured Validation Results (`experiments/results/day9_models_validation.json`)

### 2.1 1D PINN vs Analytical Robin Slab (`Ly = 0.01 m`, `t in [0, 20 s]`, `T0 = 300 K`, `T_inf = 1400 K`, `Bi = 0.5`)
- **MAE:** `9.08 K`
- **RMSE:** `11.41 K`
- **Max Absolute Error:** `56.93 K`
- **Relative $L_2$ Error:** `0.0220` (`2.20%`)
- **Scaled Relative $L_2$ Error:** `0.0479` (`4.79%`)
- **Train / Inference Time (CPU):** `10.68 s` / `0.0014 s`

### 2.2 2D Baseline MLP vs 2D PINN Prototype (`reference_blade_fixture_nominal_v1.npz` + `sensors_nominal_n16_std2_v1.npz`)
Trained on `880` sparse noisy sensor observations (`16` sensors $\times$ `55` train timestamps, $\sigma = 2\text{ K}$, $t \le 15\text{ s}$); validated on `208` points.

| Split | Model | MAE [K] | RMSE [K] | Max Err [K] | Scaled Rel $L_2$ |
|---|---|---:|---:|---:|---:|
| `val_interp` ($t \le 15\text{ s}$) | Baseline MLP | `6.48` | `9.22` | `71.13` | `0.0932` |
| `val_interp` ($t \le 15\text{ s}$) | 2D PINN | `5.93` | `8.58` | `39.87` | `0.0867` |
| `test_interp` ($t \le 15\text{ s}$) | Baseline MLP | `6.03` | `8.66` | `61.15` | `0.1055` |
| `test_interp` ($t \le 15\text{ s}$) | 2D PINN | `6.31` | `8.86` | `37.61` | `0.1080` |
| `spatial_holdout` (unseen block) | Baseline MLP | `3.13` | `4.20` | `15.64` | `0.0853` |
| `spatial_holdout` (unseen block) | 2D PINN | `3.12` | `4.05` | `12.36` | `0.0822` |
| `test_extrap` ($t > 15\text{ s}$) | Baseline MLP | `42.32` | `52.27` | `274.78` | `0.1828` |
| `test_extrap` ($t > 15\text{ s}$) | 2D PINN | **`12.29`** | **`16.63`** | **`145.90`** | **`0.0581`** |

---

## 3. Limitations & Next Steps
- **Geometry Dependency:** The 2D prototype uses the verified `synthetic_holed` blade fixture (`reference_blade_fixture_nominal_v1.npz`) because Person 3's `blade_v1.npz` has not yet been merged into `varshini-C-R`.
- **Compute:** Executed on CPU (`torch 2.15.0+cpu`, no CUDA GPU); 2D PINN training was capped at `400` Adam epochs (`30.48 s`).
- **Reproduce:**
  ```powershell
  .\.venv\Scripts\python.exe -m experiments.run_day9_baseline_and_pinn
  ```
