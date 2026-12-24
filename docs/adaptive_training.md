# AeroTwin Adaptive PINN Training (Day 13)

- **Branch:** `varshini-C-R`
- **Config:** [`experiments/configurations/day13_adaptive.yaml`](file:///E:/AeroTwin/experiments/configurations/day13_adaptive.yaml)
- **Script:** [`experiments/run_day13_adaptive_pinn.py`](file:///E:/AeroTwin/experiments/run_day13_adaptive_pinn.py)
- **Device Benchmarked:** CPU (`torch 2.15.0+cpu`, `seed=42`)

---

## 1. Implemented Components

### 1.1 `UniformSampler` ([`sampling.py`](file:///E:/AeroTwin/backend/models/sampling.py))
- Generates reproducible space-time interior points `(x_m, y_m, t_s)` uniformly inside solid triangles using area-weighted triangle CDF + uniform barycentric mapping (excluding cooling holes by construction).
- Samples outer surface and cooling-hole boundary points weighted by edge length with exact outward unit normals `(nx, ny)`.

### 1.2 `ResidualAdaptiveSampler` ([`sampling.py`](file:///E:/AeroTwin/backend/models/sampling.py))
1. Initializes `N0 = 1024` interior points via a scrambled 4D Sobol sequence (`scipy.stats.qmc.Sobol`).
2. Periodically (every `50` epochs) generates a candidate pool of `20 * N0 = 20,480` points.
3. Evaluates the dimensionless PDE residual $|r_{\text{pde}}|$ (never FEM reference error!) across the candidate pool.
4. Selects the top `50%` highest-residual points (with spatial-temporal deduplication via `_deduplicate_points`) and mixes in `50%` uniformly sampled points to prevent spatial/temporal collapse while keeping the budget fixed at `N0`.

### 1.3 `GradNormBalancer` ([`losses.py`](file:///E:/AeroTwin/backend/models/losses.py))
- Balances `("data", "phys", "bc")` using inverse gradient norms $G_i = \|\nabla_\theta L_i\|_2$:
  $$w_i^{\text{target}} = \operatorname{clip}\!\left(\frac{\overline{G}}{G_i + \epsilon}, w_{\min}, w_{\max}\right), \quad w_i \leftarrow \beta_{\text{ema}} w_i + (1 - \beta_{\text{ema}}) w_i^{\text{target}}$$
  followed by mean-1 normalization with `ema_decay=0.9`, `min_weight=0.05`, `max_weight=20.0`, and `eps=1e-8` (safe against zero/non-finite gradients).

### 1.4 Time Curriculum ([`trainer.py`](file:///E:/AeroTwin/backend/models/trainer.py))
- `TimeCurriculumStage` progressively expands the training time window while preserving the hard IC $\theta = \theta_0 + t^* \cdot \text{NN}(\dots)$:
  - Stage 1: `t in [0, 7.0 s]` (`0.35 * t_max`, `75` epochs)
  - Stage 2: `t in [0, 14.0 s]` (`0.70 * t_max`, `75` epochs)
  - Stage 3: `t in [0, 20.0 s]` (`1.00 * t_max`, `150` epochs, with validation-monitored best checkpointing and optional early stopping).

---

## 2. Fair Comparison Results (`experiments/results/day13_adaptive_comparison.json`)

Both models share identical `6x96 SiLU` architecture (`47,329` params), `1024` interior + `128` outer + `128` cooling points, `300` total Adam epochs (`lr=1e-3`), `seed=42`, and `splits_nominal_v1.json`.

| Metric / Split | Uniform PINN (Fixed `1,1,1`, Full Time) | Adaptive PINN (Sobol+RAR, GradNorm, Curriculum) |
|---|---:|---:|
| Train time (CPU) | `20.30 s` | `24.70 s` |
| `val_interp` RMSE / Scaled Rel $L_2$ | `10.60 K` / `0.1071` | `12.44 K` / `0.1257` |
| `test_interp` RMSE / Scaled Rel $L_2$ | **`9.78 K`** / **`0.1192`** | `12.41 K` / `0.1512` |
| `spatial_holdout` RMSE / Scaled Rel $L_2$ | **`4.33 K`** / **`0.0879`** | `6.44 K` / `0.1306` |
| `test_extrap` ($t > 15\text{ s}$) MAE / RMSE | `22.50 K` / `24.44 K` | **`19.68 K`** / **`23.03 K`** |
| `test_extrap` Scaled Rel $L_2$ | `0.0855` | **`0.0805`** |
| Probe PDE Residual RMS (scaled) | **`0.0252`** | `0.0343` |
| Probe Outer Robin RMS (scaled) | `0.0420` | **`0.0386`** |

### Key Observation (Honest Assessment)
Under a fixed `300`-epoch CPU budget, the Adaptive PINN improved **temporal extrapolation** (`test_extrap` RMSE `23.03 K` vs `24.44 K`) and **outer Robin boundary residual** (`0.0386` vs `0.0420`), while the Uniform PINN achieved lower **interpolation** (`9.78 K` vs `12.41 K`) and **spatial holdout** (`4.33 K` vs `6.44 K`) errors. Two factors explain this trade-off:
1. The 3-stage curriculum allocated only `150` of the `300` epochs to the full `[0, 20 s]` window.
2. `GradNormBalancer` shifted weights toward data (`w_data = 2.26`, `w_phys = 0.14`, `w_bc = 0.60`), trading interior PDE residual tightness (`0.0343` vs `0.0252`) for boundary/data balance.

---

## 3. Limitations & Next Steps
- **Geometry:** Uses the verified `synthetic_holed` fixture (`reference_blade_fixture_nominal_v1.npz`); Person 3's `blade_v1.npz` is not yet merged into `varshini-C-R`.
- **Day 14:** Multi-seed ablation (`>= 5` seeds) and sharp-gradient / longer-horizon experiments to separate the effects of RAR vs GradNorm vs curriculum.
