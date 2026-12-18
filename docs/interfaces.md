# AeroTwin Phase 1: Versioned Scientific Engine Interfaces

- **Schema Version (`INTERFACE_SCHEMA_VERSION`):** `1.0.0`
- **Field Export Format Version (`EXPORT_FORMAT_VERSION`):** `1.0.0`
- **Checkpoint Format Version (`CHECKPOINT_FORMAT_VERSION`):** `1.0.0`
- **Public Package:** `backend.inference` & `backend.physics`
- **Dependencies:** Pure Python, NumPy, PyTorch, PyYAML (no FastAPI dependency).

> **Note:** The external "Section 11 of the AeroTwin solution document" is not stored in this repository. All interface requirements specified for M1 (inputs/outputs, shapes, dtypes, SI units, model prediction, field prediction, PDE residual, trainable parameters, checkpoint/config formats, schema versioning, error handling, and Person 2/3/4 compatibility) are defined here and implemented in `backend/inference/`.

---

## 1. Canonical SI Units, Shapes, and Data Types

All public interfaces accept and return **SI units** (`np.float64` arrays on the public boundary, even if internal neural networks run in `float32` or `float64`).

| Quantity | Field Name | Shape | Dtype | SI Unit |
| :--- | :--- | :---: | :---: | :--- |
| Spatial $x$ (pointwise / grid axis) | `x_m` | `(N,)` / `(Nx,)` | `float64` | `m` |
| Spatial $y$ (pointwise / grid axis) | `y_m` | `(N,)` / `(Ny,)` | `float64` | `m` |
| Time $t$ (pointwise / grid axis) | `t_s` | `(N,)` / `(Nt,)` | `float64` | `s` |
| Temperature | `temperature_K` | `(N,)` / `(Nt, Ny, Nx)` | `float64` | `K` |
| Spatial $x$ gradient | `dT_dx_K_per_m` | `(N,)` / `(Nt, Ny, Nx)` | `float64` | `K/m` |
| Spatial $y$ gradient | `dT_dy_K_per_m` | `(N,)` / `(Nt, Ny, Nx)` | `float64` | `K/m` |
| Time rate of change | `dT_dt_K_per_s` | `(N,)` / `(Nt, Ny, Nx)` | `float64` | `K/s` |
| Ensemble spread | `ensemble_spread_K` | `(N,)` / `(Nt, Ny, Nx)` | `float64` | `K` |
| Dimensional PDE residual | `residual_K_per_s` | `(N,)` | `float64` | `K/s` |
| Scaled PDE residual | `residual_scaled` | `(N,)` | `float64` | `1` (dimensionless) |
| Reliability uncertainty | `uncertainty_K` | `(N,)` | `float64` | `K` |
| Spatial variation per time | `spatial_variation_K` | `(Nt,)` | `float64` | `K` |

**Structured field tensor ordering:** `FieldPredictionResult` always uses `(Nt, Ny, Nx)` indexing (`t_s` first, `y_m` second, `x_m` third).

---

## 2. Core Protocols and Interfaces

### 2.1 Pointwise & Field Prediction (`predict`, `predict_field`)
- `predict(x_m, y_m, t_s, conditions, material, return_gradients=True, return_spread=False) -> PredictionResult`
- `predict_field(grid: FieldGridSpec, conditions, material, return_gradients=True, return_spread=False) -> FieldPredictionResult`
- Every output carries `ModelMetadata` (`is_dummy=True` for M1 `DummyThermalEngine`, `is_dummy=False` for M12 trained models).

### 2.2 PDE Residual Interface (`PDEResidualModel`)
- `compute_pde_residual(x_m, y_m, t_s, conditions, material) -> PDEResidualResult`
- Returns both dimensional `residual_K_per_s` and dimensionless `residual_scaled`, linked by $r_{\text{dim}} = (\Delta T / t_{\text{ref}})\, r_{\text{scaled}}$, plus `l2_norm_scaled` and `max_abs_scaled`.

### 2.3 Trainable Parameter Interface (`TrainableThermalModel`)
- `trainable_parameters() -> Sequence[TrainableParameterInfo]` (names, SI values, units, bounds, `requires_grad`)
- `get_state_dict() -> dict[str, Any]`
- `load_state_dict(state: Mapping[str, Any]) -> None`

### 2.4 Reliability Assessment (`assess_reliability`) — Person 2
- `assess_reliability(x_m, y_m, t_s, conditions, material) -> ReliabilityAssessment`
- Computes `uncertainty_K`, boolean `is_reliable`, `diagnostics`, and separate `reliability_flags`:
  - `out_of_domain`
  - `out_of_training_range` (checks coordinate & parameter training bounds)
  - `high_uncertainty`
  - `high_pde_residual`

### 2.5 Inverse Parameter Estimation (`estimate_parameters`) — Person 2
- `estimate_parameters(observations: ObservationBatch, estimate_alpha=True, estimate_h=False) -> ParameterEstimateResult`
- Returns `estimates`, `uncertainties`, `units`, `sensitivity` (e.g., Fisher condition number in M7), `identifiability_warnings`, and `converged`.

### 2.6 Thermal Analysis (`analyze_thermal`) — Persons 3 & 4
- `analyze_thermal(field: FieldPredictionResult, reference_field=None, thresholds=None) -> ThermalAnalysisResult`
- Computes `max_temperature_K`, `min_temperature_K`, `max_gradient_K_per_m`, `hotspot_coordinates_m`, `max_gradient_coordinates_m`, `spatial_variation_K`, diagnostic tier `severity`, and **four separate illustrative flags** (`high_temperature`, `high_gradient`, `reference_deviation`, `high_uncertainty`).
- `ThermalThresholds` enforces `is_illustrative=True` (never certified aerospace safety limits).

---

## 3. Versioned Export, Checkpoint, and Config Formats

### 3.1 Temperature Field Export (`export_temperature_field_dict`, `save_temperature_field_json`, `load_temperature_field_json`)
Produces a self-describing JSON payload for Person 3 (3D visualization) and Person 4 (API responses):
```json
{
  "export_format_version": "1.0.0",
  "schema_version": "1.0.0",
  "layout": "Nt_Ny_Nx",
  "shape": [5, 11, 21],
  "axes": {"t_s": [...], "y_m": [...], "x_m": [...]},
  "fields": {
    "temperature_K": [[[...]]],
    "dT_dx_K_per_m": [[[...]]],
    "dT_dy_K_per_m": [[[...]]],
    "dT_dt_K_per_s": [[[...]]]
  },
  "units": {"temperature_K": "K", "...": "..."},
  "metadata": {"model_name": "...", "is_dummy": true, "...": "..."}
}
```

### 3.2 Checkpoint & YAML Configuration (`save_checkpoint`, `load_checkpoint`, `ThermalConditions.from_yaml`, `load_training_config`)
- `CheckpointPayload` bundles `format_version`, `schema_version`, `model_metadata`, `training_config`, `reference_scales`, `material`, `conditions`, `model_state_dict`, and `extra_state`.
- Domain/material/boundary configs live in YAML (e.g., [default_thermal.yaml](file:///E:/AeroTwin/experiments/configurations/default_thermal.yaml)).

---

## 4. Schema Versioning and Error Handling

- Major version mismatches (e.g., `"2.0.0"` vs `"1.0.0"`) or malformed version strings raise `SchemaVersionError`.
- Invalid shapes, NaN/Inf values, out-of-domain coordinates, or non-positive physical constants raise `ValidationError`.
- Missing or malformed YAML/config values raise `ConfigurationError`.
- All exceptions inherit from `AeroTwinError`.
- **Backward-compatible `DomainSpec` extension (Day 7):** Added optional `x_min_m = 0.0` and `y_min_m = 0.0` (with `x_max_m`/`y_max_m` properties) so Person 3's airfoil `blade_v1.npz` coordinates (`y in [-0.00285, 0.00471] m`, `x in [0, 0.0500] m`) validate cleanly without altering existing `[0, Lx] x [0, Ly]` calls.

---

## 5. Teammate Integration Quickstart (M1 Dummy Backend)

```python
from backend.inference import DummyThermalEngine, FieldGridSpec, export_temperature_field_dict
from backend.physics import ThermalConditions

conditions, material, scales = ThermalConditions.from_yaml(
    "experiments/configurations/default_thermal.yaml"
)
engine = DummyThermalEngine(reference_scales=scales)

# Person 3 / 4: structured field + JSON-ready export
grid = FieldGridSpec(
    x_m=[0.0, 0.01, 0.02],
    y_m=[0.0, 0.005, 0.01],
    t_s=[0.0, 10.0, 20.0],
    domain=conditions.domain,
)
field = engine.predict_field(grid, conditions, material, return_spread=True)
payload = export_temperature_field_dict(field)
analysis = engine.analyze_thermal(field)
```
