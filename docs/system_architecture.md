# AeroTwin Phase 1: System Architecture

- **Owner:** Person 1 (Scientific Core — Mathematics, Reference Solver, Data, Models, Evaluation, Inference Contracts)
- **Active Branch:** `varshini-C-R`
- **Core Stack:** Python 3.12, PyTorch 2.15, NumPy, SciPy, Matplotlib, PyYAML, pytest, ruff (no FastAPI dependency inside Person 1 modules).

---

## 1. Architectural Overview

AeroTwin separates the **scientific core** (Person 1) from **reliability/sensor intelligence** (Person 2), **3D digital twin visualization** (Person 3), and **API/deployment** (Person 4) through versioned SI-unit contracts in [`backend/inference/`](../backend/inference/).

```text
YAML Configs (experiments/configurations/)
        │
        ▼
backend/physics/  ──────────────────────────────────────────┐
  ├── types.py       (SI units, Domain/Material/BC types)   │
  ├── parameters.py  (12-param registry + provenance)       │
  ├── nondim.py      (Fo, Bi, SI <-> dimensionless ops)     │
  └── equations.py   (PyTorch autograd PDE/BC/IC residuals) │
                                                            │
Planned M2–M10 Core                                         │
  ├── backend/numerical/   (M2 Crank-Nicolson solver)       │
  ├── backend/data/        (M3 synthetic data & splits)     │
  ├── backend/models/      (M4-M10 MLP/PINN/ensembles)      │
  ├── backend/training/    (M5-M6 Adam/L-BFGS/adaptive)     │
  ├── backend/inverse/     (M7 alpha & h + Fisher)          │
  ├── backend/reliability/ (M8 ensemble diagnostics)        │
  └── backend/analysis/    (M9 gradients & hotspots)        │
                                                            ▼
backend/inference/ (M1 Contract -> M12 Real Engine)
  ├── errors.py         (AeroTwinError hierarchy)
  ├── contracts.py      (Dataclasses, Protocols, v1.0.0)
  ├── serialization.py  (JSON field export, torch ckpts)
  └── dummy.py          (DummyThermalEngine, is_dummy=True)
        │
        ├──► Person 2 (assess_reliability, estimate_parameters)
        ├──► Person 3 (predict_field, export_temperature_field_dict, analyze_thermal)
        └──► Person 4 (predict, predict_field, checkpoints, YAML configs)
```

---

## 2. Implemented Modules (Through Day 2)

### 2.1 `backend/physics/`
- **`types.py`:** Canonical SI unit dictionary (`UNITS`), `BoundaryConditionType`, `DomainSpec`, `MaterialProperties`, `ReferenceScales`, `BoundarySpec`, and `ThermalConditions` with strict validation and `from_yaml`.
- **`parameters.py`:** `ThermalParameterRegistry` storing name, symbol, value, SI unit, meaning, source, `illustrative`/`derived`/`verified` status, and valid ranges for all required thermal parameters plus `GaussianHeatSourceSpec`.
- **`nondim.py`:** `Nondimensionalizer` and dimensionless group functions (`fourier_number`, `biot_number`, `diffusivity_ratio`, `dimensionless_source`) supporting both NumPy arrays and PyTorch tensors while preserving autograd graphs.
- **`equations.py`:** Pure PyTorch `HeatTransferEquations` implementing dimensional & dimensionless PDE residuals (constant $k$ and spatially varying $k(x, y)$), initial condition residuals, Dirichlet/Neumann/Robin boundary residuals (outer gas-side $h_g(s) h_{\text{scale}}$ and cooling-hole $h_c$), and Gaussian heat sources.

### 2.2 `backend/inference/`
- **`contracts.py`:** Versioned (`1.0.0`) dataclasses and runtime-checkable protocols (`ScientificEngine`, `PDEResidualModel`, `TrainableThermalModel`) with strict `(N,)` and `(Nt, Ny, Nx)` shape checks, `float64` SI interface boundary, and explicit `ModelMetadata`.
- **`serialization.py`:** Versioned JSON temperature field export/load (`EXPORT_FORMAT_VERSION = "1.0.0"`), PyTorch checkpoint save/load (`CHECKPOINT_FORMAT_VERSION = "1.0.0"`), and YAML config loaders with `SchemaVersionError` enforcement.
- **`dummy.py`:** Clearly flagged `DummyThermalEngine` (`is_dummy=True`) allowing downstream integration tests before M5–M12 models are trained.

---

## 3. Cross-Team Integration Boundaries

| Teammate | Consumed Interfaces | Key Guarantees |
| :--- | :--- | :--- |
| **Person 2** (Discovery & Reliability) | `assess_reliability`, `estimate_parameters`, `compute_pde_residual` | Out-of-training-range flags, uncertainty in K, identifiability warnings & sensitivity dict |
| **Person 3** (Geometry & 3D Twin) | `predict_field`, `export_temperature_field_dict`, `analyze_thermal` | Canonical `(Nt, Ny, Nx)` grid order, self-describing JSON units/axes, hotspot coords & 4 flags |
| **Person 4** (Backend API & Deployment) | `ScientificEngine`, `ThermalConditions.from_yaml`, `save_checkpoint` / `load_checkpoint` | Zero FastAPI coupling in scientific core; deterministic seeded outputs; schema version checks |

---

## 4. Non-Goals in Phase 1

- No FastAPI endpoints or React/Three.js frontend inside Person 1 deliverables.
- No CFD/Navier–Stokes, thermoelasticity, or 3D mesh generation in the Phase 1 solver/PINN core.
- DeepXDE is not a required dependency; pure PyTorch autograd is used throughout.
