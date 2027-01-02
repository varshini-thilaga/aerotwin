# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-12

---

## Completed Milestones

### M0: Inspection, specification, plan (`COMPLETE`)
- Committed in `af10f9e` (`chore: add scientific specification and project scaffold`), followed by user commit `8f335f9` preserving `README.md`, `docs/project_overview.md`, and placeholder docs.

### M1: Interface contract (`COMPLETE`)
- **Specification alignment:**
  - Updated [`docs/scientific_spec.md`](docs/scientific_spec.md) and created [`experiments/configurations/default_thermal.yaml`](experiments/configurations/default_thermal.yaml) with user-approved illustrative benchmark defaults ($T_0 = 300\text{ K}$, $T_{\text{gas,peak}} = 1400\text{ K}$, $\tau_{\text{ramp}} = 20\text{ s}$, `h_scale = 1.0`, $Q = 0$, top outer Robin BC, bottom cooling-wall Robin BC, adiabatic side walls, $T_{\text{ref}} = 300\text{ K}$, $\Delta T = 1100\text{ K}$).
- **Files created/updated in M1:**
  - [`backend/__init__.py`](backend/__init__.py)
  - [`backend/physics/types.py`](backend/physics/types.py) & [`backend/physics/__init__.py`](backend/physics/__init__.py): canonical SI `UNITS`, `BoundaryConditionType`, `DomainSpec`, `MaterialProperties`, `ReferenceScales`, `BoundarySpec`, and `ThermalConditions` with YAML loading and validation.
  - [`backend/inference/errors.py`](backend/inference/errors.py): `AeroTwinError`, `ValidationError`, `SchemaVersionError`, `ConfigurationError`.
  - [`backend/inference/contracts.py`](backend/inference/contracts.py): `INTERFACE_SCHEMA_VERSION`, `EXPORT_FORMAT_VERSION`, `CHECKPOINT_FORMAT_VERSION` (`"1.0.0"`), typed dataclasses (`PredictionRequest`, `PredictionResult`, `FieldGridSpec`, `FieldPredictionResult`, `PDEResidualResult`, `TrainableParameterInfo`, `ReliabilityAssessment`, `ObservationBatch`, `ParameterEstimateResult`, `ThermalThresholds`, `ThermalAnalysisResult`, `CheckpointPayload`, `TrainingConfig`, `ModelMetadata`), and runtime-checkable protocols (`PDEResidualModel`, `TrainableThermalModel`, `ScientificEngine`).
  - [`backend/inference/serialization.py`](backend/inference/serialization.py): versioned JSON field export/import, PyTorch checkpoint save/load, and YAML training config loader with major-version compatibility checks.
  - [`backend/inference/dummy.py`](backend/inference/dummy.py) & [`backend/inference/__init__.py`](backend/inference/__init__.py): clearly labeled `DummyThermalEngine` (`is_dummy=True`) implementing all protocols with analytical surrogate values and exact closed-form gradients/residuals.
  - [`docs/interfaces.md`](docs/interfaces.md): interface contract reference for Persons 2, 3, and 4 (no FastAPI dependency).
  - [`backend/tests/fixtures/interface_fixtures.py`](backend/tests/fixtures/interface_fixtures.py) & [`backend/tests/test_interfaces.py`](backend/tests/test_interfaces.py): 10 contract, validation, serialization, gradient, residual, and schema tests.
  - [`pyproject.toml`](pyproject.toml): added `pythonpath = ["."]` under `[tool.pytest.ini_options]`.
- **Measured test & lint results (M1):**
  - `pytest -v`: `12 passed in 3.01s` (2 environment tests + 10 M1 interface tests).
  - `ruff check .` and `ruff format --check .`: passed cleanly (`22 files already formatted`).
- **Experiments status:** All solver and ML benchmarks remain `PENDING` (M2–M11).

---

## Open Issues & Decisions Needed

1. **External reference note:** "Section 11 of the AeroTwin solution document" is not present in the repository; M1 interfaces implement every item listed in the prompt and M1 instructions.
2. **Pre-existing 0-byte docs:** `docs/development_roadmap.md`, `docs/mathematical_model.md`, and `docs/system_architecture.md` remain untouched at 0 bytes.

---

## Next Step

- **M2: Numerical reference solver** — implement independent `float64` 2D Crank–Nicolson finite-difference solver in `backend/numerical/` with sparse linear algebra, ghost-node Neumann/Robin boundaries, corner treatment, $\alpha\Delta t/\Delta x^2$ oscillation warning, analytical/MMS/convergence-order/energy-balance verification tests, and saved grid-refinement figures/results.

## P3 daily log
- Added PointProbe: click a blade node, see temperature and uncertainty over time (Plotly)
- Added nearest-node picking with unit tests (11 frontend tests passing)
- Next: SensorMarkers and LayerPanel
- Added sensor markers, sensor readout chips and a layer panel (placeholder sensor positions, 14 frontend tests passing)
- Added reliability badge and uncertainty hotspot markers (placeholder thresholds, 21 frontend tests passing)
- Added compare view (prediction, reference, error) with MAE, RMSE and max error; synthetic reference field in the fixture (25 frontend and 15 geometry tests passing)
- Added anomaly panel: sensor readings vs model prediction and uncertainty, with explanations and red markers (placeholder thresholds, synthetic readings; 36 frontend and 17 geometry tests passing)
- Added condition panel (T_gas, h_scale, ramp) with contract-shaped run request, and metrics panel for the model comparison table (placeholder values; 50 frontend and 18 geometry tests passing)
- Added typed API client (runs, field, anomalies, placement) with schema version check; run button calls POST /runs when VITE_API_URL is set (62 frontend tests passing)
- Added persistence window (3 steps) and a watching state to the anomaly check, so single noisy readings do not raise alarms (73 frontend tests passing)
- Wrote demo script (walkthrough, screenshot list, troubleshooting) and updated the frontend README with the feature map and placeholder list
- Polish: keyboard shortcuts for playback, error fallback when WebGL is unavailable, accessibility announcements and reduced-motion support (83 frontend tests passing)
- Cleanup: removed stale untracked `.gitignore_backup` and `.gitignore_temp` files (already superseded by `.gitignore`)
- Week 3 (P3): added error-vs-reference field layer, "Mask low reliability" fade toggle, Float32Array FrameBuffer preloading, localized red anomaly halos, reference curve in PointProbe, and SensorMarkers with recommended sensor placement (API POST /placement with local greedy-variance placeholder fallback; 93 frontend tests passing, strict tsc and Vite build green)
- Added mesh quality report: angles, areas, edge lengths, hole accuracy and boundary tags for blade_v1, with 5 acceptance checks (25 geometry tests passing)
- Designed a realistic turbine blade section (blade_v2: 26% thick, 10% camber, blunt trailing edge, 5 cooling channels), added mesh quality reports, mesh-driven sensor placement and auto camera framing (33 geometry and 83 frontend tests passing)
- Dashboard polish on blade_v2: restored all Week 3 viewer features (error layer, reliability mask, FrameBuffer, SensorMarkers placement, anomaly halos, PointProbe reference curve) fixing the LayerPanel type mismatch from ce02de6; added KPI summary strip, overlay legend, subtle extrusion depth shading, dark-mode scene sync, and WebGL disposal cleanup (33 geometry and 93 frontend tests passing, strict tsc and Vite build green)
- Completed P3 REST client coverage (`requestInverse`, `getMetrics`), added InversePanel with confidence-interval bars and convergence pills (API POST /inverse with placeholder fallback), wired getMetrics with fixture fallback, and added Relative L2 error metric to CompareView (102 frontend tests passing, strict tsc and Vite build green)
