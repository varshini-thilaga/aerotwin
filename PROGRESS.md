# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-13

---

## Completed Milestones

### M0: Inspection, specification, plan (`COMPLETE`)
- Committed in `af10f9e`, followed by user commit `8f335f9`.

### M1: Interface contract (`COMPLETE`)
- Committed in `b35e546` (`feat: define versioned scientific engine interfaces`).
- Delivered `backend/physics/types.py`, `backend/inference/{errors,contracts,serialization,dummy}.py`, `experiments/configurations/default_thermal.yaml`, `docs/interfaces.md`, and `backend/tests/test_interfaces.py`.

### Day 2: Thermal equations, parameter registry, and nondimensionalization (`COMPLETE`)
- **Files created:**
  - [`backend/physics/parameters.py`](backend/physics/parameters.py): `ThermalParameterRegistry`, `PhysicalParameterSpec`, `ParameterStatus`, and `GaussianHeatSourceSpec` covering all 11+ thermal parameters with name, symbol, SI value, unit, meaning, source, status (`illustrative` / `derived`), and valid ranges.
  - [`backend/physics/nondim.py`](backend/physics/nondim.py): `Nondimensionalizer`, `DimensionlessSummary`, `fourier_number`, `biot_number`, `diffusivity_ratio`, and `dimensionless_source` supporting NumPy arrays and PyTorch tensors.
  - [`backend/physics/equations.py`](backend/physics/equations.py): pure PyTorch `HeatTransferEquations` implementing constant-$k$ and spatially varying $k(x, y)$ PDE residuals, IC residuals, Dirichlet/Neumann/Robin boundary residuals (outer gas $h_g(s) h_{\text{scale}}$ and cooling-hole $h_c$), Gaussian heat source, and tensor shape/dtype/NaN checks.
  - [`backend/tests/test_physics.py`](backend/tests/test_physics.py): 7 comprehensive unit and numerical verification tests covering diffusivity, analytical decay mode, variable-$k$ MMS, constant-$T$ solution, IC, outer/cooling Robin sign conventions, dimensional vs nondimensional consistency, Gaussian source, `float32`/`float64`, and invalid input rejection.
- **Files updated:**
  - [`backend/physics/__init__.py`](backend/physics/__init__.py)
  - [`experiments/configurations/default_thermal.yaml`](experiments/configurations/default_thermal.yaml)
  - [`docs/mathematical_model.md`](docs/mathematical_model.md), [`docs/system_architecture.md`](docs/system_architecture.md), [`docs/project_overview.md`](docs/project_overview.md)
- **Measured dimensionless groups (default illustrative config):**
  - $L = 0.01\text{ m}$, $t_c = 20.5\text{ s}$, $T_{\text{ref}} = 300.0\text{ K}$, $\Delta T = 1100.0\text{ K}$, $\alpha_{\text{ref}} = 4.87804878 \times 10^{-6}\text{ m}^2/\text{s}$, $\alpha^* = 1.0$, $\text{Fo}(t_{\max}=20\text{ s}) \approx 0.9756$, $\text{Bi}_g = 0.50$, $\text{Bi}_c = 0.25$.
- **Measured test & lint results:**
  - `pytest -v`: `19 passed` (2 environment + 10 M1 interface + 7 Day 2 physics tests).
  - `ruff check .` and `ruff format --check .`: passed cleanly.
- **Experiments status:** Solver and ML benchmarks remain `PENDING` (M2–M11).

---

## Open Issues & Decisions Needed

1. **External reference note:** "Section 11 of the AeroTwin solution document" is not stored in this repository; M1 interfaces implement all required contracts and are verified by tests.
2. **Pre-existing 0-byte file:** `docs/development_roadmap.md` remains at 0 bytes (untouched; `docs/plan.md` holds the M0–M12 roadmap).

---

## Next Step (Day 3 / M2)

- **M2: Numerical reference solver** — implement independent `float64` 2D Crank–Nicolson finite-difference solver in `backend/numerical/` with sparse linear algebra, ghost-node Neumann/Robin boundaries, corner treatment, $\alpha\Delta t/\Delta x^2$ oscillation warning, analytical/MMS/order-2 convergence/energy-balance tests, and saved grid-refinement figures/results.
