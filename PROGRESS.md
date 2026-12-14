# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-14

---

## Completed Milestones

### M0: Inspection, specification, plan (`COMPLETE`)
- Committed in `af10f9e`, followed by user commit `8f335f9`.

### M1: Interface contract (`COMPLETE`)
- Committed in `b35e546` (`feat: define versioned scientific engine interfaces`).

### Day 2: Thermal equations, parameter registry, and nondimensionalization (`COMPLETE`)
- Committed in `2853908` (`feat(physics): implement thermal equations and nondimensionalization`).

### Day 3: Finalized Mathematical Formulation (`COMPLETE`)
- **Code refinements & tests:**
  - Updated [`backend/physics/parameters.py`](backend/physics/parameters.py): added `L_ref` ($L$) and `t_c` ($t_c = L^2 / \alpha_{\text{ref}}$) to `ThermalParameterRegistry.REQUIRED_KEYS` with strict consistency validation, completing all 12 core parameters.
  - Updated [`backend/tests/test_physics.py`](backend/tests/test_physics.py): added `L_ref`/`t_c` registry checks and 1D analytical slab conduction mode PDE residual verification.
- **Documentation completed:**
  - [`docs/mathematical_model.md`](docs/mathematical_model.md): integral conservation of thermal energy -> differential equation, constant vs variable $k(x,y)$, IC/BC compatibility & well-posedness, step-by-step nondimensionalization, PINN objective & autograd formulation, and complete $P_1$ Galerkin FEM weak formulation + Backward Euler discretization for Days 4–5.
  - [`docs/physics_assumptions.md`](docs/physics_assumptions.md): geometry, material, boundary, omitted physics, synthetic data, and Person 2–4 interface assumptions.
  - [`docs/parameter_specification.md`](docs/parameter_specification.md): complete 12-parameter table (+ operating/scaling/anomaly parameters) with units, status (`illustrative`/`derived`), source, configurability, and validity constraints.
  - [`docs/verification_plan.md`](docs/verification_plan.md): 7-item verification plan (1D analytical, FEM/reference vs analytical & MMS, mesh refinement, $\Delta t$ refinement, energy conservation, PINN autodiff, BC residuals) with explicit proof boundaries.
- **Measured test & lint results (Day 3):**
  - `pytest -v`: `19 passed` (2 environment + 10 M1 interface + 7 physics tests).
  - `ruff check .` and `ruff format --check .`: passed cleanly.
- **Experiments status:** FEM/numerical solver and PINN benchmarks remain `PENDING` (scheduled Days 4–5+).

---

## Open Issues & Decisions Needed

1. **External reference note:** "Section 11 of the AeroTwin solution document" is not stored in this repository; M1 interfaces implement all required contracts and are verified by tests.
2. **Pre-existing 0-byte file:** `docs/development_roadmap.md` remains at 0 bytes (`docs/plan.md` holds the M0–M12 roadmap).
3. **Solver alignment for Days 4–5:** Section 8 of Day 3 specifies a $P_1$ Galerkin FEM + Backward Euler reference solver for 2D blade cross-sections with cooling holes, while `docs/plan.md` M2 also mentions Crank–Nicolson on rectangular grids; in Days 4–5 we will build the independent `float64` reference solver supporting verified rectangular benchmarks and/or 2D FEM Backward Euler cleanly behind the same reference interface.

---

## Next Step (Day 4)

- Begin **Numerical Reference Solver (`backend/numerical/`)**: implement the independent `float64` 2D transient heat conduction solver (`P1` FEM Backward Euler and/or Crank–Nicolson), sparse linear algebra, Robin outer & cooling-hole boundaries, and verify against the 1D/2D analytical benchmarks, MMS, mesh/time-step refinement, and global energy balance.
