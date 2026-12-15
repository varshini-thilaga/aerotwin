# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-15

---

## Completed Milestones

### M0: Inspection, specification, plan (`COMPLETE`)
- Committed in `af10f9e`, followed by user commit `8f335f9`.

### M1: Interface contract (`COMPLETE`)
- Committed in `b35e546` (`feat: define versioned scientific engine interfaces`).

### Day 2: Thermal equations, parameter registry, and nondimensionalization (`COMPLETE`)
- Committed in `2853908` (`feat(physics): implement thermal equations and nondimensionalization`).

### Day 3: Finalized Mathematical Formulation (`COMPLETE`)
- Committed in `004bc9a` (`docs(physics): finalize AeroTwin mathematical formulation`).

### Day 4: Rectangular P1 FEM Heat Solver & 1D Analytical Validation (`COMPLETE`)
- **Dependency added:** `scikit-fem==12.0.2` pinned in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml).
- **Files created:**
  - [`backend/numerical/mesh_utils.py`](backend/numerical/mesh_utils.py): `RectangularMeshSpec`, `MeshSummary`, `create_rectangular_mesh`, `validate_mesh`, `summarize_mesh`, `evaluate_nodal_field`.
  - [`backend/numerical/boundary_conditions.py`](backend/numerical/boundary_conditions.py): `BoundaryConditionSet`, `BoundaryAssemblyResult`, `assemble_robin_matrix`, `assemble_boundary_forcing_components`, `assemble_boundary_forcing` (supporting Robin outer $h_g(s) h_{\text{scale}}$, cooling-hole $h_c$, Neumann, and Dirichlet).
  - [`backend/numerical/fem_solver.py`](backend/numerical/fem_solver.py): `FEMHeatSolver.solve(mesh, material, conditions)` using `float64` `P1` Galerkin FEM + Backward Euler (`splu` / `spsolve`) + `EnergyBalanceHistory`.
  - [`backend/numerical/verification.py`](backend/numerical/verification.py): independent 150-mode 1D Fourier-series Robin & Dirichlet slab benchmarks, `ThermalErrorMetrics`, `run_1d_robin_validation`, and 6 verification plot generators.
  - [`backend/numerical/__init__.py`](backend/numerical/__init__.py)
  - [`experiments/run_day4_fem_validation.py`](experiments/run_day4_fem_validation.py), [`experiments/results/day4_fem_validation.json`](experiments/results/day4_fem_validation.json), and 6 plots under `experiments/figures/day4_fem/`.
  - [`backend/tests/test_boundary_conditions.py`](backend/tests/test_boundary_conditions.py), [`backend/tests/test_analytical_solution.py`](backend/tests/test_analytical_solution.py), [`backend/tests/test_fem_solver.py`](backend/tests/test_fem_solver.py).
  - [`docs/fem_solver.md`](docs/fem_solver.md).
- **Measured Day 4 verification results (`41 x 41` nodes, `3200` TriP1, `dt = 0.05 s`, `t_max = 20 s`, wall time `0.779 s`):**
  - Overall vs 150-mode analytical 1D Robin slab: `MAE = 0.1649 K`, `RMSE = 0.2129 K`, `max_abs_error = 4.533 K`, `scaled_relative_l2 = 8.944e-4`.
  - Final $t = 20\text{ s}$: `MAE = 0.1656 K`, `RMSE = 0.1665 K`, `max_abs_error = 0.2770 K`, `scaled_relative_l2 = 4.364e-4`.
  - Discrete energy balance: `max_abs_residual = 5.17e-8 J/m`, `relative_residual = 1.67e-13`.
  - Temporal refinement ($\Delta t = 0.4 \to 0.05\text{ s}$): observed orders `0.984`, `0.951`, `0.862` (first-order Backward Euler).
- **Measured test & lint results (Day 4):**
  - `pytest -v`: `31 passed` (2 env + 10 M1 interfaces + 7 physics + 3 BC + 3 analytical + 6 FEM solver tests).
  - `ruff check .` and `ruff format --check .`: passed cleanly.

---

## Open Issues & Decisions Needed

1. **External reference note:** "Section 11 of the AeroTwin solution document" is not stored in the repository; M1 interfaces remain verified and backward-compatible.
2. **Pre-existing 0-byte file:** `docs/development_roadmap.md` remains untouched at 0 bytes (`docs/plan.md` holds the roadmap).

---

## Next Step (Day 5)

- **2D Spatial Mesh Refinement & MMS Verification:** Add 2D manufactured-solution (Robin & Neumann) and $O(h^2)$ spatial mesh-refinement verification, run the default smoothly-ramped turbine-section rectangular benchmark (`300 K -> 1400 K` over `20 s`, cooling wall at `300 K`), and prepare synthetic dataset generation & splits (M3).
