# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-16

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
- Committed in `1c205fc` (`feat(fem): implement rectangular heat solver and analytical validation`).

### Day 5: Solver Verification, Mesh & Time-Step Convergence, and Energy Balance (`COMPLETE`)
- **Improvements implemented in [`backend/numerical/verification.py`](backend/numerical/verification.py) & [`backend/numerical/__init__.py`](backend/numerical/__init__.py):**
  - Added continuous $L_2(\Omega)$ FEM mass-matrix error metric (`compute_fem_l2_error`).
  - Added exact-in-time 2D Robin+Neumann Method of Manufactured Solutions (`analytical_2d_mms_robin_solution`, `manufactured_2d_mms_robin_source`, `run_2d_mms_spatial_convergence`).
  - Added systematic mesh refinement (`run_1d_robin_mesh_convergence`) and time-step refinement (`run_1d_robin_timestep_convergence`) runners.
  - Added approved default ramped turbine-section benchmark runner (`run_default_ramped_benchmark`) and Day 5 convergence/field plot generator (`generate_day5_convergence_plots`).
- **Measured Day 5 results ([`day5_fem_convergence.json`](experiments/results/day5_fem_convergence.json)):**
  - **2D Robin+Neumann MMS spatial convergence (`11x6 -> 21x11 -> 41x21 -> 81x41`):** continuous rel. $L_2(\Omega)$ drops `3.160e-3 -> 7.907e-4 -> 1.977e-4 -> 4.942e-5` with observed $L_2$ orders **`1.997`**, **`1.999`**, **`2.000`** ($O(h^2)$) and energy residual $\le 8.46\times 10^{-14}$.
  - **1D analytical Robin mesh convergence (`11x11 -> 81x81`, `dt=0.02 s`):** overall RMSE drops `0.4595 -> 0.1489 -> 0.0934 -> 0.0848 K` (reaching the `dt=0.02 s` temporal floor).
  - **1D analytical Robin time-step convergence (`dt = 0.8 -> 0.4 -> 0.2 -> 0.1 -> 0.05 s`, `11x81`):** final RMSE drops `1.5774 -> 0.8042 -> 0.4043 -> 0.2061 -> 0.1092 K` with observed temporal orders **`0.972`**, **`0.992`**, **`0.972`**, **`0.917`** ($O(\Delta t)$).
  - **Default ramped turbine-section benchmark (`41x41`, `dt=0.05 s`, `t=20 s`):** `T_min = 427.37 K`, `T_max = 630.80 K`, `T_mean = 500.15 K`; stored energy change `+163,531.71 J/m`, energy relative residual `2.41e-13`.
- **Visualizations saved under `experiments/figures/day5_fem/`:** 9 PNG plots (mesh, IC, 1D/default temperature fields, analytical vs FEM, error distribution, mesh convergence, timestep convergence, energy balance).
- **Tests added in [`backend/tests/test_fem_solver.py`](backend/tests/test_fem_solver.py) & verified (`pytest -v`):**
  - Added 3 Day 5 tests (`test_2d_mms_spatial_second_order_convergence`, `test_1d_mesh_and_timestep_convergence_studies`, `test_default_ramped_benchmark_and_variable_k_neumann_energy_balance`).
  - Full suite: `34 passed` (`ruff check .` and `ruff format --check .` clean).

---

## Open Issues & Decisions Needed

1. **External reference note:** "Section 11 of the AeroTwin solution document" is not stored in the repository; M1 interfaces remain verified and backward-compatible.
2. **Pre-existing 0-byte file:** `docs/development_roadmap.md` remains untouched at 0 bytes (`docs/plan.md` holds the roadmap).
3. **Blade-section mesh readiness:** `FEMHeatSolver` and `BoundaryConditionSet` already accept arbitrary `skfem.MeshTri` objects with `"outer"` and `"cooling_hole"` boundary names, ready for Day 6 blade-section / cooling-hole reference data and M3 synthetic dataset splits.

---

## Next Step (Day 6)

- **Synthetic Datasets, Splits & Blade-Section Geometry Prep (M3):** Build `backend/data/` for reproducible dense numerical reference fields, sparse noisy sensor datasets at multiple densities/noise levels, deterministic spatial-block / temporal-interpolation / temporal-extrapolation / parametric-OOD splits (stored before any training), training-only normalization statistics, and dataset manifests.
