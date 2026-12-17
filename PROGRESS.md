# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-17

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
- Committed in `fa1702b` (`feat(fem): improve solver verification and numerical convergence`).

### Day 6: Blade-Section Multiply-Connected FEM & Reference Dataset v1 (`COMPLETE`)
- **Person 3 mesh contract inspection:**
  - Confirmed `data/mesh/blade_v1.npz` and `docs/mesh_contract.md` exist on remote branch `origin/Pasupuleti-Lakshmi-Sowmya-sri` (not yet merged into `main` or `varshini-C-R`).
  - Verified read-only compatibility of our loader and FEM solver against `blade_v1.npz` in scratch (`509` nodes, `765` triangles, 4 cooling holes, `energy_rel_res = 8.49e-15`, zero node reordering).
  - Built a clearly labeled synthetic 2-hole fixture (`create_synthetic_holed_mesh_fixture`) in `varshini-C-R` matching Person 3's exact `.npz` schema and boundary tags.
- **Files created/modified:**
  - [`backend/numerical/mesh_utils.py`](backend/numerical/mesh_utils.py): added `BladeMeshData`, `blade_mesh_data_to_skfem`, `load_blade_mesh_npz`, `save_blade_mesh_npz`, `create_synthetic_holed_mesh_fixture`, `is_outer_boundary_tag`, `is_cooling_boundary_tag`.
  - [`backend/numerical/boundary_conditions.py`](backend/numerical/boundary_conditions.py): mapped outer tags (`pressure_side`, `suction_side`, `leading_edge`, `trailing_edge`, `outer`) to `top_outer` (`h_g * h_scale`) and cooling tags (`hole_*`, `cooling_hole`) to `bottom_cooling` (`h_c`).
  - [`backend/numerical/verification.py`](backend/numerical/verification.py) & [`backend/numerical/__init__.py`](backend/numerical/__init__.py): added `common_interior_points`, `run_blade_mesh_convergence`, `run_blade_timestep_convergence`, `generate_day6_blade_plots`.
  - [`backend/data/generate_reference.py`](backend/data/generate_reference.py), [`backend/data/__init__.py`](backend/data/__init__.py), [`data_gen/generate_reference.py`](data_gen/generate_reference.py), [`data_gen/__init__.py`](data_gen/__init__.py), [`reference/README.md`](reference/README.md), [`.gitignore`](.gitignore): implemented Reference Dataset v1 pipeline with `[nt, nn]` `float64` fields, SHA-256 `config_hash`, seed, and companion JSON manifests.
  - [`experiments/run_day6_blade_and_reference.py`](experiments/run_day6_blade_and_reference.py), [`experiments/results/day6_blade_validation.json`](experiments/results/day6_blade_validation.json), and 8 plots under `experiments/figures/day6_blade/`.
  - [`backend/tests/test_blade_solver.py`](backend/tests/test_blade_solver.py) & [`backend/tests/test_reference_data.py`](backend/tests/test_reference_data.py).
  - [`docs/fem_solver.md`](docs/fem_solver.md) & [`docs/verification_plan.md`](docs/verification_plan.md).
- **Measured Day 6 results ([`day6_blade_validation.json`](experiments/results/day6_blade_validation.json)):**
  - **Mesh convergence (synthetic 2-hole fixture, `1222` shared points, `dt = 0.25 s`, `t = 20 s`):** `coarse` (`297` nodes, `RMSE = 0.5829 K`) -> `medium` (`683` nodes, `RMSE = 0.2370 K`) -> `fine` (`1838` nodes, `RMSE = 0.0934 K`) vs `reference` (`3991` nodes); energy relative residual $\le 6.18 \times 10^{-14}$.
  - **Time-step convergence (`1838` nodes, vs `dt_ref = 0.05 s`):** `dt = 1.0 -> 0.5 -> 0.25 -> 0.125 s` yields final RMSE `7.515 -> 3.613 -> 1.618 -> 0.609 K`.
  - **Reference Dataset v1 (`reference_blade_fixture_nominal_v1.npz`):** `201` frames (`t in [0, 20 s]`) x `1838` nodes, `T in [300.0, 868.08] K`, `energy_balance_relative_residual = 3.77e-14`.

---

## Open Issues & Decisions Needed

1. **Person 3 `blade_v1.npz` merge timing:** `data/mesh/blade_v1.npz` is ready on `origin/Pasupuleti-Lakshmi-Sowmya-sri`; once merged to `main` / integrated, `data_gen.generate_reference --geometry blade_npz --mesh-npz data/mesh/blade_v1.npz` generates the official airfoil reference dataset with zero code changes.
2. **Pre-existing 0-byte file:** `docs/development_roadmap.md` remains untouched at 0 bytes (`docs/plan.md` tracks the active roadmap).

---

## Next Step (Day 7)

- **Multi-Scenario Reference Datasets & Train/Validation/Test Splits (M3):** Generate Reference Dataset v1 across varied operating conditions ($h_{\text{scale}}, k, T_{\text{gas,peak}}, Q$), create sparse noisy sensor datasets at multiple densities and Gaussian noise levels, and build deterministic spatial-block, temporal-interpolation/extrapolation, and parametric-OOD splits with training-only normalization statistics before any ML training.
