# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-20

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
- Committed in `dd69099` (`feat(fem): implement blade-section solver and reference data pipeline`).

### Day 7: Finalized Blade Validation, Multi-Condition Reference Suite & Sparse Sensors (`COMPLETE`)
- **Files created/modified:**
  - [`backend/numerical/fem_solver.py`](backend/numerical/fem_solver.py): added strict Kelvin positivity checks (`T > 0 K`), `preserve_node_order`, and `all_finite` solver metadata.
  - [`backend/numerical/verification.py`](backend/numerical/verification.py) & [`backend/numerical/__init__.py`](backend/numerical/__init__.py): added `blade_energy_balance.png` (9th required blade plot) and `plot_sensor_observations`.
  - [`backend/data/generate_reference.py`](backend/data/generate_reference.py) & [`data_gen/generate_reference.py`](data_gen/generate_reference.py): added 5-scenario multi-condition Reference Dataset v1 suite (`build_default_reference_suite`, `generate_reference_suite`, `--suite`).
  - [`backend/data/sensors.py`](backend/data/sensors.py) & [`data_gen/sensors.py`](data_gen/sensors.py): implemented `SensorLayout`, `sample_sensor_observations` (P1 interpolation + seeded Gaussian noise), `.to_observation_batch`, and CLI.
  - [`backend/data/splits.py`](backend/data/splits.py) & [`backend/data/__init__.py`](backend/data/__init__.py): implemented disjoint spatial-block, temporal-interpolation, and temporal-extrapolation splits with training-only `NormalizationStats`.
  - [`experiments/run_day7_validation_and_dataset.py`](experiments/run_day7_validation_and_dataset.py), [`experiments/results/day7_blade_and_dataset.json`](experiments/results/day7_blade_and_dataset.json), 10 PNG plots in `experiments/figures/day7_blade/`, and manifests in `reference/`.
  - [`backend/tests/test_sensors_and_splits.py`](backend/tests/test_sensors_and_splits.py) & [`backend/tests/test_reference_data.py`](backend/tests/test_reference_data.py).
  - [`docs/data_methodology.md`](docs/data_methodology.md), [`docs/day7_completion_report.md`](docs/day7_completion_report.md), [`docs/fem_solver.md`](docs/fem_solver.md), [`docs/plan.md`](docs/plan.md).
- **Measured Day 7 artifacts (`reference/`):**
  - 5-case Reference Dataset v1 suite (`201 x 1838` `float64`, ~`3.04 MB` each, energy rel. residual `3.34e-14` to `6.16e-14`): `nominal`, `high_conv`, `low_conv`, `hot_gas_ood`, `low_k`.
  - 4 sparse noisy sensor datasets (`n=8, 16, 32`, `std=2.0, 5.0 K`, empirical stds `1.966`, `2.000`, `4.999`, `2.007 K`).
  - Spatiotemporal split (`splits_nominal_v1.json`): `1717` train nodes, `121` holdout nodes, `107` train times, `22` val interp, `22` test interp, `50` test extrap (`t > 15 s`), training-only norm `T_mean=357.43 K`, `T_std=69.31 K`.

---

## Open Issues & Dependencies

1. **Person 3 `blade_v1.npz` merge:** `data/mesh/blade_v1.npz` remains on `origin/Pasupuleti-Lakshmi-Sowmya-sri` (not yet merged to `main` or `varshini-C-R`); read-only scratch verification succeeded (`509` nodes, `765` tris, `energy_rel_res=8.49e-15`).
2. **Pre-existing 0-byte file:** `docs/development_roadmap.md` remains untouched at 0 bytes (`docs/plan.md` holds the active roadmap).

---

## Next Step (Day 10 / M6)

- **2D PINN Refinement & Adaptive Collocation / Loss Balancing:** Extend 2D PINN training (longer Adam + L-BFGS schedule, multi-condition training across Reference Dataset v1), and begin adaptive residual-based collocation sampling and gradient-norm loss balancing.

---

## Day 9: Conventional Baseline NN, 1D PINN & 2D Blade-Fixture PINN Prototype (`COMPLETE`)
- **Files created:**
  - [`backend/models/baseline_nn.py`](backend/models/baseline_nn.py), [`backend/models/pinn.py`](backend/models/pinn.py), [`backend/models/losses.py`](backend/models/losses.py), [`backend/models/trainer.py`](backend/models/trainer.py), [`backend/models/__init__.py`](backend/models/__init__.py), and [`models/`](models/__init__.py) re-exports.
  - [`experiments/configurations/day9_models.yaml`](experiments/configurations/day9_models.yaml), [`experiments/run_day9_baseline_and_pinn.py`](experiments/run_day9_baseline_and_pinn.py), [`experiments/results/day9_models_validation.json`](experiments/results/day9_models_validation.json), and 4 plots in `experiments/figures/day9_models/`.
  - [`backend/tests/test_day9_models.py`](backend/tests/test_day9_models.py) and [`docs/models_and_pinn.md`](docs/models_and_pinn.md).
- **Measured Day 9 Results (`cpu`, `seed=42`):**
  - **1D PINN (`4x64 tanh`, hard IC, 800 Adam + 100 L-BFGS, pure physics):** `MAE = 9.08 K`, `RMSE = 11.41 K`, `Max = 56.93 K`, `Scaled Rel L2 = 0.0479` (`10.68 s`).
  - **2D Comparison (`6x96 SiLU`, `47,329` params, trained on 880 sparse noisy sensors at `t <= 15 s`):**
    - `test_interp` (`t <= 15 s`): Baseline `RMSE = 8.66 K` (`Scaled Rel L2 = 0.1055`) vs 2D PINN `RMSE = 8.86 K` (`Scaled Rel L2 = 0.1080`).
    - `test_extrap` (`t > 15 s`): Baseline `RMSE = 52.27 K` (`Scaled Rel L2 = 0.1828`) vs 2D PINN `RMSE = 16.63 K` (`Scaled Rel L2 = 0.0581`, >3x lower extrapolation RMSE).
