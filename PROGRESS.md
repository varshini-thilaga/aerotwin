# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-18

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

## Next Step (Day 8 / M4–M5)

- **Baseline Neural Network (M4) & Standard PINN Foundation (M5):** Implement `(x, y, t) -> T` MLP baselines (sensors-only and sensors+IC/BC) with evaluation metrics (`MAE`, `RMSE`, scaled relative $L_2$, max error, train/inference time) and checkpoint round-trip, followed by the standard `4x64` tanh PyTorch PINN (`L = lambda_d L_data + lambda_p L_phys + lambda_b L_bc + lambda_i L_ic`).
