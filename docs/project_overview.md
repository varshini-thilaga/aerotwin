# AeroTwin: Physics-Informed Neural Network for Aerospace Turbine Blade Thermal Prediction

## 1. Project Overview

AeroTwin is a Scientific Machine Learning (SciML) project that aims to predict the thermal behavior of aerospace turbine blades using Physics-Informed Neural Networks (PINNs).

Unlike conventional neural networks that depend heavily on training data, PINNs incorporate governing physical equations into their training process.

This helps the model learn temperature distributions while respecting the underlying laws of heat transfer.

## 2. Problem Statement

Aerospace turbine blades operate under demanding thermal conditions. Collecting sufficient real-world sensor data can be expensive and difficult.

Conventional data-driven models may produce physically inconsistent predictions, especially in regions where sensor observations are unavailable.

AeroTwin explores how Physics-Informed Neural Networks can combine limited observations with governing physical equations to estimate temperature distributions.

## 3. Project Objectives

- Understand and implement the governing heat-transfer equations.
- Generate synthetic thermal data using a numerical reference solver.
- Develop a Physics-Informed Neural Network using PyTorch.
- Incorporate physical constraints into the training loss.
- Evaluate predictions against independent numerical reference solutions.
- Investigate inverse parameter estimation, such as thermal conductivity.
- Visualize temperature distributions using an interactive 3D interface.

## 4. Major Modules

### 4.1 Scientific Machine Learning Engine
Develop pure PyTorch PINN and baseline models (`backend/models/`, `backend/training/`) using automatic differentiation to solve forward and inverse heat-conduction problems. DeepXDE is optional and not a required dependency.

### 4.2 Physics-Based Equations and Nondimensionalization
Implement the 2D transient heat conduction PDE, outward-normal Robin/Neumann/Dirichlet boundary conditions, localized Gaussian heat sources, and dimensionless scaling (`backend/physics/`).

### 4.3 Versioned Inference Contracts and Data Ingestion
Provide typed SI-unit dataclasses, schemas, and serialization (`backend/inference/`) for downstream reliability, 3D digital twin visualization, and API integration, backed by reproducible numerical reference datasets (`backend/numerical/`, `backend/data/`).

### 4.4 Digital Twin Dashboard (Out of Person 1 Phase 1 Scope)
Downstream visualization (React/Three.js) and FastAPI deployment are owned by teammates and consume the versioned JSON/dataclass contracts exposed by `backend/inference/`.

## 5. Initial Development Scope

The first implementation will focus on a simplified transient heat-conduction problem.

A two-dimensional model will be developed and validated against a numerical reference solver before attempting more complex turbine geometries or three-dimensional simulations.

The project will progressively investigate more advanced physical modeling, inverse problems and 3D visualization.

## 6. Technology Stack (Phase 1 Scientific Core)

- Python 3.12 (3.11+ required)
- PyTorch (pure PyTorch autograd; DeepXDE optional only)
- NumPy and SciPy
- Matplotlib
- PyYAML
- pytest and ruff

(FastAPI, React, TypeScript, and Three.js belong to teammate integration/frontend scopes outside Person 1's Phase 1 core.)

## 7. Expected Outcome

A prototype Scientific Machine Learning system that predicts temperature distributions using physics-informed learning, evaluates its predictions against numerical reference solutions and presents the results through an interactive visualization interface.

## 8. Scientific Validation and Limitations

Model performance will be evaluated using numerical error metrics, including MAE, RMSE, and scaled relative $L_2$ error.

Physical consistency will also be evaluated using PDE residuals, initial/boundary condition errors, and energy balances.

**Explicit Phase 1 limits:**
- 2D rectangular cross-section approximation only (not full 3D turbine blade aerodynamics or geometry).
- Constant isotropic properties in the baseline solver (no Navier–Stokes fluid flow, film cooling, radiation, or thermoelastic stress).
- Reference datasets are synthetic numerical outputs, not experimentally validated engine measurements.
- No superiority over conventional CFD or FEA will be claimed without experimental evidence.
