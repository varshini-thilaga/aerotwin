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
Develop PINN models using PyTorch and DeepXDE to solve forward and inverse physical problems.

### 4.2 Physics-Based Loss Functions
Combine prediction error with physics-based constraints, including governing PDE, initial conditions and boundary conditions.

### 4.3 Data Ingestion and Meshing
Prepare spatial coordinates, numerical observations and turbine geometry for model training and inference.

### 4.4 Digital Twin Dashboard
Develop an interactive visualization interface using React and Three.js or Plotly to display thermal predictions.

## 5. Initial Development Scope

The first implementation will focus on a simplified transient heat-conduction problem.

A two-dimensional model will be developed and validated against a numerical reference solver before attempting more complex turbine geometries or three-dimensional simulations.

The project will progressively investigate more advanced physical modeling, inverse problems and 3D visualization.

## 6. Planned Technology Stack

- Python
- PyTorch
- DeepXDE
- NumPy
- SciPy
- Pandas
- Matplotlib
- FastAPI
- React
- TypeScript
- Three.js

## 7. Expected Outcome

A prototype Scientific Machine Learning system that predicts temperature distributions using physics-informed learning, evaluates its predictions against numerical reference solutions and presents the results through an interactive visualization interface.

## 8. Scientific Validation

Model performance will be evaluated using numerical error metrics, including MAE, RMSE and relative L2 error.

Physical consistency will also be evaluated using PDE residuals and initial and boundary condition errors.

No performance improvement over conventional CFD methods will be claimed without experimental evidence.
