# System Architecture

## 1. Overview

AeroTwin is a Physics-Informed Neural Network (PINN)-based system designed to predict the transient temperature distribution in a turbine blade. It combines heat transfer equations, numerical simulation, and machine learning to estimate temperature behavior under different thermal conditions.

The system follows a modular architecture in which each component performs a specific task and shares information with the next component.

## 2. Architecture Components

### 2.1 Input Layer

The system accepts the physical and thermal parameters required for heat conduction analysis.

The inputs include:
- Blade domain dimensions.
- Thermal conductivity.
- Density and specific heat capacity.
- Initial temperature.
- Boundary temperatures.
- Heat transfer coefficient.
- Time duration.
- Temperature observation data.

### 2.2 Numerical Solver Layer

The numerical solver uses the Crank–Nicolson finite-difference method to calculate reference temperature distributions.

It provides numerical solutions that are used to verify and evaluate the PINN predictions.

### 2.3 Data Generation Layer

This layer generates synthetic temperature observations using the numerical reference solution. It can also introduce noise into observations to represent measurement uncertainty.

### 2.4 PINN Model Layer

The Physics-Informed Neural Network predicts temperature values using spatial coordinates and time as inputs.

The model learns from both temperature observations and the governing heat conduction equation. Its loss function considers data error and physics-based residual error.

### 2.5 Parameter Estimation Layer

This layer estimates unknown thermal parameters, such as thermal diffusivity and the heat transfer coefficient, using available temperature observations.

### 2.6 Thermal Analysis Layer

The predicted temperature field is analysed to identify:
- Temperature distribution.
- Thermal gradients.
- Maximum temperature regions.
- Potential hotspots.
- Differences between numerical and PINN predictions.

### 2.7 Output Layer

The system produces predicted temperature distributions, estimated thermal parameters, model evaluation results, and thermal analysis outputs.

## 3. Data Flow

The overall workflow is:

1. Provide thermal and physical input parameters.
2. Define the computational domain and boundary conditions.
3. Generate reference solutions using the numerical solver.
4. Generate synthetic temperature observations.
5. Train the PINN model using data and governing physics.
6. Estimate unknown thermal parameters.
7. Predict temperature distribution over space and time.
8. Analyse thermal gradients and hotspots.
9. Evaluate predictions against numerical reference results.

## 4. Modular Design

The system is divided into independent modules to improve maintainability, testing, and future development.

Each module has a clearly defined responsibility, allowing individual components to be developed and verified independently.

## 5. Scope and Limitations

The current system focuses on simplified two-dimensional transient heat conduction with constant and isotropic material properties.

It does not currently include full three-dimensional blade geometry, fluid-flow simulation, temperature-dependent material properties, or thermoelastic analysis.
