"""Physics equations, parameter registry, nondimensionalization, and SI types."""

from __future__ import annotations

from backend.physics.equations import (
    HeatTransferEquations,
    autograd_grad,
    compute_first_and_second_derivatives,
    evaluate_gas_temperature,
    evaluate_heat_source,
    evaluate_outer_convection_coeff,
    outward_normal_derivative,
)
from backend.physics.nondim import (
    DimensionlessSummary,
    Nondimensionalizer,
    biot_number,
    diffusivity_ratio,
    dimensionless_source,
    fourier_number,
)
from backend.physics.parameters import (
    GaussianHeatSourceSpec,
    ParameterStatus,
    PhysicalParameterSpec,
    ThermalParameterRegistry,
)
from backend.physics.types import (
    UNITS,
    BoundaryConditionType,
    BoundarySpec,
    DomainSpec,
    MaterialProperties,
    ReferenceScales,
    ThermalConditions,
)

__all__ = [
    "UNITS",
    "BoundaryConditionType",
    "BoundarySpec",
    "DimensionlessSummary",
    "DomainSpec",
    "GaussianHeatSourceSpec",
    "HeatTransferEquations",
    "MaterialProperties",
    "Nondimensionalizer",
    "ParameterStatus",
    "PhysicalParameterSpec",
    "ReferenceScales",
    "ThermalConditions",
    "ThermalParameterRegistry",
    "autograd_grad",
    "biot_number",
    "compute_first_and_second_derivatives",
    "diffusivity_ratio",
    "dimensionless_source",
    "evaluate_gas_temperature",
    "evaluate_heat_source",
    "evaluate_outer_convection_coeff",
    "fourier_number",
    "outward_normal_derivative",
]
