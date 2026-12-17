"""Discovery and identifiability analysis package for AeroTwin."""

from __future__ import annotations

from discovery.identifiability import (
    PARAM_UNITS,
    FisherIdentifiabilityResult,
    ForwardModelFn,
    ObservationData,
    ParameterEstimationOutput,
    SensitivityResult,
    ThermalProblemSpec,
    analyze_identifiability,
    analyze_observation_batch,
    analytical_robin_slab_temperature,
    compute_fisher_information,
    compute_sensitivity_matrix,
    estimate_parameters_nls,
    make_fem_solver_forward,
    make_scientific_engine_forward,
)

__all__ = [
    "PARAM_UNITS",
    "FisherIdentifiabilityResult",
    "ForwardModelFn",
    "ObservationData",
    "ParameterEstimationOutput",
    "SensitivityResult",
    "ThermalProblemSpec",
    "analyze_identifiability",
    "analyze_observation_batch",
    "analytical_robin_slab_temperature",
    "compute_fisher_information",
    "compute_sensitivity_matrix",
    "estimate_parameters_nls",
    "make_fem_solver_forward",
    "make_scientific_engine_forward",
]
