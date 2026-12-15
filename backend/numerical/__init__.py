"""Independent P1 Galerkin FEM transient heat solver and verification suite."""

from __future__ import annotations

from backend.numerical.boundary_conditions import (
    BoundaryAssemblyResult,
    BoundaryConditionSet,
    assemble_boundary_contributions,
    assemble_boundary_forcing,
    assemble_boundary_forcing_components,
    assemble_robin_matrix,
)
from backend.numerical.fem_solver import (
    EnergyBalanceHistory,
    FEMHeatSolver,
    FEMRunConfig,
    FEMSolution,
    FEMSystemMatrices,
    build_time_grid,
)
from backend.numerical.mesh_utils import (
    MeshSummary,
    RectangularMeshSpec,
    create_rectangular_mesh,
    evaluate_nodal_field,
    summarize_mesh,
    validate_mesh,
)
from backend.numerical.verification import (
    ThermalErrorMetrics,
    analytical_1d_dirichlet_slab,
    analytical_1d_robin_slab,
    build_1d_robin_validation_conditions,
    compute_error_metrics,
    generate_validation_plots,
    robin_slab_eigenvalues,
    run_1d_robin_validation,
)

__all__ = [
    "BoundaryAssemblyResult",
    "BoundaryConditionSet",
    "EnergyBalanceHistory",
    "FEMHeatSolver",
    "FEMRunConfig",
    "FEMSolution",
    "FEMSystemMatrices",
    "MeshSummary",
    "RectangularMeshSpec",
    "ThermalErrorMetrics",
    "analytical_1d_dirichlet_slab",
    "analytical_1d_robin_slab",
    "assemble_boundary_contributions",
    "assemble_boundary_forcing",
    "assemble_boundary_forcing_components",
    "assemble_robin_matrix",
    "build_1d_robin_validation_conditions",
    "build_time_grid",
    "compute_error_metrics",
    "create_rectangular_mesh",
    "evaluate_nodal_field",
    "generate_validation_plots",
    "robin_slab_eigenvalues",
    "run_1d_robin_validation",
    "summarize_mesh",
    "validate_mesh",
]
