"""Neural network baseline and Physics-Informed Neural Network (PINN) models."""

from backend.models.baseline_nn import (
    BaselineMLPConfig,
    BaselineThermalMLP,
    build_mlp,
    encode_condition_vector,
    evaluate_si_predictions,
    resolve_device,
    set_global_seed,
)
from backend.models.interface import AeroTwinModel, export_model_info
from backend.models.losses import (
    GradNormBalancer,
    LossWeights,
    PINNLossBreakdown,
    compute_1d_pinn_loss,
    compute_2d_pinn_loss,
    compute_2d_pinn_loss_components,
)
from backend.models.pinn import (
    BoundaryGeometry2D,
    FourierFeatureEncoding,
    PINN1DConfig,
    PINN2DConfig,
    ThermalPINN1D,
    ThermalPINN2D,
    extract_boundary_geometry,
)
from backend.models.sampling import (
    CollocationBatch,
    ResidualAdaptiveSampler,
    UniformSampler,
)
from backend.models.trainer import (
    TimeCurriculumStage,
    TrainingResult,
    sample_interior_points_on_mesh,
    train_1d_pinn,
    train_2d_pinn,
    train_2d_pinn_adaptive,
    train_baseline_mlp,
)

__all__ = [
    "AeroTwinModel",
    "BaselineMLPConfig",
    "BaselineThermalMLP",
    "BoundaryGeometry2D",
    "CollocationBatch",
    "FourierFeatureEncoding",
    "GradNormBalancer",
    "LossWeights",
    "PINN1DConfig",
    "PINN2DConfig",
    "PINNLossBreakdown",
    "ResidualAdaptiveSampler",
    "ThermalPINN1D",
    "ThermalPINN2D",
    "TimeCurriculumStage",
    "TrainingResult",
    "UniformSampler",
    "build_mlp",
    "compute_1d_pinn_loss",
    "compute_2d_pinn_loss",
    "compute_2d_pinn_loss_components",
    "encode_condition_vector",
    "evaluate_si_predictions",
    "export_model_info",
    "extract_boundary_geometry",
    "resolve_device",
    "sample_interior_points_on_mesh",
    "set_global_seed",
    "train_1d_pinn",
    "train_2d_pinn",
    "train_2d_pinn_adaptive",
    "train_baseline_mlp",
]
