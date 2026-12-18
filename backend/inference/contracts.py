"""Versioned scientific engine interface contracts, dataclasses, and protocols."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from backend.inference.errors import ConfigurationError, SchemaVersionError, ValidationError
from backend.physics.types import (
    UNITS,
    DomainSpec,
    MaterialProperties,
    ReferenceScales,
    ThermalConditions,
)

INTERFACE_SCHEMA_VERSION = "1.0.0"
EXPORT_FORMAT_VERSION = "1.0.0"
CHECKPOINT_FORMAT_VERSION = "1.0.0"


def check_schema_compatibility(version: str, expected: str, kind: str = "schema") -> None:
    """Verify major version compatibility of a semantic version string."""
    try:
        got_parts = [int(p) for p in version.split(".")]
        exp_parts = [int(p) for p in expected.split(".")]
    except (AttributeError, ValueError) as exc:
        raise SchemaVersionError(f"Malformed {kind} version {version!r}") from exc
    if len(got_parts) != 3 or len(exp_parts) != 3:
        raise SchemaVersionError(
            f"Malformed {kind} version {version!r}; expected MAJOR.MINOR.PATCH"
        )
    if got_parts[0] != exp_parts[0]:
        raise SchemaVersionError(
            f"Incompatible {kind} major version {version!r} (expected {expected!r})"
        )


def validate_1d_float64(values: Any, name: str) -> NDArray[np.float64]:
    """Validate a non-empty, finite 1D array and coerce to float64."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be 1D with shape (N,), got shape {arr.shape}")
    if arr.size == 0:
        raise ValidationError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} contains NaN or Inf values")
    return arr


def validate_coordinates(
    x_m: Any,
    y_m: Any,
    t_s: Any,
    domain: DomainSpec | None = None,
    *,
    allow_out_of_domain: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate pointwise coordinate vectors (x_m, y_m, t_s) of matching shape (N,)."""
    x = validate_1d_float64(x_m, "x_m")
    y = validate_1d_float64(y_m, "y_m")
    t = validate_1d_float64(t_s, "t_s")
    if not (x.shape == y.shape == t.shape):
        raise ValidationError(
            f"Coordinate shapes must match: x={x.shape}, y={y.shape}, t={t.shape}"
        )
    if domain is not None and not allow_out_of_domain:
        if np.any((x < domain.x_min_m) | (x > domain.x_max_m)):
            raise ValidationError(f"x_m must lie within [{domain.x_min_m}, {domain.x_max_m}] m")
        if np.any((y < domain.y_min_m) | (y > domain.y_max_m)):
            raise ValidationError(f"y_m must lie within [{domain.y_min_m}, {domain.y_max_m}] m")
        if np.any((t < 0.0) | (t > domain.t_max_s)):
            raise ValidationError(f"t_s must lie within [0, {domain.t_max_s}] s")
    return x, y, t


def _validate_grid_axis(values: Any, name: str, upper_bound: float) -> NDArray[np.float64]:
    arr = validate_1d_float64(values, name)
    if arr.size < 2:
        raise ValidationError(f"{name} grid axis must contain at least 2 points")
    if np.any(np.diff(arr) <= 0.0):
        raise ValidationError(f"{name} grid axis must be strictly increasing")
    if arr[0] < 0.0 or arr[-1] > upper_bound:
        raise ValidationError(f"{name} grid axis must lie within [0, {upper_bound}]")
    return arr


@dataclass(frozen=True)
class ModelMetadata:
    """Provenance and runtime metadata attached to every model prediction."""

    model_name: str
    model_version: str
    model_type: str
    is_dummy: bool
    schema_version: str = INTERFACE_SCHEMA_VERSION
    device: str = "cpu"
    dtype: str = "float64"
    seed: int | None = None
    git_hash: str | None = None
    training_domain: dict[str, tuple[float, float]] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to a JSON-serializable dictionary."""
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "model_type": self.model_type,
            "is_dummy": self.is_dummy,
            "schema_version": self.schema_version,
            "device": self.device,
            "dtype": self.dtype,
            "seed": self.seed,
            "git_hash": self.git_hash,
            "training_domain": {k: list(v) for k, v in self.training_domain.items()},
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelMetadata:
        """Reconstruct ModelMetadata from a mapping and check schema compatibility."""
        schema_version = str(data.get("schema_version", INTERFACE_SCHEMA_VERSION))
        check_schema_compatibility(schema_version, INTERFACE_SCHEMA_VERSION, kind="interface")
        raw_domain = data.get("training_domain", {})
        parsed_domain = {str(k): (float(v[0]), float(v[1])) for k, v in raw_domain.items()}
        return cls(
            model_name=str(data["model_name"]),
            model_version=str(data["model_version"]),
            model_type=str(data["model_type"]),
            is_dummy=bool(data["is_dummy"]),
            schema_version=schema_version,
            device=str(data.get("device", "cpu")),
            dtype=str(data.get("dtype", "float64")),
            seed=data.get("seed"),
            git_hash=data.get("git_hash"),
            training_domain=parsed_domain,
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class TrainingConfig:
    """Serializable training configuration for neural baseline and PINN models."""

    seed: int = 42
    epochs_adam: int = 1000
    epochs_lbfgs: int = 0
    learning_rate: float = 1e-3
    hidden_layers: tuple[int, ...] = (64, 64, 64, 64)
    activation: str = "tanh"
    loss_weights: dict[str, float] = field(
        default_factory=lambda: {"data": 1.0, "physics": 1.0, "boundary": 1.0, "initial": 1.0}
    )
    collocation_points: int = 4096
    dtype: str = "float32"
    device: str = "cpu"
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.epochs_adam < 0 or self.epochs_lbfgs < 0:
            raise ConfigurationError("Epoch counts must be non-negative")
        if self.learning_rate <= 0.0:
            raise ConfigurationError("learning_rate must be positive")
        if not self.hidden_layers or any(width <= 0 for width in self.hidden_layers):
            raise ConfigurationError("hidden_layers must be non-empty positive integers")
        if self.dtype not in {"float32", "float64"}:
            raise ConfigurationError(f"Unsupported dtype {self.dtype!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize training configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["hidden_layers"] = list(self.hidden_layers)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingConfig:
        """Reconstruct TrainingConfig from a dictionary."""
        try:
            return cls(
                seed=int(data["seed"]),
                epochs_adam=int(data["epochs_adam"]),
                epochs_lbfgs=int(data.get("epochs_lbfgs", 0)),
                learning_rate=float(data["learning_rate"]),
                hidden_layers=tuple(int(w) for w in data["hidden_layers"]),
                activation=str(data["activation"]),
                loss_weights={str(k): float(v) for k, v in data["loss_weights"].items()},
                collocation_points=int(data["collocation_points"]),
                dtype=str(data.get("dtype", "float32")),
                device=str(data.get("device", "cpu")),
                extras=dict(data.get("extras", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Malformed TrainingConfig: {exc}") from exc


@dataclass(frozen=True)
class PredictionRequest:
    """Validated pointwise prediction request in SI units."""

    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    t_s: NDArray[np.float64]
    conditions: ThermalConditions
    material: MaterialProperties
    return_gradients: bool = True
    return_spread: bool = False

    def __post_init__(self) -> None:
        x, y, t = validate_coordinates(self.x_m, self.y_m, self.t_s, self.conditions.domain)
        object.__setattr__(self, "x_m", x)
        object.__setattr__(self, "y_m", y)
        object.__setattr__(self, "t_s", t)


@dataclass(frozen=True)
class PredictionResult:
    """Pointwise prediction output in SI units with shape (N,)."""

    temperature_K: NDArray[np.float64]
    dT_dx_K_per_m: NDArray[np.float64] | None
    dT_dy_K_per_m: NDArray[np.float64] | None
    dT_dt_K_per_s: NDArray[np.float64] | None
    ensemble_spread_K: NDArray[np.float64] | None
    metadata: ModelMetadata
    units: dict[str, str] = field(
        default_factory=lambda: {
            "temperature_K": UNITS["temperature"],
            "dT_dx_K_per_m": UNITS["temperature_gradient"],
            "dT_dy_K_per_m": UNITS["temperature_gradient"],
            "dT_dt_K_per_s": UNITS["temperature_rate"],
            "ensemble_spread_K": UNITS["temperature"],
        }
    )
    schema_version: str = INTERFACE_SCHEMA_VERSION


@dataclass(frozen=True)
class FieldGridSpec:
    """Structured Cartesian grid in SI units for full-field predictions."""

    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    t_s: NDArray[np.float64]
    domain: DomainSpec = field(default_factory=DomainSpec)

    def __post_init__(self) -> None:
        x = _validate_grid_axis(self.x_m, "x_m", self.domain.Lx_m)
        y = _validate_grid_axis(self.y_m, "y_m", self.domain.Ly_m)
        t = _validate_grid_axis(self.t_s, "t_s", self.domain.t_max_s)
        object.__setattr__(self, "x_m", x)
        object.__setattr__(self, "y_m", y)
        object.__setattr__(self, "t_s", t)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Canonical 3D field tensor shape (Nt, Ny, Nx)."""
        return (int(self.t_s.size), int(self.y_m.size), int(self.x_m.size))


@dataclass(frozen=True)
class FieldPredictionResult:
    """Structured grid temperature prediction with shape (Nt, Ny, Nx) in SI units."""

    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    t_s: NDArray[np.float64]
    temperature_K: NDArray[np.float64]
    dT_dx_K_per_m: NDArray[np.float64] | None
    dT_dy_K_per_m: NDArray[np.float64] | None
    dT_dt_K_per_s: NDArray[np.float64] | None
    ensemble_spread_K: NDArray[np.float64] | None
    metadata: ModelMetadata
    units: dict[str, str] = field(
        default_factory=lambda: {
            "x_m": UNITS["length"],
            "y_m": UNITS["length"],
            "t_s": UNITS["time"],
            "temperature_K": UNITS["temperature"],
            "dT_dx_K_per_m": UNITS["temperature_gradient"],
            "dT_dy_K_per_m": UNITS["temperature_gradient"],
            "dT_dt_K_per_s": UNITS["temperature_rate"],
            "ensemble_spread_K": UNITS["temperature"],
        }
    )
    schema_version: str = INTERFACE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        expected = (int(self.t_s.size), int(self.y_m.size), int(self.x_m.size))
        if self.temperature_K.shape != expected:
            raise ValidationError(
                f"temperature_K must have shape {expected}, got {self.temperature_K.shape}"
            )


@dataclass(frozen=True)
class PDEResidualResult:
    """Dimensional and dimensionless PDE residuals at N evaluation points."""

    residual_K_per_s: NDArray[np.float64]
    residual_scaled: NDArray[np.float64]
    l2_norm_scaled: float
    max_abs_scaled: float
    units: dict[str, str] = field(
        default_factory=lambda: {
            "residual_K_per_s": UNITS["temperature_rate"],
            "residual_scaled": UNITS["dimensionless"],
        }
    )
    schema_version: str = INTERFACE_SCHEMA_VERSION


@dataclass(frozen=True)
class TrainableParameterInfo:
    """Descriptor for an inverse or physical trainable model parameter."""

    name: str
    value_si: float
    unit: str
    lower_bound: float | None = None
    upper_bound: float | None = None
    requires_grad: bool = True


@dataclass(frozen=True)
class ReliabilityAssessment:
    """Uncertainty, diagnostic flags, and out-of-training-range checks."""

    uncertainty_K: NDArray[np.float64]
    reliability_flags: dict[str, NDArray[np.bool_]]
    is_reliable: NDArray[np.bool_]
    diagnostics: dict[str, Any]
    metadata: ModelMetadata
    units: dict[str, str] = field(default_factory=lambda: {"uncertainty_K": UNITS["temperature"]})
    schema_version: str = INTERFACE_SCHEMA_VERSION


@dataclass(frozen=True)
class ObservationBatch:
    """Sparse sensor observations in SI units for inverse parameter estimation."""

    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    t_s: NDArray[np.float64]
    temperature_K: NDArray[np.float64]
    conditions: ThermalConditions
    known_material: MaterialProperties | None = None
    noise_std_K: float | NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        x, y, t = validate_coordinates(self.x_m, self.y_m, self.t_s, self.conditions.domain)
        temp = validate_1d_float64(self.temperature_K, "temperature_K")
        if temp.shape != x.shape:
            raise ValidationError(
                f"temperature_K shape {temp.shape} must match coordinates shape {x.shape}"
            )
        if np.any(temp <= 0.0):
            raise ValidationError("temperature_K observations must be strictly positive in Kelvin")
        object.__setattr__(self, "x_m", x)
        object.__setattr__(self, "y_m", y)
        object.__setattr__(self, "t_s", t)
        object.__setattr__(self, "temperature_K", temp)


@dataclass(frozen=True)
class ParameterEstimateResult:
    """Inverse parameter estimates, uncertainties, sensitivity, and identifiability warnings."""

    estimates: dict[str, float]
    uncertainties: dict[str, float]
    units: dict[str, str]
    sensitivity: dict[str, Any]
    identifiability_warnings: list[str]
    converged: bool
    metadata: ModelMetadata
    schema_version: str = INTERFACE_SCHEMA_VERSION


@dataclass(frozen=True)
class ThermalThresholds:
    """Configurable illustrative thresholds for diagnostic thermal analysis (not safety limits)."""

    max_temperature_K: float = 1100.0
    max_gradient_K_per_m: float = 50_000.0
    max_deviation_K: float = 100.0
    max_uncertainty_K: float = 25.0
    is_illustrative: bool = True

    def __post_init__(self) -> None:
        if not self.is_illustrative:
            raise ValidationError("Phase 1 thresholds must remain labeled is_illustrative=True")


@dataclass(frozen=True)
class ThermalAnalysisResult:
    """Thermal gradient, hotspot, and four-flag diagnostic summary of a temperature field."""

    max_temperature_K: float
    min_temperature_K: float
    max_gradient_K_per_m: float
    hotspot_coordinates_m: tuple[float, float, float]
    max_gradient_coordinates_m: tuple[float, float, float]
    spatial_variation_K: NDArray[np.float64]
    severity: str
    flags: dict[str, bool]
    thresholds_used: ThermalThresholds
    metadata: ModelMetadata
    units: dict[str, str] = field(
        default_factory=lambda: {
            "max_temperature_K": UNITS["temperature"],
            "min_temperature_K": UNITS["temperature"],
            "max_gradient_K_per_m": UNITS["temperature_gradient"],
            "hotspot_coordinates_m": "(m, m, s)",
            "spatial_variation_K": UNITS["temperature"],
        }
    )
    schema_version: str = INTERFACE_SCHEMA_VERSION


@dataclass(frozen=True)
class CheckpointPayload:
    """Versioned checkpoint payload for saving and resuming trained or dummy models."""

    format_version: str
    schema_version: str
    model_metadata: ModelMetadata
    training_config: TrainingConfig
    reference_scales: ReferenceScales
    material: MaterialProperties
    conditions: ThermalConditions
    model_state_dict: dict[str, Any]
    extra_state: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class PDEResidualModel(Protocol):
    """Protocol for models capable of evaluating dimensional and scaled PDE residuals."""

    def compute_pde_residual(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: ThermalConditions,
        material: MaterialProperties,
    ) -> PDEResidualResult:
        """Evaluate PDE residual at (x_m, y_m, t_s) in both K/s and dimensionless units."""


@runtime_checkable
class TrainableThermalModel(Protocol):
    """Protocol for models exposing trainable parameters and serializable state."""

    def trainable_parameters(self) -> Sequence[TrainableParameterInfo]:
        """Return descriptors of trainable physical or network parameters."""

    def get_state_dict(self) -> dict[str, Any]:
        """Return serializable state dictionary."""

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore model state from a state dictionary."""


@runtime_checkable
class ScientificEngine(PDEResidualModel, TrainableThermalModel, Protocol):
    """Unified Person 1 scientific engine contract for Persons 2, 3, and 4."""

    def predict(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: ThermalConditions,
        material: MaterialProperties,
        *,
        return_gradients: bool = True,
        return_spread: bool = False,
    ) -> PredictionResult:
        """Predict temperature and optional gradients/spread at pointwise SI coordinates."""

    def predict_field(
        self,
        grid: FieldGridSpec,
        conditions: ThermalConditions,
        material: MaterialProperties,
        *,
        return_gradients: bool = True,
        return_spread: bool = False,
    ) -> FieldPredictionResult:
        """Predict temperature field over a structured (Nt, Ny, Nx) SI grid."""

    def assess_reliability(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: ThermalConditions,
        material: MaterialProperties,
    ) -> ReliabilityAssessment:
        """Assess prediction uncertainty, out-of-range conditions, and reliability flags."""

    def estimate_parameters(
        self,
        observations: ObservationBatch,
        *,
        estimate_alpha: bool = True,
        estimate_h: bool = False,
    ) -> ParameterEstimateResult:
        """Estimate unknown thermal parameters with sensitivity and identifiability warnings."""

    def analyze_thermal(
        self,
        field: FieldPredictionResult,
        *,
        reference_field: FieldPredictionResult | None = None,
        thresholds: ThermalThresholds | None = None,
    ) -> ThermalAnalysisResult:
        """Compute gradients, hotspot coordinates, and four separate diagnostic flags."""
