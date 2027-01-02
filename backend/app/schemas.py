"""Pydantic request and response schemas aligned with AeroTwin scientific contracts."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _reject_bool_scalar(value: Any, field_name: str) -> Any:
    """Reject boolean values before float coercion."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not boolean")
    return value


def _reject_bool_sequence(values: Any, field_name: str) -> Any:
    """Reject boolean entries in a list before float coercion."""
    if isinstance(values, list) and any(isinstance(item, bool) for item in values):
        raise ValueError(f"{field_name} values must be numeric, not boolean")
    return values


def _check_finite_float(value: float, field_name: str) -> float:
    """Reject NaN or Inf floating-point values."""
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    return value


def _validate_grid_axis_values(values: list[float], axis_name: str) -> list[float]:
    """Ensure a coordinate axis has at least 2 finite, strictly increasing values."""
    if len(values) < 2:
        raise ValueError(f"{axis_name} must contain at least 2 grid points")
    for val in values:
        if not math.isfinite(val):
            raise ValueError(f"{axis_name} must contain only finite numbers")
    for prev, curr in zip(values, values[1:], strict=False):
        if curr <= prev:
            raise ValueError(f"{axis_name} must be strictly increasing")
    return values


class HealthResponse(BaseModel):
    """Health check response describing the active scientific engine."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    model_name: str
    model_version: str
    model_type: str
    is_dummy: bool
    schema_version: str
    export_format_version: str


class MaterialPropertiesRequest(BaseModel):
    """Optional material property overrides in SI units matching MaterialProperties."""

    model_config = ConfigDict(extra="forbid")

    k_W_per_mK: float = Field(..., gt=0.0, description="Thermal conductivity in W/(m*K)")
    rho_kg_per_m3: float = Field(..., gt=0.0, description="Density in kg/m^3")
    cp_J_per_kgK: float = Field(..., gt=0.0, description="Specific heat capacity in J/(kg*K)")

    @field_validator("k_W_per_mK", "rho_kg_per_m3", "cp_J_per_kgK", mode="before")
    @classmethod
    def reject_bool(cls, value: Any) -> Any:
        """Reject boolean values before float coercion."""
        return _reject_bool_scalar(value, "Material property values")

    @field_validator("k_W_per_mK", "rho_kg_per_m3", "cp_J_per_kgK")
    @classmethod
    def check_finite(cls, value: float) -> float:
        """Reject non-finite floating-point values."""
        return _check_finite_float(value, "Material property values")


class _StructuredGridAxesMixin(BaseModel):
    """Shared strictly increasing SI grid axis fields and validation."""

    model_config = ConfigDict(extra="forbid")

    x_m: list[float] = Field(..., min_length=2, description="Strictly increasing x-axis in m")
    y_m: list[float] = Field(..., min_length=2, description="Strictly increasing y-axis in m")
    t_s: list[float] = Field(..., min_length=2, description="Strictly increasing time axis in s")

    @field_validator("x_m", "y_m", "t_s", mode="before")
    @classmethod
    def reject_bool_items(cls, values: Any) -> Any:
        """Reject boolean coordinate entries before float coercion."""
        return _reject_bool_sequence(values, "Coordinate")

    @field_validator("x_m")
    @classmethod
    def validate_x_m(cls, values: list[float]) -> list[float]:
        """Validate x_m grid axis ordering and finiteness."""
        return _validate_grid_axis_values(values, "x_m")

    @field_validator("y_m")
    @classmethod
    def validate_y_m(cls, values: list[float]) -> list[float]:
        """Validate y_m grid axis ordering and finiteness."""
        return _validate_grid_axis_values(values, "y_m")

    @field_validator("t_s")
    @classmethod
    def validate_t_s(cls, values: list[float]) -> list[float]:
        """Validate t_s grid axis ordering and finiteness."""
        return _validate_grid_axis_values(values, "t_s")


class FieldPredictionRequest(_StructuredGridAxesMixin):
    """Request payload for structured 2D transient field prediction in SI units."""

    return_gradients: bool = Field(
        default=True,
        description="Include dT_dx_K_per_m, dT_dy_K_per_m, and dT_dt_K_per_s in response",
    )
    return_spread: bool = Field(
        default=False,
        description="Include ensemble_spread_K in response",
    )
    material: MaterialPropertiesRequest | None = Field(
        default=None,
        description="Optional SI material property overrides; uses default config when omitted",
    )
    persist: bool = Field(
        default=False,
        description="Persist run metadata and SI temperature summary to SQLite",
    )
    label: str | None = Field(
        default=None,
        max_length=128,
        description="Optional human-readable label for a persisted prediction run",
    )


class FieldAxesResponse(BaseModel):
    """Structured grid axes in SI units."""

    model_config = ConfigDict(extra="forbid")

    t_s: list[float]
    y_m: list[float]
    x_m: list[float]


class FieldDataResponse(BaseModel):
    """3D field arrays ordered as (Nt, Ny, Nx) in SI units."""

    model_config = ConfigDict(extra="forbid")

    temperature_K: list[list[list[float]]]
    dT_dx_K_per_m: list[list[list[float]]] | None = None
    dT_dy_K_per_m: list[list[list[float]]] | None = None
    dT_dt_K_per_s: list[list[list[float]]] | None = None
    ensemble_spread_K: list[list[list[float]]] | None = None


class ModelMetadataResponse(BaseModel):
    """Model provenance metadata matching ModelMetadata.to_dict()."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_version: str
    model_type: str
    is_dummy: bool
    schema_version: str
    device: str
    dtype: str
    seed: int | None = None
    git_hash: str | None = None
    training_domain: dict[str, list[float]] = Field(default_factory=dict)
    notes: str = ""


class FieldPredictionResponse(BaseModel):
    """Versioned field prediction payload matching export_temperature_field_dict()."""

    model_config = ConfigDict(extra="forbid")

    export_format_version: str
    schema_version: str
    layout: Literal["Nt_Ny_Nx"]
    shape: list[int]
    axes: FieldAxesResponse
    fields: FieldDataResponse
    units: dict[str, str]
    metadata: ModelMetadataResponse
    run_id: int | None = None


class ErrorResponse(BaseModel):
    """Standard JSON error envelope for HTTP error responses."""

    model_config = ConfigDict(extra="forbid")

    detail: str
    error_type: str


class _PointCoordinateVectorsMixin(BaseModel):
    """Shared pointwise SI coordinate vectors and length/finiteness validation."""

    model_config = ConfigDict(extra="forbid")

    x_m: list[float] = Field(..., min_length=1, description="Spatial x coordinates in m")
    y_m: list[float] = Field(..., min_length=1, description="Spatial y coordinates in m")
    t_s: list[float] = Field(..., min_length=1, description="Time coordinates in s")

    @field_validator("x_m", "y_m", "t_s", mode="before")
    @classmethod
    def reject_bool_items(cls, values: Any) -> Any:
        """Reject boolean coordinate entries before float coercion."""
        return _reject_bool_sequence(values, "Coordinate")

    @field_validator("x_m", "y_m", "t_s")
    @classmethod
    def check_finite_items(cls, values: list[float]) -> list[float]:
        """Reject NaN or Inf values in coordinate vectors."""
        return [_check_finite_float(val, "Coordinate") for val in values]

    @model_validator(mode="after")
    def validate_matching_lengths(self) -> _PointCoordinateVectorsMixin:
        """Require x_m, y_m, and t_s to have identical lengths."""
        if not (len(self.x_m) == len(self.y_m) == len(self.t_s)):
            raise ValueError(
                f"Coordinate vectors must have matching lengths: "
                f"x_m={len(self.x_m)}, y_m={len(self.y_m)}, t_s={len(self.t_s)}"
            )
        return self


class PointPredictionRequest(_PointCoordinateVectorsMixin):
    """Request payload for pointwise 2D transient thermal prediction in SI units."""

    return_gradients: bool = Field(
        default=True,
        description="Include dT_dx_K_per_m, dT_dy_K_per_m, and dT_dt_K_per_s in response",
    )
    return_spread: bool = Field(
        default=False,
        description="Include ensemble_spread_K in response",
    )
    material: MaterialPropertiesRequest | None = Field(
        default=None,
        description="Optional SI material property overrides; uses default config when omitted",
    )
    persist: bool = Field(
        default=False,
        description="Persist run metadata and SI temperature summary to SQLite",
    )
    label: str | None = Field(
        default=None,
        max_length=128,
        description="Optional human-readable label for a persisted prediction run",
    )


class PointPredictionResponse(BaseModel):
    """Pointwise prediction response aligned with PredictionResult in SI units."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    count: int
    temperature_K: list[float]
    dT_dx_K_per_m: list[float] | None = None
    dT_dy_K_per_m: list[float] | None = None
    dT_dt_K_per_s: list[float] | None = None
    ensemble_spread_K: list[float] | None = None
    units: dict[str, str]
    metadata: ModelMetadataResponse
    run_id: int | None = None


class SensorObservationRecord(BaseModel):
    """Single sparse sensor observation record in SI units."""

    model_config = ConfigDict(extra="forbid")

    x_m: float = Field(..., description="Spatial x coordinate in m")
    y_m: float = Field(..., description="Spatial y coordinate in m")
    t_s: float = Field(..., description="Time coordinate in s")
    temperature_K: float = Field(..., gt=0.0, description="Observed temperature in K")
    noise_std_K: float | None = Field(
        default=None, ge=0.0, description="Optional observation noise std dev in K"
    )

    @field_validator("x_m", "y_m", "t_s", "temperature_K", "noise_std_K", mode="before")
    @classmethod
    def reject_bool(cls, value: Any) -> Any:
        """Reject boolean values before float coercion."""
        return _reject_bool_scalar(value, "Sensor observation fields")

    @field_validator("x_m", "y_m", "t_s", "temperature_K", "noise_std_K")
    @classmethod
    def check_finite(cls, value: float | None) -> float | None:
        """Reject non-finite floating-point values."""
        if value is not None:
            _check_finite_float(value, "Sensor observation fields")
        return value


class SensorJsonIngestionRequest(BaseModel):
    """JSON sensor ingestion request supporting record-list or columnar SI payloads."""

    model_config = ConfigDict(extra="forbid")

    observations: list[SensorObservationRecord] | None = Field(
        default=None,
        min_length=1,
        description="List of sensor observation records in SI units",
    )
    x_m: list[float] | None = Field(default=None, min_length=1, description="x coordinates in m")
    y_m: list[float] | None = Field(default=None, min_length=1, description="y coordinates in m")
    t_s: list[float] | None = Field(default=None, min_length=1, description="time values in s")
    temperature_K: list[float] | None = Field(
        default=None, min_length=1, description="temperatures in K"
    )
    noise_std_K: float | list[float] | None = Field(
        default=None, description="Optional scalar or per-observation noise std dev in K"
    )
    material: MaterialPropertiesRequest | None = Field(
        default=None,
        description="Optional known SI material properties for the observation batch",
    )
    persist: bool = Field(
        default=True,
        description="Persist validated observations into the SQLite database",
    )
    label: str | None = Field(
        default=None,
        max_length=128,
        description="Optional human-readable label for the persisted observation batch",
    )

    @field_validator("x_m", "y_m", "t_s", "temperature_K", mode="before")
    @classmethod
    def reject_bool_columns(cls, values: Any) -> Any:
        """Reject boolean values inside columnar coordinate or temperature lists."""
        return _reject_bool_sequence(values, "Sensor column")

    @field_validator("noise_std_K", mode="before")
    @classmethod
    def reject_bool_noise(cls, value: Any) -> Any:
        """Reject boolean noise values before float coercion."""
        if isinstance(value, list):
            return _reject_bool_sequence(value, "noise_std_K")
        return _reject_bool_scalar(value, "noise_std_K")

    @model_validator(mode="after")
    def validate_layout(self) -> SensorJsonIngestionRequest:
        """Require either 'observations' or all four columnar SI arrays, not both."""
        column_names = ("x_m", "y_m", "t_s", "temperature_K")
        present_cols = [name for name in column_names if getattr(self, name) is not None]
        if self.observations is not None:
            if present_cols:
                raise ValueError("Provide either 'observations' or columnar arrays, not both")
            return self
        if len(present_cols) != len(column_names):
            missing = [name for name in column_names if name not in present_cols]
            raise ValueError(f"Provide 'observations' or all columnar fields (missing: {missing})")
        return self


class SensorCsvIngestionRequest(BaseModel):
    """CSV sensor ingestion request payload."""

    model_config = ConfigDict(extra="forbid")

    csv_content: str = Field(
        ...,
        min_length=1,
        description="CSV text with x_m, y_m, t_s, temperature_K columns (and optional noise_std_K)",
    )
    noise_std_K: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional fallback scalar noise std dev in K when no CSV column is present",
    )
    material: MaterialPropertiesRequest | None = Field(
        default=None,
        description="Optional known SI material properties for the observation batch",
    )
    persist: bool = Field(
        default=True,
        description="Persist validated observations into the SQLite database",
    )
    label: str | None = Field(
        default=None,
        max_length=128,
        description="Optional human-readable label for the persisted observation batch",
    )

    @field_validator("noise_std_K", mode="before")
    @classmethod
    def reject_bool_noise(cls, value: Any) -> Any:
        """Reject boolean noise_std_K values."""
        return _reject_bool_scalar(value, "noise_std_K")

    @field_validator("noise_std_K")
    @classmethod
    def check_finite_noise(cls, value: float | None) -> float | None:
        """Reject non-finite noise_std_K values."""
        if value is not None:
            _check_finite_float(value, "noise_std_K")
        return value


class SensorBatchSummaryResponse(BaseModel):
    """Summary bounds and metadata for a validated ObservationBatch."""

    model_config = ConfigDict(extra="forbid")

    observation_count: int
    x_range_m: list[float]
    y_range_m: list[float]
    t_range_s: list[float]
    temperature_range_K: list[float]
    has_noise_std: bool


class SensorIngestionResponse(BaseModel):
    """Validated sensor ingestion payload aligned with ObservationBatch and SI units."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    source_format: Literal["csv", "json"]
    batch_id: int | None = None
    label: str | None = None
    created_at: str | None = None
    observation_count: int
    summary: SensorBatchSummaryResponse
    observations: dict[str, list[float]]
    units: dict[str, str]


class SensorBatchListItemResponse(BaseModel):
    """Metadata summary for a persisted sensor observation batch."""

    model_config = ConfigDict(extra="forbid")

    batch_id: int
    source_format: Literal["csv", "json"]
    label: str | None = None
    case_name: str
    observation_count: int
    created_at: str


class SensorBatchListResponse(BaseModel):
    """Paginated list of persisted sensor observation batches."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    batches: list[SensorBatchListItemResponse]


class SensorBatchDeleteResponse(BaseModel):
    """Confirmation payload after deleting a persisted sensor observation batch."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    deleted: bool
    batch_id: int


class ThermalThresholdsRequest(BaseModel):
    """Configurable illustrative thresholds for diagnostic thermal analysis."""

    model_config = ConfigDict(extra="forbid")

    max_temperature_K: float = Field(default=1100.0, gt=0.0, description="Max temperature in K")
    max_gradient_K_per_m: float = Field(
        default=50_000.0, gt=0.0, description="Max thermal gradient magnitude in K/m"
    )
    max_deviation_K: float = Field(default=100.0, gt=0.0, description="Max deviation in K")
    max_uncertainty_K: float = Field(default=25.0, gt=0.0, description="Max uncertainty in K")
    is_illustrative: bool = Field(
        default=True,
        description="Must remain True for illustrative Phase 1 diagnostics",
    )

    @field_validator(
        "max_temperature_K",
        "max_gradient_K_per_m",
        "max_deviation_K",
        "max_uncertainty_K",
        mode="before",
    )
    @classmethod
    def reject_bool(cls, value: Any) -> Any:
        """Reject boolean threshold values before float coercion."""
        return _reject_bool_scalar(value, "Thermal threshold values")

    @field_validator(
        "max_temperature_K",
        "max_gradient_K_per_m",
        "max_deviation_K",
        "max_uncertainty_K",
    )
    @classmethod
    def check_finite(cls, value: float) -> float:
        """Reject NaN or Inf threshold values."""
        return _check_finite_float(value, "Thermal threshold values")


class ThermalAnalysisRequest(_StructuredGridAxesMixin):
    """Request payload for thermal gradient, hotspot, and diagnostic flag analysis."""

    return_spread: bool = Field(
        default=True,
        description="Include model spread for high_uncertainty diagnostic evaluation",
    )
    material: MaterialPropertiesRequest | None = Field(
        default=None,
        description="Optional SI material property overrides; uses default config when omitted",
    )
    thresholds: ThermalThresholdsRequest | None = Field(
        default=None,
        description="Optional illustrative diagnostic thresholds",
    )


class ThermalThresholdsResponse(BaseModel):
    """Serialized illustrative thresholds applied during thermal analysis."""

    model_config = ConfigDict(extra="forbid")

    max_temperature_K: float
    max_gradient_K_per_m: float
    max_deviation_K: float
    max_uncertainty_K: float
    is_illustrative: bool


class ThermalFlagsResponse(BaseModel):
    """Four separate illustrative diagnostic flags from analyze_thermal()."""

    model_config = ConfigDict(extra="forbid")

    high_temperature: bool
    high_gradient: bool
    reference_deviation: bool
    high_uncertainty: bool


class ThermalAnalysisResponse(BaseModel):
    """Thermal gradient, hotspot, and diagnostic summary response in SI units."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    t_s: list[float]
    max_temperature_K: float
    min_temperature_K: float
    max_gradient_K_per_m: float
    hotspot_coordinates_m: list[float]
    max_gradient_coordinates_m: list[float]
    spatial_variation_K: list[float]
    severity: Literal["nominal", "elevated", "high", "critical"]
    flags: ThermalFlagsResponse
    thresholds_used: ThermalThresholdsResponse
    units: dict[str, str]
    metadata: ModelMetadataResponse


class ReliabilityAssessmentRequest(_PointCoordinateVectorsMixin):
    """Request payload for pointwise uncertainty and out-of-range reliability checks."""

    h_scale: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional gas-side convection scaling override (dimensionless)",
    )
    material: MaterialPropertiesRequest | None = Field(
        default=None,
        description="Optional SI material property overrides; uses default config when omitted",
    )

    @field_validator("h_scale", mode="before")
    @classmethod
    def reject_bool_h_scale(cls, value: Any) -> Any:
        """Reject boolean h_scale values before float coercion."""
        return _reject_bool_scalar(value, "h_scale")

    @field_validator("h_scale")
    @classmethod
    def check_finite_h_scale(cls, value: float | None) -> float | None:
        """Reject NaN or Inf h_scale values."""
        if value is not None:
            _check_finite_float(value, "h_scale")
        return value


class ReliabilityFlagsResponse(BaseModel):
    """Pointwise boolean reliability flags from assess_reliability()."""

    model_config = ConfigDict(extra="forbid")

    out_of_domain: list[bool]
    out_of_training_range: list[bool]
    high_uncertainty: list[bool]
    high_pde_residual: list[bool]


class ReliabilityAssessmentResponse(BaseModel):
    """Pointwise uncertainty and reliability diagnostics response in SI units."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    count: int
    uncertainty_K: list[float]
    is_reliable: list[bool]
    reliability_flags: ReliabilityFlagsResponse
    diagnostics: dict[str, Any]
    units: dict[str, str]
    metadata: ModelMetadataResponse


class MaterialSummaryResponse(BaseModel):
    """Serialized SI material properties stored with a prediction run."""

    model_config = ConfigDict(extra="forbid")

    k_W_per_mK: float
    rho_kg_per_m3: float
    cp_J_per_kgK: float


class PredictionRunSummaryResponse(BaseModel):
    """Persisted prediction run metadata and SI temperature summary."""

    model_config = ConfigDict(extra="forbid")

    run_id: int
    run_type: Literal["field", "pointwise"]
    label: str | None = None
    case_name: str
    model_name: str
    model_version: str
    is_dummy: bool
    material: MaterialSummaryResponse
    h_scale: float
    point_count: int
    min_temperature_K: float
    max_temperature_K: float
    units: dict[str, str]
    created_at: str


class PredictionRunListResponse(BaseModel):
    """Paginated list of persisted thermal prediction runs."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    runs: list[PredictionRunSummaryResponse]


class PredictionRunDeleteResponse(BaseModel):
    """Confirmation payload after deleting a persisted prediction run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    deleted: bool
    run_id: int


class ParameterEstimateRequest(BaseModel):
    """Request payload for inverse parameter estimation on a persisted sensor batch."""

    model_config = ConfigDict(extra="forbid")

    estimate_alpha: bool = Field(
        default=True,
        description="Estimate thermal diffusivity alpha in m^2/s",
    )
    estimate_h: bool = Field(
        default=False,
        description="Estimate outer gas-side convection coefficient h in W/(m^2*K)",
    )
    material: MaterialPropertiesRequest | None = Field(
        default=None,
        description="Optional known SI material properties for the observation batch",
    )

    @model_validator(mode="after")
    def validate_target_parameters(self) -> ParameterEstimateRequest:
        """Require at least one target parameter to be enabled for estimation."""
        if not self.estimate_alpha and not self.estimate_h:
            raise ValueError("At least one of estimate_alpha or estimate_h must be True")
        return self


class ParameterEstimateResponse(BaseModel):
    """Inverse parameter estimates, uncertainties, and identifiability warnings in SI units."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    batch_id: int
    estimates: dict[str, float]
    uncertainties: dict[str, float | None]
    units: dict[str, str]
    sensitivity: dict[str, Any]
    identifiability_warnings: list[str]
    converged: bool
    metadata: ModelMetadataResponse
