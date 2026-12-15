"""Pydantic request and response schemas aligned with AeroTwin scientific contracts."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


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
        if isinstance(value, bool):
            raise ValueError("Material property values must be numeric, not boolean")
        return value

    @field_validator("k_W_per_mK", "rho_kg_per_m3", "cp_J_per_kgK")
    @classmethod
    def check_finite(cls, value: float) -> float:
        """Reject non-finite floating-point values."""
        if not math.isfinite(value):
            raise ValueError("Material property values must be finite")
        return value


class FieldPredictionRequest(BaseModel):
    """Request payload for structured 2D transient field prediction in SI units."""

    model_config = ConfigDict(extra="forbid")

    x_m: list[float] = Field(..., min_length=2, description="Strictly increasing x-axis in m")
    y_m: list[float] = Field(..., min_length=2, description="Strictly increasing y-axis in m")
    t_s: list[float] = Field(..., min_length=2, description="Strictly increasing time axis in s")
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

    @field_validator("x_m", "y_m", "t_s", mode="before")
    @classmethod
    def reject_bool_items(cls, values: Any) -> Any:
        """Reject boolean coordinate entries before float coercion."""
        if isinstance(values, list) and any(isinstance(item, bool) for item in values):
            raise ValueError("Coordinate values must be numeric, not boolean")
        return values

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


class ErrorResponse(BaseModel):
    """Standard JSON error envelope for HTTP error responses."""

    model_config = ConfigDict(extra="forbid")

    detail: str
    error_type: str
