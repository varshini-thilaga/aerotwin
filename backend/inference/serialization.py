"""Versioned export format and checkpoint/configuration serialization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from backend.inference.contracts import (
    CHECKPOINT_FORMAT_VERSION,
    EXPORT_FORMAT_VERSION,
    INTERFACE_SCHEMA_VERSION,
    CheckpointPayload,
    FieldPredictionResult,
    ModelMetadata,
    TrainingConfig,
    check_schema_compatibility,
)
from backend.inference.errors import ConfigurationError, ValidationError
from backend.physics.types import (
    BoundaryConditionType,
    BoundarySpec,
    DomainSpec,
    MaterialProperties,
    ReferenceScales,
    ThermalConditions,
)


def export_temperature_field_dict(field: FieldPredictionResult) -> dict[str, Any]:
    """Serialize a FieldPredictionResult into a versioned, JSON-compatible dictionary."""
    check_schema_compatibility(field.schema_version, INTERFACE_SCHEMA_VERSION, kind="interface")
    fields_payload: dict[str, Any] = {
        "temperature_K": field.temperature_K.tolist(),
    }
    if field.dT_dx_K_per_m is not None:
        fields_payload["dT_dx_K_per_m"] = field.dT_dx_K_per_m.tolist()
    if field.dT_dy_K_per_m is not None:
        fields_payload["dT_dy_K_per_m"] = field.dT_dy_K_per_m.tolist()
    if field.dT_dt_K_per_s is not None:
        fields_payload["dT_dt_K_per_s"] = field.dT_dt_K_per_s.tolist()
    if field.ensemble_spread_K is not None:
        fields_payload["ensemble_spread_K"] = field.ensemble_spread_K.tolist()

    return {
        "export_format_version": EXPORT_FORMAT_VERSION,
        "schema_version": field.schema_version,
        "layout": "Nt_Ny_Nx",
        "shape": list(field.temperature_K.shape),
        "axes": {
            "t_s": field.t_s.tolist(),
            "y_m": field.y_m.tolist(),
            "x_m": field.x_m.tolist(),
        },
        "fields": fields_payload,
        "units": dict(field.units),
        "metadata": field.metadata.to_dict(),
    }


def save_temperature_field_json(field: FieldPredictionResult, path: str | Path) -> Path:
    """Write a versioned temperature field export to a JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = export_temperature_field_dict(field)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_temperature_field_json(path: str | Path) -> FieldPredictionResult:
    """Load and validate a versioned temperature field JSON export."""
    in_path = Path(path)
    raw = json.loads(in_path.read_text(encoding="utf-8"))
    check_schema_compatibility(
        str(raw.get("export_format_version", "")),
        EXPORT_FORMAT_VERSION,
        kind="export_format",
    )
    check_schema_compatibility(
        str(raw.get("schema_version", "")),
        INTERFACE_SCHEMA_VERSION,
        kind="interface",
    )
    if raw.get("layout") != "Nt_Ny_Nx":
        raise ValidationError(f"Unsupported field layout {raw.get('layout')!r}")

    axes = raw["axes"]
    fields = raw["fields"]
    x_m = np.asarray(axes["x_m"], dtype=np.float64)
    y_m = np.asarray(axes["y_m"], dtype=np.float64)
    t_s = np.asarray(axes["t_s"], dtype=np.float64)

    def _opt_array(key: str) -> np.ndarray | None:
        return np.asarray(fields[key], dtype=np.float64) if key in fields else None

    return FieldPredictionResult(
        x_m=x_m,
        y_m=y_m,
        t_s=t_s,
        temperature_K=np.asarray(fields["temperature_K"], dtype=np.float64),
        dT_dx_K_per_m=_opt_array("dT_dx_K_per_m"),
        dT_dy_K_per_m=_opt_array("dT_dy_K_per_m"),
        dT_dt_K_per_s=_opt_array("dT_dt_K_per_s"),
        ensemble_spread_K=_opt_array("ensemble_spread_K"),
        metadata=ModelMetadata.from_dict(raw["metadata"]),
        units=dict(raw["units"]),
        schema_version=str(raw["schema_version"]),
    )


def _boundary_from_dict(data: dict[str, Any]) -> BoundarySpec:
    return BoundarySpec(
        bc_type=BoundaryConditionType(data["bc_type"]),
        temperature_K=data.get("temperature_K"),
        q_out_W_per_m2=data.get("q_out_W_per_m2"),
        h_W_per_m2K=data.get("h_W_per_m2K"),
        T_inf_K=data.get("T_inf_K"),
        T_inf_peak_K=data.get("T_inf_peak_K"),
        ramp_time_s=data.get("ramp_time_s"),
        ramp_profile=str(data.get("ramp_profile", "constant")),
    )


def _conditions_from_dict(data: dict[str, Any]) -> ThermalConditions:
    return ThermalConditions(
        case_name=str(data.get("case_name", "loaded_case")),
        is_thermal_shock=bool(data.get("is_thermal_shock", False)),
        initial_temperature_K=float(data["initial_temperature_K"]),
        peak_gas_temperature_K=float(data["peak_gas_temperature_K"]),
        gas_ramp_time_s=float(data["gas_ramp_time_s"]),
        h_scale=float(data["h_scale"]),
        nominal_heat_source_W_per_m3=float(data["nominal_heat_source_W_per_m3"]),
        domain=DomainSpec.from_dict(data["domain"]),
        top_outer=_boundary_from_dict(data["top_outer"]),
        bottom_cooling=_boundary_from_dict(data["bottom_cooling"]),
        left_wall=_boundary_from_dict(data["left_wall"]),
        right_wall=_boundary_from_dict(data["right_wall"]),
    )


def save_checkpoint(payload: CheckpointPayload, path: str | Path) -> Path:
    """Persist a versioned model checkpoint via torch.save."""
    check_schema_compatibility(
        payload.format_version, CHECKPOINT_FORMAT_VERSION, kind="checkpoint_format"
    )
    check_schema_compatibility(payload.schema_version, INTERFACE_SCHEMA_VERSION, kind="interface")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        "format_version": payload.format_version,
        "schema_version": payload.schema_version,
        "model_metadata": payload.model_metadata.to_dict(),
        "training_config": payload.training_config.to_dict(),
        "reference_scales": payload.reference_scales.to_dict(),
        "material": payload.material.to_dict(),
        "conditions": payload.conditions.to_dict(),
        "model_state_dict": payload.model_state_dict,
        "extra_state": payload.extra_state,
    }
    torch.save(serialized, out_path)
    return out_path


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> CheckpointPayload:
    """Load and validate a versioned model checkpoint."""
    in_path = Path(path)
    raw = torch.load(in_path, map_location=map_location, weights_only=False)
    if not isinstance(raw, dict):
        raise ValidationError(f"Checkpoint at {in_path} must deserialize to a mapping")
    format_version = str(raw.get("format_version", ""))
    schema_version = str(raw.get("schema_version", ""))
    check_schema_compatibility(format_version, CHECKPOINT_FORMAT_VERSION, kind="checkpoint_format")
    check_schema_compatibility(schema_version, INTERFACE_SCHEMA_VERSION, kind="interface")

    return CheckpointPayload(
        format_version=format_version,
        schema_version=schema_version,
        model_metadata=ModelMetadata.from_dict(raw["model_metadata"]),
        training_config=TrainingConfig.from_dict(raw["training_config"]),
        reference_scales=ReferenceScales.from_dict(raw["reference_scales"]),
        material=MaterialProperties.from_dict(raw["material"]),
        conditions=_conditions_from_dict(raw["conditions"]),
        model_state_dict=dict(raw["model_state_dict"]),
        extra_state=dict(raw.get("extra_state", {})),
    )


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load a TrainingConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigurationError(f"Training config file not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {cfg_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Training config YAML in {cfg_path} must be a mapping")
    return TrainingConfig.from_dict(raw)
