"""Canonical SI units, domain, material, boundary, and scaling definitions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from backend.inference.errors import ConfigurationError, ValidationError

UNITS: dict[str, str] = {
    "length": "m",
    "time": "s",
    "temperature": "K",
    "temperature_gradient": "K/m",
    "temperature_rate": "K/s",
    "thermal_conductivity": "W/(m*K)",
    "density": "kg/m^3",
    "specific_heat": "J/(kg*K)",
    "thermal_diffusivity": "m^2/s",
    "heat_transfer_coefficient": "W/(m^2*K)",
    "heat_flux": "W/m^2",
    "volumetric_heat_source": "W/m^3",
    "dimensionless": "1",
}


def _require_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    return val


def _require_positive(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val <= 0.0:
        raise ValidationError(f"{name} must be strictly positive, got {val}")
    return val


def _require_non_negative(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val < 0.0:
        raise ValidationError(f"{name} must be non-negative, got {val}")
    return val


class BoundaryConditionType(StrEnum):
    """Supported boundary condition types with outward-normal sign convention."""

    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"
    ROBIN = "robin"


@dataclass(frozen=True)
class DomainSpec:
    """2D spatial bounding box [x_min, x_min + Lx] x [y_min, y_min + Ly] and [0, t_max]."""

    Lx_m: float = 0.02
    Ly_m: float = 0.01
    t_max_s: float = 20.0
    x_min_m: float = 0.0
    y_min_m: float = 0.0

    def __post_init__(self) -> None:
        _require_positive(self.Lx_m, "Lx_m")
        _require_positive(self.Ly_m, "Ly_m")
        _require_positive(self.t_max_s, "t_max_s")
        _require_finite(self.x_min_m, "x_min_m")
        _require_finite(self.y_min_m, "y_min_m")

    @property
    def x_max_m(self) -> float:
        """Upper spatial x bound in meters."""
        return float(self.x_min_m + self.Lx_m)

    @property
    def y_max_m(self) -> float:
        """Upper spatial y bound in meters."""
        return float(self.y_min_m + self.Ly_m)

    def to_dict(self) -> dict[str, float]:
        """Serialize domain specification to a plain dictionary."""
        return {
            "Lx_m": float(self.Lx_m),
            "Ly_m": float(self.Ly_m),
            "t_max_s": float(self.t_max_s),
            "x_min_m": float(self.x_min_m),
            "y_min_m": float(self.y_min_m),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DomainSpec:
        """Construct DomainSpec from a configuration mapping."""
        try:
            return cls(
                Lx_m=float(data["Lx_m"]),
                Ly_m=float(data["Ly_m"]),
                t_max_s=float(data["t_max_s"]),
                x_min_m=float(data.get("x_min_m", 0.0)),
                y_min_m=float(data.get("y_min_m", 0.0)),
            )
        except KeyError as exc:
            raise ConfigurationError(f"Missing domain field: {exc}") from exc


@dataclass(frozen=True)
class MaterialProperties:
    """Constant isotropic solid thermal properties in SI units."""

    k_W_per_mK: float = 20.0
    rho_kg_per_m3: float = 8200.0
    cp_J_per_kgK: float = 500.0

    def __post_init__(self) -> None:
        _require_positive(self.k_W_per_mK, "k_W_per_mK")
        _require_positive(self.rho_kg_per_m3, "rho_kg_per_m3")
        _require_positive(self.cp_J_per_kgK, "cp_J_per_kgK")

    @property
    def alpha_m2_per_s(self) -> float:
        """Thermal diffusivity alpha = k / (rho * cp) in m^2/s."""
        return self.k_W_per_mK / (self.rho_kg_per_m3 * self.cp_J_per_kgK)

    def to_dict(self) -> dict[str, float]:
        """Serialize material properties to a plain dictionary."""
        return {
            "k_W_per_mK": float(self.k_W_per_mK),
            "rho_kg_per_m3": float(self.rho_kg_per_m3),
            "cp_J_per_kgK": float(self.cp_J_per_kgK),
            "alpha_m2_per_s": float(self.alpha_m2_per_s),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaterialProperties:
        """Construct MaterialProperties from a configuration mapping."""
        try:
            return cls(
                k_W_per_mK=float(data["k_W_per_mK"]),
                rho_kg_per_m3=float(data["rho_kg_per_m3"]),
                cp_J_per_kgK=float(data["cp_J_per_kgK"]),
            )
        except KeyError as exc:
            raise ConfigurationError(f"Missing material field: {exc}") from exc


@dataclass(frozen=True)
class ReferenceScales:
    """Fixed nondimensionalization scales; alpha_ref stays fixed across varying materials."""

    L_ref_m: float = 0.01
    T_ref_K: float = 300.0
    delta_T_K: float = 1100.0
    alpha_ref_m2_per_s: float = 20.0 / (8200.0 * 500.0)

    def __post_init__(self) -> None:
        _require_positive(self.L_ref_m, "L_ref_m")
        _require_positive(self.T_ref_K, "T_ref_K")
        _require_positive(self.delta_T_K, "delta_T_K")
        _require_positive(self.alpha_ref_m2_per_s, "alpha_ref_m2_per_s")

    @property
    def t_ref_s(self) -> float:
        """Diffusion reference time t_ref = L_ref^2 / alpha_ref in seconds."""
        return (self.L_ref_m**2) / self.alpha_ref_m2_per_s

    def scale_coordinates(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Convert SI coordinates (m, m, s) to dimensionless coordinates (x_hat, y_hat, t_hat)."""
        return x_m / self.L_ref_m, y_m / self.L_ref_m, t_s / self.t_ref_s

    def scale_temperature(self, T_K: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert temperature in Kelvin to dimensionless theta = (T - T_ref) / delta_T."""
        return (T_K - self.T_ref_K) / self.delta_T_K

    def unscale_temperature(self, theta: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert dimensionless theta back to Kelvin: T = T_ref + delta_T * theta."""
        return self.T_ref_K + self.delta_T_K * theta

    def to_dict(self) -> dict[str, float]:
        """Serialize reference scales to a plain dictionary."""
        return {
            "L_ref_m": float(self.L_ref_m),
            "T_ref_K": float(self.T_ref_K),
            "delta_T_K": float(self.delta_T_K),
            "alpha_ref_m2_per_s": float(self.alpha_ref_m2_per_s),
            "t_ref_s": float(self.t_ref_s),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReferenceScales:
        """Construct ReferenceScales from a configuration mapping."""
        try:
            return cls(
                L_ref_m=float(data["L_ref_m"]),
                T_ref_K=float(data["T_ref_K"]),
                delta_T_K=float(data["delta_T_K"]),
                alpha_ref_m2_per_s=float(data["alpha_ref_m2_per_s"]),
            )
        except KeyError as exc:
            raise ConfigurationError(f"Missing reference_scales field: {exc}") from exc


@dataclass(frozen=True)
class BoundarySpec:
    """Specification for a single boundary edge under outward normal n."""

    bc_type: BoundaryConditionType
    temperature_K: float | None = None
    q_out_W_per_m2: float | None = None
    h_W_per_m2K: float | None = None
    T_inf_K: float | None = None
    T_inf_peak_K: float | None = None
    ramp_time_s: float | None = None
    ramp_profile: str = "constant"

    def __post_init__(self) -> None:
        if not isinstance(self.bc_type, BoundaryConditionType):
            object.__setattr__(self, "bc_type", BoundaryConditionType(self.bc_type))
        if self.bc_type == BoundaryConditionType.DIRICHLET:
            if self.temperature_K is None:
                raise ValidationError("Dirichlet boundary requires temperature_K")
            _require_positive(self.temperature_K, "temperature_K")
        elif self.bc_type == BoundaryConditionType.NEUMANN:
            if self.q_out_W_per_m2 is None:
                raise ValidationError("Neumann boundary requires q_out_W_per_m2")
            _require_finite(self.q_out_W_per_m2, "q_out_W_per_m2")
        elif self.bc_type == BoundaryConditionType.ROBIN:
            if self.h_W_per_m2K is None or self.T_inf_K is None:
                raise ValidationError("Robin boundary requires h_W_per_m2K and T_inf_K")
            _require_non_negative(self.h_W_per_m2K, "h_W_per_m2K")
            _require_positive(self.T_inf_K, "T_inf_K")
            if self.T_inf_peak_K is not None:
                _require_positive(self.T_inf_peak_K, "T_inf_peak_K")
            if self.ramp_time_s is not None:
                _require_positive(self.ramp_time_s, "ramp_time_s")

    def ambient_temperature_at(self, t_s: float) -> float:
        """Evaluate boundary ambient temperature T_inf(t) in Kelvin for Robin boundaries."""
        if self.T_inf_K is None:
            raise ValidationError("ambient_temperature_at applies only to boundaries with T_inf_K")
        t_val = _require_non_negative(t_s, "t_s")
        if self.T_inf_peak_K is None or self.ramp_time_s is None or self.ramp_profile == "constant":
            return float(self.T_inf_K)
        tau = min(t_val / self.ramp_time_s, 1.0)
        if self.ramp_profile == "smooth_sin2":
            weight = math.sin(0.5 * math.pi * tau) ** 2
        elif self.ramp_profile == "linear":
            weight = tau
        else:
            raise ConfigurationError(f"Unsupported ramp_profile: {self.ramp_profile!r}")
        return float(self.T_inf_K + (self.T_inf_peak_K - self.T_inf_K) * weight)

    def to_dict(self) -> dict[str, Any]:
        """Serialize boundary condition specification to a plain dictionary."""
        return {
            "bc_type": self.bc_type.value,
            "temperature_K": self.temperature_K,
            "q_out_W_per_m2": self.q_out_W_per_m2,
            "h_W_per_m2K": self.h_W_per_m2K,
            "T_inf_K": self.T_inf_K,
            "T_inf_peak_K": self.T_inf_peak_K,
            "ramp_time_s": self.ramp_time_s,
            "ramp_profile": self.ramp_profile,
        }


def _default_top_outer() -> BoundarySpec:
    return BoundarySpec(
        bc_type=BoundaryConditionType.ROBIN,
        h_W_per_m2K=1000.0,
        T_inf_K=300.0,
        T_inf_peak_K=1400.0,
        ramp_time_s=20.0,
        ramp_profile="smooth_sin2",
    )


def _default_bottom_cooling() -> BoundarySpec:
    return BoundarySpec(
        bc_type=BoundaryConditionType.ROBIN,
        h_W_per_m2K=500.0,
        T_inf_K=300.0,
    )


def _default_adiabatic() -> BoundarySpec:
    return BoundarySpec(
        bc_type=BoundaryConditionType.NEUMANN,
        q_out_W_per_m2=0.0,
    )


@dataclass(frozen=True)
class ThermalConditions:
    """Initial, boundary, and source operating conditions for a thermal scenario."""

    initial_temperature_K: float = 300.0
    peak_gas_temperature_K: float = 1400.0
    gas_ramp_time_s: float = 20.0
    h_scale: float = 1.0
    nominal_heat_source_W_per_m3: float = 0.0
    domain: DomainSpec = field(default_factory=DomainSpec)
    top_outer: BoundarySpec = field(default_factory=_default_top_outer)
    bottom_cooling: BoundarySpec = field(default_factory=_default_bottom_cooling)
    left_wall: BoundarySpec = field(default_factory=_default_adiabatic)
    right_wall: BoundarySpec = field(default_factory=_default_adiabatic)
    case_name: str = "default_turbine_section_benchmark"
    is_thermal_shock: bool = False

    def __post_init__(self) -> None:
        _require_positive(self.initial_temperature_K, "initial_temperature_K")
        _require_positive(self.peak_gas_temperature_K, "peak_gas_temperature_K")
        _require_positive(self.gas_ramp_time_s, "gas_ramp_time_s")
        _require_positive(self.h_scale, "h_scale")
        _require_finite(self.nominal_heat_source_W_per_m3, "nominal_heat_source_W_per_m3")

    @property
    def effective_h_top_W_per_m2K(self) -> float | None:
        """Effective outer gas-side convection coefficient after h_scale."""
        if self.top_outer.h_W_per_m2K is None:
            return None
        return float(self.h_scale * self.top_outer.h_W_per_m2K)

    def to_dict(self) -> dict[str, Any]:
        """Serialize conditions to a plain dictionary."""
        return {
            "case_name": self.case_name,
            "is_thermal_shock": self.is_thermal_shock,
            "initial_temperature_K": float(self.initial_temperature_K),
            "peak_gas_temperature_K": float(self.peak_gas_temperature_K),
            "gas_ramp_time_s": float(self.gas_ramp_time_s),
            "h_scale": float(self.h_scale),
            "nominal_heat_source_W_per_m3": float(self.nominal_heat_source_W_per_m3),
            "domain": self.domain.to_dict(),
            "top_outer": self.top_outer.to_dict(),
            "bottom_cooling": self.bottom_cooling.to_dict(),
            "left_wall": self.left_wall.to_dict(),
            "right_wall": self.right_wall.to_dict(),
        }

    @classmethod
    def from_yaml(
        cls, path: str | Path
    ) -> tuple[ThermalConditions, MaterialProperties, ReferenceScales]:
        """Load conditions, material properties, and reference scales from YAML config."""
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise ConfigurationError(f"Configuration file not found: {cfg_path}")
        try:
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML in {cfg_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigurationError(f"YAML root in {cfg_path} must be a mapping")

        try:
            domain = DomainSpec.from_dict(raw["domain"])
            material = MaterialProperties.from_dict(raw["material"])
            scales = ReferenceScales.from_dict(raw["reference_scales"])
            cond = raw["conditions"]
            bcs = cond["boundaries"]
            ramp_profile = str(cond.get("ramp_profile", "smooth_sin2"))
            ramp_time_s = float(cond["gas_ramp_time_s"])
            top_cfg = bcs["top_outer_surface"]
            bot_cfg = bcs["bottom_cooling_wall"]
            left_cfg = bcs["left_wall"]
            right_cfg = bcs["right_wall"]

            conditions = cls(
                case_name=str(raw.get("case_name", "custom_case")),
                initial_temperature_K=float(cond["initial_temperature_K"]),
                peak_gas_temperature_K=float(cond["peak_gas_temperature_K"]),
                gas_ramp_time_s=ramp_time_s,
                h_scale=float(cond["h_scale"]),
                nominal_heat_source_W_per_m3=float(cond["nominal_heat_source_W_per_m3"]),
                domain=domain,
                top_outer=BoundarySpec(
                    bc_type=BoundaryConditionType(top_cfg["type"]),
                    h_W_per_m2K=float(top_cfg["h_base_W_per_m2K"]),
                    T_inf_K=float(top_cfg["T_inf_start_K"]),
                    T_inf_peak_K=float(top_cfg["T_inf_peak_K"]),
                    ramp_time_s=ramp_time_s,
                    ramp_profile=ramp_profile,
                ),
                bottom_cooling=BoundarySpec(
                    bc_type=BoundaryConditionType(bot_cfg["type"]),
                    h_W_per_m2K=float(bot_cfg["h_W_per_m2K"]),
                    T_inf_K=float(bot_cfg["T_inf_K"]),
                ),
                left_wall=BoundarySpec(
                    bc_type=BoundaryConditionType(left_cfg["type"]),
                    q_out_W_per_m2=float(left_cfg.get("q_out_W_per_m2", 0.0)),
                ),
                right_wall=BoundarySpec(
                    bc_type=BoundaryConditionType(right_cfg["type"]),
                    q_out_W_per_m2=float(right_cfg.get("q_out_W_per_m2", 0.0)),
                ),
            )
            return conditions, material, scales
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Malformed thermal config in {cfg_path}: {exc}") from exc
