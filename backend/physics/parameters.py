"""Centralized thermal parameter definitions, metadata, and configuration registry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from backend.inference.errors import ConfigurationError, ValidationError
from backend.physics.types import (
    UNITS,
    BoundaryConditionType,
    BoundarySpec,
    DomainSpec,
    MaterialProperties,
    ReferenceScales,
    ThermalConditions,
)


class ParameterStatus(StrEnum):
    """Provenance classification for physical parameters."""

    ILLUSTRATIVE = "illustrative"
    VERIFIED = "verified"
    DERIVED = "derived"


@dataclass(frozen=True)
class PhysicalParameterSpec:
    """Complete metadata record for a physical parameter in SI units."""

    key: str
    name: str
    symbol: str
    value: float
    unit: str
    meaning: str
    source: str
    status: ParameterStatus
    valid_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.key or not self.name or not self.symbol or not self.unit:
            raise ValidationError("Parameter key, name, symbol, and unit must be non-empty")
        if not self.meaning or not self.source:
            raise ValidationError(f"Parameter {self.key!r} requires meaning and source")
        if not math.isfinite(float(self.value)):
            raise ValidationError(f"Parameter {self.key!r} value must be finite, got {self.value}")
        if not isinstance(self.status, ParameterStatus):
            object.__setattr__(self, "status", ParameterStatus(self.status))
        if self.valid_range is not None:
            lo, hi = float(self.valid_range[0]), float(self.valid_range[1])
            if lo > hi:
                raise ValidationError(f"Invalid valid_range ({lo}, {hi}) for {self.key!r}")
            if not (lo <= float(self.value) <= hi):
                raise ValidationError(
                    f"Parameter {self.key!r}={self.value} outside valid_range [{lo}, {hi}]"
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/table-friendly dictionary of parameter metadata."""
        return {
            "key": self.key,
            "name": self.name,
            "symbol": self.symbol,
            "value": float(self.value),
            "unit": self.unit,
            "meaning": self.meaning,
            "source": self.source,
            "status": self.status.value,
            "valid_range": list(self.valid_range) if self.valid_range is not None else None,
        }


@dataclass(frozen=True)
class GaussianHeatSourceSpec:
    """Optional localized 2D Gaussian volumetric heat source for anomaly experiments."""

    enabled: bool = False
    peak_Q_W_per_m3: float = 0.0
    center_x_m: float = 0.01
    center_y_m: float = 0.005
    sigma_x_m: float = 0.0015
    sigma_y_m: float = 0.0015
    turn_on_time_s: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.peak_Q_W_per_m3)):
            raise ValidationError("peak_Q_W_per_m3 must be finite")
        for attr in ("center_x_m", "center_y_m"):
            if not math.isfinite(float(getattr(self, attr))):
                raise ValidationError(f"{attr} must be finite")
        for attr in ("sigma_x_m", "sigma_y_m", "turn_on_time_s"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val <= 0.0:
                raise ValidationError(f"{attr} must be finite and strictly positive, got {val}")


@dataclass(frozen=True)
class ThermalParameterRegistry:
    """Centralized registry holding all physical parameters with metadata and provenance."""

    domain: DomainSpec
    parameters: dict[str, PhysicalParameterSpec]
    reference_scales: ReferenceScales
    gaussian_source: GaussianHeatSourceSpec = GaussianHeatSourceSpec()
    ramp_profile: str = "smooth_sin2"
    case_name: str = "default_turbine_section_benchmark"

    REQUIRED_KEYS: tuple[str, ...] = (
        "rho",
        "cp",
        "k",
        "alpha",
        "T0",
        "T_gas_peak",
        "T_cool",
        "h_g",
        "h_c",
        "h_scale",
        "Q_nominal",
        "gas_ramp_time",
        "L_ref",
        "t_c",
    )

    def __post_init__(self) -> None:
        missing = [key for key in self.REQUIRED_KEYS if key not in self.parameters]
        if missing:
            raise ConfigurationError(f"Missing required thermal parameters: {missing}")

        rho = self.parameters["rho"].value
        cp = self.parameters["cp"].value
        k = self.parameters["k"].value
        alpha = self.parameters["alpha"].value
        expected_alpha = k / (rho * cp)
        if not math.isclose(alpha, expected_alpha, rel_tol=1e-9, abs_tol=1e-15):
            raise ValidationError(f"alpha ({alpha}) must equal k/(rho*cp) ({expected_alpha})")

        L_ref = self.parameters["L_ref"].value
        t_c = self.parameters["t_c"].value
        expected_t_c = (L_ref**2) / self.reference_scales.alpha_ref_m2_per_s
        if not math.isclose(t_c, expected_t_c, rel_tol=1e-9, abs_tol=1e-12):
            raise ValidationError(f"t_c ({t_c}) must equal L_ref^2/alpha_ref ({expected_t_c})")

    def get(self, key: str) -> PhysicalParameterSpec:
        """Retrieve a PhysicalParameterSpec by canonical key."""
        if key not in self.parameters:
            raise ConfigurationError(f"Unknown parameter key: {key!r}")
        return self.parameters[key]

    def value(self, key: str) -> float:
        """Return numeric SI value for parameter key."""
        return float(self.get(key).value)

    def to_material_properties(self) -> MaterialProperties:
        """Build MaterialProperties from registry parameters."""
        return MaterialProperties(
            k_W_per_mK=self.value("k"),
            rho_kg_per_m3=self.value("rho"),
            cp_J_per_kgK=self.value("cp"),
        )

    def to_thermal_conditions(self) -> ThermalConditions:
        """Build ThermalConditions from registry parameters."""
        T0 = self.value("T0")
        T_gas_peak = self.value("T_gas_peak")
        ramp_time = self.value("gas_ramp_time")
        return ThermalConditions(
            case_name=self.case_name,
            initial_temperature_K=T0,
            peak_gas_temperature_K=T_gas_peak,
            gas_ramp_time_s=ramp_time,
            h_scale=self.value("h_scale"),
            nominal_heat_source_W_per_m3=self.value("Q_nominal"),
            domain=self.domain,
            top_outer=BoundarySpec(
                bc_type=BoundaryConditionType.ROBIN,
                h_W_per_m2K=self.value("h_g"),
                T_inf_K=T0,
                T_inf_peak_K=T_gas_peak,
                ramp_time_s=ramp_time,
                ramp_profile=self.ramp_profile,
            ),
            bottom_cooling=BoundarySpec(
                bc_type=BoundaryConditionType.ROBIN,
                h_W_per_m2K=self.value("h_c"),
                T_inf_K=self.value("T_cool"),
            ),
            left_wall=BoundarySpec(bc_type=BoundaryConditionType.NEUMANN, q_out_W_per_m2=0.0),
            right_wall=BoundarySpec(bc_type=BoundaryConditionType.NEUMANN, q_out_W_per_m2=0.0),
        )

    def as_table(self) -> list[dict[str, Any]]:
        """Return ordered parameter metadata records for documentation and logging."""
        return [self.parameters[k].to_dict() for k in self.REQUIRED_KEYS]

    @classmethod
    def from_values(
        cls,
        *,
        Lx_m: float = 0.02,
        Ly_m: float = 0.01,
        t_max_s: float = 20.0,
        rho: float = 8200.0,
        cp: float = 500.0,
        k: float = 20.0,
        T0: float = 300.0,
        T_gas_peak: float = 1400.0,
        T_cool: float = 300.0,
        h_g: float = 1000.0,
        h_c: float = 500.0,
        h_scale: float = 1.0,
        Q_nominal: float = 0.0,
        gas_ramp_time: float = 20.0,
        ramp_profile: str = "smooth_sin2",
        reference_scales: ReferenceScales | None = None,
        gaussian_source: GaussianHeatSourceSpec | None = None,
        case_name: str = "default_turbine_section_benchmark",
    ) -> ThermalParameterRegistry:
        """Construct a validated registry with complete SI units and provenance metadata."""
        if rho <= 0.0 or cp <= 0.0 or k <= 0.0:
            raise ValidationError("Material properties rho, cp, and k must be strictly positive")
        alpha_val = k / (rho * cp)
        domain = DomainSpec(Lx_m=Lx_m, Ly_m=Ly_m, t_max_s=t_max_s)

        params = {
            "rho": PhysicalParameterSpec(
                key="rho",
                name="Density",
                symbol="rho",
                value=rho,
                unit=UNITS["density"],
                meaning="Solid blade alloy mass per unit volume",
                source="Illustrative nickel-superalloy order-of-magnitude synthetic default",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(4000.0, 10000.0),
            ),
            "cp": PhysicalParameterSpec(
                key="cp",
                name="Specific heat capacity",
                symbol="c_p",
                value=cp,
                unit=UNITS["specific_heat"],
                meaning="Thermal energy stored per unit mass and Kelvin",
                source="Illustrative metallic alloy synthetic default",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(300.0, 900.0),
            ),
            "k": PhysicalParameterSpec(
                key="k",
                name="Thermal conductivity",
                symbol="k",
                value=k,
                unit=UNITS["thermal_conductivity"],
                meaning="Conductive heat flux proportionality under Fourier's law",
                source="Illustrative turbine-section synthetic default",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(5.0, 60.0),
            ),
            "alpha": PhysicalParameterSpec(
                key="alpha",
                name="Thermal diffusivity",
                symbol="alpha",
                value=alpha_val,
                unit=UNITS["thermal_diffusivity"],
                meaning="Ratio of heat conduction rate to thermal storage capacity k/(rho*cp)",
                source="Derived analytically from k, rho, and cp",
                status=ParameterStatus.DERIVED,
                valid_range=(1e-7, 1e-4),
            ),
            "T0": PhysicalParameterSpec(
                key="T0",
                name="Initial temperature",
                symbol="T_0",
                value=T0,
                unit=UNITS["temperature"],
                meaning="Uniform initial solid temperature at t = 0 s",
                source="Approved AeroTwin Phase 1 synthetic benchmark baseline",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(200.0, 2200.0),
            ),
            "T_gas_peak": PhysicalParameterSpec(
                key="T_gas_peak",
                name="Peak gas temperature",
                symbol="T_gas,peak",
                value=T_gas_peak,
                unit=UNITS["temperature"],
                meaning="Peak ambient gas temperature on outer convective surface",
                source="Approved AeroTwin Phase 1 synthetic benchmark baseline",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(200.0, 2200.0),
            ),
            "T_cool": PhysicalParameterSpec(
                key="T_cool",
                name="Coolant temperature",
                symbol="T_cool",
                value=T_cool,
                unit=UNITS["temperature"],
                meaning="Ambient coolant temperature along internal cooling-wall boundary",
                source="Approved AeroTwin Phase 1 synthetic benchmark baseline",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(200.0, 2200.0),
            ),
            "h_g": PhysicalParameterSpec(
                key="h_g",
                name="Gas-side convection coefficient",
                symbol="h_g",
                value=h_g,
                unit=UNITS["heat_transfer_coefficient"],
                meaning="Base convective heat transfer coefficient on outer surface",
                source="Illustrative Phase 1 convective heat transfer benchmark",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(0.0, 10000.0),
            ),
            "h_c": PhysicalParameterSpec(
                key="h_c",
                name="Cooling-side convection coefficient",
                symbol="h_c",
                value=h_c,
                unit=UNITS["heat_transfer_coefficient"],
                meaning="Convective heat transfer coefficient on cooling-hole wall proxy",
                source="Illustrative Phase 1 internal cooling benchmark",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(0.0, 10000.0),
            ),
            "h_scale": PhysicalParameterSpec(
                key="h_scale",
                name="Operating-condition convection scaling",
                symbol="h_scale",
                value=h_scale,
                unit=UNITS["dimensionless"],
                meaning="Dimensionless multiplier scaling outer gas-side convection h_g",
                source="Approved AeroTwin Phase 1 operating-condition parameter",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(0.1, 5.0),
            ),
            "Q_nominal": PhysicalParameterSpec(
                key="Q_nominal",
                name="Nominal volumetric heat generation",
                symbol="Q",
                value=Q_nominal,
                unit=UNITS["volumetric_heat_source"],
                meaning="Internal volumetric heat source rate (0 for nominal operation)",
                source="Approved AeroTwin Phase 1 nominal condition (zero internal generation)",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(-1e9, 1e9),
            ),
            "gas_ramp_time": PhysicalParameterSpec(
                key="gas_ramp_time",
                name="Gas temperature ramp time",
                symbol="tau_ramp",
                value=gas_ramp_time,
                unit=UNITS["time"],
                meaning="Duration over which T_gas(t) ramps smoothly from T0 to T_gas_peak",
                source="Approved AeroTwin Phase 1 synthetic benchmark baseline",
                status=ParameterStatus.ILLUSTRATIVE,
                valid_range=(0.01, 120.0),
            ),
        }

        scales = reference_scales or ReferenceScales(
            L_ref_m=Ly_m,
            T_ref_K=T0,
            delta_T_K=max(abs(T_gas_peak - T0), 1.0),
            alpha_ref_m2_per_s=alpha_val,
        )
        params["L_ref"] = PhysicalParameterSpec(
            key="L_ref",
            name="Characteristic length",
            symbol="L",
            value=scales.L_ref_m,
            unit=UNITS["length"],
            meaning="Reference conduction length scale used for nondimensionalization",
            source="Section thickness Ly of 2D turbine-section benchmark",
            status=ParameterStatus.ILLUSTRATIVE,
            valid_range=(1e-4, 1.0),
        )
        params["t_c"] = PhysicalParameterSpec(
            key="t_c",
            name="Characteristic diffusion time",
            symbol="t_c",
            value=scales.t_ref_s,
            unit=UNITS["time"],
            meaning="Reference thermal diffusion timescale L^2 / alpha_ref",
            source="Derived analytically from L and fixed alpha_ref",
            status=ParameterStatus.DERIVED,
            valid_range=(1e-3, 1e5),
        )
        return cls(
            domain=domain,
            parameters=params,
            reference_scales=scales,
            gaussian_source=gaussian_source or GaussianHeatSourceSpec(),
            ramp_profile=ramp_profile,
            case_name=case_name,
        )

    @classmethod
    def default(cls) -> ThermalParameterRegistry:
        """Create default registry matching experiments/configurations/default_thermal.yaml."""
        return cls.from_values()

    @classmethod
    def from_yaml(cls, path: str | Path) -> ThermalParameterRegistry:
        """Load parameter registry from a thermal YAML configuration file."""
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
            dom = raw["domain"]
            mat = raw["material"]
            cond = raw["conditions"]
            bcs = cond["boundaries"]
            scales = ReferenceScales.from_dict(raw["reference_scales"])
            top = bcs["top_outer_surface"]
            bot = bcs["bottom_cooling_wall"]
            gauss_raw = cond.get("gaussian_heat_source")
            gauss = (
                GaussianHeatSourceSpec(
                    enabled=bool(gauss_raw.get("enabled", False)),
                    peak_Q_W_per_m3=float(gauss_raw.get("peak_Q_W_per_m3", 0.0)),
                    center_x_m=float(gauss_raw.get("center_x_m", 0.01)),
                    center_y_m=float(gauss_raw.get("center_y_m", 0.005)),
                    sigma_x_m=float(gauss_raw.get("sigma_x_m", 0.0015)),
                    sigma_y_m=float(gauss_raw.get("sigma_y_m", 0.0015)),
                    turn_on_time_s=float(gauss_raw.get("turn_on_time_s", 1.0)),
                )
                if isinstance(gauss_raw, dict)
                else GaussianHeatSourceSpec()
            )

            return cls.from_values(
                Lx_m=float(dom["Lx_m"]),
                Ly_m=float(dom["Ly_m"]),
                t_max_s=float(dom["t_max_s"]),
                rho=float(mat["rho_kg_per_m3"]),
                cp=float(mat["cp_J_per_kgK"]),
                k=float(mat["k_W_per_mK"]),
                T0=float(cond["initial_temperature_K"]),
                T_gas_peak=float(cond["peak_gas_temperature_K"]),
                T_cool=float(bot["T_inf_K"]),
                h_g=float(top["h_base_W_per_m2K"]),
                h_c=float(bot["h_W_per_m2K"]),
                h_scale=float(cond["h_scale"]),
                Q_nominal=float(cond["nominal_heat_source_W_per_m3"]),
                gas_ramp_time=float(cond["gas_ramp_time_s"]),
                ramp_profile=str(cond.get("ramp_profile", "smooth_sin2")),
                reference_scales=scales,
                gaussian_source=gauss,
                case_name=str(raw.get("case_name", "custom_case")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Malformed parameter config in {cfg_path}: {exc}") from exc
