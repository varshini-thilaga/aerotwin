"""Pure PyTorch 2D transient heat conduction equations, boundary operators, and sources."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from backend.inference.errors import ConfigurationError, ValidationError
from backend.physics.nondim import (
    Nondimensionalizer,
    biot_number,
    diffusivity_ratio,
    dimensionless_source,
)
from backend.physics.parameters import GaussianHeatSourceSpec
from backend.physics.types import MaterialProperties, ThermalConditions

ScalarFieldFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
BoundaryProfileFn = Callable[[torch.Tensor], torch.Tensor]


def validate_column_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    expected_rows: int | None = None,
) -> torch.Tensor:
    """Validate a PyTorch floating-point column tensor of shape (N, 1) with finite values."""
    if not isinstance(tensor, torch.Tensor):
        raise ValidationError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise ValidationError(f"{name} must have a floating-point dtype, got {tensor.dtype}")
    if tensor.ndim != 2 or tensor.shape[1] != 1 or tensor.shape[0] == 0:
        raise ValidationError(
            f"{name} must have shape (N, 1) with N > 0, got {tuple(tensor.shape)}"
        )
    if expected_rows is not None and tensor.shape[0] != expected_rows:
        raise ValidationError(
            f"{name} row count {tensor.shape[0]} does not match expected {expected_rows}"
        )
    if not torch.all(torch.isfinite(tensor)):
        raise ValidationError(f"{name} contains NaN or Inf values")
    return tensor


def validate_coordinate_tensors(
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor | None = None,
) -> int:
    """Validate matching (N, 1) floating-point coordinate tensors and return batch size N."""
    validate_column_tensor(x, "x")
    n = int(x.shape[0])
    validate_column_tensor(y, "y", expected_rows=n)
    if t is not None:
        validate_column_tensor(t, "t", expected_rows=n)
    if x.dtype != y.dtype or (t is not None and x.dtype != t.dtype):
        raise ValidationError("Coordinate tensors x, y, t must share the same floating-point dtype")
    if x.device != y.device or (t is not None and x.device != t.device):
        raise ValidationError("Coordinate tensors x, y, t must reside on the same device")
    return n


def validate_normal_vectors(
    nx: torch.Tensor,
    ny: torch.Tensor,
    *,
    expected_rows: int | None = None,
) -> None:
    """Validate unit outward normal vector components (nx, ny) with shape (N, 1)."""
    validate_column_tensor(nx, "nx", expected_rows=expected_rows)
    validate_column_tensor(ny, "ny", expected_rows=int(nx.shape[0]))
    norm_sq = nx * nx + ny * ny
    if not torch.allclose(norm_sq, torch.ones_like(norm_sq), rtol=1e-4, atol=1e-5):
        raise ValidationError("Outward normal vectors (nx, ny) must have unit Euclidean length")


def autograd_grad(output: torch.Tensor, wrt: torch.Tensor) -> torch.Tensor:
    """Compute d(output)/d(wrt) with create_graph=True, returning zeros when independent."""
    if not output.requires_grad or not wrt.requires_grad:
        return torch.zeros_like(wrt)
    grad = torch.autograd.grad(
        outputs=output,
        inputs=wrt,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    return torch.zeros_like(wrt) if grad is None else grad


def compute_first_and_second_derivatives(
    field: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (df/dx, df/dy, df/dt, d2f/dx2, d2f/dy2) via PyTorch autograd."""
    n = validate_coordinate_tensors(x, y, t)
    validate_column_tensor(field, "field", expected_rows=n)
    df_dx = autograd_grad(field, x)
    df_dy = autograd_grad(field, y)
    df_dt = autograd_grad(field, t)
    d2f_dx2 = autograd_grad(df_dx, x)
    d2f_dy2 = autograd_grad(df_dy, y)
    return df_dx, df_dy, df_dt, d2f_dx2, d2f_dy2


def evaluate_heat_source(
    x_m: torch.Tensor,
    y_m: torch.Tensor,
    t_s: torch.Tensor,
    conditions: ThermalConditions,
    gaussian_source: GaussianHeatSourceSpec | None = None,
) -> torch.Tensor:
    """Evaluate volumetric heat generation Q(x, y, t) in W/m^3 as a PyTorch tensor."""
    validate_coordinate_tensors(x_m, y_m, t_s)
    Q = torch.full_like(x_m, float(conditions.nominal_heat_source_W_per_m3))
    if gaussian_source is not None and gaussian_source.enabled:
        dx = (x_m - gaussian_source.center_x_m) / gaussian_source.sigma_x_m
        dy = (y_m - gaussian_source.center_y_m) / gaussian_source.sigma_y_m
        spatial = torch.exp(-0.5 * (dx * dx + dy * dy))
        temporal = 1.0 - torch.exp(-torch.clamp(t_s, min=0.0) / gaussian_source.turn_on_time_s)
        Q = Q + gaussian_source.peak_Q_W_per_m3 * spatial * temporal
    return Q


def evaluate_gas_temperature(
    t_s: torch.Tensor,
    conditions: ThermalConditions,
) -> torch.Tensor:
    """Evaluate outer gas ambient temperature T_gas(t) in Kelvin as a PyTorch tensor."""
    validate_column_tensor(t_s, "t_s")
    top = conditions.top_outer
    if top.T_inf_K is None:
        raise ConfigurationError("Outer boundary requires T_inf_K for gas temperature evaluation")
    T_start = float(top.T_inf_K)
    if top.T_inf_peak_K is None or top.ramp_time_s is None or top.ramp_profile == "constant":
        return torch.full_like(t_s, T_start)

    tau = torch.clamp(t_s / float(top.ramp_time_s), min=0.0, max=1.0)
    if top.ramp_profile == "smooth_sin2":
        weight = torch.sin(0.5 * math.pi * tau) ** 2
    elif top.ramp_profile == "linear":
        weight = tau
    else:
        raise ConfigurationError(f"Unsupported ramp_profile: {top.ramp_profile!r}")
    return T_start + (float(top.T_inf_peak_K) - T_start) * weight


def evaluate_outer_convection_coeff(
    s_coord_m: torch.Tensor,
    conditions: ThermalConditions,
    h_g_profile: BoundaryProfileFn | None = None,
) -> torch.Tensor:
    """Evaluate scaled outer convective coefficient h_g(s) * h_scale in W/(m^2*K)."""
    validate_column_tensor(s_coord_m, "s_coord_m")
    if h_g_profile is not None:
        h_base = h_g_profile(s_coord_m)
        validate_column_tensor(h_base, "h_g(s)", expected_rows=int(s_coord_m.shape[0]))
        if torch.any(h_base < 0.0):
            raise ValidationError("Spatially varying h_g(s) must be non-negative")
    else:
        if conditions.top_outer.h_W_per_m2K is None:
            raise ConfigurationError("Outer boundary requires h_W_per_m2K")
        h_base = torch.full_like(s_coord_m, float(conditions.top_outer.h_W_per_m2K))
    return h_base * float(conditions.h_scale)


def outward_normal_derivative(
    df_dx: torch.Tensor,
    df_dy: torch.Tensor,
    nx: torch.Tensor,
    ny: torch.Tensor,
) -> torch.Tensor:
    """Compute directional derivative df/dn = nx * df/dx + ny * df/dy along outward normal n."""
    validate_normal_vectors(nx, ny, expected_rows=int(df_dx.shape[0]))
    return nx * df_dx + ny * df_dy


class HeatTransferEquations:
    """Pure PyTorch PDE, initial, and boundary residuals in SI and dimensionless forms."""

    @staticmethod
    def _validate_k_field(
        k_val: torch.Tensor,
        expected_rows: int,
    ) -> torch.Tensor:
        validate_column_tensor(k_val, "k(x, y)", expected_rows=expected_rows)
        if torch.any(k_val <= 0.0):
            raise ValidationError(
                "Spatially varying conductivity k(x, y) must be strictly positive"
            )
        return k_val

    @classmethod
    def energy_form_pde_residual(
        cls,
        T_K: torch.Tensor,
        x_m: torch.Tensor,
        y_m: torch.Tensor,
        t_s: torch.Tensor,
        material: MaterialProperties,
        conditions: ThermalConditions,
        *,
        k_fn: ScalarFieldFn | None = None,
        gaussian_source: GaussianHeatSourceSpec | None = None,
    ) -> torch.Tensor:
        """Evaluate energy-form PDE residual: rho*cp*dT/dt - div(k*grad(T)) - Q [W/m^3]."""
        n = validate_coordinate_tensors(x_m, y_m, t_s)
        validate_column_tensor(T_K, "T_K", expected_rows=n)
        dT_dx = autograd_grad(T_K, x_m)
        dT_dy = autograd_grad(T_K, y_m)
        dT_dt = autograd_grad(T_K, t_s)

        if k_fn is None:
            d2T_dx2 = autograd_grad(dT_dx, x_m)
            d2T_dy2 = autograd_grad(dT_dy, y_m)
            div_k_grad_T = material.k_W_per_mK * (d2T_dx2 + d2T_dy2)
        else:
            k_field = cls._validate_k_field(k_fn(x_m, y_m), expected_rows=n)
            flux_x = k_field * dT_dx
            flux_y = k_field * dT_dy
            div_k_grad_T = autograd_grad(flux_x, x_m) + autograd_grad(flux_y, y_m)

        Q = evaluate_heat_source(x_m, y_m, t_s, conditions, gaussian_source=gaussian_source)
        rho_cp = material.rho_kg_per_m3 * material.cp_J_per_kgK
        return rho_cp * dT_dt - div_k_grad_T - Q

    @classmethod
    def dimensional_pde_residual(
        cls,
        T_K: torch.Tensor,
        x_m: torch.Tensor,
        y_m: torch.Tensor,
        t_s: torch.Tensor,
        material: MaterialProperties,
        conditions: ThermalConditions,
        *,
        k_fn: ScalarFieldFn | None = None,
        gaussian_source: GaussianHeatSourceSpec | None = None,
    ) -> torch.Tensor:
        """Evaluate temperature-rate PDE residual in K/s."""
        energy_res = cls.energy_form_pde_residual(
            T_K,
            x_m,
            y_m,
            t_s,
            material,
            conditions,
            k_fn=k_fn,
            gaussian_source=gaussian_source,
        )
        return energy_res / (material.rho_kg_per_m3 * material.cp_J_per_kgK)

    @classmethod
    def dimensionless_pde_residual(
        cls,
        theta: torch.Tensor,
        x_star: torch.Tensor,
        y_star: torch.Tensor,
        t_star: torch.Tensor,
        material: MaterialProperties,
        conditions: ThermalConditions,
        nondim: Nondimensionalizer,
        *,
        k_fn: ScalarFieldFn | None = None,
        gaussian_source: GaussianHeatSourceSpec | None = None,
    ) -> torch.Tensor:
        """Evaluate dimensionless PDE residual r* = dtheta/dt* - div*(alpha* grad*(theta)) - Q*."""
        n = validate_coordinate_tensors(x_star, y_star, t_star)
        validate_column_tensor(theta, "theta", expected_rows=n)
        dtheta_dx = autograd_grad(theta, x_star)
        dtheta_dy = autograd_grad(theta, y_star)
        dtheta_dt = autograd_grad(theta, t_star)

        x_m, y_m, t_s = nondim.coords_to_si(x_star, y_star, t_star)
        rho_cp = material.rho_kg_per_m3 * material.cp_J_per_kgK

        if k_fn is None:
            d2theta_dx2 = autograd_grad(dtheta_dx, x_star)
            d2theta_dy2 = autograd_grad(dtheta_dy, y_star)
            alpha_star = diffusivity_ratio(
                material.alpha_m2_per_s, nondim.scales.alpha_ref_m2_per_s
            )
            diff_term = alpha_star * (d2theta_dx2 + d2theta_dy2)
        else:
            k_field = cls._validate_k_field(k_fn(x_m, y_m), expected_rows=n)
            alpha_star_field = k_field / (rho_cp * nondim.scales.alpha_ref_m2_per_s)
            diff_term = autograd_grad(alpha_star_field * dtheta_dx, x_star) + autograd_grad(
                alpha_star_field * dtheta_dy, y_star
            )

        Q = evaluate_heat_source(x_m, y_m, t_s, conditions, gaussian_source=gaussian_source)
        Q_star = dimensionless_source(
            Q, nondim.t_c, material.rho_kg_per_m3, material.cp_J_per_kgK, nondim.delta_T
        )
        return dtheta_dt - diff_term - Q_star

    @staticmethod
    def initial_condition_residual(
        T_K: torch.Tensor,
        conditions: ThermalConditions,
    ) -> torch.Tensor:
        """Evaluate dimensional initial-condition residual T(x, y, 0) - T0 [K]."""
        validate_column_tensor(T_K, "T_K")
        return T_K - float(conditions.initial_temperature_K)

    @staticmethod
    def dimensionless_initial_condition_residual(
        theta: torch.Tensor,
        conditions: ThermalConditions,
        nondim: Nondimensionalizer,
    ) -> torch.Tensor:
        """Evaluate scaled initial-condition residual theta(x*, y*, 0) - theta_0."""
        validate_column_tensor(theta, "theta")
        theta_0 = (float(conditions.initial_temperature_K) - nondim.T_ref) / nondim.delta_T
        return theta - theta_0

    @staticmethod
    def dirichlet_boundary_residual(
        T_K: torch.Tensor,
        T_b_K: torch.Tensor | float,
    ) -> torch.Tensor:
        """Evaluate Dirichlet residual T - T_b [K]."""
        validate_column_tensor(T_K, "T_K")
        if isinstance(T_b_K, torch.Tensor):
            validate_column_tensor(T_b_K, "T_b_K", expected_rows=int(T_K.shape[0]))
        return T_K - T_b_K

    @staticmethod
    def neumann_boundary_residual(
        T_K: torch.Tensor,
        x_m: torch.Tensor,
        y_m: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        k_W_per_mK: float,
        q_out_W_per_m2: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        """Evaluate Neumann flux residual -k * dT/dn - q_out [W/m^2] under outward normal."""
        n = validate_coordinate_tensors(x_m, y_m)
        validate_column_tensor(T_K, "T_K", expected_rows=n)
        if k_W_per_mK <= 0.0:
            raise ValidationError("k_W_per_mK must be strictly positive")
        dT_dx = autograd_grad(T_K, x_m)
        dT_dy = autograd_grad(T_K, y_m)
        dT_dn = outward_normal_derivative(dT_dx, dT_dy, nx, ny)
        return -float(k_W_per_mK) * dT_dn - q_out_W_per_m2

    @staticmethod
    def _robin_residual_dim(
        T_K: torch.Tensor,
        x_m: torch.Tensor,
        y_m: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        k_W_per_mK: float,
        h_eff: torch.Tensor | float,
        T_inf_K: torch.Tensor | float,
    ) -> torch.Tensor:
        """Shared dimensional Robin residual: -k * dT/dn - h_eff * (T - T_inf) [W/m^2]."""
        n = validate_coordinate_tensors(x_m, y_m)
        validate_column_tensor(T_K, "T_K", expected_rows=n)
        dT_dx = autograd_grad(T_K, x_m)
        dT_dy = autograd_grad(T_K, y_m)
        dT_dn = outward_normal_derivative(dT_dx, dT_dy, nx, ny)
        return -float(k_W_per_mK) * dT_dn - h_eff * (T_K - T_inf_K)

    @staticmethod
    def _robin_residual_dimless(
        theta: torch.Tensor,
        x_star: torch.Tensor,
        y_star: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        biot: torch.Tensor | float,
        theta_inf: torch.Tensor | float,
    ) -> torch.Tensor:
        """Shared dimensionless Robin residual: dtheta/dn* + Bi * (theta - theta_inf)."""
        n = validate_coordinate_tensors(x_star, y_star)
        validate_column_tensor(theta, "theta", expected_rows=n)
        dtheta_dx = autograd_grad(theta, x_star)
        dtheta_dy = autograd_grad(theta, y_star)
        dtheta_dn = outward_normal_derivative(dtheta_dx, dtheta_dy, nx, ny)
        return dtheta_dn + biot * (theta - theta_inf)

    @classmethod
    def outer_robin_boundary_residual(
        cls,
        T_K: torch.Tensor,
        x_m: torch.Tensor,
        y_m: torch.Tensor,
        t_s: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        material: MaterialProperties,
        conditions: ThermalConditions,
        *,
        s_coord_m: torch.Tensor | None = None,
        h_g_profile: BoundaryProfileFn | None = None,
    ) -> torch.Tensor:
        """Outer surface Robin residual: -k*dT/dn - h_g(s)*h_scale*(T - T_gas(t)) [W/m^2]."""
        s = x_m if s_coord_m is None else s_coord_m
        h_eff = evaluate_outer_convection_coeff(s, conditions, h_g_profile=h_g_profile)
        T_gas = evaluate_gas_temperature(t_s, conditions)
        return cls._robin_residual_dim(T_K, x_m, y_m, nx, ny, material.k_W_per_mK, h_eff, T_gas)

    @classmethod
    def dimensionless_outer_robin_residual(
        cls,
        theta: torch.Tensor,
        x_star: torch.Tensor,
        y_star: torch.Tensor,
        t_star: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        material: MaterialProperties,
        conditions: ThermalConditions,
        nondim: Nondimensionalizer,
        *,
        s_coord_m: torch.Tensor | None = None,
        h_g_profile: BoundaryProfileFn | None = None,
    ) -> torch.Tensor:
        """Scaled outer Robin residual: dtheta/dn* + Bi_g*(theta - theta_gas(t*))."""
        x_m, _, t_s = nondim.coords_to_si(x_star, y_star, t_star)
        s = x_m if s_coord_m is None else s_coord_m
        h_eff = evaluate_outer_convection_coeff(s, conditions, h_g_profile=h_g_profile)
        bi_g = h_eff * (nondim.L / material.k_W_per_mK)
        theta_gas = nondim.temp_to_dimless(evaluate_gas_temperature(t_s, conditions))
        return cls._robin_residual_dimless(theta, x_star, y_star, nx, ny, bi_g, theta_gas)

    @classmethod
    def cooling_robin_boundary_residual(
        cls,
        T_K: torch.Tensor,
        x_m: torch.Tensor,
        y_m: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        material: MaterialProperties,
        conditions: ThermalConditions,
    ) -> torch.Tensor:
        """Cooling-hole wall Robin residual: -k*dT/dn - h_c*(T - T_cool) [W/m^2]."""
        if (
            conditions.bottom_cooling.h_W_per_m2K is None
            or conditions.bottom_cooling.T_inf_K is None
        ):
            raise ConfigurationError("Cooling-wall boundary requires h_W_per_m2K and T_inf_K")
        return cls._robin_residual_dim(
            T_K,
            x_m,
            y_m,
            nx,
            ny,
            material.k_W_per_mK,
            float(conditions.bottom_cooling.h_W_per_m2K),
            float(conditions.bottom_cooling.T_inf_K),
        )

    @classmethod
    def dimensionless_cooling_robin_residual(
        cls,
        theta: torch.Tensor,
        x_star: torch.Tensor,
        y_star: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        material: MaterialProperties,
        conditions: ThermalConditions,
        nondim: Nondimensionalizer,
    ) -> torch.Tensor:
        """Scaled cooling-hole wall Robin residual: dtheta/dn* + Bi_c*(theta - theta_cool)."""
        if (
            conditions.bottom_cooling.h_W_per_m2K is None
            or conditions.bottom_cooling.T_inf_K is None
        ):
            raise ConfigurationError("Cooling-wall boundary requires h_W_per_m2K and T_inf_K")
        bi_c = biot_number(
            float(conditions.bottom_cooling.h_W_per_m2K), nondim.L, material.k_W_per_mK
        )
        theta_cool = (float(conditions.bottom_cooling.T_inf_K) - nondim.T_ref) / nondim.delta_T
        return cls._robin_residual_dimless(theta, x_star, y_star, nx, ny, bi_c, theta_cool)
