"""Nondimensionalization utilities and dimensionless heat-transfer groups."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from backend.inference.errors import ValidationError
from backend.physics.types import MaterialProperties, ReferenceScales, ThermalConditions


def _check_positive_scalar(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValidationError(f"{name} must be finite and strictly positive, got {value!r}")
    return val


def _check_non_negative_scalar(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValidationError(f"{name} must be finite and non-negative, got {value!r}")
    return val


def fourier_number[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
    alpha_m2_per_s: float,
    t_s: ArrayOrTensor | float,
    L_ref_m: float,
) -> ArrayOrTensor | float:
    """Compute Fourier number Fo = alpha * t / L^2 (dimensionless diffusion time)."""
    alpha = _check_positive_scalar(alpha_m2_per_s, "alpha_m2_per_s")
    L = _check_positive_scalar(L_ref_m, "L_ref_m")
    if isinstance(t_s, (int, float)):
        t_val = _check_non_negative_scalar(float(t_s), "t_s")
        return alpha * t_val / (L**2)
    return t_s * (alpha / (L**2))


def biot_number(
    h_W_per_m2K: float,
    L_ref_m: float,
    k_W_per_mK: float,
) -> float:
    """Compute Biot number Bi = h * L / k (ratio of convective to conductive resistance)."""
    h = _check_non_negative_scalar(h_W_per_m2K, "h_W_per_m2K")
    L = _check_positive_scalar(L_ref_m, "L_ref_m")
    k = _check_positive_scalar(k_W_per_mK, "k_W_per_mK")
    return h * L / k


def diffusivity_ratio(alpha_m2_per_s: float, alpha_ref_m2_per_s: float) -> float:
    """Compute dimensionless diffusivity ratio alpha* = alpha / alpha_ref."""
    alpha = _check_positive_scalar(alpha_m2_per_s, "alpha_m2_per_s")
    alpha_ref = _check_positive_scalar(alpha_ref_m2_per_s, "alpha_ref_m2_per_s")
    return alpha / alpha_ref


def dimensionless_source[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
    Q_W_per_m3: ArrayOrTensor | float,
    t_c_s: float,
    rho_kg_per_m3: float,
    cp_J_per_kgK: float,
    delta_T_K: float,
) -> ArrayOrTensor | float:
    """Convert volumetric heat source Q (W/m^3) to Q* = Q * t_c / (rho * cp * delta_T)."""
    t_c = _check_positive_scalar(t_c_s, "t_c_s")
    rho = _check_positive_scalar(rho_kg_per_m3, "rho_kg_per_m3")
    cp = _check_positive_scalar(cp_J_per_kgK, "cp_J_per_kgK")
    dT = _check_positive_scalar(delta_T_K, "delta_T_K")
    scale = t_c / (rho * cp * dT)
    return Q_W_per_m3 * scale


@dataclass(frozen=True)
class DimensionlessSummary:
    """Summary of characteristic scales and dimensionless groups for a problem setup."""

    L_ref_m: float
    t_c_s: float
    T_ref_K: float
    delta_T_K: float
    alpha_ref_m2_per_s: float
    diffusivity_ratio: float
    fourier_number_at_t_max: float
    biot_gas: float
    biot_cooling: float


class Nondimensionalizer:
    """Reusable SI <-> dimensionless converter for both NumPy arrays and PyTorch tensors."""

    def __init__(self, scales: ReferenceScales | None = None) -> None:
        self.scales = scales or ReferenceScales()

    @property
    def L(self) -> float:
        """Characteristic length scale L in meters."""
        return self.scales.L_ref_m

    @property
    def t_c(self) -> float:
        """Characteristic diffusion time t_c = L^2 / alpha_ref in seconds."""
        return self.scales.t_ref_s

    @property
    def T_ref(self) -> float:
        """Reference temperature offset T_ref in Kelvin."""
        return self.scales.T_ref_K

    @property
    def delta_T(self) -> float:
        """Characteristic temperature span delta_T in Kelvin."""
        return self.scales.delta_T_K

    def coords_to_dimless[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self,
        x_m: ArrayOrTensor,
        y_m: ArrayOrTensor,
        t_s: ArrayOrTensor,
    ) -> tuple[ArrayOrTensor, ArrayOrTensor, ArrayOrTensor]:
        """Map SI (x, y, t) to dimensionless (x*, y*, t*) = (x/L, y/L, t/t_c)."""
        return x_m / self.L, y_m / self.L, t_s / self.t_c

    def coords_to_si[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self,
        x_star: ArrayOrTensor,
        y_star: ArrayOrTensor,
        t_star: ArrayOrTensor,
    ) -> tuple[ArrayOrTensor, ArrayOrTensor, ArrayOrTensor]:
        """Map dimensionless (x*, y*, t*) back to SI (x, y, t) = (L*x*, L*y*, t_c*t*)."""
        return x_star * self.L, y_star * self.L, t_star * self.t_c

    def temp_to_dimless[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self, T_K: ArrayOrTensor
    ) -> ArrayOrTensor:
        """Map temperature T (K) to dimensionless theta = (T - T_ref) / delta_T."""
        return (T_K - self.T_ref) / self.delta_T

    def temp_to_si[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self, theta: ArrayOrTensor
    ) -> ArrayOrTensor:
        """Map dimensionless theta back to Kelvin T = T_ref + delta_T * theta."""
        return self.T_ref + theta * self.delta_T

    def grad_to_si[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self,
        dtheta_dx_star: ArrayOrTensor,
        dtheta_dy_star: ArrayOrTensor,
        dtheta_dt_star: ArrayOrTensor,
    ) -> tuple[ArrayOrTensor, ArrayOrTensor, ArrayOrTensor]:
        """Convert dimensionless derivatives to SI (dT/dx, dT/dy, dT/dt) via chain rule."""
        spatial_scale = self.delta_T / self.L
        time_scale = self.delta_T / self.t_c
        return (
            dtheta_dx_star * spatial_scale,
            dtheta_dy_star * spatial_scale,
            dtheta_dt_star * time_scale,
        )

    def grad_to_dimless[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self,
        dT_dx: ArrayOrTensor,
        dT_dy: ArrayOrTensor,
        dT_dt: ArrayOrTensor,
    ) -> tuple[ArrayOrTensor, ArrayOrTensor, ArrayOrTensor]:
        """Convert SI derivatives (dT/dx, dT/dy, dT/dt) to dimensionless derivatives."""
        inv_spatial = self.L / self.delta_T
        inv_time = self.t_c / self.delta_T
        return dT_dx * inv_spatial, dT_dy * inv_spatial, dT_dt * inv_time

    def pde_residual_to_si[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self, r_star: ArrayOrTensor
    ) -> ArrayOrTensor:
        """Convert dimensionless PDE residual r* to K/s: r_dim = (delta_T / t_c) * r*."""
        return r_star * (self.delta_T / self.t_c)

    def pde_residual_to_dimless[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self, r_dim: ArrayOrTensor
    ) -> ArrayOrTensor:
        """Convert dimensional PDE residual (K/s) to dimensionless r* = (t_c / delta_T) * r_dim."""
        return r_dim * (self.t_c / self.delta_T)

    def robin_residual_to_si[ArrayOrTensor: (NDArray[np.float64], torch.Tensor)](
        self,
        r_robin_star: ArrayOrTensor,
        k_W_per_mK: float,
    ) -> ArrayOrTensor:
        """Convert scaled Robin residual dtheta/dn* + Bi*(theta - theta_inf) to W/m^2.

        Under outward-normal convention `-k dT/dn - h(T - T_inf) = -(k * delta_T / L) * r*`.
        """
        k = _check_positive_scalar(k_W_per_mK, "k_W_per_mK")
        return r_robin_star * (-k * self.delta_T / self.L)

    def compute_groups(
        self,
        material: MaterialProperties,
        conditions: ThermalConditions,
    ) -> DimensionlessSummary:
        """Compute Fourier number, Biot numbers, and diffusivity ratio for a setup."""
        alpha = material.alpha_m2_per_s
        h_top_eff = conditions.effective_h_top_W_per_m2K or 0.0
        h_bot = conditions.bottom_cooling.h_W_per_m2K or 0.0
        fo_max = float(fourier_number(alpha, conditions.domain.t_max_s, self.L))
        return DimensionlessSummary(
            L_ref_m=self.L,
            t_c_s=self.t_c,
            T_ref_K=self.T_ref,
            delta_T_K=self.delta_T,
            alpha_ref_m2_per_s=self.scales.alpha_ref_m2_per_s,
            diffusivity_ratio=diffusivity_ratio(alpha, self.scales.alpha_ref_m2_per_s),
            fourier_number_at_t_max=fo_max,
            biot_gas=biot_number(h_top_eff, self.L, material.k_W_per_mK),
            biot_cooling=biot_number(h_bot, self.L, material.k_W_per_mK),
        )
