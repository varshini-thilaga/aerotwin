"""Clearly labeled dummy implementation of the AeroTwin M1 scientific engine contract.

This module enables Persons 2, 3, and 4 to develop and test integrations against
exact SI shapes, dtypes, units, and schemas before trained PINN models land in M5-M12.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.inference.contracts import (
    INTERFACE_SCHEMA_VERSION,
    FieldGridSpec,
    FieldPredictionResult,
    ModelMetadata,
    ObservationBatch,
    ParameterEstimateResult,
    PDEResidualResult,
    PredictionRequest,
    PredictionResult,
    ReliabilityAssessment,
    ThermalAnalysisResult,
    ThermalThresholds,
    TrainableParameterInfo,
    validate_coordinates,
)
from backend.inference.errors import ValidationError
from backend.physics.types import (
    UNITS,
    MaterialProperties,
    ReferenceScales,
    ThermalConditions,
)


class DummyThermalEngine:
    """Placeholder analytical surrogate implementing the full ScientificEngine protocol.

    WARNING: This is a dummy M1 interface stub (`is_dummy=True`), NOT a trained
    PINN or converged numerical solver.
    """

    def __init__(
        self,
        *,
        reference_scales: ReferenceScales | None = None,
        training_domain: dict[str, tuple[float, float]] | None = None,
        seed: int = 0,
    ) -> None:
        self.reference_scales = reference_scales or ReferenceScales()
        self.seed = int(seed)
        self.training_domain: dict[str, tuple[float, float]] = training_domain or {
            "x_m": (0.0, 0.02),
            "y_m": (0.0, 0.01),
            "t_s": (0.0, 20.0),
            "h_scale": (0.5, 2.0),
            "k_W_per_mK": (10.0, 40.0),
        }
        self._dummy_alpha_scale: float = 1.0
        self._dummy_h_scale: float = 1.0
        self.metadata = ModelMetadata(
            model_name="aerotwin_dummy_surrogate",
            model_version="0.1.0-dummy",
            model_type="dummy_analytical_surrogate",
            is_dummy=True,
            schema_version=INTERFACE_SCHEMA_VERSION,
            device="cpu",
            dtype="float64",
            seed=self.seed,
            training_domain=dict(self.training_domain),
            notes="M1 placeholder implementation for interface testing; not a trained model.",
        )

    def _eval_surrogate_and_derivatives(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: ThermalConditions,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Evaluate smooth surrogate T(x, y, t) and exact first/second partial derivatives."""
        Lx = conditions.domain.Lx_m
        Ly = conditions.domain.Ly_m
        t_ramp = conditions.gas_ramp_time_s
        T0 = conditions.initial_temperature_K
        dT_span = conditions.peak_gas_temperature_K - T0

        tau = np.minimum(t_s / t_ramp, 1.0)
        half_pi_tau = 0.5 * math.pi * tau
        g_t = np.sin(half_pi_tau) ** 2
        dg_dt = np.where(
            t_s < t_ramp,
            (0.5 * math.pi / t_ramp) * np.sin(math.pi * tau),
            0.0,
        )

        # Smooth spatial shape: hotter at y=Ly (gas side), cooler at y=0 (cooling wall).
        f_y = 0.2 + 0.8 * (y_m / Ly)
        df_dy = np.full_like(y_m, 0.8 / Ly)
        d2f_dy2 = np.zeros_like(y_m)

        k_x = math.pi / Lx
        h_x = 1.0 - 0.05 * np.cos(k_x * x_m)
        dh_dx = 0.05 * k_x * np.sin(k_x * x_m)
        d2h_dx2 = 0.05 * (k_x**2) * np.cos(k_x * x_m)

        T_K = T0 + dT_span * g_t * f_y * h_x
        dT_dt = dT_span * dg_dt * f_y * h_x
        dT_dx = dT_span * g_t * f_y * dh_dx
        dT_dy = dT_span * g_t * df_dy * h_x
        d2T_dx2 = dT_span * g_t * f_y * d2h_dx2
        d2T_dy2 = dT_span * g_t * d2f_dy2 * h_x
        return T_K, dT_dx, dT_dy, dT_dt, d2T_dx2, d2T_dy2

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
        req = PredictionRequest(
            x_m=x_m,
            y_m=y_m,
            t_s=t_s,
            conditions=conditions,
            material=material,
            return_gradients=return_gradients,
            return_spread=return_spread,
        )
        T_K, dT_dx, dT_dy, dT_dt, _, _ = self._eval_surrogate_and_derivatives(
            req.x_m, req.y_m, req.t_s, req.conditions
        )
        spread = (
            0.02 * np.abs(T_K - req.conditions.initial_temperature_K) + 0.5
            if req.return_spread
            else None
        )
        return PredictionResult(
            temperature_K=T_K,
            dT_dx_K_per_m=dT_dx if req.return_gradients else None,
            dT_dy_K_per_m=dT_dy if req.return_gradients else None,
            dT_dt_K_per_s=dT_dt if req.return_gradients else None,
            ensemble_spread_K=spread,
            metadata=self.metadata,
        )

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
        T_grid, Y_grid, X_grid = np.meshgrid(grid.t_s, grid.y_m, grid.x_m, indexing="ij")
        flat_res = self.predict(
            X_grid.ravel(),
            Y_grid.ravel(),
            T_grid.ravel(),
            conditions,
            material,
            return_gradients=return_gradients,
            return_spread=return_spread,
        )
        shape = grid.shape

        def _reshape_opt(arr: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
            return None if arr is None else arr.reshape(shape)

        return FieldPredictionResult(
            x_m=grid.x_m,
            y_m=grid.y_m,
            t_s=grid.t_s,
            temperature_K=flat_res.temperature_K.reshape(shape),
            dT_dx_K_per_m=_reshape_opt(flat_res.dT_dx_K_per_m),
            dT_dy_K_per_m=_reshape_opt(flat_res.dT_dy_K_per_m),
            dT_dt_K_per_s=_reshape_opt(flat_res.dT_dt_K_per_s),
            ensemble_spread_K=_reshape_opt(flat_res.ensemble_spread_K),
            metadata=self.metadata,
        )

    def compute_pde_residual(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: ThermalConditions,
        material: MaterialProperties,
    ) -> PDEResidualResult:
        """Compute dimensional and scaled heat-equation residuals at pointwise coordinates."""
        x, y, t = validate_coordinates(x_m, y_m, t_s, conditions.domain)
        _, _, _, dT_dt, d2T_dx2, d2T_dy2 = self._eval_surrogate_and_derivatives(x, y, t, conditions)
        alpha = material.alpha_m2_per_s * self._dummy_alpha_scale
        q_term = conditions.nominal_heat_source_W_per_m3 / (
            material.rho_kg_per_m3 * material.cp_J_per_kgK
        )
        res_dim = dT_dt - alpha * (d2T_dx2 + d2T_dy2) - q_term
        res_scaled = res_dim * (self.reference_scales.t_ref_s / self.reference_scales.delta_T_K)
        return PDEResidualResult(
            residual_K_per_s=res_dim,
            residual_scaled=res_scaled,
            l2_norm_scaled=float(np.sqrt(np.mean(res_scaled**2))),
            max_abs_scaled=float(np.max(np.abs(res_scaled))),
        )

    def assess_reliability(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: ThermalConditions,
        material: MaterialProperties,
    ) -> ReliabilityAssessment:
        """Evaluate dummy reliability flags, including out-of-training-range detection."""
        x, y, t = validate_coordinates(x_m, y_m, t_s, conditions.domain, allow_out_of_domain=True)
        out_of_domain = (
            (x < 0.0)
            | (x > conditions.domain.Lx_m)
            | (y < 0.0)
            | (y > conditions.domain.Ly_m)
            | (t < 0.0)
            | (t > conditions.domain.t_max_s)
        )

        x_lo, x_hi = self.training_domain["x_m"]
        y_lo, y_hi = self.training_domain["y_m"]
        t_lo, t_hi = self.training_domain["t_s"]
        h_lo, h_hi = self.training_domain["h_scale"]
        k_lo, k_hi = self.training_domain["k_W_per_mK"]

        param_ood = not (h_lo <= conditions.h_scale <= h_hi and k_lo <= material.k_W_per_mK <= k_hi)
        coord_ood = (x < x_lo) | (x > x_hi) | (y < y_lo) | (y > y_hi) | (t < t_lo) | (t > t_hi)
        out_of_training_range = coord_ood | np.full_like(coord_ood, param_ood, dtype=bool)

        clipped_x = np.clip(x, 0.0, conditions.domain.Lx_m)
        clipped_y = np.clip(y, 0.0, conditions.domain.Ly_m)
        clipped_t = np.clip(t, 0.0, conditions.domain.t_max_s)
        pred = self.predict(
            clipped_x, clipped_y, clipped_t, conditions, material, return_spread=True
        )
        assert pred.ensemble_spread_K is not None
        uncertainty = np.where(
            out_of_training_range, pred.ensemble_spread_K * 4.0, pred.ensemble_spread_K
        )

        res = self.compute_pde_residual(clipped_x, clipped_y, clipped_t, conditions, material)
        high_uncertainty = uncertainty > 25.0
        high_pde_residual = np.abs(res.residual_scaled) > 1.0
        flags = {
            "out_of_domain": out_of_domain,
            "out_of_training_range": out_of_training_range,
            "high_uncertainty": high_uncertainty,
            "high_pde_residual": high_pde_residual,
        }
        is_reliable = ~(out_of_domain | out_of_training_range | high_uncertainty)
        return ReliabilityAssessment(
            uncertainty_K=uncertainty,
            reliability_flags=flags,
            is_reliable=is_reliable,
            diagnostics={
                "is_dummy": True,
                "param_out_of_training_range": param_ood,
                "max_uncertainty_K": float(np.max(uncertainty)),
                "mean_uncertainty_K": float(np.mean(uncertainty)),
                "pde_l2_norm_scaled": res.l2_norm_scaled,
            },
            metadata=self.metadata,
        )

    def estimate_parameters(
        self,
        observations: ObservationBatch,
        *,
        estimate_alpha: bool = True,
        estimate_h: bool = False,
    ) -> ParameterEstimateResult:
        """Return placeholder inverse estimates with explicit M1 dummy warning."""
        if not estimate_alpha and not estimate_h:
            raise ValidationError("At least one of estimate_alpha or estimate_h must be True")
        estimates: dict[str, float] = {}
        uncertainties: dict[str, float] = {}
        units: dict[str, str] = {}
        if estimate_alpha:
            base_alpha = (
                observations.known_material.alpha_m2_per_s
                if observations.known_material is not None
                else self.reference_scales.alpha_ref_m2_per_s
            )
            estimates["alpha_m2_per_s"] = float(base_alpha * self._dummy_alpha_scale)
            uncertainties["alpha_m2_per_s"] = float(0.1 * base_alpha)
            units["alpha_m2_per_s"] = UNITS["thermal_diffusivity"]
        if estimate_h:
            base_h = observations.conditions.effective_h_top_W_per_m2K or 1000.0
            estimates["h_top_W_per_m2K"] = float(base_h * self._dummy_h_scale)
            uncertainties["h_top_W_per_m2K"] = float(0.1 * base_h)
            units["h_top_W_per_m2K"] = UNITS["heat_transfer_coefficient"]

        warnings = [
            "DummyThermalEngine does not run real inverse optimization (implemented in M7).",
            "Temperature observations alone cannot uniquely separate k from rho*cp.",
        ]
        if estimate_h:
            warnings.append("Robin boundary data primarily constrains the ratio h/k.")

        return ParameterEstimateResult(
            estimates=estimates,
            uncertainties=uncertainties,
            units=units,
            sensitivity={
                "is_dummy": True,
                "fisher_condition_number": float("nan"),
                "observation_count": int(observations.temperature_K.size),
            },
            identifiability_warnings=warnings,
            converged=False,
            metadata=self.metadata,
        )

    def analyze_thermal(
        self,
        field: FieldPredictionResult,
        *,
        reference_field: FieldPredictionResult | None = None,
        thresholds: ThermalThresholds | None = None,
    ) -> ThermalAnalysisResult:
        """Compute hotspot coordinates, gradient maxima, and four illustrative diagnostic flags."""
        thresh = thresholds or ThermalThresholds()
        T = field.temperature_K
        max_idx = tuple(int(i) for i in np.unravel_index(int(np.argmax(T)), T.shape))
        max_temp = float(T[max_idx])
        min_temp = float(np.min(T))
        hotspot_coords = (
            float(field.x_m[max_idx[2]]),
            float(field.y_m[max_idx[1]]),
            float(field.t_s[max_idx[0]]),
        )

        if field.dT_dx_K_per_m is not None and field.dT_dy_K_per_m is not None:
            dT_dx = field.dT_dx_K_per_m
            dT_dy = field.dT_dy_K_per_m
        else:
            _, dT_dy, dT_dx = np.gradient(T, field.t_s, field.y_m, field.x_m)

        grad_mag = np.hypot(dT_dx, dT_dy)
        grad_idx = tuple(int(i) for i in np.unravel_index(int(np.argmax(grad_mag)), grad_mag.shape))
        max_grad = float(grad_mag[grad_idx])
        grad_coords = (
            float(field.x_m[grad_idx[2]]),
            float(field.y_m[grad_idx[1]]),
            float(field.t_s[grad_idx[0]]),
        )
        spatial_var = np.max(T, axis=(1, 2)) - np.min(T, axis=(1, 2))

        if reference_field is not None:
            if reference_field.temperature_K.shape != T.shape:
                raise ValidationError("reference_field shape must match field shape")
            max_dev = float(np.max(np.abs(T - reference_field.temperature_K)))
        else:
            max_dev = 0.0

        max_unc = (
            float(np.max(field.ensemble_spread_K)) if field.ensemble_spread_K is not None else 0.0
        )

        flags = {
            "high_temperature": max_temp > thresh.max_temperature_K,
            "high_gradient": max_grad > thresh.max_gradient_K_per_m,
            "reference_deviation": max_dev > thresh.max_deviation_K,
            "high_uncertainty": max_unc > thresh.max_uncertainty_K,
        }
        active_count = sum(int(v) for v in flags.values())
        severity_map = {0: "nominal", 1: "elevated", 2: "high", 3: "critical", 4: "critical"}
        return ThermalAnalysisResult(
            max_temperature_K=max_temp,
            min_temperature_K=min_temp,
            max_gradient_K_per_m=max_grad,
            hotspot_coordinates_m=hotspot_coords,
            max_gradient_coordinates_m=grad_coords,
            spatial_variation_K=spatial_var,
            severity=severity_map[active_count],
            flags=flags,
            thresholds_used=thresh,
            metadata=self.metadata,
        )

    def trainable_parameters(self) -> Sequence[TrainableParameterInfo]:
        """Expose dummy scalar physical multipliers satisfying TrainableThermalModel."""
        return (
            TrainableParameterInfo(
                name="dummy_alpha_scale",
                value_si=self._dummy_alpha_scale,
                unit=UNITS["dimensionless"],
                lower_bound=0.1,
                upper_bound=10.0,
                requires_grad=False,
            ),
            TrainableParameterInfo(
                name="dummy_h_scale",
                value_si=self._dummy_h_scale,
                unit=UNITS["dimensionless"],
                lower_bound=0.1,
                upper_bound=10.0,
                requires_grad=False,
            ),
        )

    def get_state_dict(self) -> dict[str, Any]:
        """Return serializable state dictionary for checkpointing."""
        return {
            "dummy_alpha_scale": self._dummy_alpha_scale,
            "dummy_h_scale": self._dummy_h_scale,
            "seed": self.seed,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore dummy engine state from a serialized state dictionary."""
        if "dummy_alpha_scale" not in state or "dummy_h_scale" not in state:
            raise ValidationError("Missing required keys in DummyThermalEngine state dict")
        self._dummy_alpha_scale = float(state["dummy_alpha_scale"])
        self._dummy_h_scale = float(state["dummy_h_scale"])
        if "seed" in state:
            self.seed = int(state["seed"])
