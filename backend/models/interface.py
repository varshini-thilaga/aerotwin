"""M1-compatible AeroTwinModel wrapper for trained Baseline NN and 2D PINN models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from backend.inference.contracts import (
    ModelMetadata,
    PDEResidualModel,
    PDEResidualResult,
    PredictionResult,
    validate_coordinates,
)
from backend.inference.errors import ConfigurationError
from backend.models.baseline_nn import (
    BaselineThermalMLP,
    encode_condition_vector,
    get_git_hash,
    resolve_device,
)
from backend.models.pinn import ThermalPINN2D
from backend.physics.equations import HeatTransferEquations, autograd_grad
from backend.physics.nondim import Nondimensionalizer
from backend.physics.types import MaterialProperties, ReferenceScales, ThermalConditions


class AeroTwinModel(PDEResidualModel):
    """Unified SI-unit inference wrapper for BaselineThermalMLP and ThermalPINN2D."""

    def __init__(
        self,
        model: BaselineThermalMLP | ThermalPINN2D,
        *,
        scales: ReferenceScales | None = None,
        model_name: str = "aerotwin_thermal_model",
        model_version: str = "0.1.0",
        device: str | torch.device | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.nondim = Nondimensionalizer(scales or ReferenceScales())
        self.dtype = next(self.model.parameters()).dtype
        self.model_name = model_name
        self.model_version = model_version
        self.model_type = "pinn_2d" if isinstance(self.model, ThermalPINN2D) else "baseline_mlp"

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        model_name: str | None = None,
        device: str | torch.device | None = None,
    ) -> AeroTwinModel:
        """Load either a BaselineThermalMLP or ThermalPINN2D checkpoint into AeroTwinModel."""
        dev = resolve_device(device)
        payload = torch.load(Path(path), map_location=dev, weights_only=False)
        mtype = payload.get("model_type")
        if mtype == "pinn_2d":
            model, _ = ThermalPINN2D.load_checkpoint(path, device=dev)
        elif mtype == "baseline_mlp":
            model, _ = BaselineThermalMLP.load_checkpoint(path, device=dev)
        else:
            raise ConfigurationError(
                f"Unsupported checkpoint model_type for 2D inference: {mtype!r}"
            )

        raw_scales = payload.get("scales")
        scales = (
            ReferenceScales(**raw_scales) if isinstance(raw_scales, dict) else ReferenceScales()
        )
        return cls(
            model,
            scales=scales,
            model_name=model_name or f"aerotwin_{mtype}",
            device=dev,
        )

    def _build_metadata(self, conditions: ThermalConditions) -> ModelMetadata:
        return ModelMetadata(
            model_name=self.model_name,
            model_version=self.model_version,
            model_type=self.model_type,
            is_dummy=False,
            device=str(self.device),
            dtype="float64" if self.dtype == torch.float64 else "float32",
            seed=int(self.model.config.seed),
            git_hash=get_git_hash(),
            training_domain={
                "x_m": (conditions.domain.x_min_m, conditions.domain.x_max_m),
                "y_m": (conditions.domain.y_min_m, conditions.domain.y_max_m),
                "t_s": (0.0, conditions.domain.t_max_s),
            },
            notes="Trained PyTorch scientific ML model (not an ensemble; spread=None).",
        )

    def _prepare_inputs(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: ThermalConditions,
        *,
        requires_grad: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xs, ys, ts = self.nondim.coords_to_dimless(x_m, y_m, t_s)
        x_t = torch.tensor(
            xs[:, None], dtype=self.dtype, device=self.device, requires_grad=requires_grad
        )
        y_t = torch.tensor(
            ys[:, None], dtype=self.dtype, device=self.device, requires_grad=requires_grad
        )
        t_t = torch.tensor(
            ts[:, None], dtype=self.dtype, device=self.device, requires_grad=requires_grad
        )
        use_cond = getattr(self.model.config, "use_condition_inputs", False) or (
            isinstance(self.model, BaselineThermalMLP) and self.model.config.in_dim == 6
        )
        c_t = (
            encode_condition_vector(
                conditions,
                len(xs),
                dtype=self.dtype,
                device=self.device,
                T_ref_K=self.nondim.T_ref,
                delta_T_K=self.nondim.delta_T,
                t_ref_s=conditions.domain.t_max_s,
            )
            if use_cond
            else None
        )
        return x_t, y_t, t_t, c_t

    def _eval_theta(
        self,
        x_t: torch.Tensor,
        y_t: torch.Tensor,
        t_t: torch.Tensor,
        c_t: torch.Tensor | None,
    ) -> torch.Tensor:
        if isinstance(self.model, ThermalPINN2D):
            return self.model(x_t, y_t, t_t, cond_vec=c_t)
        parts = [x_t, y_t, t_t]
        if c_t is not None:
            parts.append(c_t)
        return self.model(torch.cat(parts, dim=1))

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
        allow_out_of_domain: bool = False,
    ) -> PredictionResult:
        """Predict SI temperature [K] and optional autograd gradients at (x_m, y_m, t_s)."""
        # Material properties enter PDE residual; forward prediction uses trained weights + scales.
        _ = material
        x, y, t = validate_coordinates(
            x_m, y_m, t_s, conditions.domain, allow_out_of_domain=allow_out_of_domain
        )
        x_t, y_t, t_t, c_t = self._prepare_inputs(
            x, y, t, conditions, requires_grad=return_gradients
        )

        if return_gradients:
            theta = self._eval_theta(x_t, y_t, t_t, c_t)
            dth_dx = autograd_grad(theta, x_t)
            dth_dy = autograd_grad(theta, y_t)
            dth_dt = autograd_grad(theta, t_t)
            dT_dx, dT_dy, dT_dt = self.nondim.grad_to_si(dth_dx, dth_dy, dth_dt)
            temp_K = self.nondim.temp_to_si(theta).detach().cpu().numpy().ravel().astype(np.float64)
            dx_np: NDArray[np.float64] | None = (
                dT_dx.detach().cpu().numpy().ravel().astype(np.float64)
            )
            dy_np: NDArray[np.float64] | None = (
                dT_dy.detach().cpu().numpy().ravel().astype(np.float64)
            )
            dt_np: NDArray[np.float64] | None = (
                dT_dt.detach().cpu().numpy().ravel().astype(np.float64)
            )
        else:
            with torch.no_grad():
                theta = self._eval_theta(x_t, y_t, t_t, c_t)
            temp_K = self.nondim.temp_to_si(theta).cpu().numpy().ravel().astype(np.float64)
            dx_np = dy_np = dt_np = None

        return PredictionResult(
            temperature_K=temp_K,
            dT_dx_K_per_m=dx_np,
            dT_dy_K_per_m=dy_np,
            dT_dt_K_per_s=dt_np,
            ensemble_spread_K=None if not return_spread else np.zeros_like(temp_K),
            metadata=self._build_metadata(conditions),
        )

    def compute_pde_residual(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: ThermalConditions,
        material: MaterialProperties,
        *,
        allow_out_of_domain: bool = False,
    ) -> PDEResidualResult:
        """Evaluate scaled and dimensional (K/s) PDE residuals at (x_m, y_m, t_s)."""
        x, y, t = validate_coordinates(
            x_m, y_m, t_s, conditions.domain, allow_out_of_domain=allow_out_of_domain
        )
        x_t, y_t, t_t, c_t = self._prepare_inputs(x, y, t, conditions, requires_grad=True)
        theta = self._eval_theta(x_t, y_t, t_t, c_t)
        r_scaled_t = HeatTransferEquations.dimensionless_pde_residual(
            theta, x_t, y_t, t_t, material, conditions, self.nondim
        )
        r_scaled = r_scaled_t.detach().cpu().numpy().ravel().astype(np.float64)
        r_K_per_s = r_scaled * (self.nondim.delta_T / self.nondim.t_c)
        return PDEResidualResult(
            residual_K_per_s=r_K_per_s,
            residual_scaled=r_scaled,
            l2_norm_scaled=float(np.sqrt(np.mean(r_scaled**2))),
            max_abs_scaled=float(np.max(np.abs(r_scaled))),
        )


def export_model_info(model: AeroTwinModel) -> dict[str, Any]:
    """Return lightweight dictionary summary of an AeroTwinModel instance."""
    return {
        "model_name": model.model_name,
        "model_version": model.model_version,
        "model_type": model.model_type,
        "device": str(model.device),
        "n_params": sum(p.numel() for p in model.model.parameters() if p.requires_grad),
    }
