"""Physics-informed loss terms for 1D and 2D transient heat conduction PINNs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import torch
from torch import nn

from backend.inference.errors import ValidationError
from backend.models.pinn import ThermalPINN1D, ThermalPINN2D
from backend.physics.equations import HeatTransferEquations, autograd_grad
from backend.physics.nondim import Nondimensionalizer, diffusivity_ratio, dimensionless_source
from backend.physics.types import MaterialProperties, ThermalConditions


@dataclass(frozen=True)
class LossWeights:
    """Loss weights for L = lambda_d*L_data + lambda_p*L_phys + lambda_b*L_bc + lambda_ic*L_ic."""

    lambda_data: float = 1.0
    lambda_phys: float = 1.0
    lambda_bc: float = 1.0
    lambda_ic: float = 0.0

    def __post_init__(self) -> None:
        for name, val in (
            ("lambda_data", self.lambda_data),
            ("lambda_phys", self.lambda_phys),
            ("lambda_bc", self.lambda_bc),
            ("lambda_ic", self.lambda_ic),
        ):
            if val < 0.0:
                raise ValidationError(f"{name} must be non-negative, got {val}")

    def to_dict(self) -> dict[str, float]:
        """Serialize loss weights to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class PINNLossBreakdown:
    """Scalar loss breakdown for logging and verification."""

    total_loss: float
    data_loss: float
    phys_loss: float
    bc_loss: float
    bc_outer_loss: float
    bc_cooling_loss: float
    ic_loss: float

    def to_dict(self) -> dict[str, float]:
        """Serialize loss breakdown to a plain dictionary."""
        return asdict(self)


def compute_1d_pinn_loss(
    model: ThermalPINN1D,
    *,
    x_phys_star: torch.Tensor,
    t_phys_star: torch.Tensor,
    x_bc_left_star: torch.Tensor,
    t_bc_left_star: torch.Tensor,
    x_bc_right_star: torch.Tensor,
    t_bc_right_star: torch.Tensor,
    biot_right: float,
    theta_inf_right: float,
    alpha_star: float = 1.0,
    Q_star: float = 0.0,
    x_data_star: torch.Tensor | None = None,
    t_data_star: torch.Tensor | None = None,
    theta_data: torch.Tensor | None = None,
    x_ic_star: torch.Tensor | None = None,
    theta_0: float = 0.0,
    weights: LossWeights | None = None,
) -> tuple[torch.Tensor, PINNLossBreakdown]:
    """Compute 1D slab PINN loss (insulated x=0, Robin x=L)."""
    w = weights or LossWeights()
    # 1. PDE residual at interior collocation points
    theta_p, _, dtheta_dt, d2theta_dx2 = model.forward_with_derivatives(x_phys_star, t_phys_star)
    _ = theta_p
    r_pde = dtheta_dt - float(alpha_star) * d2theta_dx2 - float(Q_star)
    l_phys = torch.mean(r_pde * r_pde)

    # 2. Left boundary (x* = 0, outward normal n_x = -1 -> dtheta/dn* = -dtheta/dx* = 0)
    theta_l = model(x_bc_left_star, t_bc_left_star)
    dtheta_dx_l = autograd_grad(theta_l, x_bc_left_star)
    l_bc_left = torch.mean(dtheta_dx_l * dtheta_dx_l)

    # 3. Right boundary (x* = L*, outward normal n_x = +1 -> dtheta/dx* + Bi*(theta - theta_inf))
    theta_r = model(x_bc_right_star, t_bc_right_star)
    dtheta_dx_r = autograd_grad(theta_r, x_bc_right_star)
    r_bc_right = dtheta_dx_r + float(biot_right) * (theta_r - float(theta_inf_right))
    l_bc_right = torch.mean(r_bc_right * r_bc_right)

    l_bc = 0.5 * (l_bc_left + l_bc_right)

    # 4. Data observation loss (optional)
    if x_data_star is not None and t_data_star is not None and theta_data is not None:
        theta_pred = model(x_data_star, t_data_star)
        l_data = torch.mean((theta_pred - theta_data) ** 2)
    else:
        l_data = torch.zeros_like(l_phys)

    # 5. Initial condition loss (zero when hard_ic=True unless explicitly weighted)
    if x_ic_star is not None and w.lambda_ic > 0.0:
        t_zero = torch.zeros_like(x_ic_star)
        theta_ic = model(x_ic_star, t_zero)
        l_ic = torch.mean((theta_ic - float(theta_0)) ** 2)
    else:
        l_ic = torch.zeros_like(l_phys)

    total = (
        w.lambda_data * l_data + w.lambda_phys * l_phys + w.lambda_bc * l_bc + w.lambda_ic * l_ic
    )
    breakdown = PINNLossBreakdown(
        total_loss=float(total.detach().item()),
        data_loss=float(l_data.detach().item()),
        phys_loss=float(l_phys.detach().item()),
        bc_loss=float(l_bc.detach().item()),
        bc_outer_loss=float(l_bc_right.detach().item()),
        bc_cooling_loss=float(l_bc_left.detach().item()),
        ic_loss=float(l_ic.detach().item()),
    )
    return total, breakdown


def compute_2d_pinn_loss(
    model: ThermalPINN2D,
    *,
    material: MaterialProperties,
    conditions: ThermalConditions,
    nondim: Nondimensionalizer,
    x_phys_star: torch.Tensor,
    y_phys_star: torch.Tensor,
    t_phys_star: torch.Tensor,
    cond_phys: torch.Tensor | None = None,
    x_outer_star: torch.Tensor | None = None,
    y_outer_star: torch.Tensor | None = None,
    t_outer_star: torch.Tensor | None = None,
    nx_outer: torch.Tensor | None = None,
    ny_outer: torch.Tensor | None = None,
    cond_outer: torch.Tensor | None = None,
    x_cool_star: torch.Tensor | None = None,
    y_cool_star: torch.Tensor | None = None,
    t_cool_star: torch.Tensor | None = None,
    nx_cool: torch.Tensor | None = None,
    ny_cool: torch.Tensor | None = None,
    cond_cool: torch.Tensor | None = None,
    x_data_star: torch.Tensor | None = None,
    y_data_star: torch.Tensor | None = None,
    t_data_star: torch.Tensor | None = None,
    theta_data: torch.Tensor | None = None,
    cond_data: torch.Tensor | None = None,
    x_ic_star: torch.Tensor | None = None,
    y_ic_star: torch.Tensor | None = None,
    cond_ic: torch.Tensor | None = None,
    weights: LossWeights | None = None,
) -> tuple[torch.Tensor, PINNLossBreakdown]:
    """Compute 2D turbine-blade PINN loss using HeatTransferEquations dimensionless residuals."""
    w = weights or LossWeights()
    # 1. PDE residual: dtheta/dt* - alpha* * (d2theta/dx*2 + d2theta/dy*2) - Q*
    theta_p, dtheta_dx, dtheta_dy, dtheta_dt, d2theta_dx2, d2theta_dy2 = (
        model.forward_with_derivatives(
            x_phys_star,
            y_phys_star,
            t_phys_star,
            cond_vec=cond_phys,
        )
    )
    _ = (theta_p, dtheta_dx, dtheta_dy)
    alpha_star = diffusivity_ratio(material.alpha_m2_per_s, nondim.scales.alpha_ref_m2_per_s)
    Q_star = dimensionless_source(
        float(conditions.nominal_heat_source_W_per_m3),
        nondim.t_c,
        material.rho_kg_per_m3,
        material.cp_J_per_kgK,
        nondim.delta_T,
    )
    r_pde = dtheta_dt - alpha_star * (d2theta_dx2 + d2theta_dy2) - Q_star
    l_phys = torch.mean(r_pde * r_pde)

    # 2. Outer Robin boundary residual: dtheta/dn* + Bi_g * (theta - theta_gas(t*))
    bc_terms: list[torch.Tensor] = []
    if (
        x_outer_star is not None
        and y_outer_star is not None
        and t_outer_star is not None
        and nx_outer is not None
        and ny_outer is not None
    ):
        theta_out = model(x_outer_star, y_outer_star, t_outer_star, cond_vec=cond_outer)
        r_outer = HeatTransferEquations.dimensionless_outer_robin_residual(
            theta_out,
            x_outer_star,
            y_outer_star,
            t_outer_star,
            nx_outer,
            ny_outer,
            material,
            conditions,
            nondim,
        )
        l_bc_outer = torch.mean(r_outer * r_outer)
        bc_terms.append(l_bc_outer)
    else:
        l_bc_outer = torch.zeros_like(l_phys)

    # 3. Cooling-hole Robin boundary residual: dtheta/dn* + Bi_c * (theta - theta_cool)
    if (
        x_cool_star is not None
        and y_cool_star is not None
        and t_cool_star is not None
        and nx_cool is not None
        and ny_cool is not None
    ):
        theta_cool = model(x_cool_star, y_cool_star, t_cool_star, cond_vec=cond_cool)
        r_cool = HeatTransferEquations.dimensionless_cooling_robin_residual(
            theta_cool,
            x_cool_star,
            y_cool_star,
            nx_cool,
            ny_cool,
            material,
            conditions,
            nondim,
        )
        l_bc_cool = torch.mean(r_cool * r_cool)
        bc_terms.append(l_bc_cool)
    else:
        l_bc_cool = torch.zeros_like(l_phys)

    l_bc = torch.stack(bc_terms).mean() if bc_terms else torch.zeros_like(l_phys)

    # 4. Sparse sensor / reference data loss
    if (
        x_data_star is not None
        and y_data_star is not None
        and t_data_star is not None
        and theta_data is not None
    ):
        theta_pred = model(x_data_star, y_data_star, t_data_star, cond_vec=cond_data)
        l_data = torch.mean((theta_pred - theta_data) ** 2)
    else:
        l_data = torch.zeros_like(l_phys)

    # 5. Initial condition residual (0 when hard_ic=True unless explicitly weighted)
    if x_ic_star is not None and y_ic_star is not None and w.lambda_ic > 0.0:
        t_zero = torch.zeros_like(x_ic_star)
        theta_ic = model(x_ic_star, y_ic_star, t_zero, cond_vec=cond_ic)
        r_ic = HeatTransferEquations.dimensionless_initial_condition_residual(
            theta_ic, conditions, nondim
        )
        l_ic = torch.mean(r_ic * r_ic)
    else:
        l_ic = torch.zeros_like(l_phys)

    total = (
        w.lambda_data * l_data + w.lambda_phys * l_phys + w.lambda_bc * l_bc + w.lambda_ic * l_ic
    )
    breakdown = PINNLossBreakdown(
        total_loss=float(total.detach().item()),
        data_loss=float(l_data.detach().item()),
        phys_loss=float(l_phys.detach().item()),
        bc_loss=float(l_bc.detach().item()),
        bc_outer_loss=float(l_bc_outer.detach().item()),
        bc_cooling_loss=float(l_bc_cool.detach().item()),
        ic_loss=float(l_ic.detach().item()),
    )
    return total, breakdown


def compute_2d_pinn_loss_components(
    model: ThermalPINN2D,
    *,
    material: MaterialProperties,
    conditions: ThermalConditions,
    nondim: Nondimensionalizer,
    x_phys_star: torch.Tensor,
    y_phys_star: torch.Tensor,
    t_phys_star: torch.Tensor,
    cond_phys: torch.Tensor | None = None,
    x_outer_star: torch.Tensor | None = None,
    y_outer_star: torch.Tensor | None = None,
    t_outer_star: torch.Tensor | None = None,
    nx_outer: torch.Tensor | None = None,
    ny_outer: torch.Tensor | None = None,
    cond_outer: torch.Tensor | None = None,
    x_cool_star: torch.Tensor | None = None,
    y_cool_star: torch.Tensor | None = None,
    t_cool_star: torch.Tensor | None = None,
    nx_cool: torch.Tensor | None = None,
    ny_cool: torch.Tensor | None = None,
    cond_cool: torch.Tensor | None = None,
    x_data_star: torch.Tensor | None = None,
    y_data_star: torch.Tensor | None = None,
    t_data_star: torch.Tensor | None = None,
    theta_data: torch.Tensor | None = None,
    cond_data: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return raw differentiable tensor loss terms {'data', 'phys', 'bc', ...}."""
    _, _, _, dtheta_dt, d2theta_dx2, d2theta_dy2 = model.forward_with_derivatives(
        x_phys_star,
        y_phys_star,
        t_phys_star,
        cond_vec=cond_phys,
    )
    alpha_star = diffusivity_ratio(material.alpha_m2_per_s, nondim.scales.alpha_ref_m2_per_s)
    Q_star = dimensionless_source(
        float(conditions.nominal_heat_source_W_per_m3),
        nondim.t_c,
        material.rho_kg_per_m3,
        material.cp_J_per_kgK,
        nondim.delta_T,
    )
    r_pde = dtheta_dt - alpha_star * (d2theta_dx2 + d2theta_dy2) - Q_star
    l_phys = torch.mean(r_pde * r_pde)

    bc_terms: list[torch.Tensor] = []
    if (
        x_outer_star is not None
        and y_outer_star is not None
        and t_outer_star is not None
        and nx_outer is not None
        and ny_outer is not None
    ):
        theta_out = model(x_outer_star, y_outer_star, t_outer_star, cond_vec=cond_outer)
        r_outer = HeatTransferEquations.dimensionless_outer_robin_residual(
            theta_out,
            x_outer_star,
            y_outer_star,
            t_outer_star,
            nx_outer,
            ny_outer,
            material,
            conditions,
            nondim,
        )
        l_bc_outer = torch.mean(r_outer * r_outer)
        bc_terms.append(l_bc_outer)
    else:
        l_bc_outer = torch.zeros_like(l_phys)

    if (
        x_cool_star is not None
        and y_cool_star is not None
        and t_cool_star is not None
        and nx_cool is not None
        and ny_cool is not None
    ):
        theta_cool = model(x_cool_star, y_cool_star, t_cool_star, cond_vec=cond_cool)
        r_cool = HeatTransferEquations.dimensionless_cooling_robin_residual(
            theta_cool,
            x_cool_star,
            y_cool_star,
            nx_cool,
            ny_cool,
            material,
            conditions,
            nondim,
        )
        l_bc_cool = torch.mean(r_cool * r_cool)
        bc_terms.append(l_bc_cool)
    else:
        l_bc_cool = torch.zeros_like(l_phys)

    l_bc = torch.stack(bc_terms).mean() if bc_terms else torch.zeros_like(l_phys)

    if (
        x_data_star is not None
        and y_data_star is not None
        and t_data_star is not None
        and theta_data is not None
    ):
        theta_pred = model(x_data_star, y_data_star, t_data_star, cond_vec=cond_data)
        l_data = torch.mean((theta_pred - theta_data) ** 2)
    else:
        l_data = torch.zeros_like(l_phys)

    return {
        "data": l_data,
        "phys": l_phys,
        "bc": l_bc,
        "bc_outer": l_bc_outer,
        "bc_cooling": l_bc_cool,
    }


class GradNormBalancer:
    """Smoothed, bounded gradient-norm loss balancer for PINN training."""

    def __init__(
        self,
        initial_weights: dict[str, float] | None = None,
        *,
        ema_decay: float = 0.9,
        min_weight: float = 0.05,
        max_weight: float = 20.0,
        eps: float = 1e-8,
    ) -> None:
        if not (0.0 <= ema_decay < 1.0):
            raise ValidationError("ema_decay must lie in [0, 1)")
        if min_weight <= 0.0 or max_weight < min_weight:
            raise ValidationError("min_weight must be > 0 and <= max_weight")
        defaults = {"data": 1.0, "phys": 1.0, "bc": 1.0}
        if initial_weights is not None:
            for k, v in initial_weights.items():
                if v <= 0.0 or not torch.isfinite(torch.tensor(v)):
                    raise ValidationError(f"Initial weight for {k!r} must be positive and finite")
                defaults[k] = float(v)
        self.weights: dict[str, float] = defaults
        self.ema_decay = float(ema_decay)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.eps = float(eps)
        self._normalize()

    def _normalize(self) -> None:
        """Clamp weights to [min_weight, max_weight] and normalize mean weight to 1.0."""
        keys = list(self.weights.keys())
        mean_w = sum(self.weights.values()) / max(len(keys), 1)
        if mean_w > 0.0:
            for k in keys:
                self.weights[k] = max(
                    self.min_weight, min(self.max_weight, self.weights[k] / mean_w)
                )

    def update(
        self,
        loss_terms: dict[str, torch.Tensor],
        parameters: Iterable[nn.Parameter],
    ) -> dict[str, float]:
        """Update weights using inverse gradient norms G_i = ||grad_theta L_i||_2."""
        params = [p for p in parameters if p.requires_grad]
        if not params:
            return dict(self.weights)

        grad_norms: dict[str, float] = {}
        for name in ("data", "phys", "bc"):
            term = loss_terms.get(name)
            if term is None or not term.requires_grad:
                continue
            grads = torch.autograd.grad(
                term,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            sq_sum = 0.0
            for g in grads:
                if g is not None:
                    sq_sum += float(torch.sum(g.detach() * g.detach()).item())
            norm = float(sq_sum**0.5)
            if torch.isfinite(torch.tensor(norm)) and norm > self.eps:
                grad_norms[name] = norm

        if len(grad_norms) < 2:
            return dict(self.weights)

        mean_norm = sum(grad_norms.values()) / len(grad_norms)
        targets = {
            k: max(self.min_weight, min(self.max_weight, mean_norm / (g + self.eps)))
            for k, g in grad_norms.items()
        }
        for k, tgt in targets.items():
            self.weights[k] = self.ema_decay * self.weights[k] + (1.0 - self.ema_decay) * tgt
        self._normalize()
        return dict(self.weights)

    def to_loss_weights(self, *, lambda_ic: float = 0.0) -> LossWeights:
        """Convert current balanced weights into a LossWeights dataclass."""
        return LossWeights(
            lambda_data=self.weights.get("data", 1.0),
            lambda_phys=self.weights.get("phys", 1.0),
            lambda_bc=self.weights.get("bc", 1.0),
            lambda_ic=lambda_ic,
        )
