"""Day 10 validation tests: AeroTwinModel interface, 1D autograd, and Robin sign conventions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from backend.inference.contracts import PDEResidualModel, PredictionResult
from backend.models.baseline_nn import BaselineMLPConfig, BaselineThermalMLP, set_global_seed
from backend.models.interface import AeroTwinModel
from backend.models.pinn import PINN1DConfig, PINN2DConfig, ThermalPINN1D, ThermalPINN2D
from backend.physics.equations import HeatTransferEquations
from backend.physics.nondim import Nondimensionalizer
from backend.physics.types import MaterialProperties, ReferenceScales, ThermalConditions


def test_aerotwin_model_predict_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """AeroTwinModel wraps BaselineMLP and ThermalPINN2D and satisfies M1 contracts."""
    mat = MaterialProperties()
    cond = ThermalConditions()
    scales = ReferenceScales(alpha_ref_m2_per_s=mat.alpha_m2_per_s)

    pinn = ThermalPINN2D(PINN2DConfig(hidden_layers=2, hidden_width=16, seed=42))
    ckpt = tmp_path / "pinn2d.pt"
    pinn.save_checkpoint(ckpt, scales=scales)

    wrapper = AeroTwinModel.from_checkpoint(ckpt)
    assert isinstance(wrapper, PDEResidualModel)

    x = np.array([0.005, 0.010, 0.015], dtype=np.float64)
    y = np.array([0.002, 0.005, 0.008], dtype=np.float64)
    t = np.array([1.0, 5.0, 10.0], dtype=np.float64)

    res = wrapper.predict(x, y, t, cond, mat, return_gradients=True, return_spread=False)
    assert isinstance(res, PredictionResult)
    assert res.temperature_K.shape == (3,)
    assert res.dT_dx_K_per_m is not None and res.dT_dx_K_per_m.shape == (3,)
    assert res.dT_dy_K_per_m is not None and res.dT_dy_K_per_m.shape == (3,)
    assert res.dT_dt_K_per_s is not None and res.dT_dt_K_per_s.shape == (3,)
    assert res.metadata.is_dummy is False
    assert np.all(np.isfinite(res.temperature_K))

    pde = wrapper.compute_pde_residual(x, y, t, cond, mat)
    assert pde.residual_K_per_s.shape == (3,)
    assert np.isfinite(pde.l2_norm_scaled)

    # Also verify BaselineThermalMLP wrapping
    base = BaselineThermalMLP(BaselineMLPConfig(in_dim=6, hidden_layers=2, hidden_width=16))
    bckpt = tmp_path / "base2d.pt"
    base.save_checkpoint(bckpt, scales=scales)
    bwrapper = AeroTwinModel.from_checkpoint(bckpt)
    bres = bwrapper.predict(x, y, t, cond, mat, return_gradients=False)
    assert bres.temperature_K.shape == (3,)
    assert bres.dT_dx_K_per_m is None


def test_1d_pinn_autograd_matches_finite_differences() -> None:
    """Verify ThermalPINN1D autograd d/dt, d/dx, and d2/dx2 against central finite differences."""
    set_global_seed(11)
    model = ThermalPINN1D(
        PINN1DConfig(
            hidden_layers=3, hidden_width=24, activation="tanh", hard_ic=True, dtype="float64"
        )
    )
    model.eval()
    x = torch.tensor([[0.25], [0.70]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.30], [0.85]], dtype=torch.float64, requires_grad=True)
    theta, dx_ag, dt_ag, d2x_ag = model.forward_with_derivatives(x, t)

    h1 = 1e-6
    h2 = 1e-4
    with torch.no_grad():
        dx_fd = (model(x + h1, t) - model(x - h1, t)) / (2.0 * h1)
        dt_fd = (model(x, t + h1) - model(x, t - h1)) / (2.0 * h1)
        d2x_fd = (model(x + h2, t) - 2.0 * theta + model(x - h2, t)) / (h2**2)

    assert torch.allclose(dx_ag, dx_fd, rtol=1e-5, atol=1e-6)
    assert torch.allclose(dt_ag, dt_fd, rtol=1e-5, atol=1e-6)
    assert torch.allclose(d2x_ag, d2x_fd, rtol=1e-4, atol=1e-5)


def test_robin_boundary_sign_conventions_on_known_quadratic() -> None:
    """Verify outer and cooling-hole Robin residuals on T(x,y)=300+a*x^2+b*y^2 against hand math."""
    mat = MaterialProperties(k_W_per_mK=20.0)
    cond = ThermalConditions()
    nondim = Nondimensionalizer(ReferenceScales(alpha_ref_m2_per_s=mat.alpha_m2_per_s))

    x_m = torch.tensor([[0.01]], dtype=torch.float64, requires_grad=True)
    y_m = torch.tensor([[0.01]], dtype=torch.float64, requires_grad=True)
    t_s = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    a = 1.0e5
    b = 2.0e5
    T_K = 300.0 + a * x_m**2 + b * y_m**2

    # Outer normal (0, 1): dT/dn = dT/dy = 2*b*y = 4000 K/m; T(0.01,0.01)=330 K; T_gas(0)=300 K
    # Residual = -k*dT/dn - h_g*(T - T_gas) = -20*4000 - 1000*(330 - 300) = -80000 - 30000 = -110000
    nx_out = torch.tensor([[0.0]], dtype=torch.float64)
    ny_out = torch.tensor([[1.0]], dtype=torch.float64)
    r_out = HeatTransferEquations.outer_robin_boundary_residual(
        T_K, x_m, y_m, t_s, nx_out, ny_out, mat, cond
    )
    assert torch.allclose(r_out, torch.tensor([[-110000.0]], dtype=torch.float64), rtol=1e-10)

    # Cooling-hole normal (0, -1): dT/dn = -dT/dy = -4000 K/m; h_c=500, T_cool=300
    # Residual = -20*(-4000) - 500*(330 - 300) = +80000 - 15000 = +65000
    nx_cool = torch.tensor([[0.0]], dtype=torch.float64)
    ny_cool = torch.tensor([[-1.0]], dtype=torch.float64)
    r_cool = HeatTransferEquations.cooling_robin_boundary_residual(
        T_K, x_m, y_m, nx_cool, ny_cool, mat, cond
    )
    assert torch.allclose(r_cool, torch.tensor([[65000.0]], dtype=torch.float64), rtol=1e-10)
    _ = nondim
