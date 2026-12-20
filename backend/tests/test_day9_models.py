"""Tests for Day 9 Baseline NN, 1D/2D PINNs, autograd verification, and split integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.data.generate_reference import load_reference_dataset
from backend.inference.errors import ValidationError
from backend.models.baseline_nn import (
    BaselineMLPConfig,
    BaselineThermalMLP,
    encode_condition_vector,
    set_global_seed,
)
from backend.models.pinn import (
    PINN1DConfig,
    PINN2DConfig,
    ThermalPINN1D,
    ThermalPINN2D,
    extract_boundary_geometry,
)
from backend.models.trainer import train_1d_pinn, train_2d_pinn, train_baseline_mlp
from backend.numerical.mesh_utils import create_synthetic_holed_mesh_fixture
from backend.physics.equations import HeatTransferEquations
from backend.physics.nondim import Nondimensionalizer
from backend.physics.types import MaterialProperties, ReferenceScales, ThermalConditions


def test_baseline_mlp_forward_and_validation() -> None:
    """BaselineThermalMLP enforces input shapes, finiteness, and produces finite outputs."""
    cfg = BaselineMLPConfig(in_dim=6, hidden_layers=6, hidden_width=96, activation="silu")
    model = BaselineThermalMLP(cfg)
    x = torch.randn(16, 6)
    y = model(x)
    assert y.shape == (16, 1)
    assert torch.all(torch.isfinite(y))

    with pytest.raises(ValidationError):
        model(torch.randn(16, 3))

    bad = torch.randn(4, 6)
    bad[0, 0] = float("nan")
    with pytest.raises(ValidationError):
        model(bad)


def test_pinn_1d_and_2d_hard_initial_condition() -> None:
    """Both 1D and 2D PINNs satisfy theta(t*=0) == theta_0 identically by construction."""
    p1d = ThermalPINN1D(PINN1DConfig(theta_0=0.25, hard_ic=True))
    x1 = torch.linspace(0.0, 1.0, 10).unsqueeze(1)
    t0 = torch.zeros_like(x1)
    out1 = p1d(x1, t0)
    assert out1.shape == (10, 1)
    assert torch.allclose(out1, torch.full_like(out1, 0.25), atol=1e-7)

    p2d = ThermalPINN2D(PINN2DConfig(theta_0=-0.1, hard_ic=True, use_condition_inputs=True))
    y2 = torch.linspace(0.0, 1.0, 10).unsqueeze(1)
    c2 = torch.ones(10, 3)
    out2 = p2d(x1, y2, t0, cond_vec=c2)
    assert out2.shape == (10, 1)
    assert torch.allclose(out2, torch.full_like(out2, -0.1), atol=1e-7)


def test_pinn_2d_fourier_features_option() -> None:
    """Optional Fourier features run cleanly and preserve output shape."""
    cfg = PINN2DConfig(
        hidden_layers=3,
        hidden_width=32,
        use_fourier_features=True,
        num_fourier_features=16,
        use_condition_inputs=False,
    )
    model = ThermalPINN2D(cfg)
    x = torch.rand(8, 1)
    y = torch.rand(8, 1)
    t = torch.rand(8, 1)
    out = model(x, y, t)
    assert out.shape == (8, 1)
    assert torch.all(torch.isfinite(out))


def test_autograd_derivatives_match_finite_differences_2d() -> None:
    """Verify ThermalPINN2D autograd derivatives and PDE residual against finite differences."""
    set_global_seed(7)
    model = ThermalPINN2D(
        PINN2DConfig(
            hidden_layers=4,
            hidden_width=32,
            activation="tanh",
            use_condition_inputs=False,
            hard_ic=True,
            dtype="float64",
        )
    )
    model.eval()

    x = torch.tensor([[0.35], [0.75]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[0.25], [0.60]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([[0.40], [0.80]], dtype=torch.float64, requires_grad=True)

    theta, dx_ag, dy_ag, dt_ag, d2x_ag, d2y_ag = model.forward_with_derivatives(x, y, t)

    h1 = 1e-6
    h2 = 1e-4
    with torch.no_grad():
        dx_fd = (model(x + h1, y, t) - model(x - h1, y, t)) / (2.0 * h1)
        dy_fd = (model(x, y + h1, t) - model(x, y - h1, t)) / (2.0 * h1)
        dt_fd = (model(x, y, t + h1) - model(x, y, t - h1)) / (2.0 * h1)
        d2x_fd = (model(x + h2, y, t) - 2.0 * theta + model(x - h2, y, t)) / (h2**2)
        d2y_fd = (model(x, y + h2, t) - 2.0 * theta + model(x, y - h2, t)) / (h2**2)

    assert torch.allclose(dx_ag, dx_fd, rtol=1e-5, atol=1e-6)
    assert torch.allclose(dy_ag, dy_fd, rtol=1e-5, atol=1e-6)
    assert torch.allclose(dt_ag, dt_fd, rtol=1e-5, atol=1e-6)
    assert torch.allclose(d2x_ag, d2x_fd, rtol=1e-4, atol=1e-5)
    assert torch.allclose(d2y_ag, d2y_fd, rtol=1e-4, atol=1e-5)

    mat = MaterialProperties()
    cond = ThermalConditions()
    nondim = Nondimensionalizer(ReferenceScales(alpha_ref_m2_per_s=mat.alpha_m2_per_s))
    r_ag = HeatTransferEquations.dimensionless_pde_residual(theta, x, y, t, mat, cond, nondim)
    r_fd = dt_fd - (d2x_fd + d2y_fd)
    assert torch.allclose(r_ag, r_fd, rtol=1e-4, atol=1e-5)


def test_extract_boundary_geometry_outward_normals() -> None:
    """Outward unit normals on holed mesh point outward on outer edges and into cooling holes."""
    _, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=0.002)
    bgeom = extract_boundary_geometry(mesh_data)

    norms = np.linalg.norm(bgeom.outward_normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-12)
    assert np.any(bgeom.outer_mask)
    assert np.any(bgeom.cooling_mask)

    # For circular cooling holes, outward normal from the solid points toward the hole center
    assert mesh_data.hole_centers is not None
    cool_idx = np.where(bgeom.cooling_mask)[0]
    for idx in cool_idx:
        mid = bgeom.midpoints_m[idx]
        n = bgeom.outward_normals[idx]
        dists = np.linalg.norm(mesh_data.hole_centers - mid, axis=1)
        hc = mesh_data.hole_centers[int(np.argmin(dists))]
        to_center = hc - mid
        assert float(np.dot(n, to_center)) > 0.0


def test_baseline_checkpoint_roundtrip_and_reproducibility(tmp_path: Path) -> None:
    """Training is deterministic across seeds and checkpoint load reproduces predictions."""
    set_global_seed(123)
    x_tr = torch.rand(32, 6)
    y_tr = torch.sin(x_tr[:, :1])
    x_va = torch.rand(12, 6)
    y_va = torch.sin(x_va[:, :1])

    cfg = BaselineMLPConfig(
        in_dim=6, hidden_layers=2, hidden_width=16, epochs=5, batch_size=16, seed=123
    )
    set_global_seed(123)
    m1 = BaselineThermalMLP(cfg)
    ckpt = tmp_path / "base.pt"
    r1 = train_baseline_mlp(m1, x_tr, y_tr, x_va, y_va, config=cfg, checkpoint_path=ckpt)
    assert ckpt.exists()
    assert len(r1.history["train_loss"]) == 5

    m_loaded, payload = BaselineThermalMLP.load_checkpoint(ckpt)
    assert payload["model_type"] == "baseline_mlp"
    with torch.no_grad():
        assert torch.allclose(m1(x_va), m_loaded(x_va), atol=1e-6)

    # Second run with identical seed yields identical predictions
    set_global_seed(123)
    m2 = BaselineThermalMLP(cfg)
    train_baseline_mlp(m2, x_tr, y_tr, x_va, y_va, config=cfg)
    with torch.no_grad():
        assert torch.allclose(m1(x_va), m2(x_va), atol=1e-6)


def test_pinn_1d_and_2d_short_training_and_losses(tmp_path: Path) -> None:
    """Short 1D and 2D PINN training loops execute cleanly with finite losses and checkpoints."""
    p1d = ThermalPINN1D(PINN1DConfig(hidden_layers=2, hidden_width=16, seed=42))
    r1d = train_1d_pinn(
        p1d,
        L_star=1.0,
        t_max_star=1.0,
        biot_right=0.5,
        theta_inf_right=1.0,
        n_collocation=32,
        n_boundary=16,
        adam_epochs=5,
        lbfgs_steps=0,
        checkpoint_path=tmp_path / "p1d.pt",
        seed=42,
    )
    assert np.isfinite(r1d.history["total_loss"][-1])
    p1d_loaded, _ = ThermalPINN1D.load_checkpoint(tmp_path / "p1d.pt")
    xq = torch.rand(4, 1)
    tq = torch.rand(4, 1)
    with torch.no_grad():
        assert torch.allclose(p1d(xq, tq), p1d_loaded(xq, tq), atol=1e-6)

    _, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=0.002)
    mat = MaterialProperties()
    cond = ThermalConditions()
    nondim = Nondimensionalizer(ReferenceScales(alpha_ref_m2_per_s=mat.alpha_m2_per_s))
    p2d = ThermalPINN2D(PINN2DConfig(hidden_layers=2, hidden_width=16, seed=42))
    r2d = train_2d_pinn(
        p2d,
        mesh_data,
        mat,
        cond,
        nondim,
        n_collocation=32,
        n_boundary=16,
        epochs=4,
        checkpoint_path=tmp_path / "p2d.pt",
        seed=42,
    )
    assert np.isfinite(r2d.history["total_loss"][-1])
    assert r2d.history["bc_outer_loss"][-1] >= 0.0
    assert r2d.history["bc_cooling_loss"][-1] >= 0.0
    p2d_loaded, _ = ThermalPINN2D.load_checkpoint(tmp_path / "p2d.pt")
    cvec = encode_condition_vector(cond, 4)
    yq = torch.rand(4, 1)
    with torch.no_grad():
        assert torch.allclose(
            p2d(xq, yq, tq, cond_vec=cvec),
            p2d_loaded(xq, yq, tq, cond_vec=cvec),
            atol=1e-6,
        )


def test_reference_dataset_and_split_leakage_integrity() -> None:
    """Verify nominal Reference Dataset v1 has no NaNs and splits have zero overlap."""
    ref = load_reference_dataset("reference/reference_blade_fixture_nominal_v1.npz")
    assert ref["temperature_K"].shape == (201, 1838)
    assert np.all(np.isfinite(ref["temperature_K"]))
    assert np.all(ref["temperature_K"] > 0.0)

    splits = json.loads(Path("reference/splits_nominal_v1.json").read_text(encoding="utf-8"))
    idx = splits["indices"]
    tr_n = set(idx["train_nodes"])
    ho_n = set(idx["spatial_holdout_nodes"])
    assert tr_n.isdisjoint(ho_n)

    t_sets = [
        set(idx["train_times"]),
        set(idx["val_time_interp"]),
        set(idx["test_time_interp"]),
        set(idx["test_time_extrap"]),
    ]
    for i in range(len(t_sets)):
        for j in range(i + 1, len(t_sets)):
            assert t_sets[i].isdisjoint(t_sets[j])
