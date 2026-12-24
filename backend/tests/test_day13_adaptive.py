"""Day 13 tests for UniformSampler, ResidualAdaptiveSampler, GradNormBalancer, and Curriculum."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from backend.inference.errors import ValidationError
from backend.models.losses import GradNormBalancer
from backend.models.pinn import PINN2DConfig, ThermalPINN2D
from backend.models.sampling import ResidualAdaptiveSampler, UniformSampler, _deduplicate_points
from backend.models.trainer import TimeCurriculumStage, train_2d_pinn_adaptive
from backend.numerical.mesh_utils import create_synthetic_holed_mesh_fixture
from backend.physics.nondim import Nondimensionalizer
from backend.physics.types import MaterialProperties, ReferenceScales, ThermalConditions


def test_uniform_sampler_budget_bounds_and_reproducibility() -> None:
    """UniformSampler respects budgets, time bounds, unit normals, and seed determinism."""
    _, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=0.002)
    s1 = UniformSampler(
        mesh_data, n_interior=64, n_boundary_outer=16, n_boundary_cooling=12, seed=42
    )
    s2 = UniformSampler(
        mesh_data, n_interior=64, n_boundary_outer=16, n_boundary_cooling=12, seed=42
    )

    b1 = s1.sample(t_min_s=1.0, t_max_s=5.0)
    b2 = s2.sample(t_min_s=1.0, t_max_s=5.0)

    assert b1.x_phys_m.shape == (64,)
    assert b1.x_outer_m.shape == (16,)
    assert b1.x_cool_m.shape == (12,)
    assert np.all((b1.t_phys_s >= 1.0) & (b1.t_phys_s <= 5.0))
    assert np.allclose(b1.nx_outer**2 + b1.ny_outer**2, 1.0)
    assert np.allclose(b1.nx_cool**2 + b1.ny_cool**2, 1.0)
    assert np.allclose(b1.x_phys_m, b2.x_phys_m)
    assert np.allclose(b1.t_phys_s, b2.t_phys_s)

    with pytest.raises(ValidationError):
        s1.sample(t_min_s=5.0, t_max_s=2.0)


def test_residual_adaptive_sampler_budget_and_deduplication() -> None:
    """ResidualAdaptiveSampler maintains fixed budget N0, uses PDE residuals, and deduplicates."""
    _, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=0.002)
    mat = MaterialProperties()
    cond = ThermalConditions()
    nondim = Nondimensionalizer(ReferenceScales(alpha_ref_m2_per_s=mat.alpha_m2_per_s))
    model = ThermalPINN2D(PINN2DConfig(hidden_layers=2, hidden_width=16, seed=7))

    sampler = ResidualAdaptiveSampler(
        mesh_data,
        n_interior=40,
        n_boundary_outer=10,
        n_boundary_cooling=10,
        pool_multiplier=10,
        top_fraction=0.5,
        seed=7,
    )
    b0 = sampler.initialize(t_min_s=0.0, t_max_s=10.0)
    assert b0.x_phys_m.shape == (40,)

    b1, stats = sampler.update_from_pde_residual(
        model, mat, cond, nondim, t_min_s=0.0, t_max_s=10.0
    )
    assert b1.x_phys_m.shape == (40,)
    assert stats["pool_size"] == 400.0
    assert stats["n_adaptive_selected"] == 20.0
    assert stats["n_uniform_mixed"] == 20.0
    assert np.isfinite(stats["pool_mean_abs_res"])

    # Deduplication helper check
    dx, dy, dt = _deduplicate_points(
        np.array([0.0, 0.0, 0.01]),
        np.array([0.0, 0.0, 0.02]),
        np.array([1.0, 1.0, 2.0]),
    )
    assert len(dx) == 2


def test_gradnorm_balancer_stability_and_normalization() -> None:
    """GradNormBalancer keeps weights positive, finite, bounded, and normalized."""
    balancer = GradNormBalancer(ema_decay=0.8, min_weight=0.1, max_weight=10.0)
    lin = torch.nn.Linear(3, 1)
    x = torch.randn(8, 3)
    y = lin(x)
    terms = {
        "data": torch.mean((y - 1.0) ** 2),
        "phys": 100.0 * torch.mean(y**2),
        "bc": 0.01 * torch.mean((y + 0.5) ** 2),
    }
    w = balancer.update(terms, lin.parameters())
    assert set(w.keys()) == {"data", "phys", "bc"}
    for val in w.values():
        assert np.isfinite(val)
        assert 0.1 <= val <= 10.0
    assert abs(sum(w.values()) / 3.0 - 1.0) < 0.2

    # Zero-gradient / single-term edge case should not divide by zero
    w_safe = balancer.update({"data": torch.tensor(0.0)}, lin.parameters())
    assert all(np.isfinite(v) for v in w_safe.values())


def test_time_curriculum_and_adaptive_training_smoke(tmp_path: Path) -> None:
    """Time curriculum progresses through stages, covers full domain, and saves checkpoint."""
    _, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=0.002)
    mat = MaterialProperties()
    cond = ThermalConditions()
    nondim = Nondimensionalizer(ReferenceScales(alpha_ref_m2_per_s=mat.alpha_m2_per_s))
    model = ThermalPINN2D(PINN2DConfig(hidden_layers=2, hidden_width=16, seed=42))

    sampler = ResidualAdaptiveSampler(
        mesh_data,
        n_interior=32,
        n_boundary_outer=8,
        n_boundary_cooling=8,
        pool_multiplier=4,
        seed=42,
    )
    balancer = GradNormBalancer()
    curriculum = (
        TimeCurriculumStage(t_max_fraction=0.5, epochs=3),
        TimeCurriculumStage(t_max_fraction=1.0, epochs=4),
    )

    res = train_2d_pinn_adaptive(
        model,
        sampler,
        mat,
        cond,
        nondim,
        curriculum=curriculum,
        resample_interval=2,
        gradnorm_balancer=balancer,
        gradnorm_interval=2,
        x_data_m=np.array([0.005, 0.010]),
        y_data_m=np.array([0.005, 0.005]),
        t_data_s=np.array([5.0, 15.0]),
        T_data_K=np.array([320.0, 450.0]),
        checkpoint_path=tmp_path / "adap.pt",
        seed=42,
    )
    assert len(res.history["total_loss"]) == 7
    assert res.history["stage_t_max_s"][0] == pytest.approx(10.0)
    assert res.history["stage_t_max_s"][-1] == pytest.approx(20.0)
    assert all(np.isfinite(res.history["total_loss"]))
    assert (tmp_path / "adap.pt").exists()
