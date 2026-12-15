"""Tests for independent 1D analytical transient conduction benchmarks and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from backend.inference.errors import ValidationError
from backend.numerical import (
    analytical_1d_dirichlet_slab,
    analytical_1d_robin_slab,
    compute_error_metrics,
    robin_slab_eigenvalues,
)
from backend.physics import MaterialProperties


def test_robin_eigenvalues_satisfy_transcendental_equation() -> None:
    """Verify roots zeta_m satisfy zeta * tan(zeta) = Bi to high precision."""
    bi = 0.5
    roots = robin_slab_eigenvalues(bi, n_modes=40)
    assert np.all(np.diff(roots) > 0.0)
    residuals = roots * np.tan(roots) - bi
    assert float(np.max(np.abs(residuals))) < 1e-12


def test_analytical_1d_robin_slab_ic_bcs_and_asymptote() -> None:
    """Verify 1D analytical Fourier solution satisfies IC, insulated bottom, and Robin top."""
    mat = MaterialProperties()
    Ly = 0.01
    h = 1000.0
    T_init = 300.0
    T_inf = 1400.0

    y = np.linspace(0.0, Ly, 101, dtype=np.float64)
    t = np.array([0.0, 2.0, 10.0, 20.0, 500.0], dtype=np.float64)
    T = analytical_1d_robin_slab(
        y,
        t,
        Ly_m=Ly,
        alpha_m2_per_s=mat.alpha_m2_per_s,
        k_W_per_mK=mat.k_W_per_mK,
        h_W_per_m2K=h,
        T_init_K=T_init,
        T_inf_K=T_inf,
        n_modes=150,
    )
    assert T.shape == (5, 101)
    np.testing.assert_allclose(T[0], T_init)

    # Bottom symmetry y=0: dT/dy ~ 0
    dy = y[1] - y[0]
    dT_dy_bot = (-3.0 * T[2, 0] + 4.0 * T[2, 1] - T[2, 2]) / (2.0 * dy)
    assert abs(dT_dy_bot) < 1e-1

    # Top Robin y=Ly: -k dT/dy = h (T - T_inf)
    dT_dy_top = (3.0 * T[2, -1] - 4.0 * T[2, -2] + T[2, -3]) / (2.0 * dy)
    robin_lhs = -mat.k_W_per_mK * dT_dy_top
    robin_rhs = h * (T[2, -1] - T_inf)
    assert abs(robin_lhs - robin_rhs) / abs(robin_rhs) < 1e-3

    # Long time t = 500 s approaches steady T_inf = 1400 K
    assert np.all(T[-1] > 1399.0)


def test_analytical_1d_dirichlet_slab_and_error_metrics() -> None:
    """Verify 1D Dirichlet slab and hand-calculated error metrics."""
    mat = MaterialProperties()
    Ly = 0.01
    y = np.linspace(0.0, Ly, 21, dtype=np.float64)
    t = np.array([0.0, 5.0, 20.0], dtype=np.float64)
    T = analytical_1d_dirichlet_slab(
        y,
        t,
        Ly_m=Ly,
        alpha_m2_per_s=mat.alpha_m2_per_s,
        T_init_K=300.0,
        T_surface_K=1400.0,
    )
    np.testing.assert_allclose(T[0], 300.0)
    np.testing.assert_allclose(T[1:, -1], 1400.0, atol=1e-6)

    ref = np.array([400.0, 500.0], dtype=np.float64)
    pred = np.array([402.0, 496.0], dtype=np.float64)
    metrics = compute_error_metrics(pred, ref, T_offset_K=300.0)
    assert metrics.mae_K == pytest.approx(3.0)
    assert metrics.rmse_K == pytest.approx(np.sqrt(10.0))
    assert metrics.max_abs_error_K == pytest.approx(4.0)
    assert metrics.scaled_relative_l2_error == pytest.approx(
        np.linalg.norm([2.0, -4.0]) / np.linalg.norm([100.0, 200.0])
    )

    with pytest.raises(ValidationError):
        compute_error_metrics(pred, np.array([1.0]))
