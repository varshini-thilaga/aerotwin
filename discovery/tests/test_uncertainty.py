"""Unit tests for ensemble uncertainty quantification and confidence intervals."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from discovery import (
    EnsembleUQ,
    ThermalProblemSpec,
    analytical_robin_slab_temperature,
    compute_empirical_confidence_interval,
    compute_ensemble_statistics,
    compute_gaussian_confidence_interval,
    evaluate_uncertainty_calibration,
    predict_ensemble_uncertainty,
    quantify_ensemble_uncertainty,
    validate_ensemble_predictions,
)


def test_ensemble_mean_std_and_90pct_gaussian_empirical_ci_exact() -> None:
    """Verify ensemble mean, unbiased std, and 90% Gaussian vs empirical quantile CIs."""
    # Exact 5-member synthetic ensemble at 3 evaluation points
    preds = np.array(
        [
            [300.0, 500.0, 900.0],
            [302.0, 505.0, 910.0],
            [304.0, 510.0, 920.0],
            [306.0, 515.0, 930.0],
            [308.0, 520.0, 940.0],
        ],
        dtype=np.float64,
    )
    mean_K, std_K = compute_ensemble_statistics(preds, ddof=1)
    np.testing.assert_allclose(mean_K, [304.0, 510.0, 920.0])
    np.testing.assert_allclose(std_K, np.std(preds, axis=0, ddof=1))

    uq = quantify_ensemble_uncertainty(preds, confidence_level=0.90)
    assert uq.n_members == 5
    assert uq.confidence_level == pytest.approx(0.90)
    assert uq.units["mean_K"] == "K"
    assert uq.units["std_K"] == "K"

    z_90 = float(norm.ppf(0.95))
    assert z_90 == pytest.approx(1.6448536269514722, rel=1e-12)
    np.testing.assert_allclose(uq.gaussian_ci.lower_K, mean_K - z_90 * std_K, rtol=1e-12)
    np.testing.assert_allclose(uq.gaussian_ci.upper_K, mean_K + z_90 * std_K, rtol=1e-12)
    np.testing.assert_allclose(uq.gaussian_ci.width_K, 2.0 * z_90 * std_K, rtol=1e-12)

    expected_emp = np.quantile(preds, [0.05, 0.95], axis=0, method="linear")
    np.testing.assert_allclose(uq.empirical_ci.lower_K, expected_emp[0], rtol=1e-12)
    np.testing.assert_allclose(uq.empirical_ci.upper_K, expected_emp[1], rtol=1e-12)
    np.testing.assert_allclose(uq.empirical_ci.width_K, expected_emp[1] - expected_emp[0])

    summary = uq.to_dict()
    assert summary["n_members"] == 5
    assert summary["confidence_level"] == pytest.approx(0.90)
    assert summary["shape"] == [3]


def test_synthetic_gaussian_ensemble_achieves_nominal_90pct_coverage() -> None:
    """Verify both Gaussian and empirical 90% CIs achieve ~90% PICP on normal ensembles."""
    rng = np.random.default_rng(42)
    spec = ThermalProblemSpec()
    y_grid, t_grid = np.meshgrid(
        np.linspace(0.001, spec.Ly_m, 20),
        np.linspace(1.0, 20.0, 25),
        indexing="ij",
    )
    y_pts = y_grid.ravel()
    t_pts = t_grid.ravel()
    x_pts = np.full_like(y_pts, 0.01)
    ref_T = analytical_robin_slab_temperature(x_pts, y_pts, t_pts, spec)

    # K = 60 exchangeable draws from N(T_true, sigma^2) and synthetic realizations from same law
    n_members = 60
    true_sigma = 2.0 + 6.0 * (y_pts / spec.Ly_m)
    ensemble_preds = ref_T[None, :] + rng.normal(
        0.0, 1.0, size=(n_members, ref_T.size)
    ) * true_sigma[None, :]
    realized_T = ref_T + rng.normal(0.0, 1.0, size=ref_T.size) * true_sigma

    uq = quantify_ensemble_uncertainty(ensemble_preds, confidence_level=0.90)
    metrics = evaluate_uncertainty_calibration(
        uq, realized_T, delta_T_K=1100.0, predictions=ensemble_preds
    )
    assert 0.85 <= metrics.gaussian_picp <= 0.95
    assert 0.84 <= metrics.empirical_picp <= 0.95
    assert metrics.calibration_error < 0.05
    assert metrics.gaussian_mpiw_K == pytest.approx(
        metrics.gaussian_mpiw_scaled * 1100.0, rel=1e-12
    )
    assert metrics.empirical_mpiw_K == pytest.approx(
        metrics.empirical_mpiw_scaled * 1100.0, rel=1e-12
    )


def test_skewed_synthetic_ensemble_separates_empirical_and_gaussian_ci() -> None:
    """Verify empirical 90% CI captures asymmetry that symmetric Gaussian CI misses."""
    rng = np.random.default_rng(7)
    n_members = 200
    n_pts = 50
    # Zero-mean right-skewed exponential shifts: skewed upper tail, bounded lower tail
    raw = rng.exponential(scale=10.0, size=(n_members, n_pts)) - 10.0
    ensemble_preds = 600.0 + raw

    uq = quantify_ensemble_uncertainty(ensemble_preds, confidence_level=0.90)
    # Gaussian CI is symmetric around mean, while empirical 5%/95% quantiles reflect right skew
    g_lo_dist = uq.mean_K - uq.gaussian_ci.lower_K
    g_hi_dist = uq.gaussian_ci.upper_K - uq.mean_K
    np.testing.assert_allclose(g_lo_dist, g_hi_dist, rtol=1e-12)

    e_lo_dist = uq.mean_K - uq.empirical_ci.lower_K
    e_hi_dist = uq.empirical_ci.upper_K - uq.mean_K
    assert np.all(e_hi_dist > 1.5 * e_lo_dist)
    # Bounded below at 590 K, whereas Gaussian lower bound overshoots below 590 K
    assert np.all(uq.empirical_ci.lower_K >= 590.0)
    assert np.all(uq.gaussian_ci.lower_K < 590.0)


def test_field_grid_shape_error_spread_correlation_and_ause() -> None:
    """Verify (K, Nt, Ny, Nx) field ensembles, error-spread correlation, and AUSE."""
    rng = np.random.default_rng(99)
    n_members, nt, ny, nx = 15, 3, 6, 5
    ref_field = 300.0 + np.linspace(0.0, 500.0, nt * ny * nx).reshape(nt, ny, nx)

    # Create heteroscedastic uncertainty across grid (low at y=0, high at y=Ly)
    y_scale = np.linspace(0.5, 20.0, ny)[None, :, None]
    sigma_grid = np.broadcast_to(y_scale, (nt, ny, nx))
    # Simulate systematic bias proportional to local uncertainty + zero-mean member noise
    mean_bias = 0.8 * sigma_grid
    ensemble_fields = (
        ref_field[None, ...]
        + mean_bias[None, ...]
        + rng.normal(0.0, 1.0, size=(n_members, nt, ny, nx)) * sigma_grid[None, ...]
    )

    uq = quantify_ensemble_uncertainty(ensemble_fields, confidence_level=0.90)
    assert uq.mean_K.shape == (nt, ny, nx)
    assert uq.std_K.shape == (nt, ny, nx)
    assert uq.gaussian_ci.lower_K.shape == (nt, ny, nx)
    assert uq.empirical_ci.upper_K.shape == (nt, ny, nx)

    metrics = evaluate_uncertainty_calibration(
        uq, ref_field, predictions=ensemble_fields
    )
    assert metrics.pearson_error_spread > 0.6
    assert metrics.spearman_error_spread > 0.6
    assert 0.0 <= metrics.ause < 3.0
    assert math.isfinite(metrics.gaussian_nll)
    assert metrics.gaussian_interval_score_K >= metrics.gaussian_mpiw_K


def test_prediction_result_sequence_and_predict_ensemble_uncertainty() -> None:
    """Verify compatibility with PredictionResult sequence and AeroTwin model predict()."""
    spec = ThermalProblemSpec()
    x = np.array([0.005, 0.010, 0.015], dtype=np.float64)
    y = np.array([0.002, 0.005, 0.008], dtype=np.float64)
    t = np.array([2.0, 8.0, 16.0], dtype=np.float64)

    class _FakeEnsembleMember:
        def __init__(self, k_val: float) -> None:
            self._k = k_val

        def predict(
            self,
            xm: np.ndarray,
            ym: np.ndarray,
            tm: np.ndarray,
            conditions: object,
            material: object,
            *,
            return_gradients: bool = True,
            return_spread: bool = False,
        ) -> SimpleNamespace:
            del conditions, material, return_gradients, return_spread
            cand = ThermalProblemSpec(k_W_per_mK=self._k)
            return SimpleNamespace(
                temperature_K=analytical_robin_slab_temperature(xm, ym, tm, cand)
            )

    members = [_FakeEnsembleMember(k_val) for k_val in (18.0, 19.0, 20.0, 21.0, 22.0)]
    uq = predict_ensemble_uncertainty(
        members, x, y, t, conditions=object(), material=object(), confidence_level=0.90
    )
    assert uq.n_members == 5
    assert uq.mean_K.shape == (3,)
    assert np.all(uq.std_K > 0.0)
    assert np.all(uq.gaussian_ci.lower_K < uq.mean_K)
    assert np.all(uq.gaussian_ci.upper_K > uq.mean_K)

    # Direct validation from PredictionResult-like sequence
    pred_objs = [m.predict(x, y, t, None, None) for m in members]
    stacked = validate_ensemble_predictions(pred_objs)
    assert stacked.shape == (5, 3)


def test_uncertainty_validation_errors() -> None:
    """Verify clear ValueError messages for invalid ensemble shapes, NaNs, or levels."""
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        validate_ensemble_predictions(np.array([300.0, 310.0]))

    with pytest.raises(ValueError, match="at least 2 members"):
        validate_ensemble_predictions(np.array([[300.0, 310.0]]))

    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_ensemble_predictions(np.array([[300.0, np.nan], [305.0, 310.0]]))

    with pytest.raises(ValueError, match="confidence_level"):
        quantify_ensemble_uncertainty(np.ones((3, 4)) * 300.0, confidence_level=1.0)

    with pytest.raises(ValueError, match="ddof"):
        compute_ensemble_statistics(np.ones((2, 4)) * 300.0, ddof=2)

    with pytest.raises(ValueError, match="non-negative"):
        compute_gaussian_confidence_interval(np.array([300.0]), np.array([-1.0]))

    with pytest.raises(ValueError, match="confidence_level"):
        compute_empirical_confidence_interval(np.ones((3, 4)) * 300.0, confidence_level=0.0)

    uq = quantify_ensemble_uncertainty(np.ones((3, 4)) * 300.0)
    with pytest.raises(ValueError, match="must match mean_K shape"):
        evaluate_uncertainty_calibration(uq, np.ones(5) * 300.0)

    with pytest.raises(ValueError, match="at least 2 models"):
        predict_ensemble_uncertainty(
            [object()], np.array([0.01]), np.array([0.005]), np.array([1.0]), None, None
        )


def test_ensemble_uq_class_methods_synthetic_predictions_and_field() -> None:
    """Verify EnsembleUQ class computes mean, std, 90% Gaussian/empirical CIs, and calibration."""
    rng = np.random.default_rng(123)
    n_members, n_pts = 50, 120
    ref_T = np.linspace(350.0, 950.0, n_pts, dtype=np.float64)
    sigma_true = np.linspace(2.0, 10.0, n_pts, dtype=np.float64)
    synthetic_preds = ref_T[None, :] + rng.normal(
        0.0, 1.0, size=(n_members, n_pts)
    ) * sigma_true[None, :]
    realized_T = ref_T + rng.normal(0.0, 1.0, size=n_pts) * sigma_true

    uq_tool = EnsembleUQ(confidence_level=0.90, ddof=1)
    mean_K, std_K = uq_tool.compute_mean_and_std(synthetic_preds)
    np.testing.assert_allclose(mean_K, np.mean(synthetic_preds, axis=0))
    np.testing.assert_allclose(std_K, np.std(synthetic_preds, axis=0, ddof=1))

    g_ci_from_preds = uq_tool.gaussian_confidence_interval(synthetic_preds)
    g_ci_from_stats = uq_tool.gaussian_confidence_interval(mean_K, std_K)
    np.testing.assert_allclose(g_ci_from_preds.lower_K, g_ci_from_stats.lower_K)
    np.testing.assert_allclose(g_ci_from_preds.upper_K, g_ci_from_stats.upper_K)
    assert g_ci_from_preds.confidence_level == pytest.approx(0.90)
    assert g_ci_from_preds.method == "gaussian"

    e_ci = uq_tool.empirical_confidence_interval(synthetic_preds)
    expected_q = np.quantile(synthetic_preds, [0.05, 0.95], axis=0, method="linear")
    np.testing.assert_allclose(e_ci.lower_K, expected_q[0])
    np.testing.assert_allclose(e_ci.upper_K, expected_q[1])
    assert e_ci.method == "empirical_quantile"

    res = uq_tool.quantify(synthetic_preds)
    np.testing.assert_allclose(res.mean_K, mean_K)
    np.testing.assert_allclose(res.std_K, std_K)
    np.testing.assert_allclose(res.gaussian_ci.lower_K, g_ci_from_preds.lower_K)
    np.testing.assert_allclose(res.empirical_ci.upper_K, e_ci.upper_K)

    metrics = uq_tool.evaluate(synthetic_preds, realized_T)
    assert 0.80 <= metrics.gaussian_picp <= 0.98
    assert 0.80 <= metrics.empirical_picp <= 0.98

    # Model-backed EnsembleUQ.predict and EnsembleUQ.predict_field
    class _FakeModel:
        def __init__(self, shift_K: float) -> None:
            self._shift = shift_K

        def predict(
            self,
            xm: np.ndarray,
            ym: np.ndarray,
            tm: np.ndarray,
            conditions: object,
            material: object,
            *,
            return_gradients: bool = True,
            return_spread: bool = False,
        ) -> SimpleNamespace:
            del conditions, material, return_gradients, return_spread
            vals = 300.0 + 1000.0 * ym + 2.0 * tm + 5.0 * xm + self._shift
            return SimpleNamespace(temperature_K=vals)

        def predict_field(
            self,
            grid: SimpleNamespace,
            conditions: object,
            material: object,
            *,
            return_gradients: bool = True,
            return_spread: bool = False,
        ) -> SimpleNamespace:
            del conditions, material, return_gradients, return_spread
            tt, yy, xx = np.meshgrid(grid.t_s, grid.y_m, grid.x_m, indexing="ij")
            return SimpleNamespace(
                temperature_K=300.0 + 1000.0 * yy + 2.0 * tt + 5.0 * xx + self._shift
            )

    models = [_FakeModel(s) for s in (-4.0, -2.0, 0.0, 2.0, 4.0)]
    model_uq = EnsembleUQ(models, confidence_level=0.90)
    pt_res = model_uq.predict(
        np.array([0.005, 0.015]),
        np.array([0.002, 0.008]),
        np.array([5.0, 15.0]),
        conditions=object(),
        material=object(),
    )
    assert pt_res.n_members == 5
    assert pt_res.mean_K.shape == (2,)
    np.testing.assert_allclose(pt_res.std_K, np.full(2, math.sqrt(10.0)))

    grid = SimpleNamespace(
        x_m=np.array([0.0, 0.01, 0.02]),
        y_m=np.array([0.0, 0.005, 0.01]),
        t_s=np.array([1.0, 10.0]),
    )
    field_res = model_uq.predict_field(grid, conditions=object(), material=object())
    assert field_res.mean_K.shape == (2, 3, 3)
    assert field_res.empirical_ci.lower_K.shape == (2, 3, 3)
    np.testing.assert_allclose(field_res.std_K, np.full((2, 3, 3), math.sqrt(10.0)))

    # Validation checks on EnsembleUQ constructor and model requirement
    with pytest.raises(ValueError, match="at least 2 models"):
        EnsembleUQ([models[0]])
    with pytest.raises(ValueError, match="ddof must be non-negative"):
        EnsembleUQ(ddof=-1)
    with pytest.raises(ValueError, match="requires models"):
        EnsembleUQ().predict(np.array([0.01]), np.array([0.005]), np.array([1.0]), None, None)
    with pytest.raises(ValueError, match="requires models"):
        EnsembleUQ().predict_field(grid, None, None)
