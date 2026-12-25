"""Unit tests for calibration metrics, error-uncertainty correlation, and reliability plots."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from discovery import (
    CalibrationAnalyzer,
    EnsembleUQ,
    analyze_calibration,
    compute_binned_error_vs_spread,
    compute_error_uncertainty_correlation,
    compute_interval_coverage_and_width,
    compute_reliability_diagram_data,
    plot_reliability_diagram,
)


def test_90pct_interval_coverage_and_average_width_exact() -> None:
    """Verify exact PICP, average width in K, and scaled width for synthetic intervals."""
    ref = np.array([300.0, 400.0, 500.0, 600.0, 700.0], dtype=np.float64)
    lo = np.array([290.0, 395.0, 480.0, 610.0, 690.0], dtype=np.float64)  # 4/5 covered
    hi = np.array([310.0, 405.0, 520.0, 630.0, 710.0], dtype=np.float64)  # widths: 20,10,40,20,20

    cov, avg_width_K, avg_width_scaled = compute_interval_coverage_and_width(
        lo, hi, ref, delta_T_K=1100.0
    )
    assert cov == pytest.approx(0.80)
    assert avg_width_K == pytest.approx(22.0)
    assert avg_width_scaled == pytest.approx(22.0 / 1100.0)


def test_error_uncertainty_correlation_exact_and_degenerate() -> None:
    """Verify Pearson and Spearman correlation between predicted uncertainty and error."""
    ref = np.array([300.0, 400.0, 500.0, 600.0, 700.0], dtype=np.float64)
    std = np.array([1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float64)
    mean = ref + np.array([2.0, 4.0, 8.0, 16.0, 32.0], dtype=np.float64)

    pearson_r, spearman_r = compute_error_uncertainty_correlation(mean, std, ref)
    assert pearson_r == pytest.approx(1.0, rel=1e-12)
    assert spearman_r == pytest.approx(1.0, rel=1e-12)

    # Constant spread returns (0.0, 0.0) safely without NaNs
    p_const, s_const = compute_error_uncertainty_correlation(mean, np.full_like(std, 5.0), ref)
    assert p_const == 0.0
    assert s_const == 0.0


def test_well_calibrated_synthetic_ensemble_and_reliability_diagram(tmp_path: Path) -> None:
    """Verify 90% coverage, correlation, binned error-vs-spread, and diagram plot saving."""
    rng = np.random.default_rng(2026)
    n_members = 80
    n_pts = 800
    ref_T = np.linspace(300.0, 1300.0, n_pts, dtype=np.float64)
    sigma_true = np.linspace(1.0, 25.0, n_pts, dtype=np.float64)

    ensemble_preds = ref_T[None, :] + rng.normal(0.0, 1.0, size=(n_members, n_pts)) * sigma_true
    realized_T = ref_T + rng.normal(0.0, 1.0, size=n_pts) * sigma_true

    summary = analyze_calibration(
        ensemble_preds,
        realized_T,
        confidence_level=0.90,
        delta_T_K=1100.0,
        diagram_method="gaussian",
    )
    assert summary.confidence_level == pytest.approx(0.90)
    assert 0.86 <= summary.interval_coverage_gaussian <= 0.94
    assert 0.85 <= summary.interval_coverage_empirical <= 0.94
    assert summary.average_width_K_gaussian > 0.0
    assert summary.average_width_scaled_gaussian == pytest.approx(
        summary.average_width_K_gaussian / 1100.0, rel=1e-12
    )
    assert summary.pearson_error_uncertainty > 0.45
    assert summary.spearman_error_uncertainty > 0.45
    assert summary.calibration_error < 0.04
    assert summary.reliability_diagram.ece < 0.04
    assert summary.reliability_diagram.mce < 0.08
    assert np.all(np.diff(summary.reliability_diagram.mean_interval_width_K) > 0.0)

    out_png = tmp_path / "figures" / "reliability_diagram.png"
    analyzer = CalibrationAnalyzer(confidence_level=0.90, diagram_method="empirical_quantile")
    emp_data, fig, ax = analyzer.reliability_diagram(
        ensemble_preds, realized_T, output_path=out_png
    )
    assert out_png.exists()
    assert out_png.stat().st_size > 1000
    assert emp_data.method == "empirical_quantile"
    assert emp_data.ece < 0.04
    assert ax.get_xlabel() == "Nominal Confidence Level"
    assert "Observed" in ax.get_ylabel()
    assert len(ax.lines) == 2
    assert fig is ax.figure

    # Binned spread vs error tracks sigma_true across bins
    mean_K, std_K = EnsembleUQ().compute_mean_and_std(ensemble_preds)
    binned = compute_binned_error_vs_spread(mean_K, std_K, realized_T, n_bins=8)
    assert binned.bin_counts.sum() == n_pts
    assert np.corrcoef(binned.bin_rms_spread_K, binned.bin_rmse_K)[0, 1] > 0.9

    # Overconfident ensemble produces negative calibration gap and higher ECE
    under_dispersed = ref_T[None, :] + 0.25 * (
        rng.normal(0.0, 1.0, size=(n_members, n_pts)) * sigma_true
    )
    overconf = analyze_calibration(under_dispersed, realized_T, confidence_level=0.90)
    assert overconf.interval_coverage_gaussian < 0.50
    assert overconf.reliability_diagram.ece > 0.25
    assert np.all(overconf.reliability_diagram.calibration_gap <= 0.0)

    # Serialization sanity check
    as_dict = summary.to_dict()
    assert as_dict["confidence_level"] == pytest.approx(0.90)
    assert len(as_dict["reliability_diagram"]["nominal_levels"]) == 10
    assert math.isfinite(as_dict["gaussian_nll"])


def test_reliability_diagram_from_uq_result_and_validation_errors() -> None:
    """Verify EnsembleUncertaintyResult compatibility and invalid input rejection."""
    rng = np.random.default_rng(7)
    preds = 500.0 + rng.normal(0.0, 5.0, size=(20, 60))
    ref = 500.0 + rng.normal(0.0, 5.0, size=60)

    uq = EnsembleUQ().quantify(preds)
    diag = compute_reliability_diagram_data(uq, ref, method="gaussian")
    assert diag.n_samples == 60
    fig, ax = plot_reliability_diagram(diag, show_gap=False)
    assert fig is ax.figure

    with pytest.raises(ValueError, match="raw ensemble predictions"):
        compute_reliability_diagram_data(uq, ref, method="empirical_quantile")

    with pytest.raises(ValueError, match="Unsupported method"):
        compute_reliability_diagram_data(preds, ref, method="bad_method")

    with pytest.raises(ValueError, match="strictly in \\(0, 1\\)"):
        compute_reliability_diagram_data(preds, ref, nominal_levels=(0.5, 1.0))

    with pytest.raises(ValueError, match="upper_K must be >= lower_K"):
        compute_interval_coverage_and_width(np.array([10.0]), np.array([5.0]), np.array([7.0]))

    with pytest.raises(ValueError, match="n_bins must be >= 2"):
        compute_binned_error_vs_spread(uq.mean_K, uq.std_K, ref, n_bins=1)

    with pytest.raises(ValueError, match="confidence_level"):
        CalibrationAnalyzer(confidence_level=0.0)
