"""Calibration metrics and reliability diagram utilities for AeroTwin.

Implements Module 4 and Module 5 calibration diagnostics from
``docs/person2_metrics.md`` while reusing :mod:`discovery.uncertainty`:

- Interval coverage (PICP) and average interval width (MPIW, default 90% CI)
  for Gaussian and empirical quantile uncertainty intervals.
- Pearson and Spearman correlations between predicted uncertainty and actual
  pointwise prediction error.
- Multi-level reliability diagram computation (nominal confidence level vs.
  observed coverage, calibration gap, ECE, MCE) and Matplotlib plotting.
- Equal-count uncertainty-bin RMSE vs. RMS spread diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.stats import spearmanr

from discovery.uncertainty import (
    EnsembleUncertaintyResult,
    compute_empirical_confidence_interval,
    compute_gaussian_confidence_interval,
    evaluate_uncertainty_calibration,
    quantify_ensemble_uncertainty,
    validate_ensemble_predictions,
)

DEFAULT_NOMINAL_LEVELS: tuple[float, ...] = (
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
)


@dataclass(frozen=True)
class ReliabilityDiagramData:
    """Nominal confidence levels vs. observed empirical coverage diagnostics."""

    method: str
    nominal_levels: NDArray[np.float64]
    observed_coverage: NDArray[np.float64]
    mean_interval_width_K: NDArray[np.float64]
    calibration_gap: NDArray[np.float64]
    ece: float
    mce: float
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize reliability diagram arrays and summary errors to a dictionary."""
        return {
            "method": self.method,
            "n_samples": self.n_samples,
            "nominal_levels": self.nominal_levels.tolist(),
            "observed_coverage": self.observed_coverage.tolist(),
            "mean_interval_width_K": self.mean_interval_width_K.tolist(),
            "calibration_gap": self.calibration_gap.tolist(),
            "ece": self.ece,
            "mce": self.mce,
        }


@dataclass(frozen=True)
class BinnedSpreadErrorResult:
    """Equal-count uncertainty-bin comparison of RMS spread vs. empirical RMSE."""

    bin_edges_K: NDArray[np.float64]
    bin_counts: NDArray[np.int64]
    bin_rms_spread_K: NDArray[np.float64]
    bin_rmse_K: NDArray[np.float64]


@dataclass(frozen=True)
class CalibrationSummary:
    """Complete Module 4 & 5 calibration summary for a predictive ensemble."""

    confidence_level: float
    interval_coverage_gaussian: float
    interval_coverage_empirical: float
    average_width_K_gaussian: float
    average_width_K_empirical: float
    average_width_scaled_gaussian: float
    average_width_scaled_empirical: float
    pearson_error_uncertainty: float
    spearman_error_uncertainty: float
    rmse_K: float
    mae_K: float
    gaussian_nll: float
    winkler_score_K_gaussian: float
    winkler_score_K_empirical: float
    calibration_error: float
    ause: float
    reliability_diagram: ReliabilityDiagramData

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar calibration metrics and diagram data to a dictionary."""
        return {
            "confidence_level": self.confidence_level,
            "interval_coverage_gaussian": self.interval_coverage_gaussian,
            "interval_coverage_empirical": self.interval_coverage_empirical,
            "average_width_K_gaussian": self.average_width_K_gaussian,
            "average_width_K_empirical": self.average_width_K_empirical,
            "average_width_scaled_gaussian": self.average_width_scaled_gaussian,
            "average_width_scaled_empirical": self.average_width_scaled_empirical,
            "pearson_error_uncertainty": self.pearson_error_uncertainty,
            "spearman_error_uncertainty": self.spearman_error_uncertainty,
            "rmse_K": self.rmse_K,
            "mae_K": self.mae_K,
            "gaussian_nll": self.gaussian_nll,
            "winkler_score_K_gaussian": self.winkler_score_K_gaussian,
            "winkler_score_K_empirical": self.winkler_score_K_empirical,
            "calibration_error": self.calibration_error,
            "ause": self.ause,
            "reliability_diagram": self.reliability_diagram.to_dict(),
        }


def _validate_finite_matching(
    values: Any, name: str, expected_shape: tuple[int, ...] | None = None
) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"{name} shape {arr.shape} must match expected shape {expected_shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


def _validate_nominal_levels(nominal_levels: Sequence[float]) -> NDArray[np.float64]:
    if len(nominal_levels) == 0:
        raise ValueError("nominal_levels must be non-empty")
    levels = np.asarray(nominal_levels, dtype=np.float64)
    if levels.ndim != 1 or not np.all(np.isfinite(levels)):
        raise ValueError("nominal_levels must be a finite 1D sequence")
    if np.any((levels <= 0.0) | (levels >= 1.0)):
        raise ValueError("All nominal_levels must lie strictly in (0, 1)")
    return np.sort(levels)


def compute_interval_coverage_and_width(
    lower_K: Any,
    upper_K: Any,
    reference_K: Any,
    *,
    delta_T_K: float = 1100.0,
) -> tuple[float, float, float]:
    """Compute empirical interval coverage (PICP) and average interval width (MPIW).

    Returns ``(coverage, average_width_K, average_width_scaled)``.
    """
    if float(delta_T_K) <= 0.0 or not math.isfinite(float(delta_T_K)):
        raise ValueError(f"delta_T_K must be finite and positive, got {delta_T_K}")
    ref = _validate_finite_matching(reference_K, "reference_K")
    lo = _validate_finite_matching(lower_K, "lower_K", ref.shape)
    hi = _validate_finite_matching(upper_K, "upper_K", ref.shape)
    if np.any(hi < lo):
        raise ValueError("upper_K must be >= lower_K at all points")

    inside = (ref >= lo) & (ref <= hi)
    widths = hi - lo
    coverage = float(np.mean(inside))
    avg_width_K = float(np.mean(widths))
    return coverage, avg_width_K, avg_width_K / float(delta_T_K)


def compute_error_uncertainty_correlation(
    mean_K: Any,
    std_K: Any,
    reference_K: Any,
) -> tuple[float, float]:
    """Compute Pearson and Spearman correlations between ``|mean - ref|`` and ``std``.

    Returns ``(pearson_r, spearman_r)``. Returns ``(0.0, 0.0)`` when fewer than 2 points
    or zero variance prevents correlation calculation.
    """
    ref = _validate_finite_matching(reference_K, "reference_K")
    mean_arr = _validate_finite_matching(mean_K, "mean_K", ref.shape)
    std_arr = _validate_finite_matching(std_K, "std_K", ref.shape)
    if np.any(std_arr < 0.0):
        raise ValueError("std_K must be non-negative")

    abs_err = np.abs(mean_arr - ref).ravel()
    spread = std_arr.ravel()
    if abs_err.size < 2 or np.std(abs_err) <= 0.0 or np.std(spread) <= 0.0:
        return 0.0, 0.0

    pearson_r = float(np.corrcoef(abs_err, spread)[0, 1])
    sp_res = spearmanr(abs_err, spread)
    spearman_val = float(sp_res.statistic)
    spearman_r = 0.0 if math.isnan(spearman_val) else spearman_val
    return pearson_r, spearman_r


def compute_reliability_diagram_data(
    predictions_or_uq: Any,
    reference_K: Any,
    *,
    nominal_levels: Sequence[float] = DEFAULT_NOMINAL_LEVELS,
    method: str = "gaussian",
    ddof: int = 1,
) -> ReliabilityDiagramData:
    """Compute nominal confidence level vs. observed coverage for a reliability diagram."""
    if method not in {"gaussian", "empirical_quantile"}:
        raise ValueError(
            f"Unsupported method {method!r}; expected 'gaussian' or 'empirical_quantile'"
        )
    levels = _validate_nominal_levels(nominal_levels)

    if isinstance(predictions_or_uq, EnsembleUncertaintyResult):
        if method == "empirical_quantile":
            raise ValueError(
                "method='empirical_quantile' requires raw ensemble predictions, "
                "not only EnsembleUncertaintyResult"
            )
        mean_K = predictions_or_uq.mean_K
        std_K = predictions_or_uq.std_K
        arr = None
    else:
        arr = validate_ensemble_predictions(predictions_or_uq)
        uq = quantify_ensemble_uncertainty(arr, confidence_level=0.90, ddof=ddof)
        mean_K = uq.mean_K
        std_K = uq.std_K

    ref = _validate_finite_matching(reference_K, "reference_K", mean_K.shape)
    obs_cov = np.empty(levels.size, dtype=np.float64)
    widths = np.empty(levels.size, dtype=np.float64)

    for idx, p in enumerate(levels):
        p_val = float(p)
        if method == "gaussian":
            ci = compute_gaussian_confidence_interval(mean_K, std_K, confidence_level=p_val)
        else:
            assert arr is not None
            ci = compute_empirical_confidence_interval(arr, confidence_level=p_val)
        cov_p, width_p, _ = compute_interval_coverage_and_width(ci.lower_K, ci.upper_K, ref)
        obs_cov[idx] = cov_p
        widths[idx] = width_p

    gaps = obs_cov - levels
    abs_gaps = np.abs(gaps)
    return ReliabilityDiagramData(
        method=method,
        nominal_levels=levels,
        observed_coverage=obs_cov,
        mean_interval_width_K=widths,
        calibration_gap=gaps,
        ece=float(np.mean(abs_gaps)),
        mce=float(np.max(abs_gaps)),
        n_samples=int(ref.size),
    )


def compute_binned_error_vs_spread(
    mean_K: Any,
    std_K: Any,
    reference_K: Any,
    *,
    n_bins: int = 10,
) -> BinnedSpreadErrorResult:
    """Compare bin-wise RMS predicted uncertainty against empirical RMSE."""
    if int(n_bins) < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    ref = _validate_finite_matching(reference_K, "reference_K")
    mean_arr = _validate_finite_matching(mean_K, "mean_K", ref.shape)
    std_arr = _validate_finite_matching(std_K, "std_K", ref.shape)
    if np.any(std_arr < 0.0):
        raise ValueError("std_K must be non-negative")

    spread = std_arr.ravel()
    sq_err = ((mean_arr - ref) ** 2).ravel()

    edges = np.quantile(spread, np.linspace(0.0, 1.0, int(n_bins) + 1))
    edges = np.unique(edges)
    if edges.size < 2:
        # Constant predicted spread across all points -> single bin
        return BinnedSpreadErrorResult(
            bin_edges_K=np.array([float(spread[0]), float(spread[0])], dtype=np.float64),
            bin_counts=np.array([spread.size], dtype=np.int64),
            bin_rms_spread_K=np.array([float(np.sqrt(np.mean(spread**2)))], dtype=np.float64),
            bin_rmse_K=np.array([float(np.sqrt(np.mean(sq_err)))], dtype=np.float64),
        )

    counts: list[int] = []
    rms_spreads: list[float] = []
    rmses: list[float] = []
    n_intervals = edges.size - 1
    for b in range(n_intervals):
        if b == n_intervals - 1:
            mask = (spread >= edges[b]) & (spread <= edges[b + 1])
        else:
            mask = (spread >= edges[b]) & (spread < edges[b + 1])
        if not np.any(mask):
            continue
        counts.append(int(np.sum(mask)))
        rms_spreads.append(float(np.sqrt(np.mean(spread[mask] ** 2))))
        rmses.append(float(np.sqrt(np.mean(sq_err[mask]))))

    return BinnedSpreadErrorResult(
        bin_edges_K=edges,
        bin_counts=np.asarray(counts, dtype=np.int64),
        bin_rms_spread_K=np.asarray(rms_spreads, dtype=np.float64),
        bin_rmse_K=np.asarray(rmses, dtype=np.float64),
    )


def analyze_calibration(
    predictions: Any,
    reference_K: Any,
    *,
    confidence_level: float = 0.90,
    delta_T_K: float = 1100.0,
    nominal_levels: Sequence[float] = DEFAULT_NOMINAL_LEVELS,
    diagram_method: str = "gaussian",
    ddof: int = 1,
) -> CalibrationSummary:
    """Compute 90% coverage, average width, error-spread correlation, and reliability data."""
    arr = validate_ensemble_predictions(predictions)
    uq = quantify_ensemble_uncertainty(arr, confidence_level=confidence_level, ddof=ddof)
    levels = _validate_nominal_levels(nominal_levels)
    metrics = evaluate_uncertainty_calibration(
        uq,
        reference_K,
        delta_T_K=delta_T_K,
        predictions=arr if diagram_method == "empirical_quantile" else None,
        calibration_levels=tuple(float(x) for x in levels),
    )
    diagram = compute_reliability_diagram_data(
        arr,
        reference_K,
        nominal_levels=levels,
        method=diagram_method,
        ddof=ddof,
    )
    return CalibrationSummary(
        confidence_level=uq.confidence_level,
        interval_coverage_gaussian=metrics.gaussian_picp,
        interval_coverage_empirical=metrics.empirical_picp,
        average_width_K_gaussian=metrics.gaussian_mpiw_K,
        average_width_K_empirical=metrics.empirical_mpiw_K,
        average_width_scaled_gaussian=metrics.gaussian_mpiw_scaled,
        average_width_scaled_empirical=metrics.empirical_mpiw_scaled,
        pearson_error_uncertainty=metrics.pearson_error_spread,
        spearman_error_uncertainty=metrics.spearman_error_spread,
        rmse_K=metrics.rmse_K,
        mae_K=metrics.mae_K,
        gaussian_nll=metrics.gaussian_nll,
        winkler_score_K_gaussian=metrics.gaussian_interval_score_K,
        winkler_score_K_empirical=metrics.empirical_interval_score_K,
        calibration_error=metrics.calibration_error,
        ause=metrics.ause,
        reliability_diagram=diagram,
    )


def plot_reliability_diagram(
    diagram: ReliabilityDiagramData,
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
    show_gap: bool = True,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Generate a Matplotlib reliability diagram (expected confidence vs. observed coverage)."""
    if ax is None:
        fig = Figure(figsize=(6.0, 5.5), dpi=150)
        FigureCanvasAgg(fig)
        target_ax = fig.add_subplot(1, 1, 1)
    else:
        target_ax = ax
        fig = target_ax.figure

    x = diagram.nominal_levels
    y = diagram.observed_coverage
    target_ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#4a5568", label="Ideal (y = x)")
    target_ax.plot(
        x,
        y,
        marker="o",
        linewidth=2.0,
        color="#1d4ed8",
        label=f"{diagram.method} (ECE={diagram.ece:.3f})",
    )
    if show_gap:
        target_ax.fill_between(
            x,
            x,
            y,
            color="#93c5fd",
            alpha=0.35,
            label="Calibration gap",
        )

    target_ax.set_xlim(0.0, 1.0)
    target_ax.set_ylim(0.0, 1.0)
    target_ax.set_xlabel("Nominal Confidence Level")
    target_ax.set_ylabel("Observed Interval Coverage (PICP)")
    target_ax.set_title(title or f"Uncertainty Reliability Diagram ({diagram.method})")
    target_ax.grid(True, linestyle=":", alpha=0.6)
    target_ax.legend(loc="upper left")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig, target_ax


class CalibrationAnalyzer:
    """Reusable calibration and reliability-diagram evaluator for AeroTwin ensembles."""

    def __init__(
        self,
        *,
        confidence_level: float = 0.90,
        delta_T_K: float = 1100.0,
        nominal_levels: Sequence[float] = DEFAULT_NOMINAL_LEVELS,
        diagram_method: str = "gaussian",
        ddof: int = 1,
    ) -> None:
        if not (0.0 < float(confidence_level) < 1.0):
            raise ValueError(
                f"confidence_level must lie strictly in (0, 1), got {confidence_level}"
            )
        if float(delta_T_K) <= 0.0 or not math.isfinite(float(delta_T_K)):
            raise ValueError(f"delta_T_K must be finite and positive, got {delta_T_K}")
        if diagram_method not in {"gaussian", "empirical_quantile"}:
            raise ValueError(
                f"Unsupported diagram_method {diagram_method!r}; "
                "expected 'gaussian' or 'empirical_quantile'"
            )
        self.confidence_level = float(confidence_level)
        self.delta_T_K = float(delta_T_K)
        self.nominal_levels = tuple(float(v) for v in _validate_nominal_levels(nominal_levels))
        self.diagram_method = diagram_method
        self.ddof = int(ddof)

    def analyze(self, predictions: Any, reference_K: Any) -> CalibrationSummary:
        """Compute all calibration metrics and reliability diagram data."""
        return analyze_calibration(
            predictions,
            reference_K,
            confidence_level=self.confidence_level,
            delta_T_K=self.delta_T_K,
            nominal_levels=self.nominal_levels,
            diagram_method=self.diagram_method,
            ddof=self.ddof,
        )

    def reliability_diagram(
        self,
        predictions_or_uq: Any,
        reference_K: Any,
        *,
        output_path: str | Path | None = None,
        title: str | None = None,
    ) -> tuple[ReliabilityDiagramData, Figure, Axes]:
        """Compute reliability diagram data and render/save the Matplotlib plot."""
        data = compute_reliability_diagram_data(
            predictions_or_uq,
            reference_K,
            nominal_levels=self.nominal_levels,
            method=self.diagram_method,
            ddof=self.ddof,
        )
        fig, ax = plot_reliability_diagram(data, output_path=output_path, title=title)
        return data, fig, ax
