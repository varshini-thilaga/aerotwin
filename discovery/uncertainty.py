"""Ensemble uncertainty quantification and confidence intervals for AeroTwin.

Implements Module 4 and Module 5 reliability metrics from ``docs/person2_metrics.md``:

- Ensemble mean and unbiased sample standard deviation (``ensemble_spread_K``).
- Configurable (default 90%) confidence intervals using both Gaussian normal
  approximation and empirical quantile methods.
- Calibration and error-uncertainty diagnostics (PICP, MPIW, Winkler interval
  score, Gaussian NLL, multi-level calibration error, Pearson/Spearman
  error-spread correlation, and AUSE).
- Direct compatibility with AeroTwin ``PredictionResult`` / ``FieldPredictionResult``
  and sequences of ``ScientificEngine`` / ``AeroTwinModel`` members.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, spearmanr


@dataclass(frozen=True)
class ConfidenceIntervalResult:
    """Pointwise or fieldwise predictive confidence interval in Kelvin."""

    confidence_level: float
    method: str
    lower_K: NDArray[np.float64]
    upper_K: NDArray[np.float64]
    width_K: NDArray[np.float64]
    mean_width_K: float


@dataclass(frozen=True)
class EnsembleUncertaintyResult:
    """Ensemble predictive mean, spread, and Gaussian/empirical confidence intervals."""

    n_members: int
    confidence_level: float
    mean_K: NDArray[np.float64]
    std_K: NDArray[np.float64]
    gaussian_ci: ConfidenceIntervalResult
    empirical_ci: ConfidenceIntervalResult
    units: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar summary diagnostics to a JSON-compatible dictionary."""
        return {
            "n_members": self.n_members,
            "confidence_level": self.confidence_level,
            "shape": list(self.mean_K.shape),
            "mean_std_K": float(np.mean(self.std_K)),
            "max_std_K": float(np.max(self.std_K)),
            "gaussian_mpiw_K": self.gaussian_ci.mean_width_K,
            "empirical_mpiw_K": self.empirical_ci.mean_width_K,
            "units": dict(self.units),
        }


@dataclass(frozen=True)
class UncertaintyCalibrationMetrics:
    """Module 4 & 5 calibration, sharpness, and error-spread correlation metrics."""

    confidence_level: float
    rmse_K: float
    mae_K: float
    gaussian_picp: float
    gaussian_mpiw_K: float
    gaussian_mpiw_scaled: float
    gaussian_interval_score_K: float
    gaussian_nll: float
    empirical_picp: float
    empirical_mpiw_K: float
    empirical_mpiw_scaled: float
    empirical_interval_score_K: float
    calibration_error: float
    pearson_error_spread: float
    spearman_error_spread: float
    ause: float


def _validate_confidence_level(confidence_level: float) -> float:
    level = float(confidence_level)
    if not math.isfinite(level) or not (0.0 < level < 1.0):
        raise ValueError(f"confidence_level must lie strictly in (0, 1), got {confidence_level!r}")
    return level


def validate_ensemble_predictions(predictions: Any) -> NDArray[np.float64]:
    """Validate and coerce ensemble predictions to float64 with shape (K, ...), K >= 2.

    Accepts either a stacked array-like of shape ``(K, ...)`` or a sequence of
    ``PredictionResult`` / ``FieldPredictionResult`` objects exposing ``.temperature_K``.
    """
    if isinstance(predictions, Sequence) and not isinstance(
        predictions, (np.ndarray, str, bytes)
    ):
        if len(predictions) > 0 and hasattr(predictions[0], "temperature_K"):
            arrays = [np.asarray(item.temperature_K, dtype=np.float64) for item in predictions]
            shapes = {a.shape for a in arrays}
            if len(shapes) != 1:
                raise ValueError(
                    f"All ensemble prediction items must share the same shape, got {shapes}"
                )
            arr = np.stack(arrays, axis=0)
        else:
            arr = np.asarray(predictions, dtype=np.float64)
    else:
        arr = np.asarray(predictions, dtype=np.float64)

    if arr.ndim < 2:
        raise ValueError(
            f"Ensemble predictions must have at least 2 dimensions (K, ...), got shape {arr.shape}"
        )
    if arr.shape[0] < 2:
        raise ValueError(
            f"Ensemble predictions require at least 2 members (K >= 2), got {arr.shape[0]}"
        )
    if arr.size == 0 or any(dim == 0 for dim in arr.shape):
        raise ValueError(f"Ensemble predictions must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Ensemble predictions contain NaN or Inf values")
    return arr


def compute_ensemble_statistics(
    predictions: Any,
    *,
    ddof: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute ensemble mean and standard deviation across member axis 0."""
    arr = validate_ensemble_predictions(predictions)
    if int(ddof) < 0 or int(ddof) >= arr.shape[0]:
        raise ValueError(
            f"ddof must satisfy 0 <= ddof < n_members ({arr.shape[0]}), got {ddof}"
        )
    mean_K = np.mean(arr, axis=0, dtype=np.float64)
    std_K = np.std(arr, axis=0, ddof=int(ddof), dtype=np.float64)
    return mean_K, std_K


def compute_gaussian_confidence_interval(
    mean_K: NDArray[np.float64],
    std_K: NDArray[np.float64],
    *,
    confidence_level: float = 0.90,
) -> ConfidenceIntervalResult:
    """Compute two-sided Gaussian confidence interval [mean - z*std, mean + z*std]."""
    level = _validate_confidence_level(confidence_level)
    mean_arr = np.asarray(mean_K, dtype=np.float64)
    std_arr = np.asarray(std_K, dtype=np.float64)
    if mean_arr.shape != std_arr.shape or mean_arr.size == 0:
        raise ValueError(
            f"mean_K and std_K must be non-empty with matching shapes, "
            f"got {mean_arr.shape} vs {std_arr.shape}"
        )
    if not np.all(np.isfinite(mean_arr)) or not np.all(np.isfinite(std_arr)):
        raise ValueError("mean_K and std_K must contain finite values")
    if np.any(std_arr < 0.0):
        raise ValueError("std_K must be non-negative")

    z_crit = float(norm.ppf(0.5 + 0.5 * level))
    half_width = z_crit * std_arr
    lower_K = mean_arr - half_width
    upper_K = mean_arr + half_width
    width_K = upper_K - lower_K
    return ConfidenceIntervalResult(
        confidence_level=level,
        method="gaussian",
        lower_K=lower_K,
        upper_K=upper_K,
        width_K=width_K,
        mean_width_K=float(np.mean(width_K)),
    )


def compute_empirical_confidence_interval(
    predictions: Any,
    *,
    confidence_level: float = 0.90,
    quantile_method: str = "linear",
) -> ConfidenceIntervalResult:
    """Compute two-sided empirical quantile confidence interval across ensemble members."""
    level = _validate_confidence_level(confidence_level)
    arr = validate_ensemble_predictions(predictions)
    alpha = 1.0 - level
    q_lo = 0.5 * alpha
    q_hi = 1.0 - 0.5 * alpha
    bounds = np.quantile(arr, [q_lo, q_hi], axis=0, method=quantile_method)
    lower_K = np.asarray(bounds[0], dtype=np.float64)
    upper_K = np.asarray(bounds[1], dtype=np.float64)
    width_K = upper_K - lower_K
    return ConfidenceIntervalResult(
        confidence_level=level,
        method="empirical_quantile",
        lower_K=lower_K,
        upper_K=upper_K,
        width_K=width_K,
        mean_width_K=float(np.mean(width_K)),
    )


def quantify_ensemble_uncertainty(
    predictions: Any,
    *,
    confidence_level: float = 0.90,
    ddof: int = 1,
    quantile_method: str = "linear",
) -> EnsembleUncertaintyResult:
    """Compute ensemble mean, std, and 90% (configurable) Gaussian & empirical CIs."""
    level = _validate_confidence_level(confidence_level)
    arr = validate_ensemble_predictions(predictions)
    mean_K, std_K = compute_ensemble_statistics(arr, ddof=ddof)
    gaussian_ci = compute_gaussian_confidence_interval(
        mean_K, std_K, confidence_level=level
    )
    empirical_ci = compute_empirical_confidence_interval(
        arr, confidence_level=level, quantile_method=quantile_method
    )
    return EnsembleUncertaintyResult(
        n_members=int(arr.shape[0]),
        confidence_level=level,
        mean_K=mean_K,
        std_K=std_K,
        gaussian_ci=gaussian_ci,
        empirical_ci=empirical_ci,
        units={
            "mean_K": "K",
            "std_K": "K",
            "lower_K": "K",
            "upper_K": "K",
            "width_K": "K",
        },
    )


def _interval_picp_and_winkler(
    ci: ConfidenceIntervalResult,
    ref: NDArray[np.float64],
) -> tuple[float, float]:
    alpha = 1.0 - ci.confidence_level
    inside = (ref >= ci.lower_K) & (ref <= ci.upper_K)
    picp = float(np.mean(inside))
    winkler = (
        ci.width_K
        + (2.0 / alpha) * np.maximum(ci.lower_K - ref, 0.0)
        + (2.0 / alpha) * np.maximum(ref - ci.upper_K, 0.0)
    )
    return picp, float(np.mean(winkler))


def _compute_ause(errors: NDArray[np.float64], spread: NDArray[np.float64]) -> float:
    """Area Under Sparsification Error Curve comparing spread vs oracle error ranking."""
    n = errors.size
    if n < 2:
        return 0.0
    order_unc = np.argsort(-spread, kind="mergesort")
    order_ora = np.argsort(-errors, kind="mergesort")
    sq_unc = errors[order_unc] ** 2
    sq_ora = errors[order_ora] ** 2

    # Compute remaining RMSE as top-k most uncertain / highest-error points are removed.
    cum_unc = np.cumsum(sq_unc[::-1])[::-1]
    cum_ora = np.cumsum(sq_ora[::-1])[::-1]
    counts = np.arange(n, 0, -1, dtype=np.float64)
    rmse_unc = np.sqrt(cum_unc / counts)
    rmse_ora = np.sqrt(cum_ora / counts)
    diff = rmse_unc - rmse_ora
    fracs = np.arange(n, dtype=np.float64) / float(n)
    return float(np.trapezoid(diff, fracs))


def evaluate_uncertainty_calibration(
    uncertainty: EnsembleUncertaintyResult,
    reference_temperature_K: Any,
    *,
    delta_T_K: float = 1100.0,
    predictions: Any | None = None,
    calibration_levels: Sequence[float] = (0.50, 0.80, 0.90, 0.95),
    eps_std: float = 1e-12,
) -> UncertaintyCalibrationMetrics:
    """Evaluate Module 4 & 5 calibration, sharpness, NLL, correlation, and AUSE."""
    if float(delta_T_K) <= 0.0 or not math.isfinite(float(delta_T_K)):
        raise ValueError(f"delta_T_K must be finite and positive, got {delta_T_K}")
    ref = np.asarray(reference_temperature_K, dtype=np.float64)
    if ref.shape != uncertainty.mean_K.shape:
        raise ValueError(
            f"reference_temperature_K shape {ref.shape} must match mean_K shape "
            f"{uncertainty.mean_K.shape}"
        )
    if not np.all(np.isfinite(ref)):
        raise ValueError("reference_temperature_K contains NaN or Inf values")

    diff = uncertainty.mean_K - ref
    abs_err = np.abs(diff).ravel()
    spread_flat = uncertainty.std_K.ravel()
    rmse_K = float(np.sqrt(np.mean(diff**2)))
    mae_K = float(np.mean(abs_err))

    g_picp, g_winkler = _interval_picp_and_winkler(uncertainty.gaussian_ci, ref)
    e_picp, e_winkler = _interval_picp_and_winkler(uncertainty.empirical_ci, ref)

    var_safe = np.maximum(uncertainty.std_K**2, eps_std**2)
    gaussian_nll = float(0.5 * np.mean(np.log(2.0 * math.pi * var_safe) + (diff**2) / var_safe))

    # Multi-level calibration error (empirical intervals if predictions given, else Gaussian)
    arr_opt = validate_ensemble_predictions(predictions) if predictions is not None else None
    cal_errs: list[float] = []
    for p_lvl in calibration_levels:
        p = _validate_confidence_level(p_lvl)
        if arr_opt is not None:
            ci_p = compute_empirical_confidence_interval(arr_opt, confidence_level=p)
        else:
            ci_p = compute_gaussian_confidence_interval(
                uncertainty.mean_K, uncertainty.std_K, confidence_level=p
            )
        picp_p, _ = _interval_picp_and_winkler(ci_p, ref)
        cal_errs.append(abs(picp_p - p))
    cal_err = float(np.mean(cal_errs)) if cal_errs else 0.0

    if abs_err.size < 2 or np.std(abs_err) <= 0.0 or np.std(spread_flat) <= 0.0:
        pearson_r = 0.0
        spearman_r = 0.0
    else:
        pearson_r = float(np.corrcoef(abs_err, spread_flat)[0, 1])
        sp_res = spearmanr(abs_err, spread_flat)
        spearman_val = float(sp_res.statistic)
        spearman_r = 0.0 if math.isnan(spearman_val) else spearman_val

    ause = _compute_ause(abs_err, spread_flat)

    return UncertaintyCalibrationMetrics(
        confidence_level=uncertainty.confidence_level,
        rmse_K=rmse_K,
        mae_K=mae_K,
        gaussian_picp=g_picp,
        gaussian_mpiw_K=uncertainty.gaussian_ci.mean_width_K,
        gaussian_mpiw_scaled=uncertainty.gaussian_ci.mean_width_K / float(delta_T_K),
        gaussian_interval_score_K=g_winkler,
        gaussian_nll=gaussian_nll,
        empirical_picp=e_picp,
        empirical_mpiw_K=uncertainty.empirical_ci.mean_width_K,
        empirical_mpiw_scaled=uncertainty.empirical_ci.mean_width_K / float(delta_T_K),
        empirical_interval_score_K=e_winkler,
        calibration_error=cal_err,
        pearson_error_spread=pearson_r,
        spearman_error_spread=spearman_r,
        ause=ause,
    )


def predict_ensemble_uncertainty(
    models: Sequence[Any],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    conditions: Any,
    material: Any,
    *,
    confidence_level: float = 0.90,
    ddof: int = 1,
    quantile_method: str = "linear",
) -> EnsembleUncertaintyResult:
    """Evaluate a sequence of AeroTwin models/engines and quantify ensemble uncertainty."""
    if len(models) < 2:
        raise ValueError(f"Ensemble prediction requires at least 2 models, got {len(models)}")
    preds = [
        model.predict(
            x_m,
            y_m,
            t_s,
            conditions,
            material,
            return_gradients=False,
            return_spread=False,
        )
        for model in models
    ]
    return quantify_ensemble_uncertainty(
        preds,
        confidence_level=confidence_level,
        ddof=ddof,
        quantile_method=quantile_method,
    )


class EnsembleUQ:
    """Ensemble uncertainty quantification helper for AeroTwin predictions.

    Computes ensemble mean, standard deviation, and Gaussian / empirical-quantile
    confidence intervals (default 90%) from synthetic prediction arrays or AeroTwin
    model sequences.
    """

    def __init__(
        self,
        models: Sequence[Any] | None = None,
        *,
        confidence_level: float = 0.90,
        ddof: int = 1,
        quantile_method: str = "linear",
        delta_T_K: float = 1100.0,
    ) -> None:
        self.confidence_level = _validate_confidence_level(confidence_level)
        if int(ddof) < 0:
            raise ValueError(f"ddof must be non-negative, got {ddof}")
        self.ddof = int(ddof)
        self.quantile_method = str(quantile_method)
        if float(delta_T_K) <= 0.0 or not math.isfinite(float(delta_T_K)):
            raise ValueError(f"delta_T_K must be finite and positive, got {delta_T_K}")
        self.delta_T_K = float(delta_T_K)
        if models is not None:
            model_tuple = tuple(models)
            if len(model_tuple) < 2:
                raise ValueError(
                    f"EnsembleUQ requires at least 2 models when provided, got {len(model_tuple)}"
                )
            self.models: tuple[Any, ...] | None = model_tuple
        else:
            self.models = None

    def compute_mean_and_std(
        self, predictions: Any
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Calculate ensemble mean and standard deviation across member axis 0."""
        return compute_ensemble_statistics(predictions, ddof=self.ddof)

    def gaussian_confidence_interval(
        self,
        predictions_or_mean: Any,
        std_K: NDArray[np.float64] | None = None,
        *,
        confidence_level: float | None = None,
    ) -> ConfidenceIntervalResult:
        """Compute two-sided Gaussian confidence interval from predictions or (mean, std)."""
        level = (
            self.confidence_level
            if confidence_level is None
            else _validate_confidence_level(confidence_level)
        )
        if std_K is None:
            mean_K, computed_std_K = self.compute_mean_and_std(predictions_or_mean)
        else:
            mean_K = np.asarray(predictions_or_mean, dtype=np.float64)
            computed_std_K = std_K
        return compute_gaussian_confidence_interval(
            mean_K, computed_std_K, confidence_level=level
        )

    def empirical_confidence_interval(
        self,
        predictions: Any,
        *,
        confidence_level: float | None = None,
    ) -> ConfidenceIntervalResult:
        """Compute two-sided empirical quantile confidence interval across members."""
        level = (
            self.confidence_level
            if confidence_level is None
            else _validate_confidence_level(confidence_level)
        )
        return compute_empirical_confidence_interval(
            predictions, confidence_level=level, quantile_method=self.quantile_method
        )

    def quantify(
        self,
        predictions: Any,
        *,
        confidence_level: float | None = None,
    ) -> EnsembleUncertaintyResult:
        """Compute ensemble mean, std, and Gaussian + empirical confidence intervals."""
        level = (
            self.confidence_level
            if confidence_level is None
            else _validate_confidence_level(confidence_level)
        )
        return quantify_ensemble_uncertainty(
            predictions,
            confidence_level=level,
            ddof=self.ddof,
            quantile_method=self.quantile_method,
        )

    def predict(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: Any,
        material: Any,
        *,
        confidence_level: float | None = None,
    ) -> EnsembleUncertaintyResult:
        """Evaluate configured ensemble models at pointwise coordinates and quantify UQ."""
        if self.models is None:
            raise ValueError("EnsembleUQ.predict requires models to be provided at initialization")
        level = (
            self.confidence_level
            if confidence_level is None
            else _validate_confidence_level(confidence_level)
        )
        return predict_ensemble_uncertainty(
            self.models,
            x_m,
            y_m,
            t_s,
            conditions,
            material,
            confidence_level=level,
            ddof=self.ddof,
            quantile_method=self.quantile_method,
        )

    def predict_field(
        self,
        grid: Any,
        conditions: Any,
        material: Any,
        *,
        confidence_level: float | None = None,
    ) -> EnsembleUncertaintyResult:
        """Evaluate configured ensemble models on a FieldGridSpec and quantify field UQ."""
        if self.models is None:
            raise ValueError(
                "EnsembleUQ.predict_field requires models to be provided at initialization"
            )
        level = (
            self.confidence_level
            if confidence_level is None
            else _validate_confidence_level(confidence_level)
        )
        fields = [
            model.predict_field(
                grid,
                conditions,
                material,
                return_gradients=False,
                return_spread=False,
            )
            for model in self.models
        ]
        return self.quantify(fields, confidence_level=level)

    def evaluate(
        self,
        predictions: Any,
        reference_temperature_K: Any,
        *,
        confidence_level: float | None = None,
    ) -> UncertaintyCalibrationMetrics:
        """Quantify ensemble predictions and evaluate calibration against reference data."""
        uq = self.quantify(predictions, confidence_level=confidence_level)
        return evaluate_uncertainty_calibration(
            uq,
            reference_temperature_K,
            delta_T_K=self.delta_T_K,
            predictions=predictions,
        )
