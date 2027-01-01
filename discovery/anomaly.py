"""Thermal anomaly detection and spatiotemporal fault localization for AeroTwin.

Builds on :mod:`discovery.uncertainty` and :mod:`discovery.identifiability` to:

- Construct a predictive ``NormalEnvelope`` combining ensemble epistemic spread
  and aleatoric observation noise.
- Detect abnormal temperature readings via normalized residuals
  ``z = (T_obs - mean) / sqrt(ensemble_std^2 + noise_std^2)`` and ensemble
  uncertainty thresholds (``AnomalyDetector``).
- Localize faults in space ``(x_m, y_m)`` and time ``t_s`` into ranked clusters
  with onset timing, spatial centroids, and polarity diagnosis
  (``AnomalyLocalizer``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata

from discovery.identifiability import ObservationData
from discovery.uncertainty import (
    EnsembleUncertaintyResult,
    EnsembleUQ,
    quantify_ensemble_uncertainty,
)


def _validate_finite_array(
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


def _normalize_non_negative_std(
    values: float | NDArray[np.float64],
    name: str,
    target_shape: tuple[int, ...],
) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
        return np.full(target_shape, val, dtype=np.float64)
    if arr.shape != target_shape:
        raise ValueError(f"{name} must be scalar or shape {target_shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative")
    return arr


def _resolve_z_threshold(
    z_threshold: float | None,
    confidence_level: float | None,
) -> float:
    if confidence_level is not None:
        level = float(confidence_level)
        if not math.isfinite(level) or not (0.0 < level < 1.0):
            raise ValueError(
                f"confidence_level must lie strictly in (0, 1), got {confidence_level!r}"
            )
        return float(norm.ppf(0.5 + 0.5 * level))
    z_val = 3.0 if z_threshold is None else float(z_threshold)
    if not math.isfinite(z_val) or z_val <= 0.0:
        raise ValueError(f"z_threshold must be finite and strictly positive, got {z_val!r}")
    return z_val


@dataclass(frozen=True)
class NormalEnvelope:
    """Predictive normal temperature envelope combining epistemic & noise uncertainty."""

    mean_K: NDArray[np.float64]
    ensemble_std_K: NDArray[np.float64]
    noise_std_K: NDArray[np.float64]
    total_std_K: NDArray[np.float64]
    z_threshold: float
    lower_K: NDArray[np.float64]
    upper_K: NDArray[np.float64]
    uncertainty_result: EnsembleUncertaintyResult | None = None

    @classmethod
    def from_mean_and_std(
        cls,
        mean_K: Any,
        ensemble_std_K: Any,
        *,
        noise_std_K: float | NDArray[np.float64] = 0.0,
        z_threshold: float | None = 3.0,
        confidence_level: float | None = None,
        eps_std: float = 1e-12,
        uncertainty_result: EnsembleUncertaintyResult | None = None,
    ) -> NormalEnvelope:
        """Build a NormalEnvelope from predictive mean, ensemble spread, and noise std."""
        mean_arr = _validate_finite_array(mean_K, "mean_K")
        ens_arr = _normalize_non_negative_std(ensemble_std_K, "ensemble_std_K", mean_arr.shape)
        noise_arr = _normalize_non_negative_std(noise_std_K, "noise_std_K", mean_arr.shape)
        if not math.isfinite(float(eps_std)) or float(eps_std) <= 0.0:
            raise ValueError(f"eps_std must be finite and strictly positive, got {eps_std!r}")

        z_val = _resolve_z_threshold(z_threshold, confidence_level)
        total_std = np.sqrt(ens_arr**2 + noise_arr**2 + float(eps_std) ** 2)
        half_width = z_val * total_std
        return cls(
            mean_K=mean_arr,
            ensemble_std_K=ens_arr,
            noise_std_K=noise_arr,
            total_std_K=total_std,
            z_threshold=z_val,
            lower_K=mean_arr - half_width,
            upper_K=mean_arr + half_width,
            uncertainty_result=uncertainty_result,
        )

    @classmethod
    def from_uncertainty_result(
        cls,
        uq_result: EnsembleUncertaintyResult,
        *,
        noise_std_K: float | NDArray[np.float64] = 0.0,
        z_threshold: float | None = 3.0,
        confidence_level: float | None = None,
        eps_std: float = 1e-12,
    ) -> NormalEnvelope:
        """Construct a NormalEnvelope from an ``EnsembleUncertaintyResult``."""
        return cls.from_mean_and_std(
            uq_result.mean_K,
            uq_result.std_K,
            noise_std_K=noise_std_K,
            z_threshold=z_threshold,
            confidence_level=confidence_level,
            eps_std=eps_std,
            uncertainty_result=uq_result,
        )

    @classmethod
    def from_ensemble_predictions(
        cls,
        predictions: Any,
        *,
        noise_std_K: float | NDArray[np.float64] = 0.0,
        z_threshold: float | None = 3.0,
        confidence_level: float | None = None,
        ddof: int = 1,
        eps_std: float = 1e-12,
    ) -> NormalEnvelope:
        """Construct a NormalEnvelope directly from stacked ensemble predictions."""
        uq_level = 0.90 if confidence_level is None else float(confidence_level)
        uq = quantify_ensemble_uncertainty(predictions, confidence_level=uq_level, ddof=ddof)
        return cls.from_uncertainty_result(
            uq,
            noise_std_K=noise_std_K,
            z_threshold=z_threshold,
            confidence_level=confidence_level,
            eps_std=eps_std,
        )

    @classmethod
    def from_field_models(
        cls,
        models: Sequence[Any],
        grid: Any,
        conditions: Any,
        material: Any,
        *,
        noise_std_K: float | NDArray[np.float64] = 0.0,
        z_threshold: float | None = 3.0,
        confidence_level: float | None = None,
        ddof: int = 1,
        eps_std: float = 1e-12,
    ) -> NormalEnvelope:
        """Evaluate AeroTwin ensemble models over a FieldGridSpec and build a NormalEnvelope."""
        uq_level = 0.90 if confidence_level is None else float(confidence_level)
        uq = EnsembleUQ(models, confidence_level=uq_level, ddof=ddof).predict_field(
            grid, conditions, material
        )
        return cls.from_uncertainty_result(
            uq,
            noise_std_K=noise_std_K,
            z_threshold=z_threshold,
            confidence_level=confidence_level,
            eps_std=eps_std,
        )

    @classmethod
    def from_models(
        cls,
        models: Sequence[Any],
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        conditions: Any,
        material: Any,
        *,
        noise_std_K: float | NDArray[np.float64] = 0.0,
        z_threshold: float | None = 3.0,
        confidence_level: float | None = None,
        ddof: int = 1,
        eps_std: float = 1e-12,
    ) -> NormalEnvelope:
        """Evaluate AeroTwin ensemble models and construct a NormalEnvelope."""
        uq_level = 0.90 if confidence_level is None else float(confidence_level)
        uq = EnsembleUQ(models, confidence_level=uq_level, ddof=ddof).predict(
            x_m, y_m, t_s, conditions, material
        )
        return cls.from_uncertainty_result(
            uq,
            noise_std_K=noise_std_K,
            z_threshold=z_threshold,
            confidence_level=confidence_level,
            eps_std=eps_std,
        )

    def normalized_residuals(self, observed_K: Any) -> NDArray[np.float64]:
        """Compute z-scores ``(T_obs - mean) / total_std``."""
        obs = _validate_finite_array(observed_K, "observed_K", self.mean_K.shape)
        return (obs - self.mean_K) / self.total_std_K

    def contains(self, observed_K: Any) -> NDArray[np.bool_]:
        """Return True where observations lie within [lower_K, upper_K]."""
        obs = _validate_finite_array(observed_K, "observed_K", self.mean_K.shape)
        return (obs >= self.lower_K) & (obs <= self.upper_K)

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary statistics of the normal envelope."""
        return {
            "shape": list(self.mean_K.shape),
            "z_threshold": self.z_threshold,
            "mean_ensemble_std_K": float(np.mean(self.ensemble_std_K)),
            "mean_total_std_K": float(np.mean(self.total_std_K)),
            "lower_min_K": float(np.min(self.lower_K)),
            "upper_max_K": float(np.max(self.upper_K)),
        }


@dataclass(frozen=True)
class AnomalyDetectionResult:
    """Pointwise anomaly detection outputs from normalized residuals and ensemble UQ."""

    is_anomaly: NDArray[np.bool_]
    residual_anomaly: NDArray[np.bool_]
    uncertainty_anomaly: NDArray[np.bool_]
    residuals_K: NDArray[np.float64]
    normalized_residuals: NDArray[np.float64]
    abs_z_scores: NDArray[np.float64]
    ensemble_std_K: NDArray[np.float64]
    total_std_K: NDArray[np.float64]
    anomaly_indices: NDArray[np.intp]
    anomaly_count: int
    total_count: int
    anomaly_rate: float
    max_abs_z: float
    max_abs_residual_K: float
    max_ensemble_std_K: float
    severity: str
    envelope: NormalEnvelope

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar detection diagnostics to a JSON-compatible dictionary."""
        return {
            "anomaly_count": self.anomaly_count,
            "total_count": self.total_count,
            "anomaly_rate": self.anomaly_rate,
            "max_abs_z": self.max_abs_z,
            "max_abs_residual_K": self.max_abs_residual_K,
            "max_ensemble_std_K": self.max_ensemble_std_K,
            "residual_anomaly_count": int(np.sum(self.residual_anomaly)),
            "uncertainty_anomaly_count": int(np.sum(self.uncertainty_anomaly)),
            "severity": self.severity,
            "anomaly_indices": self.anomaly_indices.tolist(),
            "envelope": self.envelope.to_dict(),
        }


@dataclass(frozen=True)
class FaultRegion:
    """Spatiotemporal cluster of detected thermal anomalies."""

    cluster_id: int
    point_indices: NDArray[np.intp]
    point_count: int
    center_x_m: float
    center_y_m: float
    x_bounds_m: tuple[float, float]
    y_bounds_m: tuple[float, float]
    onset_t_s: float
    end_t_s: float
    peak_t_s: float
    peak_abs_z: float
    mean_abs_z: float
    peak_residual_K: float
    max_ensemble_std_K: float
    fault_polarity: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault cluster summary to a plain dictionary."""
        return {
            "cluster_id": self.cluster_id,
            "point_count": self.point_count,
            "center_x_m": self.center_x_m,
            "center_y_m": self.center_y_m,
            "x_bounds_m": list(self.x_bounds_m),
            "y_bounds_m": list(self.y_bounds_m),
            "onset_t_s": self.onset_t_s,
            "end_t_s": self.end_t_s,
            "peak_t_s": self.peak_t_s,
            "peak_abs_z": self.peak_abs_z,
            "mean_abs_z": self.mean_abs_z,
            "peak_residual_K": self.peak_residual_K,
            "max_ensemble_std_K": self.max_ensemble_std_K,
            "fault_polarity": self.fault_polarity,
        }


@dataclass(frozen=True)
class AnomalyLocalizationResult:
    """Spatiotemporal localization summary and ranked fault clusters."""

    anomaly_detected: bool
    detection: AnomalyDetectionResult
    n_anomalies: int
    peak_coordinates_m: tuple[float, float, float] | None
    onset_time_s: float | None
    affected_spatial_centroid_m: tuple[float, float] | None
    clusters: tuple[FaultRegion, ...]
    sensor_anomaly_counts: dict[tuple[float, float], int]
    diagnosis: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize localization result to a JSON-compatible dictionary."""
        return {
            "anomaly_detected": self.anomaly_detected,
            "n_anomalies": self.n_anomalies,
            "peak_coordinates_m": (
                None if self.peak_coordinates_m is None else list(self.peak_coordinates_m)
            ),
            "onset_time_s": self.onset_time_s,
            "affected_spatial_centroid_m": (
                None
                if self.affected_spatial_centroid_m is None
                else list(self.affected_spatial_centroid_m)
            ),
            "clusters": [c.to_dict() for c in self.clusters],
            "sensor_anomaly_counts": {
                f"({x:.6g}, {y:.6g})": cnt for (x, y), cnt in self.sensor_anomaly_counts.items()
            },
            "diagnosis": self.diagnosis,
            "detection": self.detection.to_dict(),
        }


@dataclass(frozen=True)
class AnomalyPerformanceMetrics:
    """Detection classification and spatiotemporal localization performance metrics."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    specificity: float
    accuracy: float
    auroc: float | None
    peak_localization_error_m: float | None
    centroid_localization_error_m: float | None
    onset_time_error_s: float | None
    peak_time_error_s: float | None
    cluster_localization_error_m: float | None = None
    detection_delay_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize performance metrics to a JSON-compatible dictionary."""
        return {
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "false_positive_rate": self.false_positive_rate,
            "specificity": self.specificity,
            "accuracy": self.accuracy,
            "auroc": self.auroc,
            "peak_localization_error_m": self.peak_localization_error_m,
            "centroid_localization_error_m": self.centroid_localization_error_m,
            "cluster_localization_error_m": self.cluster_localization_error_m,
            "onset_time_error_s": self.onset_time_error_s,
            "detection_delay_s": self.detection_delay_s,
            "peak_time_error_s": self.peak_time_error_s,
        }


def _coerce_envelope(
    envelope_or_predictions: Any,
    *,
    noise_std_K: float | NDArray[np.float64] | None,
    z_threshold: float,
    ddof: int,
    eps_std: float,
) -> NormalEnvelope:
    if isinstance(envelope_or_predictions, NormalEnvelope):
        if noise_std_K is not None:
            return NormalEnvelope.from_mean_and_std(
                envelope_or_predictions.mean_K,
                envelope_or_predictions.ensemble_std_K,
                noise_std_K=noise_std_K,
                z_threshold=envelope_or_predictions.z_threshold,
                eps_std=eps_std,
                uncertainty_result=envelope_or_predictions.uncertainty_result,
            )
        return envelope_or_predictions

    effective_noise: float | NDArray[np.float64] = 0.0 if noise_std_K is None else noise_std_K
    if isinstance(envelope_or_predictions, EnsembleUncertaintyResult):
        return NormalEnvelope.from_uncertainty_result(
            envelope_or_predictions,
            noise_std_K=effective_noise,
            z_threshold=z_threshold,
            eps_std=eps_std,
        )
    return NormalEnvelope.from_ensemble_predictions(
        envelope_or_predictions,
        noise_std_K=effective_noise,
        z_threshold=z_threshold,
        ddof=ddof,
        eps_std=eps_std,
    )


def _classify_severity(
    anomaly_count: int,
    anomaly_rate: float,
    max_abs_z: float,
    z_threshold: float,
) -> str:
    if anomaly_count == 0:
        return "nominal"
    if max_abs_z >= max(2.0 * z_threshold, 6.0) or anomaly_rate >= 0.20:
        return "critical"
    if max_abs_z >= max(1.5 * z_threshold, 4.5) or anomaly_rate >= 0.05:
        return "high"
    return "elevated"


class AnomalyDetector:
    """Detect abnormal thermal readings via normalized residuals and ensemble spread."""

    def __init__(
        self,
        *,
        z_threshold: float = 3.0,
        max_ensemble_std_K: float | None = None,
        uncertainty_scale_factor: float | None = None,
        ddof: int = 1,
        eps_std: float = 1e-12,
    ) -> None:
        if not math.isfinite(float(z_threshold)) or float(z_threshold) <= 0.0:
            raise ValueError(f"z_threshold must be finite and positive, got {z_threshold!r}")
        if max_ensemble_std_K is not None and (
            not math.isfinite(float(max_ensemble_std_K)) or float(max_ensemble_std_K) <= 0.0
        ):
            raise ValueError(
                f"max_ensemble_std_K must be finite and positive, got {max_ensemble_std_K!r}"
            )
        if uncertainty_scale_factor is not None and (
            not math.isfinite(float(uncertainty_scale_factor))
            or float(uncertainty_scale_factor) <= 1.0
        ):
            raise ValueError(
                "uncertainty_scale_factor must be finite and > 1.0, "
                f"got {uncertainty_scale_factor!r}"
            )
        if int(ddof) < 0:
            raise ValueError(f"ddof must be non-negative, got {ddof}")
        if not math.isfinite(float(eps_std)) or float(eps_std) <= 0.0:
            raise ValueError(f"eps_std must be finite and positive, got {eps_std!r}")

        self.z_threshold = float(z_threshold)
        self.max_ensemble_std_K = None if max_ensemble_std_K is None else float(max_ensemble_std_K)
        self.uncertainty_scale_factor = (
            None if uncertainty_scale_factor is None else float(uncertainty_scale_factor)
        )
        self.ddof = int(ddof)
        self.eps_std = float(eps_std)

    def detect(
        self,
        observed_K: Any,
        envelope_or_predictions: Any,
        *,
        noise_std_K: float | NDArray[np.float64] | None = None,
    ) -> AnomalyDetectionResult:
        """Flag readings whose normalized residual or ensemble spread exceeds thresholds."""
        envelope = _coerce_envelope(
            envelope_or_predictions,
            noise_std_K=noise_std_K,
            z_threshold=self.z_threshold,
            ddof=self.ddof,
            eps_std=self.eps_std,
        )
        obs = _validate_finite_array(observed_K, "observed_K", envelope.mean_K.shape)
        residuals_K = obs - envelope.mean_K
        norm_res = residuals_K / envelope.total_std_K
        abs_z = np.abs(norm_res)

        # Residual anomalies account for both ensemble uncertainty and sensor noise.
        residual_anomaly = abs_z > envelope.z_threshold
        uncertainty_anomaly = np.zeros_like(residual_anomaly, dtype=bool)
        if self.max_ensemble_std_K is not None:
            uncertainty_anomaly |= envelope.ensemble_std_K > self.max_ensemble_std_K
        if self.uncertainty_scale_factor is not None:
            med_ens = float(np.median(envelope.ensemble_std_K))
            med_noise = float(np.median(envelope.noise_std_K))
            baseline_std = max(med_ens, med_noise, self.eps_std)
            uncertainty_anomaly |= (
                envelope.ensemble_std_K > self.uncertainty_scale_factor * baseline_std
            )
        is_anomaly = residual_anomaly | uncertainty_anomaly

        flat_idx = np.flatnonzero(is_anomaly.ravel())
        if flat_idx.size > 0:
            flat_z = abs_z.ravel()[flat_idx]
            flat_idx = flat_idx[np.argsort(-flat_z, kind="mergesort")]

        total_count = int(obs.size)
        anomaly_count = int(flat_idx.size)
        anomaly_rate = float(anomaly_count / total_count)
        max_abs_z = float(np.max(abs_z))
        max_abs_res = float(np.max(np.abs(residuals_K)))
        max_ens_std = float(np.max(envelope.ensemble_std_K))
        severity = _classify_severity(anomaly_count, anomaly_rate, max_abs_z, envelope.z_threshold)

        return AnomalyDetectionResult(
            is_anomaly=is_anomaly,
            residual_anomaly=residual_anomaly,
            uncertainty_anomaly=uncertainty_anomaly,
            residuals_K=residuals_K,
            normalized_residuals=norm_res,
            abs_z_scores=abs_z,
            ensemble_std_K=envelope.ensemble_std_K,
            total_std_K=envelope.total_std_K,
            anomaly_indices=flat_idx.astype(np.intp),
            anomaly_count=anomaly_count,
            total_count=total_count,
            anomaly_rate=anomaly_rate,
            max_abs_z=max_abs_z,
            max_abs_residual_K=max_abs_res,
            max_ensemble_std_K=max_ens_std,
            severity=severity,
            envelope=envelope,
        )

    def detect_from_observations(
        self,
        observations: ObservationData | Any,
        envelope_or_predictions: Any,
        *,
        use_observation_noise: bool = True,
    ) -> AnomalyDetectionResult:
        """Run detection directly on ``ObservationData`` or ``ObservationBatch``."""
        if isinstance(observations, ObservationData):
            obs = observations
        elif hasattr(observations, "conditions") and hasattr(observations, "temperature_K"):
            obs = ObservationData.from_observation_batch(observations)
        else:
            raise TypeError(
                "observations must be ObservationData or ObservationBatch, "
                f"got {type(observations).__name__}"
            )
        noise = obs.noise_vector() if use_observation_noise else None
        return self.detect(obs.temperature_K, envelope_or_predictions, noise_std_K=noise)


def _polarity_label(residual_slice: NDArray[np.float64]) -> str:
    has_pos = bool(np.any(residual_slice > 0.0))
    has_neg = bool(np.any(residual_slice < 0.0))
    if has_pos and has_neg:
        return "mixed"
    if has_pos:
        return "positive_hotspot"
    if has_neg:
        return "negative_coldspot"
    return "uncertainty_only"


def _cluster_anomalies(
    anom_indices: NDArray[np.intp],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    t: NDArray[np.float64],
    residuals: NDArray[np.float64],
    abs_z: NDArray[np.float64],
    ens_std: NDArray[np.float64],
    *,
    spatial_radius_m: float,
    time_gap_s: float,
) -> tuple[FaultRegion, ...]:
    """Group anomalous points into connected spatiotemporal clusters."""
    n_anom = anom_indices.size
    if n_anom == 0:
        return ()

    ax = x[anom_indices]
    ay = y[anom_indices]
    at = t[anom_indices]

    # Spatial cKDTree search avoids O(n_anom^2) memory on dense 3D fields.
    coords_xy = np.column_stack([ax, ay])
    tree = cKDTree(coords_xy)
    cand_neighbors = tree.query_ball_point(coords_xy, r=spatial_radius_m * (1.0 + 1e-12))

    visited = np.zeros(n_anom, dtype=bool)
    raw_clusters: list[NDArray[np.intp]] = []
    for start in range(n_anom):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        members: list[int] = []
        while stack:
            curr = stack.pop()
            members.append(curr)
            for nb in cand_neighbors[curr]:
                if visited[nb]:
                    continue
                if (
                    math.hypot(float(ax[curr] - ax[nb]), float(ay[curr] - ay[nb]))
                    <= spatial_radius_m
                    and abs(float(at[curr] - at[nb])) <= time_gap_s
                ):
                    visited[nb] = True
                    stack.append(int(nb))
        raw_clusters.append(anom_indices[np.asarray(members, dtype=np.intp)])

    # Sort clusters by peak |z| descending, then build FaultRegion summaries.
    raw_clusters.sort(key=lambda idxs: float(np.max(abs_z[idxs])), reverse=True)
    regions: list[FaultRegion] = []
    for cid, idxs in enumerate(raw_clusters, start=1):
        z_c = abs_z[idxs]
        r_c = residuals[idxs]
        weights = np.maximum(z_c, 1e-12)
        cx = float(np.sum(weights * x[idxs]) / np.sum(weights))
        cy = float(np.sum(weights * y[idxs]) / np.sum(weights))
        peak_local = int(np.argmax(z_c))
        peak_idx = int(idxs[peak_local])
        peak_res_local = int(np.argmax(np.abs(r_c)))
        regions.append(
            FaultRegion(
                cluster_id=cid,
                point_indices=np.sort(idxs),
                point_count=int(idxs.size),
                center_x_m=cx,
                center_y_m=cy,
                x_bounds_m=(float(np.min(x[idxs])), float(np.max(x[idxs]))),
                y_bounds_m=(float(np.min(y[idxs])), float(np.max(y[idxs]))),
                onset_t_s=float(np.min(t[idxs])),
                end_t_s=float(np.max(t[idxs])),
                peak_t_s=float(t[peak_idx]),
                peak_abs_z=float(z_c[peak_local]),
                mean_abs_z=float(np.mean(z_c)),
                peak_residual_K=float(r_c[peak_res_local]),
                max_ensemble_std_K=float(np.max(ens_std[idxs])),
                fault_polarity=_polarity_label(r_c),
            )
        )
    return tuple(regions)


class AnomalyLocalizer:
    """Localize abnormal thermal readings across spatial coordinates and time."""

    def __init__(
        self,
        detector: AnomalyDetector | None = None,
        *,
        spatial_radius_m: float = 0.005,
        time_gap_s: float = 5.0,
    ) -> None:
        if not math.isfinite(float(spatial_radius_m)) or float(spatial_radius_m) <= 0.0:
            raise ValueError(
                f"spatial_radius_m must be finite and positive, got {spatial_radius_m!r}"
            )
        if not math.isfinite(float(time_gap_s)) or float(time_gap_s) <= 0.0:
            raise ValueError(f"time_gap_s must be finite and positive, got {time_gap_s!r}")
        self.detector = detector or AnomalyDetector()
        self.spatial_radius_m = float(spatial_radius_m)
        self.time_gap_s = float(time_gap_s)

    def localize(
        self,
        x_m: Any,
        y_m: Any,
        t_s: Any,
        observed_K: Any,
        envelope_or_predictions: Any,
        *,
        noise_std_K: float | NDArray[np.float64] | None = None,
        detection: AnomalyDetectionResult | None = None,
    ) -> AnomalyLocalizationResult:
        """Detect anomalies and localize fault clusters in (x_m, y_m, t_s)."""
        det = (
            detection
            if detection is not None
            else self.detector.detect(observed_K, envelope_or_predictions, noise_std_K=noise_std_K)
        )
        target_shape = det.is_anomaly.shape
        x = _validate_finite_array(x_m, "x_m", target_shape).ravel()
        y = _validate_finite_array(y_m, "y_m", target_shape).ravel()
        t = _validate_finite_array(t_s, "t_s", target_shape).ravel()

        if det.anomaly_count == 0:
            return AnomalyLocalizationResult(
                anomaly_detected=False,
                detection=det,
                n_anomalies=0,
                peak_coordinates_m=None,
                onset_time_s=None,
                affected_spatial_centroid_m=None,
                clusters=(),
                sensor_anomaly_counts={},
                diagnosis="No thermal anomalies detected within normal envelope.",
            )

        idxs = det.anomaly_indices
        abs_z_flat = det.abs_z_scores.ravel()
        res_flat = det.residuals_K.ravel()
        ens_flat = det.ensemble_std_K.ravel()

        peak_idx = int(idxs[0])  # anomaly_indices are already sorted descending by |z|
        peak_coords = (float(x[peak_idx]), float(y[peak_idx]), float(t[peak_idx]))
        onset_t = float(np.min(t[idxs]))

        weights = np.maximum(abs_z_flat[idxs], 1e-12)
        centroid = (
            float(np.sum(weights * x[idxs]) / np.sum(weights)),
            float(np.sum(weights * y[idxs]) / np.sum(weights)),
        )

        sensor_counts: dict[tuple[float, float], int] = {}
        for i in idxs:
            key = (round(float(x[i]), 9), round(float(y[i]), 9))
            sensor_counts[key] = sensor_counts.get(key, 0) + 1

        clusters = _cluster_anomalies(
            idxs,
            x,
            y,
            t,
            res_flat,
            abs_z_flat,
            ens_flat,
            spatial_radius_m=self.spatial_radius_m,
            time_gap_s=self.time_gap_s,
        )
        top = clusters[0]
        diagnosis = (
            f"Detected {det.anomaly_count} anomalous readings across {len(clusters)} "
            f"spatiotemporal cluster(s) (severity={det.severity}); primary {top.fault_polarity} "
            f"centered near ({top.center_x_m:.4f}, {top.center_y_m:.4f}) m starting at "
            f"t={top.onset_t_s:.2f} s (peak |z|={top.peak_abs_z:.2f}, "
            f"residual={top.peak_residual_K:+.2f} K)."
        )

        return AnomalyLocalizationResult(
            anomaly_detected=True,
            detection=det,
            n_anomalies=det.anomaly_count,
            peak_coordinates_m=peak_coords,
            onset_time_s=onset_t,
            affected_spatial_centroid_m=centroid,
            clusters=clusters,
            sensor_anomaly_counts=sensor_counts,
            diagnosis=diagnosis,
        )

    def localize_observations(
        self,
        observations: ObservationData | Any,
        envelope_or_predictions: Any,
        *,
        use_observation_noise: bool = True,
        detection: AnomalyDetectionResult | None = None,
    ) -> AnomalyLocalizationResult:
        """Localize faults directly from ``ObservationData`` or ``ObservationBatch``."""
        if isinstance(observations, ObservationData):
            obs = observations
        elif hasattr(observations, "conditions") and hasattr(observations, "temperature_K"):
            obs = ObservationData.from_observation_batch(observations)
        else:
            raise TypeError(
                "observations must be ObservationData or ObservationBatch, "
                f"got {type(observations).__name__}"
            )
        noise = obs.noise_vector() if use_observation_noise else None
        return self.localize(
            obs.x_m,
            obs.y_m,
            obs.t_s,
            obs.temperature_K,
            envelope_or_predictions,
            noise_std_K=noise,
            detection=detection,
        )

    def localize_field(
        self,
        x_axis_m: Any,
        y_axis_m: Any,
        t_axis_s: Any,
        observed_field_K: Any,
        envelope_or_predictions: Any,
        *,
        noise_std_K: float | NDArray[np.float64] | None = None,
        detection: AnomalyDetectionResult | None = None,
    ) -> AnomalyLocalizationResult:
        """Localize anomalies on a structured ``(Nt, Ny, Nx)`` field given 1D axes."""
        x_ax = _validate_finite_array(x_axis_m, "x_axis_m")
        y_ax = _validate_finite_array(y_axis_m, "y_axis_m")
        t_ax = _validate_finite_array(t_axis_s, "t_axis_s")
        if x_ax.ndim != 1 or y_ax.ndim != 1 or t_ax.ndim != 1:
            raise ValueError("x_axis_m, y_axis_m, and t_axis_s must be 1D arrays")
        expected_shape = (t_ax.size, y_ax.size, x_ax.size)
        obs_arr = _validate_finite_array(observed_field_K, "observed_field_K", expected_shape)
        t_grid, y_grid, x_grid = np.meshgrid(t_ax, y_ax, x_ax, indexing="ij")
        return self.localize(
            x_grid,
            y_grid,
            t_grid,
            obs_arr,
            envelope_or_predictions,
            noise_std_K=noise_std_K,
            detection=detection,
        )


def _compute_binary_auroc(
    scores: NDArray[np.float64],
    labels: NDArray[np.bool_],
) -> float | None:
    n_pos = int(np.sum(labels))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores, method="average")
    sum_pos_ranks = float(np.sum(ranks[labels]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def evaluate_anomaly_performance(
    result: AnomalyDetectionResult | AnomalyLocalizationResult,
    ground_truth_mask: Any,
    *,
    true_center_m: tuple[float, float] | None = None,
    true_onset_t_s: float | None = None,
    true_peak_t_s: float | None = None,
) -> AnomalyPerformanceMetrics:
    """Evaluate classification (precision/recall/F1/AUROC) and localization accuracy."""
    if isinstance(result, AnomalyLocalizationResult):
        det = result.detection
        loc: AnomalyLocalizationResult | None = result
    else:
        det = result
        loc = None

    truth = np.asarray(ground_truth_mask, dtype=bool)
    if truth.shape != det.is_anomaly.shape:
        raise ValueError(
            f"ground_truth_mask shape {truth.shape} must match detection shape "
            f"{det.is_anomaly.shape}"
        )

    pred = det.is_anomaly
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    tn = int(np.sum(~pred & ~truth))
    fn = int(np.sum(~pred & truth))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    specificity = 1.0 - fpr
    accuracy = float((tp + tn) / truth.size)
    auroc = _compute_binary_auroc(det.abs_z_scores.ravel(), truth.ravel())

    peak_err: float | None = None
    centroid_err: float | None = None
    cluster_err: float | None = None
    onset_err: float | None = None
    delay_s: float | None = None
    peak_t_err: float | None = None
    if loc is not None and loc.anomaly_detected:
        top_cluster = loc.clusters[0] if loc.clusters else None
        if true_center_m is not None:
            if loc.peak_coordinates_m is not None:
                peak_err = float(
                    math.hypot(
                        loc.peak_coordinates_m[0] - float(true_center_m[0]),
                        loc.peak_coordinates_m[1] - float(true_center_m[1]),
                    )
                )
            if loc.affected_spatial_centroid_m is not None:
                centroid_err = float(
                    math.hypot(
                        loc.affected_spatial_centroid_m[0] - float(true_center_m[0]),
                        loc.affected_spatial_centroid_m[1] - float(true_center_m[1]),
                    )
                )
            if top_cluster is not None:
                cluster_err = float(
                    math.hypot(
                        top_cluster.center_x_m - float(true_center_m[0]),
                        top_cluster.center_y_m - float(true_center_m[1]),
                    )
                )
        if true_onset_t_s is not None:
            if loc.onset_time_s is not None:
                onset_err = float(abs(loc.onset_time_s - float(true_onset_t_s)))
            if top_cluster is not None:
                delay_s = float(top_cluster.onset_t_s - float(true_onset_t_s))
            elif loc.onset_time_s is not None:
                delay_s = float(loc.onset_time_s - float(true_onset_t_s))
        if true_peak_t_s is not None and loc.peak_coordinates_m is not None:
            peak_t_err = float(abs(loc.peak_coordinates_m[2] - float(true_peak_t_s)))

    return AnomalyPerformanceMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
        false_positive_rate=fpr,
        specificity=specificity,
        accuracy=accuracy,
        auroc=auroc,
        peak_localization_error_m=peak_err,
        centroid_localization_error_m=centroid_err,
        onset_time_error_s=onset_err,
        peak_time_error_s=peak_t_err,
        cluster_localization_error_m=cluster_err,
        detection_delay_s=delay_s,
    )


@dataclass(frozen=True)
class FaultScenarioSpec:
    """Definition of one normal or injected-fault thermal evaluation scenario for E7."""

    name: str
    fault_type: str
    injected_shift_K: NDArray[np.float64]
    is_fault_scenario: bool
    true_center_m: tuple[float, float] | None = None
    true_onset_t_s: float | None = None
    true_peak_t_s: float | None = None
    expected_polarity: str | None = None
    expected_n_clusters: int = 0
    ground_truth_mask: NDArray[np.bool_] | None = None
    truth_z_multiple: float = 3.0

    def __post_init__(self) -> None:
        shift = np.asarray(self.injected_shift_K, dtype=np.float64)
        if shift.size == 0 or not np.all(np.isfinite(shift)):
            raise ValueError(f"Scenario {self.name!r} injected_shift_K must be finite/non-empty")
        object.__setattr__(self, "injected_shift_K", shift)
        if self.ground_truth_mask is not None:
            mask = np.asarray(self.ground_truth_mask, dtype=bool)
            if mask.shape != shift.shape:
                raise ValueError(
                    f"Scenario {self.name!r} ground_truth_mask shape {mask.shape} != {shift.shape}"
                )
            object.__setattr__(self, "ground_truth_mask", mask)


@dataclass(frozen=True)
class AnomalyScenarioEvaluation:
    """Aggregated E7 metrics across trials for one (scenario, z_threshold) pair."""

    scenario_name: str
    fault_type: str
    is_fault_scenario: bool
    z_threshold: float
    n_trials: int
    detection_rate: float
    mean_precision: float
    mean_recall: float
    mean_f1_score: float
    mean_fpr: float
    mean_specificity: float
    mean_accuracy: float
    mean_auroc: float | None
    mean_peak_localization_error_mm: float | None
    mean_centroid_localization_error_mm: float | None
    mean_cluster_localization_error_mm: float | None
    mean_detection_delay_s: float | None
    std_detection_delay_s: float | None
    mean_onset_time_error_s: float | None
    mean_n_clusters: float
    mean_anomaly_rate: float
    polarity_match_rate: float | None

    def to_flat_row(self) -> dict[str, Any]:
        """Convert aggregated scenario statistics into a flat CSV/table dictionary."""
        return {
            "scenario": self.scenario_name,
            "fault_type": self.fault_type,
            "is_fault_scenario": self.is_fault_scenario,
            "z_threshold": self.z_threshold,
            "n_trials": self.n_trials,
            "detection_rate": self.detection_rate,
            "precision": self.mean_precision,
            "recall": self.mean_recall,
            "f1_score": self.mean_f1_score,
            "false_positive_rate": self.mean_fpr,
            "specificity": self.mean_specificity,
            "accuracy": self.mean_accuracy,
            "auroc": self.mean_auroc,
            "peak_loc_error_mm": self.mean_peak_localization_error_mm,
            "centroid_loc_error_mm": self.mean_centroid_localization_error_mm,
            "cluster_loc_error_mm": self.mean_cluster_localization_error_mm,
            "detection_delay_s": self.mean_detection_delay_s,
            "std_detection_delay_s": self.std_detection_delay_s,
            "onset_time_error_s": self.mean_onset_time_error_s,
            "mean_n_clusters": self.mean_n_clusters,
            "mean_anomaly_rate": self.mean_anomaly_rate,
            "polarity_match_rate": self.polarity_match_rate,
        }


@dataclass(frozen=True)
class ExperimentE7Result:
    """Complete Experiment E7 evaluation across scenarios and detection thresholds."""

    scenarios: tuple[str, ...]
    z_thresholds: tuple[float, ...]
    n_trials: int
    n_points: int
    evaluations: tuple[AnomalyScenarioEvaluation, ...]
    trial_rows: tuple[dict[str, Any], ...]

    def to_comparison_rows(self) -> list[dict[str, Any]]:
        """Return all (scenario, z_threshold) rows for CSV/Markdown tables."""
        return [ev.to_flat_row() for ev in self.evaluations]

    def by_scenario_and_threshold(
        self,
    ) -> dict[tuple[str, float], AnomalyScenarioEvaluation]:
        """Index evaluations by ``(scenario_name, z_threshold)``."""
        return {(ev.scenario_name, ev.z_threshold): ev for ev in self.evaluations}

    def to_dict(self) -> dict[str, Any]:
        """Serialize E7 summary tables and per-trial details to JSON-compatible dict."""
        return {
            "scenarios": list(self.scenarios),
            "z_thresholds": list(self.z_thresholds),
            "n_trials": self.n_trials,
            "n_points": self.n_points,
            "comparison_table": self.to_comparison_rows(),
            "trials": list(self.trial_rows),
        }


def _opt_mean(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _opt_std(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.std(clean, ddof=0)) if clean else None


def run_anomaly_detection_experiment(
    x_m: Any,
    y_m: Any,
    t_s: Any,
    ensemble_predictions: Any,
    clean_baseline_K: Any,
    scenarios: Sequence[FaultScenarioSpec],
    *,
    noise_std_K: float | NDArray[np.float64] = 1.0,
    z_thresholds: Sequence[float] = (2.5, 3.0, 3.5, 4.0),
    n_trials: int = 20,
    spatial_radius_m: float = 0.004,
    time_gap_s: float = 2.5,
    base_seed: int = 42,
) -> ExperimentE7Result:
    """Evaluate Experiment E7 anomaly detection & localization across scenarios and thresholds."""
    if not scenarios:
        raise ValueError("scenarios must be non-empty")
    thresh_tuple = tuple(float(z) for z in z_thresholds)
    if not thresh_tuple:
        raise ValueError("z_thresholds must be non-empty")
    if int(n_trials) < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    base_env = NormalEnvelope.from_ensemble_predictions(
        ensemble_predictions, noise_std_K=noise_std_K, z_threshold=thresh_tuple[0]
    )
    target_shape = base_env.mean_K.shape
    x_arr = _validate_finite_array(x_m, "x_m", target_shape)
    y_arr = _validate_finite_array(y_m, "y_m", target_shape)
    t_arr = _validate_finite_array(t_s, "t_s", target_shape)
    clean_arr = _validate_finite_array(clean_baseline_K, "clean_baseline_K", target_shape)
    noise_vec = _normalize_non_negative_std(noise_std_K, "noise_std_K", target_shape)

    rng = np.random.default_rng(int(base_seed))
    noise_draws = rng.normal(0.0, 1.0, size=(int(n_trials), *target_shape)) * noise_vec[None, ...]

    evaluations: list[AnomalyScenarioEvaluation] = []
    trial_rows: list[dict[str, Any]] = []

    for scen in scenarios:
        if scen.injected_shift_K.shape != target_shape:
            raise ValueError(
                f"Scenario {scen.name!r} shift shape {scen.injected_shift_K.shape} "
                f"!= {target_shape}"
            )
        if not scen.is_fault_scenario:
            truth_mask = np.zeros(target_shape, dtype=bool)
        elif scen.ground_truth_mask is not None:
            truth_mask = scen.ground_truth_mask
        else:
            truth_mask = np.abs(scen.injected_shift_K) > (
                float(scen.truth_z_multiple) * base_env.total_std_K
            )

        for z_thr in thresh_tuple:
            env = NormalEnvelope.from_mean_and_std(
                base_env.mean_K,
                base_env.ensemble_std_K,
                noise_std_K=noise_vec,
                z_threshold=z_thr,
            )
            detector = AnomalyDetector(z_threshold=z_thr)
            localizer = AnomalyLocalizer(
                detector, spatial_radius_m=spatial_radius_m, time_gap_s=time_gap_s
            )

            det_flags: list[bool] = []
            prec_list: list[float] = []
            rec_list: list[float] = []
            f1_list: list[float] = []
            fpr_list: list[float] = []
            spec_list: list[float] = []
            acc_list: list[float] = []
            auroc_list: list[float | None] = []
            peak_mm_list: list[float | None] = []
            cent_mm_list: list[float | None] = []
            clust_mm_list: list[float | None] = []
            delay_list: list[float | None] = []
            onset_err_list: list[float | None] = []
            n_clust_list: list[int] = []
            anom_rate_list: list[float] = []
            pol_matches: list[bool] = []

            for tr_idx in range(int(n_trials)):
                obs = clean_arr + noise_draws[tr_idx] + scen.injected_shift_K
                det = detector.detect(obs, env)
                loc = localizer.localize(x_arr, y_arr, t_arr, obs, env, detection=det)
                perf = evaluate_anomaly_performance(
                    loc,
                    truth_mask,
                    true_center_m=scen.true_center_m,
                    true_onset_t_s=scen.true_onset_t_s,
                    true_peak_t_s=scen.true_peak_t_s,
                )

                det_flags.append(bool(loc.anomaly_detected))
                prec_list.append(perf.precision)
                rec_list.append(perf.recall)
                f1_list.append(perf.f1_score)
                fpr_list.append(perf.false_positive_rate)
                spec_list.append(perf.specificity)
                acc_list.append(perf.accuracy)
                auroc_list.append(perf.auroc)
                peak_mm = (
                    None
                    if perf.peak_localization_error_m is None
                    else 1e3 * perf.peak_localization_error_m
                )
                cent_mm = (
                    None
                    if perf.centroid_localization_error_m is None
                    else 1e3 * perf.centroid_localization_error_m
                )
                clust_mm = (
                    None
                    if perf.cluster_localization_error_m is None
                    else 1e3 * perf.cluster_localization_error_m
                )
                peak_mm_list.append(peak_mm)
                cent_mm_list.append(cent_mm)
                clust_mm_list.append(clust_mm)
                delay_list.append(perf.detection_delay_s)
                onset_err_list.append(perf.onset_time_error_s)
                n_clust_list.append(len(loc.clusters))
                anom_rate_list.append(det.anomaly_rate)

                pol_match: bool | None = None
                if scen.expected_polarity is not None and loc.clusters:
                    pol_match = loc.clusters[0].fault_polarity == scen.expected_polarity
                    pol_matches.append(pol_match)

                trial_rows.append(
                    {
                        "scenario": scen.name,
                        "fault_type": scen.fault_type,
                        "z_threshold": z_thr,
                        "trial_index": tr_idx,
                        "anomaly_detected": bool(loc.anomaly_detected),
                        "anomaly_count": int(det.anomaly_count),
                        "severity": det.severity,
                        "precision": perf.precision,
                        "recall": perf.recall,
                        "f1_score": perf.f1_score,
                        "false_positive_rate": perf.false_positive_rate,
                        "auroc": perf.auroc,
                        "peak_loc_error_mm": peak_mm,
                        "centroid_loc_error_mm": cent_mm,
                        "cluster_loc_error_mm": clust_mm,
                        "detection_delay_s": perf.detection_delay_s,
                        "onset_time_error_s": perf.onset_time_error_s,
                        "n_clusters": len(loc.clusters),
                        "polarity_match": pol_match,
                    }
                )

            evaluations.append(
                AnomalyScenarioEvaluation(
                    scenario_name=scen.name,
                    fault_type=scen.fault_type,
                    is_fault_scenario=scen.is_fault_scenario,
                    z_threshold=z_thr,
                    n_trials=int(n_trials),
                    detection_rate=float(np.mean(det_flags)),
                    mean_precision=float(np.mean(prec_list)),
                    mean_recall=float(np.mean(rec_list)),
                    mean_f1_score=float(np.mean(f1_list)),
                    mean_fpr=float(np.mean(fpr_list)),
                    mean_specificity=float(np.mean(spec_list)),
                    mean_accuracy=float(np.mean(acc_list)),
                    mean_auroc=_opt_mean(auroc_list),
                    mean_peak_localization_error_mm=_opt_mean(peak_mm_list),
                    mean_centroid_localization_error_mm=_opt_mean(cent_mm_list),
                    mean_cluster_localization_error_mm=_opt_mean(clust_mm_list),
                    mean_detection_delay_s=_opt_mean(delay_list),
                    std_detection_delay_s=_opt_std(delay_list),
                    mean_onset_time_error_s=_opt_mean(onset_err_list),
                    mean_n_clusters=float(np.mean(n_clust_list)),
                    mean_anomaly_rate=float(np.mean(anom_rate_list)),
                    polarity_match_rate=float(np.mean(pol_matches)) if pol_matches else None,
                )
            )

    return ExperimentE7Result(
        scenarios=tuple(s.name for s in scenarios),
        z_thresholds=thresh_tuple,
        n_trials=int(n_trials),
        n_points=int(x_arr.size),
        evaluations=tuple(evaluations),
        trial_rows=tuple(trial_rows),
    )



@dataclass(frozen=True)
class FaultScenarioSpec:
    """Definition of one normal or injected-fault thermal evaluation scenario for E7."""

    name: str
    fault_type: str
    injected_shift_K: NDArray[np.float64]
    is_fault_scenario: bool
    true_center_m: tuple[float, float] | None = None
    true_onset_t_s: float | None = None
    true_peak_t_s: float | None = None
    expected_polarity: str | None = None
    expected_n_clusters: int = 0
    ground_truth_mask: NDArray[np.bool_] | None = None
    truth_z_multiple: float = 3.0

    def __post_init__(self) -> None:
        shift = np.asarray(self.injected_shift_K, dtype=np.float64)
        if shift.size == 0 or not np.all(np.isfinite(shift)):
            raise ValueError(f"Scenario {self.name!r} injected_shift_K must be finite/non-empty")
        object.__setattr__(self, "injected_shift_K", shift)
        if self.ground_truth_mask is not None:
            mask = np.asarray(self.ground_truth_mask, dtype=bool)
            if mask.shape != shift.shape:
                raise ValueError(
                    f"Scenario {self.name!r} ground_truth_mask shape {mask.shape} != {shift.shape}"
                )
            object.__setattr__(self, "ground_truth_mask", mask)


@dataclass(frozen=True)
class AnomalyScenarioEvaluation:
    """Aggregated E7 metrics across trials for one (scenario, z_threshold) pair."""

    scenario_name: str
    fault_type: str
    is_fault_scenario: bool
    z_threshold: float
    n_trials: int
    detection_rate: float
    mean_precision: float
    mean_recall: float
    mean_f1_score: float
    mean_fpr: float
    mean_specificity: float
    mean_accuracy: float
    mean_auroc: float | None
    mean_peak_localization_error_mm: float | None
    mean_centroid_localization_error_mm: float | None
    mean_cluster_localization_error_mm: float | None
    mean_detection_delay_s: float | None
    std_detection_delay_s: float | None
    mean_onset_time_error_s: float | None
    mean_n_clusters: float
    mean_anomaly_rate: float
    polarity_match_rate: float | None

    def to_flat_row(self) -> dict[str, Any]:
        """Convert aggregated scenario statistics into a flat CSV/table dictionary."""
        return {
            "scenario": self.scenario_name,
            "fault_type": self.fault_type,
            "is_fault_scenario": self.is_fault_scenario,
            "z_threshold": self.z_threshold,
            "n_trials": self.n_trials,
            "detection_rate": self.detection_rate,
            "precision": self.mean_precision,
            "recall": self.mean_recall,
            "f1_score": self.mean_f1_score,
            "false_positive_rate": self.mean_fpr,
            "specificity": self.mean_specificity,
            "accuracy": self.mean_accuracy,
            "auroc": self.mean_auroc,
            "peak_loc_error_mm": self.mean_peak_localization_error_mm,
            "centroid_loc_error_mm": self.mean_centroid_localization_error_mm,
            "cluster_loc_error_mm": self.mean_cluster_localization_error_mm,
            "detection_delay_s": self.mean_detection_delay_s,
            "std_detection_delay_s": self.std_detection_delay_s,
            "onset_time_error_s": self.mean_onset_time_error_s,
            "mean_n_clusters": self.mean_n_clusters,
            "mean_anomaly_rate": self.mean_anomaly_rate,
            "polarity_match_rate": self.polarity_match_rate,
        }


@dataclass(frozen=True)
class ExperimentE7Result:
    """Complete Experiment E7 evaluation across scenarios and detection thresholds."""

    scenarios: tuple[str, ...]
    z_thresholds: tuple[float, ...]
    n_trials: int
    n_points: int
    evaluations: tuple[AnomalyScenarioEvaluation, ...]
    trial_rows: tuple[dict[str, Any], ...]

    def to_comparison_rows(self) -> list[dict[str, Any]]:
        """Return all (scenario, z_threshold) rows for CSV/Markdown tables."""
        return [ev.to_flat_row() for ev in self.evaluations]

    def by_scenario_and_threshold(
        self,
    ) -> dict[tuple[str, float], AnomalyScenarioEvaluation]:
        """Index evaluations by ``(scenario_name, z_threshold)``."""
        return {(ev.scenario_name, ev.z_threshold): ev for ev in self.evaluations}

    def to_dict(self) -> dict[str, Any]:
        """Serialize E7 summary tables and per-trial details to JSON-compatible dict."""
        return {
            "scenarios": list(self.scenarios),
            "z_thresholds": list(self.z_thresholds),
            "n_trials": self.n_trials,
            "n_points": self.n_points,
            "comparison_table": self.to_comparison_rows(),
            "trials": list(self.trial_rows),
        }


def _opt_mean(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _opt_std(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.std(clean, ddof=0)) if clean else None


def run_anomaly_detection_experiment(
    x_m: Any,
    y_m: Any,
    t_s: Any,
    ensemble_predictions: Any,
    clean_baseline_K: Any,
    scenarios: Sequence[FaultScenarioSpec],
    *,
    noise_std_K: float | NDArray[np.float64] = 1.0,
    z_thresholds: Sequence[float] = (2.5, 3.0, 3.5, 4.0),
    n_trials: int = 20,
    spatial_radius_m: float = 0.004,
    time_gap_s: float = 2.5,
    base_seed: int = 42,
) -> ExperimentE7Result:
    """Evaluate Experiment E7 anomaly detection & localization across scenarios and thresholds."""
    if not scenarios:
        raise ValueError("scenarios must be non-empty")
    thresh_tuple = tuple(float(z) for z in z_thresholds)
    if not thresh_tuple:
        raise ValueError("z_thresholds must be non-empty")
    if int(n_trials) < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    base_env = NormalEnvelope.from_ensemble_predictions(
        ensemble_predictions, noise_std_K=noise_std_K, z_threshold=thresh_tuple[0]
    )
    target_shape = base_env.mean_K.shape
    x_arr = _validate_finite_array(x_m, "x_m", target_shape)
    y_arr = _validate_finite_array(y_m, "y_m", target_shape)
    t_arr = _validate_finite_array(t_s, "t_s", target_shape)
    clean_arr = _validate_finite_array(clean_baseline_K, "clean_baseline_K", target_shape)
    noise_vec = _normalize_non_negative_std(noise_std_K, "noise_std_K", target_shape)

    rng = np.random.default_rng(int(base_seed))
    noise_draws = rng.normal(0.0, 1.0, size=(int(n_trials), *target_shape)) * noise_vec[None, ...]

    evaluations: list[AnomalyScenarioEvaluation] = []
    trial_rows: list[dict[str, Any]] = []

    for scen in scenarios:
        if scen.injected_shift_K.shape != target_shape:
            raise ValueError(
                f"Scenario {scen.name!r} shift shape {scen.injected_shift_K.shape} "
                f"!= {target_shape}"
            )
        if not scen.is_fault_scenario:
            truth_mask = np.zeros(target_shape, dtype=bool)
        elif scen.ground_truth_mask is not None:
            truth_mask = scen.ground_truth_mask
        else:
            truth_mask = np.abs(scen.injected_shift_K) > (
                float(scen.truth_z_multiple) * base_env.total_std_K
            )

        for z_thr in thresh_tuple:
            env = NormalEnvelope.from_mean_and_std(
                base_env.mean_K,
                base_env.ensemble_std_K,
                noise_std_K=noise_vec,
                z_threshold=z_thr,
            )
            detector = AnomalyDetector(z_threshold=z_thr)
            localizer = AnomalyLocalizer(
                detector, spatial_radius_m=spatial_radius_m, time_gap_s=time_gap_s
            )

            det_flags: list[bool] = []
            prec_list: list[float] = []
            rec_list: list[float] = []
            f1_list: list[float] = []
            fpr_list: list[float] = []
            spec_list: list[float] = []
            acc_list: list[float] = []
            auroc_list: list[float | None] = []
            peak_mm_list: list[float | None] = []
            cent_mm_list: list[float | None] = []
            clust_mm_list: list[float | None] = []
            delay_list: list[float | None] = []
            onset_err_list: list[float | None] = []
            n_clust_list: list[int] = []
            anom_rate_list: list[float] = []
            pol_matches: list[bool] = []

            for tr_idx in range(int(n_trials)):
                obs = clean_arr + noise_draws[tr_idx] + scen.injected_shift_K
                det = detector.detect(obs, env)
                loc = localizer.localize(x_arr, y_arr, t_arr, obs, env, detection=det)
                perf = evaluate_anomaly_performance(
                    loc,
                    truth_mask,
                    true_center_m=scen.true_center_m,
                    true_onset_t_s=scen.true_onset_t_s,
                    true_peak_t_s=scen.true_peak_t_s,
                )

                det_flags.append(bool(loc.anomaly_detected))
                prec_list.append(perf.precision)
                rec_list.append(perf.recall)
                f1_list.append(perf.f1_score)
                fpr_list.append(perf.false_positive_rate)
                spec_list.append(perf.specificity)
                acc_list.append(perf.accuracy)
                auroc_list.append(perf.auroc)
                peak_mm = (
                    None
                    if perf.peak_localization_error_m is None
                    else 1e3 * perf.peak_localization_error_m
                )
                cent_mm = (
                    None
                    if perf.centroid_localization_error_m is None
                    else 1e3 * perf.centroid_localization_error_m
                )
                clust_mm = (
                    None
                    if perf.cluster_localization_error_m is None
                    else 1e3 * perf.cluster_localization_error_m
                )
                peak_mm_list.append(peak_mm)
                cent_mm_list.append(cent_mm)
                clust_mm_list.append(clust_mm)
                delay_list.append(perf.detection_delay_s)
                onset_err_list.append(perf.onset_time_error_s)
                n_clust_list.append(len(loc.clusters))
                anom_rate_list.append(det.anomaly_rate)

                pol_match: bool | None = None
                if scen.expected_polarity is not None and loc.clusters:
                    pol_match = loc.clusters[0].fault_polarity == scen.expected_polarity
                    pol_matches.append(pol_match)

                trial_rows.append(
                    {
                        "scenario": scen.name,
                        "fault_type": scen.fault_type,
                        "z_threshold": z_thr,
                        "trial_index": tr_idx,
                        "anomaly_detected": bool(loc.anomaly_detected),
                        "anomaly_count": int(det.anomaly_count),
                        "severity": det.severity,
                        "precision": perf.precision,
                        "recall": perf.recall,
                        "f1_score": perf.f1_score,
                        "false_positive_rate": perf.false_positive_rate,
                        "auroc": perf.auroc,
                        "peak_loc_error_mm": peak_mm,
                        "centroid_loc_error_mm": cent_mm,
                        "cluster_loc_error_mm": clust_mm,
                        "detection_delay_s": perf.detection_delay_s,
                        "onset_time_error_s": perf.onset_time_error_s,
                        "n_clusters": len(loc.clusters),
                        "polarity_match": pol_match,
                    }
                )

            evaluations.append(
                AnomalyScenarioEvaluation(
                    scenario_name=scen.name,
                    fault_type=scen.fault_type,
                    is_fault_scenario=scen.is_fault_scenario,
                    z_threshold=z_thr,
                    n_trials=int(n_trials),
                    detection_rate=float(np.mean(det_flags)),
                    mean_precision=float(np.mean(prec_list)),
                    mean_recall=float(np.mean(rec_list)),
                    mean_f1_score=float(np.mean(f1_list)),
                    mean_fpr=float(np.mean(fpr_list)),
                    mean_specificity=float(np.mean(spec_list)),
                    mean_accuracy=float(np.mean(acc_list)),
                    mean_auroc=_opt_mean(auroc_list),
                    mean_peak_localization_error_mm=_opt_mean(peak_mm_list),
                    mean_centroid_localization_error_mm=_opt_mean(cent_mm_list),
                    mean_cluster_localization_error_mm=_opt_mean(clust_mm_list),
                    mean_detection_delay_s=_opt_mean(delay_list),
                    std_detection_delay_s=_opt_std(delay_list),
                    mean_onset_time_error_s=_opt_mean(onset_err_list),
                    mean_n_clusters=float(np.mean(n_clust_list)),
                    mean_anomaly_rate=float(np.mean(anom_rate_list)),
                    polarity_match_rate=float(np.mean(pol_matches)) if pol_matches else None,
                )
            )

    return ExperimentE7Result(
        scenarios=tuple(s.name for s in scenarios),
        z_thresholds=thresh_tuple,
        n_trials=int(n_trials),
        n_points=int(x_arr.size),
        evaluations=tuple(evaluations),
        trial_rows=tuple(trial_rows),
    )
