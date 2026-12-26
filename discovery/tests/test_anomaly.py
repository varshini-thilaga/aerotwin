"""Unit tests for thermal anomaly detection and fault localization."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from discovery import (
    AnomalyDetector,
    AnomalyLocalizer,
    NormalEnvelope,
    ObservationData,
    ThermalProblemSpec,
    analytical_robin_slab_temperature,
)


def _make_synthetic_sensor_field(
    *,
    n_members: int = 25,
    noise_std_K: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic ensemble predictions and baseline normal sensor readings."""
    rng = np.random.default_rng(seed)
    spec = ThermalProblemSpec()
    xs = np.array([0.004, 0.010, 0.016], dtype=np.float64)
    ys = np.array([0.002, 0.005, 0.008], dtype=np.float64)
    ts = np.array([1.0, 4.0, 8.0, 12.0, 16.0, 20.0], dtype=np.float64)

    t_grid, y_grid, x_grid = np.meshgrid(ts, ys, xs, indexing="ij")
    x_pts = x_grid.ravel()
    y_pts = y_grid.ravel()
    t_pts = t_grid.ravel()
    T_clean = analytical_robin_slab_temperature(x_pts, y_pts, t_pts, spec)

    # Synthetic ensemble spread representing realistic epistemic uncertainty (~1.5 - 3.5 K)
    epistemic_sigma = 1.5 + 2.0 * (y_pts / spec.Ly_m)
    ensemble_preds = T_clean[None, :] + rng.normal(
        0.0, 1.0, size=(n_members, x_pts.size)
    ) * epistemic_sigma[None, :]

    # Baseline healthy observations drawn from clean temperature + sensor noise
    normal_obs = T_clean + rng.normal(0.0, noise_std_K, size=x_pts.size)
    return x_pts, y_pts, t_pts, ensemble_preds, normal_obs


def test_normal_envelope_and_nominal_conditions_produce_no_faults() -> None:
    """Verify NormalEnvelope bounds and nominal detector/localizer behavior."""
    x, y, t, ensemble_preds, normal_obs = _make_synthetic_sensor_field(
        n_members=40, noise_std_K=0.8, seed=10
    )
    envelope = NormalEnvelope.from_ensemble_predictions(
        ensemble_preds, noise_std_K=0.8, z_threshold=3.5
    )
    assert envelope.mean_K.shape == normal_obs.shape
    expected_total = np.sqrt(envelope.ensemble_std_K**2 + 0.8**2 + 1e-24)
    np.testing.assert_allclose(envelope.total_std_K, expected_total, rtol=1e-12)
    np.testing.assert_allclose(
        envelope.upper_K - envelope.lower_K, 2.0 * 3.5 * envelope.total_std_K, rtol=1e-12
    )

    detector = AnomalyDetector(z_threshold=3.5)
    det = detector.detect(normal_obs, envelope)
    assert det.anomaly_count == 0
    assert det.anomaly_rate == 0.0
    assert det.severity == "nominal"
    assert det.max_abs_z <= 3.5
    assert np.all(envelope.contains(normal_obs))

    localizer = AnomalyLocalizer(detector)
    loc = localizer.localize(x, y, t, normal_obs, envelope, detection=det)
    assert loc.anomaly_detected is False
    assert loc.n_anomalies == 0
    assert loc.peak_coordinates_m is None
    assert loc.onset_time_s is None
    assert loc.clusters == ()
    assert "No thermal anomalies" in loc.diagnosis
    assert loc.to_dict()["anomaly_detected"] is False


def test_injected_localized_hotspot_fault_is_detected_and_localized() -> None:
    """Verify positive localized hotspot fault triggers accurate cluster localization."""
    x, y, t, ensemble_preds, obs = _make_synthetic_sensor_field(
        n_members=30, noise_std_K=1.0, seed=7
    )
    fault_mask = (np.abs(x - 0.016) < 1e-9) & (np.abs(y - 0.008) < 1e-9) & (t >= 12.0)
    assert int(np.sum(fault_mask)) == 3
    faulted_obs = obs.copy()
    faulted_obs[fault_mask] += np.array([45.0, 75.0, 110.0], dtype=np.float64)

    detector = AnomalyDetector(z_threshold=3.0)
    localizer = AnomalyLocalizer(detector, spatial_radius_m=0.003, time_gap_s=5.0)
    loc = localizer.localize(x, y, t, faulted_obs, ensemble_preds, noise_std_K=1.0)

    assert loc.anomaly_detected is True
    assert loc.n_anomalies == 3
    assert set(loc.detection.anomaly_indices.tolist()) == set(np.flatnonzero(fault_mask).tolist())
    assert loc.detection.severity == "critical"
    assert loc.peak_coordinates_m == pytest.approx((0.016, 0.008, 20.0))
    assert loc.onset_time_s == pytest.approx(12.0)
    assert loc.affected_spatial_centroid_m == pytest.approx((0.016, 0.008))

    assert len(loc.clusters) == 1
    cluster = loc.clusters[0]
    assert cluster.point_count == 3
    assert cluster.fault_polarity == "positive_hotspot"
    assert cluster.peak_t_s == pytest.approx(20.0)
    assert cluster.onset_t_s == pytest.approx(12.0)
    assert cluster.end_t_s == pytest.approx(20.0)
    assert cluster.peak_residual_K > 95.0
    assert loc.sensor_anomaly_counts[(0.016, 0.008)] == 3


def test_injected_negative_cooling_and_uncertainty_anomalies_and_multifault() -> None:
    """Verify negative coldspots, uncertainty-only flags, and multi-cluster separation."""
    x, y, t, ensemble_preds, obs = _make_synthetic_sensor_field(
        n_members=30, noise_std_K=1.0, seed=21
    )
    faulted_obs = obs.copy()

    # Fault 1 (smaller negative coldspot near bottom-left sensor at t >= 12)
    mask_cold = (np.abs(x - 0.004) < 1e-9) & (np.abs(y - 0.002) < 1e-9) & (t >= 12.0)
    faulted_obs[mask_cold] -= 35.0

    # Fault 2 (larger positive hotspot near top-right sensor at t >= 16)
    mask_hot = (np.abs(x - 0.016) < 1e-9) & (np.abs(y - 0.008) < 1e-9) & (t >= 16.0)
    faulted_obs[mask_hot] += 90.0

    localizer = AnomalyLocalizer(
        AnomalyDetector(z_threshold=3.2),
        spatial_radius_m=0.004,
        time_gap_s=5.0,
    )
    loc = localizer.localize(x, y, t, faulted_obs, ensemble_preds, noise_std_K=1.0)
    assert loc.anomaly_detected is True
    assert len(loc.clusters) == 2
    # Clusters ranked by peak |z| descending: hotspot first, coldspot second
    assert loc.clusters[0].fault_polarity == "positive_hotspot"
    assert loc.clusters[1].fault_polarity == "negative_coldspot"
    assert loc.clusters[0].peak_abs_z > loc.clusters[1].peak_abs_z
    assert loc.clusters[1].center_x_m == pytest.approx(0.004)
    assert loc.clusters[1].center_y_m == pytest.approx(0.002)

    # High ensemble spread alone triggers uncertainty_anomaly even when mean residual == 0
    mean_K = np.full(6, 500.0, dtype=np.float64)
    ens_std = np.array([1.0, 1.5, 1.2, 18.0, 2.0, 1.0], dtype=np.float64)
    env_unc = NormalEnvelope.from_mean_and_std(mean_K, ens_std, noise_std_K=1.0, z_threshold=3.0)
    det_unc = AnomalyDetector(z_threshold=3.0, max_ensemble_std_K=10.0).detect(mean_K, env_unc)
    assert det_unc.residual_anomaly.tolist() == [False] * 6
    assert det_unc.uncertainty_anomaly.tolist() == [False, False, False, True, False, False]
    assert det_unc.is_anomaly.tolist() == [False, False, False, True, False, False]
    assert det_unc.anomaly_indices.tolist() == [3]


def test_observation_data_and_model_envelope_integration() -> None:
    """Verify ObservationData, NormalEnvelope.from_models, and validation error handling."""
    x, y, t, ensemble_preds, obs = _make_synthetic_sensor_field(
        n_members=20, noise_std_K=1.0, seed=55
    )
    faulted = obs.copy()
    faulted[0] += 50.0
    obs_data = ObservationData(x_m=x, y_m=y, t_s=t, temperature_K=faulted, noise_std_K=1.0)

    loc = AnomalyLocalizer(AnomalyDetector(z_threshold=3.5)).localize_observations(
        obs_data, ensemble_preds
    )
    assert loc.anomaly_detected is True
    assert 0 in loc.detection.anomaly_indices.tolist()
    assert loc.detection.to_dict()["anomaly_count"] == loc.n_anomalies

    # Model-backed NormalEnvelope construction
    class _FakeModel:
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
            return SimpleNamespace(
                temperature_K=analytical_robin_slab_temperature(
                    xm, ym, tm, ThermalProblemSpec(k_W_per_mK=self._k)
                )
            )

    models = [_FakeModel(k) for k in (18.0, 20.0, 22.0)]
    env_models = NormalEnvelope.from_models(
        models, x, y, t, conditions=None, material=None, noise_std_K=1.0, confidence_level=0.95
    )
    assert env_models.z_threshold == pytest.approx(1.959963984540054, rel=1e-6)
    assert env_models.mean_K.shape == x.shape

    # Validation errors
    with pytest.raises(ValueError, match="z_threshold"):
        AnomalyDetector(z_threshold=0.0)
    with pytest.raises(ValueError, match="max_ensemble_std_K"):
        AnomalyDetector(max_ensemble_std_K=-1.0)
    with pytest.raises(ValueError, match="spatial_radius_m"):
        AnomalyLocalizer(spatial_radius_m=0.0)
    with pytest.raises(ValueError, match="time_gap_s"):
        AnomalyLocalizer(time_gap_s=-2.0)
    with pytest.raises(TypeError, match="ObservationData"):
        AnomalyDetector().detect_from_observations({"bad": "input"}, ensemble_preds)
    with pytest.raises(ValueError, match="shape"):
        NormalEnvelope.from_mean_and_std(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="non-negative"):
        NormalEnvelope.from_mean_and_std(np.ones(3), np.ones(3), noise_std_K=-0.1)
    assert math.isfinite(env_models.to_dict()["mean_total_std_K"])
