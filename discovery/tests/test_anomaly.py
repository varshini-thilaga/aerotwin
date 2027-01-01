"""Unit tests for thermal anomaly detection and fault localization."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from discovery import (
    AnomalyDetector,
    AnomalyLocalizer,
    ExperimentE7Result,
    FaultScenarioSpec,
    NormalEnvelope,
    ObservationData,
    ThermalProblemSpec,
    analytical_robin_slab_temperature,
    evaluate_anomaly_performance,
    run_anomaly_detection_experiment,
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
    ensemble_preds = (
        T_clean[None, :]
        + rng.normal(0.0, 1.0, size=(n_members, x_pts.size)) * epistemic_sigma[None, :]
    )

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


def test_detection_and_localization_performance_on_transient_fault_and_field() -> None:
    """Verify precision, recall, F1, AUROC, localization accuracy, and 3D field support."""
    rng = np.random.default_rng(123)
    spec = ThermalProblemSpec()
    xs = np.linspace(0.002, 0.018, 9, dtype=np.float64)
    ys = np.linspace(0.001, 0.009, 5, dtype=np.float64)
    ts = np.linspace(0.5, 20.0, 20, dtype=np.float64)
    t_grid, y_grid, x_grid = np.meshgrid(ts, ys, xs, indexing="ij")
    xp, yp, tp = x_grid.ravel(), y_grid.ravel(), t_grid.ravel()

    T_clean = analytical_robin_slab_temperature(xp, yp, tp, spec)
    ens_sigma = 1.5 + 1.5 * (yp / spec.Ly_m)
    preds = T_clean[None, :] + rng.normal(0.0, 1.0, size=(30, xp.size)) * ens_sigma[None, :]
    healthy_obs = T_clean + rng.normal(0.0, 1.0, size=xp.size)

    # Normal baseline: false-positive rate stays <= 1% at 3.5-sigma
    detector = AnomalyDetector(z_threshold=3.5)
    det_healthy = detector.detect(healthy_obs, preds, noise_std_K=1.0)
    perf_healthy = evaluate_anomaly_performance(det_healthy, np.zeros_like(healthy_obs, dtype=bool))
    assert perf_healthy.false_positive_rate <= 0.01
    assert perf_healthy.specificity >= 0.99
    assert perf_healthy.auroc is None

    # Injected Gaussian hotspot fault centered at (0.014, 0.007) starting at t = 8.0 s
    true_cx, true_cy, true_onset = 0.014, 0.007, 8.0
    fault_amp = (
        60.0
        * np.exp(-((xp - true_cx) ** 2 + (yp - true_cy) ** 2) / (2.0 * 0.0020**2))
        * (tp >= true_onset)
        * (1.0 - np.exp(-np.maximum(tp - true_onset, 0.0) / 2.5))
    )
    faulted_obs = healthy_obs + fault_amp
    env = NormalEnvelope.from_ensemble_predictions(preds, noise_std_K=1.0, z_threshold=3.0)
    det_fault = AnomalyDetector(z_threshold=3.0).detect(faulted_obs, env)
    loc_fault = AnomalyLocalizer(spatial_radius_m=0.0035, time_gap_s=2.0).localize(
        xp, yp, tp, faulted_obs, env, detection=det_fault
    )

    # Significant fault points where injected shift exceeds 3.0 * total_std
    truth_mask = fault_amp > (3.0 * env.total_std_K)
    perf = evaluate_anomaly_performance(
        loc_fault,
        truth_mask,
        true_center_m=(true_cx, true_cy),
        true_onset_t_s=true_onset,
        true_peak_t_s=20.0,
    )
    assert perf.precision >= 0.90
    assert perf.recall >= 0.90
    assert perf.f1_score >= 0.90
    assert perf.auroc is not None and perf.auroc > 0.98
    assert perf.centroid_localization_error_m is not None
    assert perf.centroid_localization_error_m < 0.0025
    assert perf.onset_time_error_s is not None and perf.onset_time_error_s <= 1.5
    assert perf.to_dict()["f1_score"] == pytest.approx(perf.f1_score)

    # 3D field envelope + localize_field + relative uncertainty_scale_factor check
    class _FakeFieldModel:
        def __init__(self, k_val: float, spike: float) -> None:
            self._k = k_val
            self._spike = spike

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
            vals = analytical_robin_slab_temperature(
                xx.ravel(), yy.ravel(), tt.ravel(), ThermalProblemSpec(k_W_per_mK=self._k)
            ).reshape(tt.shape)
            # Inject localized model disagreement spike at corner index (-1, -1, -1)
            vals[-1, -1, -1] += self._spike
            return SimpleNamespace(temperature_K=vals)

    grid = SimpleNamespace(
        x_m=np.linspace(0.002, 0.018, 5),
        y_m=np.linspace(0.001, 0.009, 4),
        t_s=np.linspace(1.0, 20.0, 5),
    )
    f_models = [_FakeFieldModel(20.0, s) for s in (-30.0, 0.0, 30.0)]
    field_env = NormalEnvelope.from_field_models(
        f_models, grid, conditions=None, material=None, noise_std_K=1.0
    )
    assert field_env.mean_K.shape == (5, 4, 5)
    rel_det = AnomalyDetector(z_threshold=3.5, uncertainty_scale_factor=5.0)
    field_loc = AnomalyLocalizer(rel_det).localize_field(
        grid.x_m, grid.y_m, grid.t_s, field_env.mean_K, field_env
    )
    assert field_loc.anomaly_detected is True
    assert field_loc.n_anomalies == 1
    assert field_loc.clusters[0].fault_polarity == "uncertainty_only"

    # Large anomalous point cloud clustering scalability check (cKDTree path)
    nx_lg, ny_lg, nt_lg = 20, 15, 10
    tg_l, yg_l, xg_l = np.meshgrid(
        np.linspace(1.0, 10.0, nt_lg),
        np.linspace(0.0, 0.01, ny_lg),
        np.linspace(0.0, 0.02, nx_lg),
        indexing="ij",
    )
    mean_lg = np.full(xg_l.shape, 400.0, dtype=np.float64)
    std_lg = np.ones(xg_l.shape, dtype=np.float64)
    obs_lg = mean_lg.copy()
    # Two separated spatial fault zones across all 10 time steps -> 2 clusters, ~2000+ points
    zone_a = xg_l <= 0.005
    zone_b = xg_l >= 0.015
    obs_lg[zone_a] += 25.0
    obs_lg[zone_b] -= 25.0
    env_lg = NormalEnvelope.from_mean_and_std(mean_lg, std_lg, noise_std_K=0.5, z_threshold=3.0)
    loc_lg = AnomalyLocalizer(
        AnomalyDetector(z_threshold=3.0), spatial_radius_m=0.002, time_gap_s=2.0
    ).localize(xg_l, yg_l, tg_l, obs_lg, env_lg)
    assert len(loc_lg.clusters) == 2
    assert loc_lg.n_anomalies == int(np.sum(zone_a | zone_b))


def test_run_anomaly_detection_experiment_and_e7_script(tmp_path: Path) -> None:
    """Verify E7 scenario sweep, threshold trade-offs, detection delay, and script artifacts."""
    rng = np.random.default_rng(321)
    spec = ThermalProblemSpec()
    xs = np.linspace(0.002, 0.018, 9, dtype=np.float64)
    ys = np.linspace(0.001, 0.009, 5, dtype=np.float64)
    ts = np.linspace(1.0, 20.0, 10, dtype=np.float64)
    t_grid, y_grid, x_grid = np.meshgrid(ts, ys, xs, indexing="ij")

    clean = analytical_robin_slab_temperature(
        x_grid.ravel(), y_grid.ravel(), t_grid.ravel(), spec
    ).reshape(t_grid.shape)
    preds = clean[None, ...] + rng.normal(0.0, 1.0, size=(20, *clean.shape))

    shift_hot = (
        55.0
        * np.exp(-((x_grid - 0.012) ** 2 + (y_grid - 0.007) ** 2) / (2.0 * 0.0022**2))
        * (t_grid >= 7.0)
    )
    scenarios = [
        FaultScenarioSpec(
            name="normal",
            fault_type="normal",
            injected_shift_K=np.zeros_like(clean),
            is_fault_scenario=False,
        ),
        FaultScenarioSpec(
            name="hotspot",
            fault_type="positive_hotspot_step",
            injected_shift_K=shift_hot,
            is_fault_scenario=True,
            true_center_m=(0.012, 0.007),
            true_onset_t_s=7.0,
            true_peak_t_s=20.0,
            expected_polarity="positive_hotspot",
        ),
    ]
    res = run_anomaly_detection_experiment(
        x_grid,
        y_grid,
        t_grid,
        preds,
        clean,
        scenarios,
        noise_std_K=1.0,
        z_thresholds=(2.5, 3.5),
        n_trials=5,
        spatial_radius_m=0.004,
        time_gap_s=2.5,
        base_seed=99,
    )
    assert isinstance(res, ExperimentE7Result)
    by_st = res.by_scenario_and_threshold()

    assert by_st[("normal", 3.5)].mean_fpr <= by_st[("normal", 2.5)].mean_fpr
    assert by_st[("normal", 3.5)].mean_fpr < 0.005
    hot_hi = by_st[("hotspot", 3.5)]
    assert hot_hi.mean_precision > 0.90
    assert hot_hi.mean_recall > 0.80
    assert hot_hi.mean_cluster_localization_error_mm is not None
    assert hot_hi.mean_cluster_localization_error_mm < 2.0
    assert hot_hi.mean_detection_delay_s is not None
    assert 0.0 <= hot_hi.mean_detection_delay_s <= 2.5
    assert hot_hi.polarity_match_rate == pytest.approx(1.0)

    # Validation checks
    with pytest.raises(ValueError, match="scenarios"):
        run_anomaly_detection_experiment(x_grid, y_grid, t_grid, preds, clean, [])
    with pytest.raises(ValueError, match="z_thresholds"):
        run_anomaly_detection_experiment(
            x_grid, y_grid, t_grid, preds, clean, scenarios, z_thresholds=()
        )

    # End-to-end E7 script verification with fast config in tmp_path
    import yaml
    from experiments.run_e7_anomaly_detection import load_e7_config, run_e7_experiment

    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "experiments"
        / "configurations"
        / "e7_anomaly_detection.yaml"
    )
    cfg = load_e7_config(cfg_path)
    cfg["experiment"]["n_trials"] = 3
    cfg["experiment"]["z_thresholds"] = [2.5, 3.0]
    tmp_cfg = tmp_path / "e7_fast.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out = run_e7_experiment(
        config_path=tmp_cfg,
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
        generate_plots=True,
    )
    assert Path(out["summary_csv"]).exists()
    assert Path(out["threshold_sweep_csv"]).exists()
    assert Path(out["results_json"]).exists()
    assert len(out["figures"]) == 3
    for p in out["figures"]:
        assert Path(p).exists() and Path(p).stat().st_size > 1000
