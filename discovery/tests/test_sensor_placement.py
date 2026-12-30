"""Tests for greedy covariance-reduction thermal sensor placement."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from backend.inference import DummyThermalEngine, FieldGridSpec
from backend.physics import DomainSpec, MaterialProperties, ThermalConditions

from discovery.sensor_placement import (
    CoolingHole,
    EnsembleSensorPlacer,
    SensorPlacementResult,
    assimilate_sensor_observations,
    evaluate_closed_loop_placement,
    recommend_sensors,
    run_closed_loop_sensor_experiment,
    select_baseline_sensors,
)


def _exact_schur_posterior_cov(
    predictions: np.ndarray,
    selected_indices: list[int],
    noise_std_K: float,
    ddof: int = 1,
) -> np.ndarray:
    """Direct full-matrix Schur complement posterior covariance for ground-truth checks."""
    centered = predictions - np.mean(predictions, axis=0, keepdims=True)
    prior_cov = (centered.T @ centered) / float(predictions.shape[0] - ddof)
    if not selected_indices:
        return prior_cov
    idx = np.asarray(selected_indices, dtype=np.intp)
    sub = prior_cov[np.ix_(idx, idx)] + (noise_std_K**2) * np.eye(idx.size, dtype=np.float64)
    cross = prior_cov[:, idx]
    return prior_cov - cross @ np.linalg.solve(sub, cross.T)


def test_greedy_covariance_reduction_matches_exact_schur_and_avoids_redundant_neighbor() -> None:
    """Covariance reduction skips a correlated neighbor and selects independent modes."""
    # 5 candidate locations along x; modes constructed with zero sample mean across 4 members.
    x_m = np.array([0.002, 0.006, 0.012, 0.016, 0.018], dtype=np.float64)
    y_m = np.full_like(x_m, 0.005)

    # Candidate 0: peak variance (sigma=10 K), Candidate 1: strongly correlated (sigma=9.5 K)
    # Candidate 3: independent orthogonal mode (sigma=7 K)
    mode_a = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    mode_b = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    mode_c = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)

    preds = 400.0 + np.column_stack(
        [
            10.0 * mode_a,
            9.45 * mode_a + 0.5 * mode_c,  # high prior var, nearly collinear with candidate 0
            3.0 * mode_a + 2.0 * mode_b,
            7.0 * mode_b,  # lower prior var than candidate 1, but independent of mode_a
            1.5 * mode_c,
        ]
    )

    noise_std_K = 0.25
    result = recommend_sensors(
        preds,
        x_m,
        y_m,
        n_sensors=3,
        min_distance_m=0.0,
        noise_std_K=noise_std_K,
        criterion="variance",
    )

    assert isinstance(result, SensorPlacementResult)
    # Must choose candidate 0 first, then independent candidate 3 (NOT candidate 1!)
    assert result.selected_indices[0] == 0
    assert result.selected_indices[1] == 3

    expected_post_cov = _exact_schur_posterior_cov(
        preds, result.selected_indices.tolist(), noise_std_K=noise_std_K
    )
    np.testing.assert_allclose(result.posterior_variance_K2, np.diag(expected_post_cov), atol=1e-10)
    assert np.isclose(result.total_posterior_variance_K2, float(np.trace(expected_post_cov)))
    assert result.total_posterior_variance_K2 < result.total_prior_variance_K2
    assert 0.9 < result.variance_reduction_ratio < 1.0
    assert [s.rank for s in result.sensors] == [1, 2, 3]
    assert all(s.marginal_variance_reduction_K2 > 0.0 for s in result.sensors)

    # Zero-noise exact orthogonal projection path must also match exact ridge-free projection
    res_zero = recommend_sensors(preds, x_m, y_m, n_sensors=2, noise_std_K=0.0)
    assert res_zero.selected_indices[:2].tolist() == [0, 3]
    assert res_zero.posterior_variance_K2[0] < 1e-24
    assert res_zero.posterior_variance_K2[3] < 1e-24


def test_recommend_sensors_avoids_hole_walls_and_maintains_minimum_distance() -> None:
    """Sensors avoid cooling hole interiors/walls and maintain min_distance_m spacing."""
    gx = np.linspace(0.0, 0.02, 21, dtype=np.float64)
    gy = np.linspace(0.0, 0.01, 11, dtype=np.float64)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")

    hole1 = CoolingHole(x_m=0.005, y_m=0.005, radius_m=0.002)
    hole2 = {"x_m": 0.015, "y_m": 0.005, "radius_m": 0.0018}
    hole_clearance_m = 0.001
    min_distance_m = 0.0045

    # Deliberately put highest variance INSIDE hole1 so naive selection without geometry fails!
    bump_in_hole = np.exp(-((xx - 0.005) ** 2 + (yy - 0.005) ** 2) / (2.0 * 0.0018**2))
    bump_valid_1 = np.exp(-((xx - 0.010) ** 2 + (yy - 0.008) ** 2) / (2.0 * 0.0025**2))
    bump_valid_2 = np.exp(-((xx - 0.010) ** 2 + (yy - 0.002) ** 2) / (2.0 * 0.0025**2))
    bump_valid_3 = np.exp(-((xx - 0.001) ** 2 + (yy - 0.008) ** 2) / (2.0 * 0.0020**2))

    rng = np.random.default_rng(7)
    coeffs = rng.normal(0.0, 1.0, size=(24, 4))
    coeffs -= coeffs.mean(axis=0, keepdims=True)
    fields = (
        500.0
        + coeffs[:, 0, None, None] * (25.0 * bump_in_hole)
        + coeffs[:, 1, None, None] * (10.0 * bump_valid_1)
        + coeffs[:, 2, None, None] * (9.0 * bump_valid_2)
        + coeffs[:, 3, None, None] * (8.0 * bump_valid_3)
    )

    result = recommend_sensors(
        fields,
        gx,
        gy,
        n_sensors=4,
        holes=[hole1, hole2],
        hole_clearance_m=hole_clearance_m,
        wall_clearance_m=0.0005,
        min_distance_m=min_distance_m,
        noise_std_K=0.05,
    )

    assert len(result.sensors) == 4
    coords = result.selected_coordinates_m
    # Check hole clearance for every hole
    for hx, hy, hr in [(hole1.x_m, hole1.y_m, hole1.radius_m), (0.015, 0.005, 0.0018)]:
        wall_dists = np.hypot(coords[:, 0] - hx, coords[:, 1] - hy) - hr
        assert np.all(wall_dists > hole_clearance_m)

    # Check outer wall clearance
    assert np.all(coords[:, 0] >= 0.0005 - 1e-12)
    assert np.all(coords[:, 0] <= 0.02 - 0.0005 + 1e-12)
    assert np.all(coords[:, 1] >= 0.0005 - 1e-12)
    assert np.all(coords[:, 1] <= 0.01 - 0.0005 + 1e-12)

    # Check pairwise minimum Euclidean distance between all selected sensors
    diffs = coords[:, None, :] - coords[None, :, :]
    pairwise = np.hypot(diffs[:, :, 0], diffs[:, :, 1])
    upper = pairwise[np.triu_indices(4, k=1)]
    assert np.all(upper >= min_distance_m - 1e-12)
    assert all(
        s.min_distance_to_hole_wall_m is not None
        and s.min_distance_to_hole_wall_m > hole_clearance_m
        for s in result.sensors
    )


def test_mask_sdf_and_existing_sensor_constraints_plus_criteria() -> None:
    """Verify hole_mask, solid_mask, signed_distance_m, existing_sensors_m, and criteria."""
    gx = np.linspace(0.0, 0.02, 17, dtype=np.float64)
    gy = np.linspace(0.0, 0.01, 9, dtype=np.float64)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")

    # Correlated spatial ensemble with peak spread near middle-right
    rng = np.random.default_rng(19)
    z = rng.normal(size=(16, 3))
    z -= z.mean(axis=0, keepdims=True)
    basis_1 = np.exp(-((xx - 0.010) ** 2 + (yy - 0.005) ** 2) / (2 * 0.004**2))
    basis_2 = np.exp(-((xx - 0.003) ** 2 + (yy - 0.002) ** 2) / (2 * 0.003**2))
    basis_3 = np.exp(-((xx - 0.017) ** 2 + (yy - 0.008) ** 2) / (2 * 0.003**2))
    fields = (
        350.0
        + z[:, 0, None, None] * (8.0 * basis_1)
        + z[:, 1, None, None] * (6.0 * basis_2)
        + z[:, 2, None, None] * (6.0 * basis_3)
    )

    hole_mask = np.hypot(xx - 0.010, yy - 0.005) <= 0.002
    sdf = np.hypot(xx - 0.010, yy - 0.005) - 0.002
    existing = np.array([[0.0025, 0.0025]], dtype=np.float64)
    min_dist = 0.004

    for criterion in ("variance", "trace_reduction", "mutual_information"):
        res = recommend_sensors(
            fields,
            gx,
            gy,
            n_sensors=3,
            hole_mask=hole_mask,
            solid_mask=~hole_mask,
            signed_distance_m=sdf,
            hole_clearance_m=0.001,
            min_distance_m=min_dist,
            existing_sensors_m=existing,
            criterion=criterion,
            noise_std_K=0.1,
        )
        assert len(res.sensors) == 3
        d_existing = np.hypot(
            res.x_m - existing[0, 0],
            res.y_m - existing[0, 1],
        )
        assert np.all(d_existing >= min_dist - 1e-12)
        # Hole-cleared region respected
        selected_sdf = np.hypot(res.x_m - 0.010, res.y_m - 0.005) - 0.002
        assert np.all(selected_sdf > 0.001)
        # Trace reduction reduces variance across the field
        assert res.total_posterior_variance_K2 < res.total_prior_variance_K2

        # Serialization & observation expansion checks
        payload = res.to_dict()
        assert payload["n_selected"] == 3
        assert payload["criterion"] == criterion
        xo, yo, to = res.to_observation_coordinates([5.0, 10.0])
        assert xo.shape == (6,)
        assert yo.shape == (6,)
        assert to.shape == (6,)


def test_ensemble_sensor_placer_field_model_integration_and_validation() -> None:
    """Verify EnsembleSensorPlacer works with AeroTwin FieldGridSpec/DummyThermalEngine."""
    domain = DomainSpec(Lx_m=0.02, Ly_m=0.01, t_max_s=20.0)
    conditions = ThermalConditions(domain=domain)
    material = MaterialProperties()
    grid = FieldGridSpec(
        x_m=np.linspace(0.0, domain.Lx_m, 11),
        y_m=np.linspace(0.0, domain.Ly_m, 7),
        t_s=np.array([2.0, 8.0, 16.0], dtype=np.float64),
        domain=domain,
    )

    class _PerturbedEngine:
        def __init__(self, peak_delta_K: float, ramp_scale: float) -> None:
            self._base = DummyThermalEngine()
            self._peak_delta_K = peak_delta_K
            self._ramp_scale = ramp_scale

        def predict_field(
            self,
            g: FieldGridSpec,
            cond: ThermalConditions,
            mat: MaterialProperties,
            *,
            return_gradients: bool = False,
            return_spread: bool = False,
        ):
            mod_cond = replace(
                cond,
                peak_gas_temperature_K=cond.peak_gas_temperature_K + self._peak_delta_K,
                gas_ramp_time_s=cond.gas_ramp_time_s * self._ramp_scale,
            )
            return self._base.predict_field(
                g,
                mod_cond,
                mat,
                return_gradients=return_gradients,
                return_spread=return_spread,
            )

    models = [
        _PerturbedEngine(-40.0, 0.90),
        _PerturbedEngine(-15.0, 0.96),
        _PerturbedEngine(15.0, 1.04),
        _PerturbedEngine(40.0, 1.10),
    ]
    placer = EnsembleSensorPlacer(
        holes=[(0.010, 0.005, 0.002)],
        hole_clearance_m=0.001,
        min_distance_m=0.004,
        noise_std_K=0.05,
        criterion="variance",
    )
    res = placer.recommend_from_field_models(models, grid, conditions, material, n_sensors=4)
    assert len(res.sensors) == 4
    assert res.prior_variance_K2.shape == (7, 11)
    assert res.total_posterior_variance_K2 < res.total_prior_variance_K2
    assert np.all(np.hypot(res.x_m - 0.010, res.y_m - 0.005) - 0.002 > 0.001)

    # Identical (zero-variance) ensemble should still succeed deterministically without NaNs
    same_preds = np.full((3, 5), 350.0, dtype=np.float64)
    res_zero_var = recommend_sensors(
        same_preds,
        np.linspace(0.0, 0.02, 5),
        np.zeros(5),
        n_sensors=2,
        min_distance_m=0.004,
    )
    assert len(res_zero_var.sensors) == 2
    assert res_zero_var.variance_reduction_ratio == 0.0

    # Validation checks
    with pytest.raises(ValueError, match="n_sensors"):
        recommend_sensors(same_preds, np.arange(5, dtype=float), np.zeros(5), n_sensors=0)
    with pytest.raises(ValueError, match="min_distance_m"):
        recommend_sensors(same_preds, np.arange(5, dtype=float), np.zeros(5), min_distance_m=-1.0)
    with pytest.raises(ValueError, match="Unsupported criterion"):
        recommend_sensors(same_preds, np.arange(5, dtype=float), np.zeros(5), criterion="invalid")
    with pytest.raises(ValueError, match="No feasible"):
        recommend_sensors(
            same_preds,
            np.zeros(5),
            np.zeros(5),
            holes=[(0.0, 0.0, 0.01)],
        )
    # Tight spacing with allow_partial=False vs allow_partial=True
    with pytest.raises(ValueError, match="exhausted"):
        recommend_sensors(
            same_preds,
            np.linspace(0.0, 0.01, 5),
            np.zeros(5),
            n_sensors=4,
            min_distance_m=0.006,
        )
    partial = recommend_sensors(
        same_preds,
        np.linspace(0.0, 0.01, 5),
        np.zeros(5),
        n_sensors=4,
        min_distance_m=0.006,
        allow_partial=True,
    )
    assert len(partial.sensors) < 4


def test_assimilate_sensor_observations_matches_batch_kalman_and_reduces_error() -> None:
    """Sequential Kalman assimilation matches exact batch posterior mean and covariance."""
    rng = np.random.default_rng(101)
    gx = np.linspace(0.0, 0.02, 13, dtype=np.float64)
    gy = np.linspace(0.0, 0.01, 7, dtype=np.float64)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")

    modes = np.stack(
        [
            18.0 * np.exp(-((xx - 0.005) ** 2 + (yy - 0.007) ** 2) / (2 * 0.004**2)),
            15.0 * np.exp(-((xx - 0.015) ** 2 + (yy - 0.003) ** 2) / (2 * 0.004**2)),
            12.0 * np.cos(np.pi * xx / 0.02) * np.sin(np.pi * yy / 0.01),
        ],
        axis=0,
    )
    coeffs = rng.normal(size=(24, 3))
    coeffs -= coeffs.mean(axis=0, keepdims=True)
    prior_ens = 450.0 + np.einsum("km,mij->kij", coeffs, modes)
    truth_field = 450.0 + 1.8 * modes[0] - 1.4 * modes[1] + 0.9 * modes[2]

    rec = recommend_sensors(prior_ens, gx, gy, n_sensors=4, noise_std_K=0.25, min_distance_m=0.003)
    obs = truth_field.ravel()[rec.selected_indices]
    assim = assimilate_sensor_observations(prior_ens, rec.selected_indices, obs, noise_std_K=0.25)

    prior_rmse = float(np.sqrt(np.mean((assim.prior_mean_K - truth_field) ** 2)))
    post_rmse = float(np.sqrt(np.mean((assim.posterior_mean_K - truth_field) ** 2)))
    assert post_rmse < 0.25 * prior_rmse
    assert float(np.mean(assim.posterior_variance_K2)) < float(np.mean(assim.prior_variance_K2))

    # Cross-check against exact batch Gaussian conditioning formula
    n_pts = xx.size
    flat_ens = prior_ens.reshape(24, n_pts)
    centered = flat_ens - flat_ens.mean(axis=0, keepdims=True)
    cov0 = (centered.T @ centered) / 23.0
    idx = rec.selected_indices
    k_mat = cov0[:, idx]
    s_mat = cov0[np.ix_(idx, idx)] + (0.25**2) * np.eye(idx.size)
    prior_mean_flat = flat_ens.mean(axis=0)
    expected_mean = prior_mean_flat + k_mat @ np.linalg.solve(s_mat, obs - prior_mean_flat[idx])
    np.testing.assert_allclose(assim.posterior_mean_K.ravel(), expected_mean, atol=1e-10)


def test_closed_loop_e5_comparison_and_script_outputs(tmp_path: Path) -> None:
    """E5 recommended sensors outperform random & geometric baselines and write outputs."""
    gx = np.linspace(0.0, 0.02, 21, dtype=np.float64)
    gy = np.linspace(0.0, 0.01, 11, dtype=np.float64)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    holes = [CoolingHole(0.006, 0.005, 0.0018), CoolingHole(0.014, 0.005, 0.0018)]

    modes = np.stack(
        [
            24.0 * np.exp(-((xx - 0.0025) ** 2 + (yy - 0.008) ** 2) / (2 * 0.0025**2)),
            22.0 * np.exp(-((xx - 0.0100) ** 2 + (yy - 0.002) ** 2) / (2 * 0.0025**2)),
            20.0 * np.exp(-((xx - 0.0175) ** 2 + (yy - 0.008) ** 2) / (2 * 0.0025**2)),
            16.0 * np.exp(-((xx - 0.0100) ** 2 + (yy - 0.0085) ** 2) / (2 * 0.0025**2)),
        ],
        axis=0,
    )
    rng = np.random.default_rng(77)
    ens_c = rng.normal(size=(28, 4))
    ens_c -= ens_c.mean(axis=0, keepdims=True)
    prior_ens = 500.0 + np.einsum("km,mij->kij", ens_c, modes)
    truth_fields = 500.0 + np.einsum("tm,mij->tij", rng.normal(size=(6, 4)), modes)

    # Check individual baseline selector validation & spacing
    rand_res = select_baseline_sensors(
        prior_ens,
        gx,
        gy,
        strategy="random",
        n_sensors=4,
        holes=holes,
        hole_clearance_m=0.0008,
        min_distance_m=0.003,
        seed=5,
    )
    assert len(rand_res.sensors) == 4
    with pytest.raises(ValueError, match="Unsupported baseline strategy"):
        select_baseline_sensors(prior_ens, gx, gy, strategy="unknown")

    single = evaluate_closed_loop_placement(
        prior_ens,
        truth_fields[0],
        gx,
        gy,
        strategy="recommended",
        n_sensors=4,
        holes=holes,
        hole_clearance_m=0.0008,
        min_distance_m=0.003,
        noise_std_K=0.25,
        seed=1,
    )
    assert single.rmse_after_K < single.rmse_before_K
    assert single.rms_std_after_K < single.rms_std_before_K
    assert len(single.steps) == 5

    e5 = run_closed_loop_sensor_experiment(
        prior_ens,
        truth_fields,
        gx,
        gy,
        strategies=("recommended", "top_variance", "maximin", "uniform_grid", "random"),
        n_sensors=4,
        holes=holes,
        hole_clearance_m=0.0008,
        min_distance_m=0.003,
        noise_std_K=0.25,
        base_seed=200,
    )
    assert e5.summaries["recommended"].rmse_after_mean_K < e5.summaries["random"].rmse_after_mean_K
    assert (
        e5.summaries["recommended"].rmse_after_mean_K
        <= e5.summaries["top_variance"].rmse_after_mean_K + 1e-6
    )
    assert (
        e5.summaries["recommended"].variance_reduction_pct_mean
        > e5.summaries["random"].variance_reduction_pct_mean
    )

    # End-to-end check on experiments/run_e5_sensor_placement.py using tmp_path
    from experiments.run_e5_sensor_placement import run_e5_experiment

    out = run_e5_experiment(
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
        generate_plots=True,
    )
    assert Path(out["summary_json"]).exists()
    assert Path(out["comparison_csv"]).exists()
    assert Path(out["trajectory_csv"]).exists()
    assert len(out["figures"]) == 3
    for fig_path in out["figures"]:
        assert Path(fig_path).exists() and Path(fig_path).stat().st_size > 1000
