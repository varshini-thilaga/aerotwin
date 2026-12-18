"""Tests for Day 7 sparse sensor sampling, Gaussian noise, and leak-free splits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from backend.data import (
    SensorLayout,
    SpatialBlockHoldout,
    create_spatiotemporal_splits,
    generate_reference_dataset,
    load_reference_dataset,
    load_sensor_observations,
    sample_sensor_observations,
)
from backend.data.generate_reference import ReferenceDatasetConfig
from backend.inference import ConfigurationError, ObservationBatch, ValidationError
from backend.physics import MaterialProperties, ThermalConditions
from data_gen.sensors import main as sensors_cli_main


def test_sparse_sensor_layouts_reproducibility_and_noise_stats(tmp_path: Path) -> None:
    """Verify sparse sensor sampling, Gaussian noise statistics, and seed reproducibility."""
    cond = ThermalConditions()
    mat = MaterialProperties()
    cfg = ReferenceDatasetConfig(
        case_name="sensor_test",
        geometry_kind="synthetic_holed",
        h_target_m=0.0012,
        dt_s=0.25,
        t_max_s=10.0,
        seed=7,
        material=mat,
        conditions=cond,
    )
    ref_res = generate_reference_dataset(cfg, output_dir=tmp_path / "ref")
    ref_data = load_reference_dataset(ref_res.npz_path)

    for strategy in ("interior_uniform", "random_interior", "outer_and_interior"):
        layout = SensorLayout(strategy=strategy, n_sensors=12, seed=42)
        obs_a = sample_sensor_observations(
            ref_data, layout, noise_std_K=2.5, time_stride=1, seed=99
        )
        obs_b = sample_sensor_observations(
            ref_data, layout, noise_std_K=2.5, time_stride=1, seed=99
        )
        obs_c = sample_sensor_observations(
            ref_data, layout, noise_std_K=2.5, time_stride=1, seed=100
        )
        assert obs_a.clean_temperature_K.shape == (ref_res.n_frames, 12)
        assert obs_a.noisy_temperature_K.shape == (ref_res.n_frames, 12)
        np.testing.assert_allclose(obs_a.noisy_temperature_K, obs_b.noisy_temperature_K)
        assert not np.allclose(obs_a.noisy_temperature_K, obs_c.noisy_temperature_K)

        # Empirical noise mean ~ 0 and std ~ 2.5 K across 41*12 = 492 samples
        assert abs(obs_a.empirical_noise_mean_K) < 0.6
        assert 1.8 < obs_a.empirical_noise_std_K < 3.2

    # Explicit layout + M1 ObservationBatch + save/load round-trip
    exp_layout = SensorLayout(
        strategy="explicit",
        x_m=(0.005, 0.020, 0.035),
        y_m=(0.003, 0.008, 0.012),
    )
    obs_exp = sample_sensor_observations(
        ref_res.npz_path, exp_layout, noise_std_K=0.0, time_stride=2, seed=42
    )
    assert obs_exp.empirical_noise_std_K == 0.0
    np.testing.assert_allclose(obs_exp.clean_temperature_K, obs_exp.noisy_temperature_K)
    batch = obs_exp.to_observation_batch(cond, known_material=mat)
    assert isinstance(batch, ObservationBatch)
    assert batch.temperature_K.size == obs_exp.n_times * 3

    saved = obs_exp.save_npz(tmp_path / "sensors.npz")
    loaded = load_sensor_observations(saved)
    assert loaded["is_synthetic_sensor_observations"] is True
    assert loaded["reference_config_hash"] == ref_res.config_hash


def test_sensor_cli_and_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify data_gen.sensors CLI and invalid layout/coordinate rejection."""
    ref_res = generate_reference_dataset(
        ReferenceDatasetConfig(
            case_name="cli_ref",
            geometry_kind="rectangular",
            rect_nx=11,
            rect_ny=6,
            dt_s=1.0,
            t_max_s=5.0,
        ),
        output_dir=tmp_path / "ref",
    )
    out_sensors = tmp_path / "cli_sensors.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data_gen.sensors",
            "--reference",
            str(ref_res.npz_path),
            "--n-sensors",
            "8",
            "--noise-std",
            "1.5",
            "--time-stride",
            "1",
            "--seed",
            "11",
            "--out",
            str(out_sensors),
        ],
    )
    sensors_cli_main()
    loaded = load_sensor_observations(out_sensors)
    assert loaded["noisy_temperature_K"].shape == (6, 8)

    with pytest.raises(ConfigurationError):
        SensorLayout(strategy="bad_strategy")

    with pytest.raises(ValidationError):
        SensorLayout(strategy="interior_uniform", n_sensors=0)

    with pytest.raises(ValidationError):
        SensorLayout(strategy="explicit", x_m=(0.01,), y_m=(np.nan,))

    # Coordinate outside rectangular [0, 0.02] x [0, 0.01]
    bad_layout = SensorLayout(strategy="explicit", x_m=(0.05,), y_m=(0.005,))
    with pytest.raises(ValidationError):
        sample_sensor_observations(ref_res.npz_path, bad_layout)

    with pytest.raises(ValidationError):
        sample_sensor_observations(ref_res.npz_path, SensorLayout(n_sensors=4), noise_std_K=-1.0)


def test_spatiotemporal_splits_no_overlap_and_training_only_norm(tmp_path: Path) -> None:
    """Verify spatial/temporal splits are disjoint and normalization ignores holdout/extrap."""
    ref_res = generate_reference_dataset(
        ReferenceDatasetConfig(
            case_name="split_test",
            geometry_kind="rectangular",
            rect_nx=15,
            rect_ny=9,
            dt_s=0.5,
            t_max_s=20.0,
        ),
        output_dir=tmp_path / "ref",
    )
    ref_data = load_reference_dataset(ref_res.npz_path)

    split = create_spatiotemporal_splits(
        ref_data["nodes"],
        ref_data["t_s"],
        ref_data["temperature_K"],
        holdout_block=SpatialBlockHoldout(0.010, 0.016, 0.002, 0.006),
        t_interp_max_s=15.0,
        seed=42,
    )
    split.validate_no_overlap()
    assert np.all(ref_data["t_s"][split.test_time_extrap_mask] > 15.0)
    assert np.all(ref_data["t_s"][split.test_time_interp_mask] <= 15.0)
    assert np.all(ref_data["t_s"][split.val_time_interp_mask] <= 15.0)
    assert split.train_time_mask[0]

    # Perturbing held-out/extrapolated data must NOT alter training-only normalization stats
    T_corrupted = ref_data["temperature_K"].copy()
    T_corrupted[split.test_time_extrap_mask, :] = 9999.0
    T_corrupted[:, split.spatial_holdout_node_mask] = 9999.0
    split2 = create_spatiotemporal_splits(
        ref_data["nodes"],
        ref_data["t_s"],
        T_corrupted,
        holdout_block=SpatialBlockHoldout(0.010, 0.016, 0.002, 0.006),
        t_interp_max_s=15.0,
        seed=42,
    )
    assert split.normalization == split2.normalization

    manifest_file = tmp_path / "splits.json"
    split.save_json(manifest_file)
    assert manifest_file.exists()
