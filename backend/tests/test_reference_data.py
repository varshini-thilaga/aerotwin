"""Tests for Day 6 Reference Dataset v1 pipeline and CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from backend.data import (
    REFERENCE_DATASET_SCHEMA_VERSION,
    ReferenceDatasetConfig,
    build_default_reference_suite,
    generate_reference_dataset,
    generate_reference_suite,
    load_reference_dataset,
)
from backend.inference import ConfigurationError, ValidationError
from backend.physics import MaterialProperties, ThermalConditions
from data_gen.generate_reference import main as cli_main


def test_reference_dataset_generation_reproducibility_and_metadata(tmp_path: Path) -> None:
    """Verify Reference Dataset v1 saves [nt, nn] float64 arrays, hashes, and manifest."""
    cond = ThermalConditions(h_scale=1.2)
    mat = MaterialProperties(k_W_per_mK=24.0)
    cfg = ReferenceDatasetConfig(
        case_name="unit_fixture",
        geometry_kind="synthetic_holed",
        h_target_m=0.0014,
        dt_s=0.5,
        t_max_s=10.0,
        seed=123,
        material=mat,
        conditions=cond,
    )
    res1 = generate_reference_dataset(cfg, output_dir=tmp_path / "run1")
    res2 = generate_reference_dataset(cfg, output_dir=tmp_path / "run2")

    assert res1.config_hash == res2.config_hash
    assert res1.npz_path.exists() and res1.manifest_path.exists()

    loaded = load_reference_dataset(res1.npz_path)
    assert loaded["schema_version"] == REFERENCE_DATASET_SCHEMA_VERSION
    assert loaded["is_numerical_reference"] is True
    assert loaded["temperature_K"].shape == res1.temperature_shape
    assert loaded["temperature_K"].dtype == np.float64
    assert loaded["t_s"].shape == (res1.n_frames,)
    assert loaded["nodes"].shape == (res1.n_nodes, 2)
    assert loaded["material"]["k_W_per_mK"] == pytest.approx(24.0)
    assert loaded["conditions"]["h_scale"] == pytest.approx(1.2)
    assert loaded["config_hash"] == res1.config_hash

    manifest = json.loads(res1.manifest_path.read_text(encoding="utf-8"))
    assert manifest["is_experimental_turbine_data"] is False
    assert manifest["is_numerical_reference"] is True
    assert manifest["config_hash"] == res1.config_hash

    # Changing operating parameter updates config_hash
    cfg_diff = ReferenceDatasetConfig(
        case_name="unit_fixture",
        geometry_kind="synthetic_holed",
        h_target_m=0.0014,
        dt_s=0.5,
        t_max_s=10.0,
        seed=123,
        material=mat,
        conditions=ThermalConditions(h_scale=1.5),
    )
    res_diff = generate_reference_dataset(cfg_diff, output_dir=tmp_path / "run3")
    assert res_diff.config_hash != res1.config_hash


def test_reference_dataset_cli_and_invalid_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify data_gen.generate_reference CLI and validation errors on bad configs."""
    out_dir = tmp_path / "cli_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data_gen.generate_reference",
            "--case-name",
            "cli_smoke",
            "--geometry",
            "rectangular",
            "--dt",
            "1.0",
            "--t-max",
            "5.0",
            "--h-scale",
            "1.1",
            "--out-dir",
            str(out_dir),
        ],
    )
    cli_main()
    npz_file = out_dir / "reference_cli_smoke_v1.npz"
    loaded = load_reference_dataset(npz_file)
    assert loaded["temperature_K"].shape[0] == 6
    assert loaded["conditions"]["h_scale"] == pytest.approx(1.1)

    with pytest.raises(ConfigurationError):
        ReferenceDatasetConfig(geometry_kind="blade_npz", mesh_npz_path=None)

    with pytest.raises(ValidationError):
        ReferenceDatasetConfig(case_name="bad/name")

    with pytest.raises(ValidationError):
        load_reference_dataset(tmp_path / "does_not_exist.npz")


def test_multi_condition_reference_suite_generation(tmp_path: Path) -> None:
    """Verify multi-condition Reference Dataset v1 suite produces distinct hashes & manifests."""
    configs = build_default_reference_suite(
        ThermalConditions(),
        MaterialProperties(),
        geometry_kind="synthetic_holed",
        h_target_m=0.0016,
        dt_s=1.0,
        t_max_s=5.0,
        seed=42,
    )
    results, suite_manifest_path = generate_reference_suite(configs, output_dir=tmp_path / "suite")
    assert len(results) == 5
    hashes = {r.config_hash for r in results}
    assert len(hashes) == 5
    suite_json = json.loads(suite_manifest_path.read_text(encoding="utf-8"))
    assert suite_json["n_cases"] == 5
    assert suite_json["is_experimental_turbine_data"] is False
    assert suite_json["is_numerical_reference"] is True
