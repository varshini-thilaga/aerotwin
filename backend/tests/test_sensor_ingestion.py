"""Unit tests for sensor CSV and JSON ingestion and ObservationBatch validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.app.sensor_ingestion import (
    load_sensor_csv,
    load_sensor_json,
    parse_sensor_csv,
    parse_sensor_json,
    summarize_observation_batch,
)
from backend.inference import ObservationBatch, ValidationError
from backend.physics import UNITS, MaterialProperties, ReferenceScales, ThermalConditions

pytest_plugins = ["backend.tests.fixtures.interface_fixtures"]


def test_parse_and_load_valid_sensor_csv(
    tmp_path: Path,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify valid CSV text and files (including UTF-8 BOM) build ObservationBatch."""
    conditions, material, _ = default_problem
    csv_text = (
        "\ufeffx_m, y_m, t_s, temperature_K, noise_std_K\n"
        "0.005, 0.002, 2.0, 315.5, 0.5\n"
        "0.010, 0.005, 10.0, 450.0, 1.0\n"
    )
    batch = parse_sensor_csv(csv_text, conditions, known_material=material)
    assert isinstance(batch, ObservationBatch)
    assert batch.known_material == material
    np.testing.assert_allclose(batch.x_m, [0.005, 0.010])
    np.testing.assert_allclose(batch.temperature_K, [315.5, 450.0])
    assert isinstance(batch.noise_std_K, np.ndarray)
    np.testing.assert_allclose(batch.noise_std_K, [0.5, 1.0])

    csv_path = tmp_path / "sensors.csv"
    csv_path.write_text(csv_text, encoding="utf-8")
    loaded = load_sensor_csv(csv_path, conditions)
    np.testing.assert_allclose(loaded.y_m, [0.002, 0.005])

    summary = summarize_observation_batch(batch)
    assert summary["observation_count"] == 2
    assert summary["summary"]["has_noise_std"] is True
    assert summary["units"]["temperature_K"] == UNITS["temperature"]


def test_parse_and_load_valid_sensor_json_layouts(
    tmp_path: Path,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify record-list, wrapped observations, and columnar JSON inputs all validate cleanly."""
    conditions, material, _ = default_problem

    records = [
        {"x_m": 0.004, "y_m": 0.002, "t_s": 1.0, "temperature_K": 310.0},
        {"x_m": 0.016, "y_m": 0.008, "t_s": 15.0, "temperature_K": 620.0},
    ]
    batch_records = parse_sensor_json(records, conditions, noise_std_K=1.5)
    assert batch_records.noise_std_K == pytest.approx(1.5)
    np.testing.assert_allclose(batch_records.t_s, [1.0, 15.0])

    columnar_json = json.dumps(
        {
            "x_m": [0.004, 0.016],
            "y_m": [0.002, 0.008],
            "t_s": [1.0, 15.0],
            "temperature_K": [310.0, 620.0],
            "noise_std_K": [0.8, 1.2],
        }
    )
    json_path = tmp_path / "sensors.json"
    json_path.write_text(columnar_json, encoding="utf-8")
    batch_col = load_sensor_json(json_path, conditions, known_material=material)
    assert batch_col.known_material == material
    assert isinstance(batch_col.noise_std_K, np.ndarray)
    np.testing.assert_allclose(batch_col.noise_std_K, [0.8, 1.2])

    wrapped = {"observations": records}
    batch_wrapped = parse_sensor_json(wrapped, conditions)
    assert batch_wrapped.noise_std_K is None


@pytest.mark.parametrize(
    "bad_csv",
    [
        "",
        "   \n  ",
        "x_m,y_m,t_s\n0.01,0.005,1.0\n",
        "x_m,y_m,t_s,temperature_K\n",
        "x_m,x_m,t_s,temperature_K\n0.01,0.005,1.0,300.0\n",
        "x_m,y_m,t_s,temperature_K\n0.01,0.005,1.0\n",
        "x_m,y_m,t_s,temperature_K\n0.01,0.005,1.0,300.0,99.0\n",
        "x_m,y_m,t_s,temperature_K\n0.01, ,1.0,300.0\n",
        "x_m,y_m,t_s,temperature_K\n0.01,0.005,abc,300.0\n",
        "x_m,y_m,t_s,temperature_K\n0.01,0.005,1.0,nan\n",
        "x_m,y_m,t_s,temperature_K\n0.01,0.005,1.0,inf\n",
        "x_m,y_m,t_s,temperature_K\n0.05,0.005,1.0,300.0\n",
        "x_m,y_m,t_s,temperature_K\n0.01,0.005,1.0,-10.0\n",
        "x_m,y_m,t_s,temperature_K\n0.01,0.005,1.0,0.0\n",
        "x_m,y_m,t_s,temperature_K,noise_std_K\n0.01,0.005,1.0,300.0,-0.1\n",
    ],
)
def test_parse_sensor_csv_rejects_invalid_inputs(
    bad_csv: str,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify malformed, missing, non-finite, out-of-domain, and non-positive CSV inputs fail."""
    conditions, _, _ = default_problem
    with pytest.raises(ValidationError):
        parse_sensor_csv(bad_csv, conditions)


@pytest.mark.parametrize(
    "bad_json",
    [
        "{not valid json",
        [],
        {},
        {"x_m": [0.01], "y_m": [0.005], "t_s": [1.0]},
        {"x_m": [0.01, 0.02], "y_m": [0.005], "t_s": [1.0, 2.0], "temperature_K": [300.0, 310.0]},
        {"x_m": [], "y_m": [], "t_s": [], "temperature_K": []},
        [{"x_m": True, "y_m": 0.005, "t_s": 1.0, "temperature_K": 300.0}],
        [{"x_m": 0.01, "y_m": 0.005, "t_s": 1.0, "temperature_K": 0.0}],
        [{"x_m": 0.01, "y_m": 0.005, "t_s": 99.0, "temperature_K": 300.0}],
        [
            {"x_m": 0.01, "y_m": 0.005, "t_s": 1.0, "temperature_K": 300.0, "noise_std_K": 0.5},
            {"x_m": 0.01, "y_m": 0.005, "t_s": 2.0, "temperature_K": 310.0},
        ],
        {
            "x_m": [0.01, 0.02],
            "y_m": [0.005, 0.005],
            "t_s": [1.0, 2.0],
            "temperature_K": [300.0, 310.0],
            "noise_std_K": [0.5],
        },
        {"observations": "not-a-list"},
        {
            "observations": [{"x_m": 0.01, "y_m": 0.005, "t_s": 1.0, "temperature_K": 300.0}],
            "x_m": [0.01],
        },
        {
            "observations": [
                {
                    "x_m": 0.01,
                    "y_m": 0.005,
                    "t_s": 1.0,
                    "temperature_K": 300.0,
                    "noise_std_K": 0.5,
                }
            ],
            "noise_std_K": 1.0,
        },
        b"\xff\xfe",
        123,
    ],
)
def test_parse_sensor_json_rejects_invalid_inputs(
    bad_json: Any,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify invalid JSON syntax, shapes, booleans, ranges, and mismatched noise fail."""
    conditions, _, _ = default_problem
    with pytest.raises(ValidationError):
        parse_sensor_json(bad_json, conditions)


def test_parse_sensor_rejects_invalid_noise_and_non_string_csv(
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify invalid scalar/array noise_std_K arguments and non-string CSV inputs fail."""
    conditions, _, _ = default_problem
    with pytest.raises(ValidationError):
        parse_sensor_csv(123, conditions)  # type: ignore[arg-type]

    valid_records = [{"x_m": 0.01, "y_m": 0.005, "t_s": 1.0, "temperature_K": 300.0}]
    for bad_noise in (-0.5, float("nan"), True, [0.5, 0.5]):
        with pytest.raises(ValidationError):
            parse_sensor_json(valid_records, conditions, noise_std_K=bad_noise)


def test_load_missing_sensor_files_raise_validation_error(
    tmp_path: Path,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify missing CSV/JSON sensor files raise ValidationError cleanly."""
    conditions, _, _ = default_problem
    with pytest.raises(ValidationError):
        load_sensor_csv(tmp_path / "missing.csv", conditions)
    with pytest.raises(ValidationError):
        load_sensor_json(tmp_path / "missing.json", conditions)
