"""Sensor CSV and JSON ingestion and validation aligned with ObservationBatch."""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.inference import ObservationBatch, ValidationError
from backend.physics import UNITS, MaterialProperties, ThermalConditions

REQUIRED_SENSOR_FIELDS: tuple[str, ...] = ("x_m", "y_m", "t_s", "temperature_K")
OPTIONAL_SENSOR_FIELDS: tuple[str, ...] = ("noise_std_K",)


def _parse_finite_float(value: Any, field_name: str, *, row_index: int | None = None) -> float:
    """Coerce a scalar input to a finite float, rejecting booleans and blanks."""
    location = f" at row {row_index}" if row_index is not None else ""
    if isinstance(value, bool):
        raise ValidationError(f"{field_name}{location} must be numeric, not boolean")
    if value is None:
        raise ValidationError(f"{field_name}{location} must not be null or empty")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValidationError(f"{field_name}{location} must not be blank")
        value = stripped
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field_name}{location} must be a valid number: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValidationError(f"{field_name}{location} must be finite, got {parsed!r}")
    return parsed


def _validate_noise_std(
    noise_std_K: float | Sequence[Any] | NDArray[np.float64] | None,
    count: int,
) -> float | NDArray[np.float64] | None:
    """Validate optional scalar or per-observation noise_std_K in Kelvin."""
    if noise_std_K is None:
        return None
    if isinstance(noise_std_K, (np.ndarray, list, tuple)):
        if len(noise_std_K) != count:
            raise ValidationError(
                f"noise_std_K length {len(noise_std_K)} must match observation count {count}"
            )
        arr = np.array(
            [_parse_finite_float(v, "noise_std_K", row_index=i) for i, v in enumerate(noise_std_K)],
            dtype=np.float64,
        )
        if np.any(arr < 0.0):
            raise ValidationError("noise_std_K values must be non-negative")
        return arr
    scalar = _parse_finite_float(noise_std_K, "noise_std_K")
    if scalar < 0.0:
        raise ValidationError("noise_std_K must be non-negative")
    return scalar


def _build_observation_batch(
    columns: Mapping[str, list[float]],
    conditions: ThermalConditions,
    *,
    known_material: MaterialProperties | None = None,
    noise_std_K: float | Sequence[Any] | NDArray[np.float64] | None = None,
) -> ObservationBatch:
    """Construct and validate an ObservationBatch from parsed SI column lists."""
    count = len(columns["x_m"])
    if count == 0:
        raise ValidationError("Sensor dataset must contain at least one observation")
    validated_noise = _validate_noise_std(noise_std_K, count)
    return ObservationBatch(
        x_m=np.asarray(columns["x_m"], dtype=np.float64),
        y_m=np.asarray(columns["y_m"], dtype=np.float64),
        t_s=np.asarray(columns["t_s"], dtype=np.float64),
        temperature_K=np.asarray(columns["temperature_K"], dtype=np.float64),
        conditions=conditions,
        known_material=known_material,
        noise_std_K=validated_noise,
    )


def _parse_record_sequence(
    records: Sequence[Any],
    conditions: ThermalConditions,
    *,
    known_material: MaterialProperties | None = None,
    noise_std_K: float | Sequence[Any] | NDArray[np.float64] | None = None,
) -> ObservationBatch:
    """Parse a sequence of record mappings into a validated ObservationBatch."""
    if not records:
        raise ValidationError("Sensor dataset must contain at least one observation")
    columns: dict[str, list[float]] = {name: [] for name in REQUIRED_SENSOR_FIELDS}
    row_noise: list[float] = []
    has_row_noise: bool | None = None

    for idx, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValidationError(f"Observation record at index {idx} must be a JSON object")
        missing = [field for field in REQUIRED_SENSOR_FIELDS if field not in record]
        if missing:
            raise ValidationError(
                f"Observation record at index {idx} is missing required fields: {missing}"
            )
        for field in REQUIRED_SENSOR_FIELDS:
            columns[field].append(_parse_finite_float(record[field], field, row_index=idx))

        record_has_noise = "noise_std_K" in record and record["noise_std_K"] is not None
        if has_row_noise is None:
            has_row_noise = record_has_noise
        elif has_row_noise != record_has_noise:
            raise ValidationError(
                "noise_std_K must either be provided for every record or omitted for all records"
            )
        if record_has_noise:
            row_noise.append(
                _parse_finite_float(record["noise_std_K"], "noise_std_K", row_index=idx)
            )

    if has_row_noise and noise_std_K is not None:
        raise ValidationError("Provide noise_std_K either per-record or at the top level, not both")
    effective_noise = row_noise if has_row_noise else noise_std_K
    return _build_observation_batch(
        columns,
        conditions,
        known_material=known_material,
        noise_std_K=effective_noise,
    )


def parse_sensor_csv(
    csv_text: str,
    conditions: ThermalConditions,
    *,
    known_material: MaterialProperties | None = None,
    noise_std_K: float | Sequence[Any] | NDArray[np.float64] | None = None,
) -> ObservationBatch:
    """Parse and validate sensor observations from CSV text into an ObservationBatch."""
    if not isinstance(csv_text, str):
        raise ValidationError("csv_text must be a string")
    cleaned = csv_text.lstrip("\ufeff")
    if not cleaned.strip():
        raise ValidationError("CSV sensor input is empty")

    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise ValidationError("CSV sensor input is missing a header row")

    normalized_headers = [
        name.strip() if isinstance(name, str) else "" for name in reader.fieldnames
    ]
    if any(not name for name in normalized_headers):
        raise ValidationError("CSV header contains an empty column name")
    if len(set(normalized_headers)) != len(normalized_headers):
        raise ValidationError("CSV header contains duplicate column names")
    reader.fieldnames = normalized_headers

    missing = [field for field in REQUIRED_SENSOR_FIELDS if field not in normalized_headers]
    if missing:
        raise ValidationError(f"CSV sensor input is missing required columns: {missing}")

    has_noise_col = "noise_std_K" in normalized_headers
    columns: dict[str, list[float]] = {name: [] for name in REQUIRED_SENSOR_FIELDS}
    col_noise: list[float] = []

    for row_idx, row in enumerate(reader, start=1):
        if None in row or any(val is None for val in row.values()):
            raise ValidationError(
                f"Malformed CSV row {row_idx}: column count does not match header"
            )
        for field in REQUIRED_SENSOR_FIELDS:
            columns[field].append(_parse_finite_float(row[field], field, row_index=row_idx))
        if has_noise_col:
            col_noise.append(
                _parse_finite_float(row["noise_std_K"], "noise_std_K", row_index=row_idx)
            )

    effective_noise = col_noise if has_noise_col else noise_std_K
    return _build_observation_batch(
        columns,
        conditions,
        known_material=known_material,
        noise_std_K=effective_noise,
    )


def parse_sensor_json(
    payload: str | bytes | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    conditions: ThermalConditions,
    *,
    known_material: MaterialProperties | None = None,
    noise_std_K: float | Sequence[Any] | NDArray[np.float64] | None = None,
) -> ObservationBatch:
    """Parse and validate sensor observations from JSON text or Python data."""
    parsed: Any = payload
    if isinstance(payload, (str, bytes, bytearray)):
        try:
            text = (
                payload.decode("utf-8-sig") if isinstance(payload, (bytes, bytearray)) else payload
            )
            parsed = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(f"Invalid JSON sensor payload: {exc}") from exc

    if isinstance(parsed, Sequence) and not isinstance(parsed, (str, bytes, bytearray)):
        return _parse_record_sequence(
            parsed,
            conditions,
            known_material=known_material,
            noise_std_K=noise_std_K,
        )

    if not isinstance(parsed, Mapping):
        raise ValidationError(
            "JSON sensor payload must be an object or a list of observation objects"
        )

    payload_noise = parsed["noise_std_K"] if parsed.get("noise_std_K") is not None else noise_std_K
    if "observations" in parsed:
        mixed_columns = [field for field in REQUIRED_SENSOR_FIELDS if field in parsed]
        if mixed_columns:
            raise ValidationError(
                "JSON sensor payload must use either 'observations' or columnar arrays, "
                f"not both (found: {mixed_columns})"
            )
        obs_list = parsed["observations"]
        if not isinstance(obs_list, Sequence) or isinstance(obs_list, (str, bytes, bytearray)):
            raise ValidationError("'observations' must be a list of observation objects")
        return _parse_record_sequence(
            obs_list,
            conditions,
            known_material=known_material,
            noise_std_K=payload_noise,
        )

    missing = [field for field in REQUIRED_SENSOR_FIELDS if field not in parsed]
    if missing:
        raise ValidationError(f"JSON sensor payload is missing required fields: {missing}")

    columns: dict[str, list[float]] = {}
    expected_len: int | None = None
    for field in REQUIRED_SENSOR_FIELDS:
        raw_col = parsed[field]
        if not isinstance(raw_col, Sequence) or isinstance(raw_col, (str, bytes, bytearray)):
            raise ValidationError(f"JSON field '{field}' must be a list of numbers")
        if len(raw_col) == 0:
            raise ValidationError(f"JSON field '{field}' must be non-empty")
        if expected_len is None:
            expected_len = len(raw_col)
        elif len(raw_col) != expected_len:
            raise ValidationError(
                f"JSON field '{field}' length {len(raw_col)} does not match {expected_len}"
            )
        columns[field] = [
            _parse_finite_float(val, field, row_index=i) for i, val in enumerate(raw_col)
        ]

    return _build_observation_batch(
        columns,
        conditions,
        known_material=known_material,
        noise_std_K=payload_noise,
    )


def load_sensor_csv(
    path: str | Path,
    conditions: ThermalConditions,
    *,
    known_material: MaterialProperties | None = None,
    noise_std_K: float | Sequence[Any] | NDArray[np.float64] | None = None,
) -> ObservationBatch:
    """Load and validate sensor observations from a CSV file into an ObservationBatch."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValidationError(f"Sensor CSV file not found: {file_path}")
    return parse_sensor_csv(
        file_path.read_text(encoding="utf-8-sig"),
        conditions,
        known_material=known_material,
        noise_std_K=noise_std_K,
    )


def load_sensor_json(
    path: str | Path,
    conditions: ThermalConditions,
    *,
    known_material: MaterialProperties | None = None,
    noise_std_K: float | Sequence[Any] | NDArray[np.float64] | None = None,
) -> ObservationBatch:
    """Load and validate sensor observations from a JSON file into an ObservationBatch."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValidationError(f"Sensor JSON file not found: {file_path}")
    return parse_sensor_json(
        file_path.read_text(encoding="utf-8-sig"),
        conditions,
        known_material=known_material,
        noise_std_K=noise_std_K,
    )


def summarize_observation_batch(batch: ObservationBatch) -> dict[str, Any]:
    """Return a JSON-serializable SI summary of a validated ObservationBatch."""
    observations: dict[str, list[float]] = {
        "x_m": batch.x_m.tolist(),
        "y_m": batch.y_m.tolist(),
        "t_s": batch.t_s.tolist(),
        "temperature_K": batch.temperature_K.tolist(),
    }
    units: dict[str, str] = {
        "x_m": UNITS["length"],
        "y_m": UNITS["length"],
        "t_s": UNITS["time"],
        "temperature_K": UNITS["temperature"],
    }
    has_noise_std = batch.noise_std_K is not None
    if batch.noise_std_K is not None:
        if isinstance(batch.noise_std_K, np.ndarray):
            observations["noise_std_K"] = batch.noise_std_K.tolist()
        else:
            observations["noise_std_K"] = [float(batch.noise_std_K)] * int(batch.temperature_K.size)
        units["noise_std_K"] = UNITS["temperature"]

    return {
        "observation_count": int(batch.temperature_K.size),
        "summary": {
            "observation_count": int(batch.temperature_K.size),
            "x_range_m": [float(np.min(batch.x_m)), float(np.max(batch.x_m))],
            "y_range_m": [float(np.min(batch.y_m)), float(np.max(batch.y_m))],
            "t_range_s": [float(np.min(batch.t_s)), float(np.max(batch.t_s))],
            "temperature_range_K": [
                float(np.min(batch.temperature_K)),
                float(np.max(batch.temperature_K)),
            ],
            "has_noise_std": has_noise_std,
        },
        "observations": observations,
        "units": units,
    }
