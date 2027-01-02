"""API integration and validation tests for the AeroTwin FastAPI backend."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.database import create_db_engine, create_session_factory, init_db
from backend.app.dependencies import ScientificRuntime, get_db_session, get_scientific_runtime
from backend.app.main import app, create_app
from backend.app.schemas import (
    ErrorResponse,
    FieldPredictionResponse,
    ParameterEstimateResponse,
    PointPredictionResponse,
    PredictionRunDeleteResponse,
    PredictionRunListResponse,
    PredictionRunSummaryResponse,
    ReliabilityAssessmentResponse,
    SensorBatchDeleteResponse,
    SensorBatchListResponse,
    SensorIngestionResponse,
    ThermalAnalysisResponse,
)
from backend.inference import (
    EXPORT_FORMAT_VERSION,
    INTERFACE_SCHEMA_VERSION,
    ConfigurationError,
    FieldGridSpec,
    SchemaVersionError,
    ThermalThresholds,
    load_temperature_field_json,
)
from backend.physics import UNITS, MaterialProperties

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_api_database(tmp_path: Path) -> Iterator[None]:
    """Use an isolated temporary SQLite database for every API test."""
    db_path = tmp_path / "api_test.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)

    def _override_db() -> Iterator[Any]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db_session] = _override_db
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_db_session, None)
        engine.dispose()


def test_health_endpoint() -> None:
    """Verify GET /health returns active dummy engine metadata and schema versions."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["is_dummy"] is True
    assert body["model_name"] == "aerotwin_dummy_surrogate"
    assert body["schema_version"] == INTERFACE_SCHEMA_VERSION
    assert body["export_format_version"] == EXPORT_FORMAT_VERSION


def test_openapi_schema_exposes_routes() -> None:
    """Verify FastAPI OpenAPI contract documents health and field prediction endpoints."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    assert "/health" in spec["paths"]
    assert "/api/v1/predict" in spec["paths"]
    assert "/api/v1/predict/field" in spec["paths"]
    assert "/api/v1/analyze/thermal" in spec["paths"]
    assert "/api/v1/reliability/assess" in spec["paths"]
    assert "/api/v1/sensors/ingest/csv" in spec["paths"]
    assert "/api/v1/sensors/ingest/json" in spec["paths"]
    assert "/api/v1/sensors/batches" in spec["paths"]
    assert "/api/v1/sensors/batches/{batch_id}" in spec["paths"]
    assert "get" in spec["paths"]["/api/v1/sensors/batches/{batch_id}"]
    assert "delete" in spec["paths"]["/api/v1/sensors/batches/{batch_id}"]
    assert "/api/v1/sensors/batches/{batch_id}/estimate" in spec["paths"]
    assert "post" in spec["paths"]["/api/v1/sensors/batches/{batch_id}/estimate"]
    assert "/api/v1/runs" in spec["paths"]
    assert "/api/v1/runs/{run_id}" in spec["paths"]
    assert "get" in spec["paths"]["/api/v1/runs/{run_id}"]
    assert "delete" in spec["paths"]["/api/v1/runs/{run_id}"]


def test_predict_field_matches_dummy_engine() -> None:
    """Verify POST /api/v1/predict/field returns versioned (Nt, Ny, Nx) SI arrays."""
    payload = {
        "x_m": [0.0, 0.005, 0.01, 0.015, 0.02],
        "y_m": [0.0, 0.003, 0.006, 0.01],
        "t_s": [0.0, 10.0, 20.0],
        "return_gradients": True,
        "return_spread": True,
    }
    response = client.post("/api/v1/predict/field", json=payload)
    assert response.status_code == 200
    body = response.json()

    assert body["export_format_version"] == EXPORT_FORMAT_VERSION
    assert body["schema_version"] == INTERFACE_SCHEMA_VERSION
    assert body["layout"] == "Nt_Ny_Nx"
    assert body["shape"] == [3, 4, 5]
    assert body["axes"]["x_m"] == payload["x_m"]
    assert body["axes"]["y_m"] == payload["y_m"]
    assert body["axes"]["t_s"] == payload["t_s"]
    assert body["units"]["temperature_K"] == UNITS["temperature"]
    assert body["units"]["dT_dx_K_per_m"] == UNITS["temperature_gradient"]
    assert body["metadata"]["is_dummy"] is True

    fields = body["fields"]
    assert set(fields.keys()) == {
        "temperature_K",
        "dT_dx_K_per_m",
        "dT_dy_K_per_m",
        "dT_dt_K_per_s",
        "ensemble_spread_K",
    }

    runtime = get_scientific_runtime()
    grid = FieldGridSpec(
        x_m=np.asarray(payload["x_m"], dtype=np.float64),
        y_m=np.asarray(payload["y_m"], dtype=np.float64),
        t_s=np.asarray(payload["t_s"], dtype=np.float64),
        domain=runtime.conditions.domain,
    )
    expected = runtime.engine.predict_field(
        grid,
        runtime.conditions,
        runtime.material,
        return_gradients=True,
        return_spread=True,
    )
    np.testing.assert_allclose(fields["temperature_K"], expected.temperature_K)
    assert expected.dT_dx_K_per_m is not None
    np.testing.assert_allclose(fields["dT_dx_K_per_m"], expected.dT_dx_K_per_m)
    assert expected.ensemble_spread_K is not None
    np.testing.assert_allclose(fields["ensemble_spread_K"], expected.ensemble_spread_K)


def test_predict_field_without_optional_outputs_and_with_material_override() -> None:
    """Verify optional gradient/spread omission and valid material property override."""
    payload = {
        "x_m": [0.0, 0.01, 0.02],
        "y_m": [0.0, 0.005, 0.01],
        "t_s": [0.0, 10.0, 20.0],
        "return_gradients": False,
        "return_spread": False,
        "material": {
            "k_W_per_mK": 25.0,
            "rho_kg_per_m3": 8000.0,
            "cp_J_per_kgK": 520.0,
        },
    }
    response = client.post("/api/v1/predict/field", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["shape"] == [3, 3, 3]
    assert set(body["fields"].keys()) == {"temperature_K"}


def test_predict_field_rejects_out_of_domain_coordinates() -> None:
    """Verify domain bounds violations from FieldGridSpec return HTTP 422."""
    payload = {
        "x_m": [0.0, 0.05],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
    }
    response = client.post("/api/v1/predict/field", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error_type"] == "ValidationError"
    assert "x_m" in body["detail"]


def test_predict_field_rejects_negative_coordinates() -> None:
    """Verify negative coordinates outside [0, Lx] return HTTP 422."""
    payload = {
        "x_m": [-0.005, 0.01],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
    }
    response = client.post("/api/v1/predict/field", json=payload)
    assert response.status_code == 422
    assert response.json()["error_type"] == "ValidationError"


def test_predict_field_rejects_invalid_axes_material_and_extra_fields() -> None:
    """Verify Pydantic validation failures conform to ErrorResponse with HTTP 422."""
    invalid_payloads: list[dict[str, Any]] = [
        {
            "x_m": [0.01, 0.01],
            "y_m": [0.0, 0.01],
            "t_s": [0.0, 20.0],
        },
        {
            "x_m": [0.01],
            "y_m": [0.0, 0.01],
            "t_s": [0.0, 20.0],
        },
        {
            "x_m": [False, True],
            "y_m": [0.0, 0.01],
            "t_s": [0.0, 20.0],
        },
        {
            "x_m": [0.0, 0.02],
            "y_m": [0.0, 0.01],
            "t_s": [0.0, 20.0],
            "material": {
                "k_W_per_mK": -5.0,
                "rho_kg_per_m3": 8200.0,
                "cp_J_per_kgK": 500.0,
            },
        },
        {
            "x_m": [0.0, 0.02],
            "y_m": [0.0, 0.01],
            "t_s": [0.0, 20.0],
            "material": {
                "k_W_per_mK": True,
                "rho_kg_per_m3": 8200.0,
                "cp_J_per_kgK": 500.0,
            },
        },
        {
            "x_m": [0.0, 0.02],
            "y_m": [0.0, 0.01],
            "t_s": [0.0, 20.0],
            "unexpected": 123,
        },
    ]
    for bad_payload in invalid_payloads:
        response = client.post("/api/v1/predict/field", json=bad_payload)
        assert response.status_code == 422
        err = ErrorResponse.model_validate(response.json())
        assert err.error_type == "RequestValidationError"
        assert err.detail


@pytest.mark.parametrize(
    ("axis_key", "bad_values"),
    [
        ("y_m", [0.0, 0.05]),
        ("t_s", [0.0, 25.0]),
    ],
)
def test_predict_field_rejects_out_of_domain_y_and_t_axes(
    axis_key: str,
    bad_values: list[float],
) -> None:
    """Verify domain upper-bound checks on y_m and t_s return ErrorResponse 422."""
    payload: dict[str, Any] = {
        "x_m": [0.0, 0.02],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
    }
    payload[axis_key] = bad_values
    response = client.post("/api/v1/predict/field", json=payload)
    assert response.status_code == 422
    err = ErrorResponse.model_validate(response.json())
    assert err.error_type == "ValidationError"
    assert axis_key in err.detail


def test_predict_field_response_round_trips_through_schema_and_serializer(tmp_path: Path) -> None:
    """Verify API JSON payload validates against FieldPredictionResponse and scientific loader."""
    payload = {
        "x_m": [0.0, 0.01, 0.02],
        "y_m": [0.0, 0.005, 0.01],
        "t_s": [0.0, 10.0, 20.0],
        "return_gradients": True,
        "return_spread": False,
    }
    response = client.post("/api/v1/predict/field", json=payload)
    assert response.status_code == 200
    parsed = FieldPredictionResponse.model_validate(response.json())
    assert parsed.layout == "Nt_Ny_Nx"
    assert parsed.fields.ensemble_spread_K is None

    out_file = tmp_path / "api_field.json"
    out_file.write_text(json.dumps(response.json()), encoding="utf-8")
    loaded = load_temperature_field_json(out_file)
    assert loaded.temperature_K.shape == (3, 3, 3)
    assert loaded.ensemble_spread_K is None


def test_error_handlers_for_configuration_and_schema_errors() -> None:
    """Verify ConfigurationError (500) and SchemaVersionError (400) map to ErrorResponse."""
    isolated_app = create_app()
    isolated_app.dependency_overrides[get_db_session] = app.dependency_overrides[get_db_session]

    def _raise_config_error() -> ScientificRuntime:
        raise ConfigurationError("Broken thermal configuration")

    isolated_app.dependency_overrides[get_scientific_runtime] = _raise_config_error
    isolated_client = TestClient(isolated_app)
    res_cfg = isolated_client.get("/health")
    assert res_cfg.status_code == 500
    err_cfg = ErrorResponse.model_validate(res_cfg.json())
    assert err_cfg.error_type == "ConfigurationError"
    assert "Broken thermal configuration" in err_cfg.detail

    base_runtime = get_scientific_runtime()

    class _BadVersionEngine:
        def predict_field(self, *_args: Any, **_kwargs: Any) -> Any:
            raise SchemaVersionError("Incompatible schema 2.0.0")

    bad_runtime = ScientificRuntime(
        engine=_BadVersionEngine(),  # type: ignore[arg-type]
        metadata=base_runtime.metadata,
        conditions=base_runtime.conditions,
        material=base_runtime.material,
        reference_scales=base_runtime.reference_scales,
    )
    isolated_app.dependency_overrides[get_scientific_runtime] = lambda: bad_runtime
    res_schema = isolated_client.post(
        "/api/v1/predict/field",
        json={"x_m": [0.0, 0.02], "y_m": [0.0, 0.01], "t_s": [0.0, 20.0]},
    )
    assert res_schema.status_code == 400
    err_schema = ErrorResponse.model_validate(res_schema.json())
    assert err_schema.error_type == "SchemaVersionError"
    assert "Incompatible schema 2.0.0" in err_schema.detail


def test_sensor_ingest_csv_endpoint_valid_and_invalid() -> None:
    """Verify POST /api/v1/sensors/ingest/csv validates CSV sensor observations."""
    csv_payload = {
        "csv_content": (
            "x_m,y_m,t_s,temperature_K,noise_std_K\n"
            "0.005,0.002,2.0,320.0,0.5\n"
            "0.015,0.008,12.0,580.0,0.5\n"
        )
    }
    response = client.post("/api/v1/sensors/ingest/csv", json=csv_payload)
    assert response.status_code == 200
    parsed = SensorIngestionResponse.model_validate(response.json())
    assert parsed.source_format == "csv"
    assert parsed.observation_count == 2
    assert parsed.summary.has_noise_std is True
    assert parsed.summary.temperature_range_K == [320.0, 580.0]
    assert parsed.units["temperature_K"] == UNITS["temperature"]

    bad_csv = {
        "csv_content": "x_m,y_m,t_s,temperature_K\n0.05,0.002,2.0,320.0\n",
    }
    bad_res = client.post("/api/v1/sensors/ingest/csv", json=bad_csv)
    assert bad_res.status_code == 422
    err = ErrorResponse.model_validate(bad_res.json())
    assert err.error_type == "ValidationError"


def test_sensor_ingest_json_endpoint_valid_and_invalid() -> None:
    """Verify POST /api/v1/sensors/ingest/json handles valid and invalid JSON payloads."""
    record_payload = {
        "observations": [
            {"x_m": 0.004, "y_m": 0.002, "t_s": 4.0, "temperature_K": 350.0},
            {"x_m": 0.012, "y_m": 0.006, "t_s": 16.0, "temperature_K": 710.0},
        ],
        "noise_std_K": 1.0,
    }
    res_records = client.post("/api/v1/sensors/ingest/json", json=record_payload)
    assert res_records.status_code == 200
    parsed = SensorIngestionResponse.model_validate(res_records.json())
    assert parsed.source_format == "json"
    assert parsed.observation_count == 2
    assert parsed.observations["noise_std_K"] == [1.0, 1.0]

    columnar_payload = {
        "x_m": [0.004, 0.012],
        "y_m": [0.002, 0.006],
        "t_s": [4.0, 16.0],
        "temperature_K": [350.0, 710.0],
    }
    res_col = client.post("/api/v1/sensors/ingest/json", json=columnar_payload)
    assert res_col.status_code == 200
    assert SensorIngestionResponse.model_validate(res_col.json()).summary.has_noise_std is False

    bad_mixed = {
        "observations": [{"x_m": 0.004, "y_m": 0.002, "t_s": 4.0, "temperature_K": 350.0}],
        "x_m": [0.004],
    }
    res_mixed = client.post("/api/v1/sensors/ingest/json", json=bad_mixed)
    assert res_mixed.status_code == 422
    assert ErrorResponse.model_validate(res_mixed.json()).error_type == "RequestValidationError"

    bad_temp = {
        "x_m": [0.004],
        "y_m": [0.002],
        "t_s": [4.0],
        "temperature_K": [-10.0],
    }
    res_temp = client.post("/api/v1/sensors/ingest/json", json=bad_temp)
    assert res_temp.status_code == 422
    assert ErrorResponse.model_validate(res_temp.json()).error_type == "ValidationError"


def test_sensor_ingest_csv_fallback_noise_and_validation_errors() -> None:
    """Verify CSV ingestion supports fallback noise_std_K and rejects malformed payloads."""
    fallback_res = client.post(
        "/api/v1/sensors/ingest/csv",
        json={
            "csv_content": (
                "x_m,y_m,t_s,temperature_K\n0.005,0.002,2.0,320.0\n0.015,0.008,12.0,580.0\n"
            ),
            "noise_std_K": 0.75,
            "material": {"k_W_per_mK": 22.0, "rho_kg_per_m3": 8100.0, "cp_J_per_kgK": 510.0},
            "persist": False,
        },
    )
    assert fallback_res.status_code == 200
    parsed = SensorIngestionResponse.model_validate(fallback_res.json())
    assert parsed.batch_id is None
    assert parsed.summary.has_noise_std is True
    assert parsed.observations["noise_std_K"] == [0.75, 0.75]
    assert (
        SensorBatchListResponse.model_validate(client.get("/api/v1/sensors/batches").json()).batches
        == []
    )

    bad_csv_inputs = [
        "   \n  ",
        "x_m,y_m,t_s\n0.005,0.002,2.0\n",
        "x_m,y_m,t_s,temperature_K\n0.005,0.002,2.0,abc\n",
        "x_m,y_m,t_s,temperature_K\n0.005,0.002,2.0,nan\n",
        "x_m,y_m,t_s,temperature_K,noise_std_K\n0.005,0.002,2.0,320.0,-0.2\n",
    ]
    for csv_content in bad_csv_inputs:
        res = client.post("/api/v1/sensors/ingest/csv", json={"csv_content": csv_content})
        assert res.status_code == 422
        assert ErrorResponse.model_validate(res.json()).error_type == "ValidationError"


@pytest.mark.parametrize(
    "bad_json_payload",
    [
        {
            "x_m": [0.004, 0.012],
            "y_m": [0.002],
            "t_s": [4.0, 16.0],
            "temperature_K": [350.0, 710.0],
        },
        {
            "x_m": [0.004, 0.012],
            "y_m": [0.002, 0.006],
            "t_s": [4.0, 16.0],
            "temperature_K": [350.0, 710.0],
            "noise_std_K": -0.5,
        },
        {
            "x_m": [0.004, 0.012],
            "y_m": [0.002, 0.006],
            "t_s": [4.0, 16.0],
            "temperature_K": [350.0, 710.0],
            "noise_std_K": [0.5],
        },
        {
            "observations": [
                {
                    "x_m": 0.004,
                    "y_m": 0.002,
                    "t_s": 4.0,
                    "temperature_K": 350.0,
                    "noise_std_K": 0.5,
                },
                {"x_m": 0.012, "y_m": 0.006, "t_s": 16.0, "temperature_K": 710.0},
            ]
        },
        {
            "observations": [
                {
                    "x_m": 0.004,
                    "y_m": 0.002,
                    "t_s": 4.0,
                    "temperature_K": 350.0,
                    "noise_std_K": 0.5,
                },
            ],
            "noise_std_K": 1.0,
        },
    ],
)
def test_sensor_ingest_json_rejects_invalid_shapes_and_noise_configs(
    bad_json_payload: dict[str, Any],
) -> None:
    """Verify JSON ingestion endpoint returns HTTP 422 on mismatched shapes and noise."""
    res = client.post("/api/v1/sensors/ingest/json", json=bad_json_payload)
    assert res.status_code == 422
    assert ErrorResponse.model_validate(res.json()).error_type == "ValidationError"


def test_sensor_batch_persistence_list_and_retrieve_endpoints() -> None:
    """Verify ingested CSV/JSON batches persist to SQLite and can be listed and fetched."""
    csv_res = client.post(
        "/api/v1/sensors/ingest/csv",
        json={
            "csv_content": (
                "x_m,y_m,t_s,temperature_K,noise_std_K\n"
                "0.005,0.002,2.0,320.0,0.5\n"
                "0.015,0.008,12.0,580.0,0.8\n"
            ),
            "label": "csv_batch",
        },
    )
    assert csv_res.status_code == 200
    csv_body = SensorIngestionResponse.model_validate(csv_res.json())
    assert csv_body.batch_id is not None
    assert csv_body.label == "csv_batch"

    dry_run_res = client.post(
        "/api/v1/sensors/ingest/json",
        json={
            "x_m": [0.004, 0.012],
            "y_m": [0.002, 0.006],
            "t_s": [4.0, 16.0],
            "temperature_K": [350.0, 710.0],
            "persist": False,
        },
    )
    assert dry_run_res.status_code == 200
    dry_run_body = SensorIngestionResponse.model_validate(dry_run_res.json())
    assert dry_run_body.batch_id is None

    list_res = client.get("/api/v1/sensors/batches")
    assert list_res.status_code == 200
    batch_list = SensorBatchListResponse.model_validate(list_res.json())
    assert len(batch_list.batches) == 1
    assert batch_list.batches[0].batch_id == csv_body.batch_id
    assert batch_list.batches[0].label == "csv_batch"

    detail_res = client.get(f"/api/v1/sensors/batches/{csv_body.batch_id}")
    assert detail_res.status_code == 200
    detail = SensorIngestionResponse.model_validate(detail_res.json())
    assert detail.batch_id == csv_body.batch_id
    assert detail.observation_count == 2
    assert detail.observations["temperature_K"] == [320.0, 580.0]
    assert detail.observations["noise_std_K"] == [0.5, 0.8]

    missing_res = client.get("/api/v1/sensors/batches/99999")
    assert missing_res.status_code == 404
    err = ErrorResponse.model_validate(missing_res.json())
    assert err.error_type == "NotFoundError"

    delete_res = client.delete(f"/api/v1/sensors/batches/{csv_body.batch_id}")
    assert delete_res.status_code == 200
    deleted_body = SensorBatchDeleteResponse.model_validate(delete_res.json())
    assert deleted_body.deleted is True
    assert deleted_body.batch_id == csv_body.batch_id
    assert deleted_body.schema_version == INTERFACE_SCHEMA_VERSION

    assert client.get(f"/api/v1/sensors/batches/{csv_body.batch_id}").status_code == 404
    after_list = SensorBatchListResponse.model_validate(
        client.get("/api/v1/sensors/batches").json()
    )
    assert after_list.batches == []

    missing_del = client.delete(f"/api/v1/sensors/batches/{csv_body.batch_id}")
    assert missing_del.status_code == 404
    assert ErrorResponse.model_validate(missing_del.json()).error_type == "NotFoundError"


def test_sensor_ingest_json_persist_true_and_retrieve() -> None:
    """Verify JSON ingestion with persist=true stores and retrieves observations in SQLite."""
    payload = {
        "observations": [
            {
                "x_m": 0.004,
                "y_m": 0.002,
                "t_s": 3.0,
                "temperature_K": 335.5,
                "noise_std_K": 0.4,
            },
            {
                "x_m": 0.016,
                "y_m": 0.008,
                "t_s": 15.0,
                "temperature_K": 645.0,
                "noise_std_K": 0.9,
            },
        ],
        "persist": True,
        "label": "  json_persisted_run  ",
    }
    ingest_res = client.post("/api/v1/sensors/ingest/json", json=payload)
    assert ingest_res.status_code == 200
    ingested = SensorIngestionResponse.model_validate(ingest_res.json())
    assert ingested.schema_version == INTERFACE_SCHEMA_VERSION
    assert ingested.source_format == "json"
    assert ingested.batch_id is not None
    assert ingested.label == "json_persisted_run"
    assert ingested.created_at is not None
    assert ingested.observation_count == 2
    assert ingested.summary.has_noise_std is True
    assert ingested.summary.temperature_range_K == [335.5, 645.0]
    assert ingested.observations["x_m"] == [0.004, 0.016]
    assert ingested.observations["y_m"] == [0.002, 0.008]
    assert ingested.observations["t_s"] == [3.0, 15.0]
    assert ingested.observations["temperature_K"] == [335.5, 645.0]
    assert ingested.observations["noise_std_K"] == [0.4, 0.9]

    list_res = client.get("/api/v1/sensors/batches")
    assert list_res.status_code == 200
    batch_list = SensorBatchListResponse.model_validate(list_res.json())
    assert len(batch_list.batches) == 1
    listed_item = batch_list.batches[0]
    assert listed_item.batch_id == ingested.batch_id
    assert listed_item.source_format == "json"
    assert listed_item.label == "json_persisted_run"
    assert listed_item.observation_count == 2

    detail_res = client.get(f"/api/v1/sensors/batches/{ingested.batch_id}")
    assert detail_res.status_code == 200
    retrieved = SensorIngestionResponse.model_validate(detail_res.json())
    assert retrieved.batch_id == ingested.batch_id
    assert retrieved.source_format == "json"
    assert retrieved.label == "json_persisted_run"
    assert retrieved.created_at == ingested.created_at
    assert retrieved.observation_count == 2
    assert retrieved.summary == ingested.summary
    assert retrieved.observations == ingested.observations
    assert retrieved.units == ingested.units


def test_sensor_batches_pagination_limit_and_offset() -> None:
    """Verify GET /api/v1/sensors/batches supports limit and offset pagination newest-first."""
    created_ids: list[int] = []
    for idx in range(3):
        res = client.post(
            "/api/v1/sensors/ingest/json",
            json={
                "observations": [
                    {
                        "x_m": 0.005,
                        "y_m": 0.002,
                        "t_s": float(idx + 1),
                        "temperature_K": 320.0 + idx * 10.0,
                    }
                ],
                "label": f"batch_{idx}",
            },
        )
        assert res.status_code == 200
        body = SensorIngestionResponse.model_validate(res.json())
        assert body.batch_id is not None
        created_ids.append(body.batch_id)

    expected_desc = list(reversed(created_ids))

    page_one = SensorBatchListResponse.model_validate(
        client.get("/api/v1/sensors/batches", params={"limit": 2}).json()
    )
    assert [item.batch_id for item in page_one.batches] == expected_desc[:2]

    middle_item = SensorBatchListResponse.model_validate(
        client.get("/api/v1/sensors/batches", params={"limit": 1, "offset": 1}).json()
    )
    assert [item.batch_id for item in middle_item.batches] == [expected_desc[1]]
    assert middle_item.batches[0].label == "batch_1"

    tail_page = SensorBatchListResponse.model_validate(
        client.get("/api/v1/sensors/batches", params={"limit": 2, "offset": 2}).json()
    )
    assert [item.batch_id for item in tail_page.batches] == [expected_desc[2]]

    empty_page = SensorBatchListResponse.model_validate(
        client.get("/api/v1/sensors/batches", params={"offset": 10}).json()
    )
    assert empty_page.batches == []


@pytest.mark.parametrize(
    "query_params",
    [
        {"limit": 0},
        {"limit": -1},
        {"limit": 201},
        {"offset": -1},
        {"limit": "abc"},
        {"offset": "abc"},
        {"source_format": "yaml"},
    ],
)
def test_sensor_batches_rejects_invalid_pagination_params(
    query_params: dict[str, int | str],
) -> None:
    """Verify invalid limit, offset, and source_format query parameters return HTTP 422."""
    response = client.get("/api/v1/sensors/batches", params=query_params)
    assert response.status_code == 422
    err = ErrorResponse.model_validate(response.json())
    assert err.error_type == "RequestValidationError"
    assert err.detail


def test_sensor_batches_filter_by_source_format() -> None:
    """Verify GET /api/v1/sensors/batches filters persisted batches by source_format."""
    csv_res = client.post(
        "/api/v1/sensors/ingest/csv",
        json={
            "csv_content": "x_m,y_m,t_s,temperature_K\n0.005,0.002,2.0,320.0\n",
            "label": "csv_filter_item",
        },
    )
    assert csv_res.status_code == 200
    csv_id = SensorIngestionResponse.model_validate(csv_res.json()).batch_id

    json_res = client.post(
        "/api/v1/sensors/ingest/json",
        json={
            "observations": [{"x_m": 0.010, "y_m": 0.005, "t_s": 5.0, "temperature_K": 410.0}],
            "label": "json_filter_item",
        },
    )
    assert json_res.status_code == 200
    json_id = SensorIngestionResponse.model_validate(json_res.json()).batch_id

    only_csv = SensorBatchListResponse.model_validate(
        client.get("/api/v1/sensors/batches", params={"source_format": "csv"}).json()
    )
    assert [item.batch_id for item in only_csv.batches] == [csv_id]
    assert only_csv.batches[0].source_format == "csv"

    only_json = SensorBatchListResponse.model_validate(
        client.get("/api/v1/sensors/batches", params={"source_format": "json"}).json()
    )
    assert [item.batch_id for item in only_json.batches] == [json_id]
    assert only_json.batches[0].source_format == "json"


def test_sensor_ingestion_persistence_and_filtered_pagination_e2e() -> None:
    """Verify CSV/columnar-JSON ingestion, failed-write isolation, filtering, and retrieval."""
    csv_one = SensorIngestionResponse.model_validate(
        client.post(
            "/api/v1/sensors/ingest/csv",
            json={
                "csv_content": "\ufeffx_m,y_m,t_s,temperature_K\n0.004,0.002,2.0,325.0\n",
                "noise_std_K": 0.6,
                "persist": True,
                "label": "csv_first",
            },
        ).json()
    )
    assert csv_one.batch_id is not None

    col_json_res = client.post(
        "/api/v1/sensors/ingest/json",
        json={
            "x_m": [0.005, 0.015],
            "y_m": [0.002, 0.008],
            "t_s": [3.0, 12.0],
            "temperature_K": [340.0, 595.0],
            "noise_std_K": [0.3, 0.7],
            "persist": True,
            "label": "  columnar_middle  ",
        },
    )
    assert col_json_res.status_code == 200
    col_json = SensorIngestionResponse.model_validate(col_json_res.json())
    assert col_json.batch_id is not None
    assert col_json.label == "columnar_middle"

    csv_two = SensorIngestionResponse.model_validate(
        client.post(
            "/api/v1/sensors/ingest/csv",
            json={
                "csv_content": (
                    "x_m,y_m,t_s,temperature_K,noise_std_K\n0.010,0.005,8.0,470.0,0.4\n"
                ),
                "persist": True,
                "label": "csv_second",
            },
        ).json()
    )
    assert csv_two.batch_id is not None

    bad_csv_res = client.post(
        "/api/v1/sensors/ingest/csv",
        json={
            "csv_content": (
                "x_m,y_m,t_s,temperature_K\n0.005,0.002,2.0,320.0\n0.050,0.002,2.0,320.0\n"
            ),
            "persist": True,
            "label": "should_not_persist_csv",
        },
    )
    assert bad_csv_res.status_code == 422
    assert ErrorResponse.model_validate(bad_csv_res.json()).error_type == "ValidationError"

    bad_json_res = client.post(
        "/api/v1/sensors/ingest/json",
        json={
            "x_m": [0.005],
            "y_m": [0.002],
            "t_s": [2.0],
            "temperature_K": [0.0],
            "persist": True,
            "label": "should_not_persist_json",
        },
    )
    assert bad_json_res.status_code == 422
    assert ErrorResponse.model_validate(bad_json_res.json()).error_type == "ValidationError"

    all_batches = SensorBatchListResponse.model_validate(
        client.get("/api/v1/sensors/batches").json()
    )
    assert [item.batch_id for item in all_batches.batches] == [
        csv_two.batch_id,
        col_json.batch_id,
        csv_one.batch_id,
    ]

    paged_csv = SensorBatchListResponse.model_validate(
        client.get(
            "/api/v1/sensors/batches",
            params={"source_format": "csv", "limit": 1, "offset": 1},
        ).json()
    )
    assert [item.batch_id for item in paged_csv.batches] == [csv_one.batch_id]
    assert paged_csv.batches[0].label == "csv_first"

    retrieved_col = SensorIngestionResponse.model_validate(
        client.get(f"/api/v1/sensors/batches/{col_json.batch_id}").json()
    )
    assert retrieved_col.source_format == "json"
    assert retrieved_col.observations == {
        "x_m": [0.005, 0.015],
        "y_m": [0.002, 0.008],
        "t_s": [3.0, 12.0],
        "temperature_K": [340.0, 595.0],
        "noise_std_K": [0.3, 0.7],
    }
    assert retrieved_col.units == col_json.units


def test_pointwise_predict_matches_dummy_engine() -> None:
    """Verify POST /api/v1/predict returns validated SI predictions matching DummyThermalEngine."""
    payload = {
        "x_m": [0.004, 0.010, 0.016],
        "y_m": [0.002, 0.005, 0.008],
        "t_s": [4.0, 10.0, 16.0],
        "return_gradients": True,
        "return_spread": True,
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    parsed = PointPredictionResponse.model_validate(response.json())
    assert parsed.schema_version == INTERFACE_SCHEMA_VERSION
    assert parsed.count == 3
    assert parsed.units["temperature_K"] == UNITS["temperature"]
    assert parsed.units["dT_dx_K_per_m"] == UNITS["temperature_gradient"]
    assert parsed.metadata.is_dummy is True

    runtime = get_scientific_runtime()
    expected = runtime.engine.predict(
        np.asarray(payload["x_m"], dtype=np.float64),
        np.asarray(payload["y_m"], dtype=np.float64),
        np.asarray(payload["t_s"], dtype=np.float64),
        runtime.conditions,
        runtime.material,
        return_gradients=True,
        return_spread=True,
    )
    np.testing.assert_allclose(parsed.temperature_K, expected.temperature_K)
    assert parsed.dT_dx_K_per_m is not None and expected.dT_dx_K_per_m is not None
    np.testing.assert_allclose(parsed.dT_dx_K_per_m, expected.dT_dx_K_per_m)
    assert parsed.dT_dy_K_per_m is not None and expected.dT_dy_K_per_m is not None
    np.testing.assert_allclose(parsed.dT_dy_K_per_m, expected.dT_dy_K_per_m)
    assert parsed.dT_dt_K_per_s is not None and expected.dT_dt_K_per_s is not None
    np.testing.assert_allclose(parsed.dT_dt_K_per_s, expected.dT_dt_K_per_s)
    assert parsed.ensemble_spread_K is not None and expected.ensemble_spread_K is not None
    np.testing.assert_allclose(parsed.ensemble_spread_K, expected.ensemble_spread_K)


def test_pointwise_predict_without_optional_outputs_and_with_material_override() -> None:
    """Verify optional gradient/spread omission and material overrides on POST /api/v1/predict."""
    payload = {
        "x_m": [0.005, 0.015],
        "y_m": [0.002, 0.008],
        "t_s": [5.0, 15.0],
        "return_gradients": False,
        "return_spread": False,
        "material": {
            "k_W_per_mK": 25.0,
            "rho_kg_per_m3": 8000.0,
            "cp_J_per_kgK": 520.0,
        },
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    parsed = PointPredictionResponse.model_validate(body)
    assert parsed.count == 2
    assert set(body.keys()) == {"schema_version", "count", "temperature_K", "units", "metadata"}


def test_pointwise_predict_rejects_invalid_and_out_of_domain_requests() -> None:
    """Verify POST /api/v1/predict rejects malformed schemas and out-of-domain coordinates."""
    schema_bad_payloads: list[dict[str, Any]] = [
        {"x_m": [], "y_m": [], "t_s": []},
        {"x_m": [0.005, 0.01], "y_m": [0.002], "t_s": [1.0, 2.0]},
        {"x_m": [True], "y_m": [0.002], "t_s": [1.0]},
        {"x_m": [0.005], "y_m": [0.002], "t_s": [1.0], "extra": 1},
    ]
    for bad in schema_bad_payloads:
        res = client.post("/api/v1/predict", json=bad)
        assert res.status_code == 422
        assert ErrorResponse.model_validate(res.json()).error_type == "RequestValidationError"

    out_of_domain = {"x_m": [0.05], "y_m": [0.005], "t_s": [10.0]}
    res_domain = client.post("/api/v1/predict", json=out_of_domain)
    assert res_domain.status_code == 422
    err_domain = ErrorResponse.model_validate(res_domain.json())
    assert err_domain.error_type == "ValidationError"
    assert "x_m" in err_domain.detail


def test_analyze_thermal_matches_dummy_engine() -> None:
    """Verify POST /api/v1/analyze/thermal matches DummyThermalEngine.analyze_thermal()."""
    payload = {
        "x_m": [0.0, 0.005, 0.01, 0.015, 0.02],
        "y_m": [0.0, 0.003, 0.006, 0.01],
        "t_s": [0.0, 10.0, 20.0],
        "return_spread": True,
    }
    response = client.post("/api/v1/analyze/thermal", json=payload)
    assert response.status_code == 200
    parsed = ThermalAnalysisResponse.model_validate(response.json())
    assert parsed.schema_version == INTERFACE_SCHEMA_VERSION
    assert parsed.t_s == payload["t_s"]
    assert parsed.thresholds_used.is_illustrative is True
    assert parsed.metadata.is_dummy is True
    assert parsed.units["max_temperature_K"] == UNITS["temperature"]
    assert parsed.units["max_gradient_K_per_m"] == UNITS["temperature_gradient"]

    runtime = get_scientific_runtime()
    grid = FieldGridSpec(
        x_m=np.asarray(payload["x_m"], dtype=np.float64),
        y_m=np.asarray(payload["y_m"], dtype=np.float64),
        t_s=np.asarray(payload["t_s"], dtype=np.float64),
        domain=runtime.conditions.domain,
    )
    field = runtime.engine.predict_field(
        grid,
        runtime.conditions,
        runtime.material,
        return_gradients=True,
        return_spread=True,
    )
    expected = runtime.engine.analyze_thermal(field)
    assert parsed.max_temperature_K == pytest.approx(expected.max_temperature_K)
    assert parsed.min_temperature_K == pytest.approx(expected.min_temperature_K)
    assert parsed.max_gradient_K_per_m == pytest.approx(expected.max_gradient_K_per_m)
    np.testing.assert_allclose(parsed.hotspot_coordinates_m, expected.hotspot_coordinates_m)
    np.testing.assert_allclose(
        parsed.max_gradient_coordinates_m, expected.max_gradient_coordinates_m
    )
    np.testing.assert_allclose(parsed.spatial_variation_K, expected.spatial_variation_K)
    assert parsed.severity == expected.severity
    assert parsed.flags.model_dump() == expected.flags


def test_analyze_thermal_with_custom_thresholds_triggers_flags() -> None:
    """Verify custom illustrative thresholds control diagnostic flags and severity."""
    payload = {
        "x_m": [0.0, 0.01, 0.02],
        "y_m": [0.0, 0.005, 0.01],
        "t_s": [0.0, 10.0, 20.0],
        "return_spread": True,
        "thresholds": {
            "max_temperature_K": 900.0,
            "max_gradient_K_per_m": 10_000.0,
            "max_deviation_K": 50.0,
            "max_uncertainty_K": 10.0,
            "is_illustrative": True,
        },
    }
    response = client.post("/api/v1/analyze/thermal", json=payload)
    assert response.status_code == 200
    parsed = ThermalAnalysisResponse.model_validate(response.json())
    assert parsed.flags.high_temperature is True
    assert parsed.flags.high_gradient is True
    assert parsed.flags.high_uncertainty is True
    assert parsed.flags.reference_deviation is False
    assert parsed.severity == "critical"
    assert (
        parsed.thresholds_used.max_temperature_K
        == ThermalThresholds(max_temperature_K=900.0).max_temperature_K
    )


def test_analyze_thermal_rejects_invalid_thresholds_and_out_of_domain_grid() -> None:
    """Verify non-illustrative thresholds, negative thresholds, and invalid grids return 422."""
    non_illustrative = {
        "x_m": [0.0, 0.02],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
        "thresholds": {"is_illustrative": False},
    }
    res_non_ill = client.post("/api/v1/analyze/thermal", json=non_illustrative)
    assert res_non_ill.status_code == 422
    assert ErrorResponse.model_validate(res_non_ill.json()).error_type == "ValidationError"

    bad_threshold = {
        "x_m": [0.0, 0.02],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
        "thresholds": {"max_temperature_K": -100.0},
    }
    res_bad_thresh = client.post("/api/v1/analyze/thermal", json=bad_threshold)
    assert res_bad_thresh.status_code == 422
    assert (
        ErrorResponse.model_validate(res_bad_thresh.json()).error_type == "RequestValidationError"
    )

    out_of_domain = {
        "x_m": [0.0, 0.05],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
    }
    res_domain = client.post("/api/v1/analyze/thermal", json=out_of_domain)
    assert res_domain.status_code == 422
    err_domain = ErrorResponse.model_validate(res_domain.json())
    assert err_domain.error_type == "ValidationError"
    assert "x_m" in err_domain.detail


def test_assess_reliability_matches_dummy_engine_and_flags_ood() -> None:
    """Verify POST /api/v1/reliability/assess flags out-of-domain and out-of-range inputs."""
    payload = {
        "x_m": [0.010, 0.025],
        "y_m": [0.005, 0.005],
        "t_s": [10.0, 10.0],
    }
    response = client.post("/api/v1/reliability/assess", json=payload)
    assert response.status_code == 200
    parsed = ReliabilityAssessmentResponse.model_validate(response.json())
    assert parsed.schema_version == INTERFACE_SCHEMA_VERSION
    assert parsed.count == 2
    assert parsed.reliability_flags.out_of_domain == [False, True]
    assert parsed.reliability_flags.out_of_training_range == [False, True]
    assert parsed.is_reliable == [True, False]
    assert parsed.units["uncertainty_K"] == UNITS["temperature"]
    assert parsed.metadata.is_dummy is True

    runtime = get_scientific_runtime()
    expected = runtime.engine.assess_reliability(
        np.asarray(payload["x_m"], dtype=np.float64),
        np.asarray(payload["y_m"], dtype=np.float64),
        np.asarray(payload["t_s"], dtype=np.float64),
        runtime.conditions,
        runtime.material,
    )
    np.testing.assert_allclose(parsed.uncertainty_K, expected.uncertainty_K)
    assert parsed.diagnostics["param_out_of_training_range"] is False

    ood_param_payload = {
        "x_m": [0.010],
        "y_m": [0.005],
        "t_s": [10.0],
        "h_scale": 4.0,
        "material": {
            "k_W_per_mK": 5.0,
            "rho_kg_per_m3": 8200.0,
            "cp_J_per_kgK": 500.0,
        },
    }
    res_ood = client.post("/api/v1/reliability/assess", json=ood_param_payload)
    assert res_ood.status_code == 200
    parsed_ood = ReliabilityAssessmentResponse.model_validate(res_ood.json())
    assert parsed_ood.reliability_flags.out_of_domain == [False]
    assert parsed_ood.reliability_flags.out_of_training_range == [True]
    assert parsed_ood.is_reliable == [False]
    assert parsed_ood.diagnostics["param_out_of_training_range"] is True

    expected_ood = runtime.engine.assess_reliability(
        np.asarray([0.010], dtype=np.float64),
        np.asarray([0.005], dtype=np.float64),
        np.asarray([10.0], dtype=np.float64),
        replace(runtime.conditions, h_scale=4.0),
        MaterialProperties(k_W_per_mK=5.0, rho_kg_per_m3=8200.0, cp_J_per_kgK=500.0),
    )
    np.testing.assert_allclose(parsed_ood.uncertainty_K, expected_ood.uncertainty_K)


def test_assess_reliability_rejects_invalid_requests() -> None:
    """Verify POST /api/v1/reliability/assess rejects malformed vectors and h_scale."""
    invalid_payloads: list[dict[str, Any]] = [
        {"x_m": [], "y_m": [], "t_s": []},
        {"x_m": [0.01, 0.02], "y_m": [0.005], "t_s": [10.0, 10.0]},
        {"x_m": [True], "y_m": [0.005], "t_s": [10.0]},
        {"x_m": [0.01], "y_m": [0.005], "t_s": [10.0], "h_scale": False},
        {"x_m": [0.01], "y_m": [0.005], "t_s": [10.0], "h_scale": -1.0},
        {"x_m": [0.01], "y_m": [0.005], "t_s": [10.0], "unexpected": 1},
    ]
    for bad in invalid_payloads:
        res = client.post("/api/v1/reliability/assess", json=bad)
        assert res.status_code == 422
        assert ErrorResponse.model_validate(res.json()).error_type == "RequestValidationError"


def test_prediction_run_persistence_list_filter_get_and_delete() -> None:
    """Verify persist=True saves field/pointwise runs and /api/v1/runs supports CRUD."""
    unpersisted = client.post(
        "/api/v1/predict",
        json={"x_m": [0.005], "y_m": [0.002], "t_s": [5.0]},
    )
    assert unpersisted.status_code == 200
    assert "run_id" not in unpersisted.json()

    field_res = client.post(
        "/api/v1/predict/field",
        json={
            "x_m": [0.0, 0.01, 0.02],
            "y_m": [0.0, 0.005, 0.01],
            "t_s": [0.0, 10.0, 20.0],
            "persist": True,
            "label": "  nominal_grid  ",
        },
    )
    assert field_res.status_code == 200
    field_body = FieldPredictionResponse.model_validate(field_res.json())
    assert field_body.run_id is not None

    point_res = client.post(
        "/api/v1/predict",
        json={
            "x_m": [0.005, 0.015],
            "y_m": [0.002, 0.008],
            "t_s": [4.0, 12.0],
            "persist": True,
            "label": "probe_pair",
            "material": {"k_W_per_mK": 24.0, "rho_kg_per_m3": 8100.0, "cp_J_per_kgK": 510.0},
        },
    )
    assert point_res.status_code == 200
    point_body = PointPredictionResponse.model_validate(point_res.json())
    assert point_body.run_id is not None

    list_all = PredictionRunListResponse.model_validate(client.get("/api/v1/runs").json())
    assert [run.run_id for run in list_all.runs] == [point_body.run_id, field_body.run_id]

    only_field = PredictionRunListResponse.model_validate(
        client.get("/api/v1/runs", params={"run_type": "field"}).json()
    )
    assert [run.run_id for run in only_field.runs] == [field_body.run_id]
    assert only_field.runs[0].label == "nominal_grid"
    assert only_field.runs[0].point_count == 27

    paged = PredictionRunListResponse.model_validate(
        client.get("/api/v1/runs", params={"limit": 1, "offset": 1}).json()
    )
    assert [run.run_id for run in paged.runs] == [field_body.run_id]

    detail_res = client.get(f"/api/v1/runs/{point_body.run_id}")
    assert detail_res.status_code == 200
    detail = PredictionRunSummaryResponse.model_validate(detail_res.json())
    assert detail.run_type == "pointwise"
    assert detail.label == "probe_pair"
    assert detail.point_count == 2
    assert detail.material.k_W_per_mK == pytest.approx(24.0)
    assert detail.units["max_temperature_K"] == UNITS["temperature"]

    del_res = client.delete(f"/api/v1/runs/{field_body.run_id}")
    assert del_res.status_code == 200
    del_body = PredictionRunDeleteResponse.model_validate(del_res.json())
    assert del_body.deleted is True
    assert del_body.run_id == field_body.run_id

    missing_get = client.get(f"/api/v1/runs/{field_body.run_id}")
    assert missing_get.status_code == 404
    assert ErrorResponse.model_validate(missing_get.json()).error_type == "NotFoundError"

    missing_del = client.delete(f"/api/v1/runs/{field_body.run_id}")
    assert missing_del.status_code == 404
    assert ErrorResponse.model_validate(missing_del.json()).error_type == "NotFoundError"


@pytest.mark.parametrize(
    "query_params",
    [
        {"limit": 0},
        {"limit": 201},
        {"offset": -1},
        {"run_type": "unknown"},
    ],
)
def test_prediction_runs_rejects_invalid_query_params(
    query_params: dict[str, int | str],
) -> None:
    """Verify invalid pagination or run_type query parameters return HTTP 422."""
    response = client.get("/api/v1/runs", params=query_params)
    assert response.status_code == 422
    assert ErrorResponse.model_validate(response.json()).error_type == "RequestValidationError"


def test_cors_allows_local_frontend_and_rejects_unknown_origin() -> None:
    """Verify CORS allows Vite dev origins, exposes X-Time, and omits untrusted origins."""
    origin = "http://localhost:5173"
    preflight = client.options(
        "/api/v1/predict/field",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == origin
    assert "POST" in preflight.headers.get("access-control-allow-methods", "")

    health_res = client.get("/health", headers={"Origin": "http://127.0.0.1:5173"})
    assert health_res.status_code == 200
    assert health_res.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"
    assert "X-Time" in health_res.headers.get("access-control-expose-headers", "")

    disallowed = client.get("/health", headers={"Origin": "http://untrusted.example"})
    assert disallowed.status_code == 200
    assert "access-control-allow-origin" not in disallowed.headers


def test_cors_supports_custom_env_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AEROTWIN_CORS_ORIGINS configures allowed origins on create_app()."""
    monkeypatch.setenv("AEROTWIN_CORS_ORIGINS", "https://viewer.example.com, http://localhost:4173")
    custom_client = TestClient(create_app())

    allowed = custom_client.get("/health", headers={"Origin": "https://viewer.example.com"})
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "https://viewer.example.com"

    rejected = custom_client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert rejected.status_code == 200
    assert "access-control-allow-origin" not in rejected.headers


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/v1/sensors/batches/0"),
        ("GET", "/api/v1/sensors/batches/-1"),
        ("DELETE", "/api/v1/sensors/batches/0"),
        ("DELETE", "/api/v1/sensors/batches/-5"),
        ("GET", "/api/v1/runs/0"),
        ("GET", "/api/v1/runs/-1"),
        ("DELETE", "/api/v1/runs/0"),
        ("DELETE", "/api/v1/runs/-5"),
    ],
)
def test_non_positive_resource_ids_return_422(method: str, path: str) -> None:
    """Verify non-positive batch_id and run_id path parameters fail with HTTP 422."""
    response = client.request(method, path)
    assert response.status_code == 422
    err = ErrorResponse.model_validate(response.json())
    assert err.error_type == "RequestValidationError"
    assert err.detail


def test_openapi_enforces_minimum_one_on_resource_id_paths() -> None:
    """Verify OpenAPI schema documents minimum=1 on batch_id and run_id path parameters."""
    spec = client.get("/openapi.json").json()
    for route_path, param_name in (
        ("/api/v1/sensors/batches/{batch_id}", "batch_id"),
        ("/api/v1/runs/{run_id}", "run_id"),
    ):
        for method in ("get", "delete"):
            params = spec["paths"][route_path][method]["parameters"]
            id_param = next(p for p in params if p["name"] == param_name)
            assert id_param["schema"]["minimum"] == 1


@pytest.mark.parametrize("mismatch_target", ["result", "metadata"])
@pytest.mark.parametrize(
    ("endpoint", "payload"),
    [
        (
            "/api/v1/predict",
            {"x_m": [0.005], "y_m": [0.002], "t_s": [5.0], "persist": True},
        ),
        (
            "/api/v1/predict/field",
            {"x_m": [0.0, 0.02], "y_m": [0.0, 0.01], "t_s": [0.0, 20.0], "persist": True},
        ),
        (
            "/api/v1/analyze/thermal",
            {"x_m": [0.0, 0.02], "y_m": [0.0, 0.01], "t_s": [0.0, 20.0]},
        ),
        (
            "/api/v1/reliability/assess",
            {"x_m": [0.005], "y_m": [0.002], "t_s": [5.0]},
        ),
    ],
)
def test_engine_endpoints_reject_incompatible_schema_version_and_skip_persist(
    endpoint: str,
    payload: dict[str, Any],
    mismatch_target: str,
) -> None:
    """Verify prediction, analysis, and reliability endpoints enforce INTERFACE_SCHEMA_VERSION."""
    base_runtime = get_scientific_runtime()

    def _with_bad_version(obj: Any) -> Any:
        if mismatch_target == "result":
            return replace(obj, schema_version="2.0.0")
        return replace(obj, metadata=replace(obj.metadata, schema_version="2.0.0"))

    class _VersionMismatchEngine:
        def predict(self, *args: Any, **kwargs: Any) -> Any:
            return _with_bad_version(base_runtime.engine.predict(*args, **kwargs))

        def predict_field(self, *args: Any, **kwargs: Any) -> Any:
            return _with_bad_version(base_runtime.engine.predict_field(*args, **kwargs))

        def analyze_thermal(self, *args: Any, **kwargs: Any) -> Any:
            return _with_bad_version(base_runtime.engine.analyze_thermal(*args, **kwargs))

        def assess_reliability(self, *args: Any, **kwargs: Any) -> Any:
            return _with_bad_version(base_runtime.engine.assess_reliability(*args, **kwargs))

    isolated_app = create_app()
    isolated_app.dependency_overrides[get_db_session] = app.dependency_overrides[get_db_session]
    isolated_app.dependency_overrides[get_scientific_runtime] = lambda: ScientificRuntime(
        engine=_VersionMismatchEngine(),  # type: ignore[arg-type]
        metadata=base_runtime.metadata,
        conditions=base_runtime.conditions,
        material=base_runtime.material,
        reference_scales=base_runtime.reference_scales,
    )
    isolated_client = TestClient(isolated_app)

    response = isolated_client.post(endpoint, json=payload)
    assert response.status_code == 400
    err = ErrorResponse.model_validate(response.json())
    assert err.error_type == "SchemaVersionError"
    assert "2.0.0" in err.detail

    runs_list = PredictionRunListResponse.model_validate(client.get("/api/v1/runs").json())
    assert runs_list.runs == []


def test_openapi_uses_error_response_across_all_error_statuses() -> None:
    """Verify all OpenAPI 4xx/5xx responses reference ErrorResponse."""
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert "ErrorResponse" in schemas
    assert "HTTPValidationError" not in schemas

    for route_path in ("/api/v1/sensors/batches", "/api/v1/runs"):
        responses = spec["paths"][route_path]["get"]["responses"]
        assert "422" in responses
        assert "500" in responses

    for path_item in spec["paths"].values():
        for operation in path_item.values():
            for status_code, response_spec in operation.get("responses", {}).items():
                if status_code.startswith(("4", "5")):
                    ref = response_spec["content"]["application/json"]["schema"]["$ref"]
                    assert ref == "#/components/schemas/ErrorResponse"


def test_estimate_sensor_batch_parameters_matches_engine_and_handles_errors() -> None:
    """Verify POST /api/v1/sensors/batches/{batch_id}/estimate integrates engine estimation."""
    ingest_res = client.post(
        "/api/v1/sensors/ingest/json",
        json={
            "observations": [
                {"x_m": 0.005, "y_m": 0.002, "t_s": 2.0, "temperature_K": 325.0},
                {"x_m": 0.015, "y_m": 0.008, "t_s": 12.0, "temperature_K": 590.0},
            ],
            "noise_std_K": 0.5,
            "persist": True,
            "label": "inverse_batch",
        },
    )
    assert ingest_res.status_code == 200
    batch_id = SensorIngestionResponse.model_validate(ingest_res.json()).batch_id
    assert batch_id is not None

    est_res = client.post(
        f"/api/v1/sensors/batches/{batch_id}/estimate",
        json={
            "estimate_alpha": True,
            "estimate_h": True,
            "material": {"k_W_per_mK": 25.0, "rho_kg_per_m3": 8000.0, "cp_J_per_kgK": 520.0},
        },
    )
    assert est_res.status_code == 200
    parsed = ParameterEstimateResponse.model_validate(est_res.json())
    expected_material = MaterialProperties(
        k_W_per_mK=25.0, rho_kg_per_m3=8000.0, cp_J_per_kgK=520.0
    )
    assert parsed.schema_version == INTERFACE_SCHEMA_VERSION
    assert parsed.batch_id == batch_id
    assert parsed.estimates["alpha_m2_per_s"] == pytest.approx(expected_material.alpha_m2_per_s)
    assert parsed.estimates["h_top_W_per_m2K"] == pytest.approx(1000.0)
    assert parsed.units["alpha_m2_per_s"] == UNITS["thermal_diffusivity"]
    assert parsed.units["h_top_W_per_m2K"] == UNITS["heat_transfer_coefficient"]
    assert parsed.sensitivity["observation_count"] == 2
    assert parsed.sensitivity["fisher_condition_number"] is None
    assert parsed.converged is False
    assert parsed.metadata.is_dummy is True
    assert parsed.identifiability_warnings

    missing_res = client.post("/api/v1/sensors/batches/99999/estimate", json={})
    assert missing_res.status_code == 404
    assert ErrorResponse.model_validate(missing_res.json()).error_type == "NotFoundError"

    bad_id_res = client.post("/api/v1/sensors/batches/0/estimate", json={})
    assert bad_id_res.status_code == 422
    assert ErrorResponse.model_validate(bad_id_res.json()).error_type == "RequestValidationError"

    no_params_res = client.post(
        f"/api/v1/sensors/batches/{batch_id}/estimate",
        json={"estimate_alpha": False, "estimate_h": False},
    )
    assert no_params_res.status_code == 422
    assert ErrorResponse.model_validate(no_params_res.json()).error_type == "RequestValidationError"


def test_estimate_sensor_batch_sanitizes_non_finite_uncertainties_and_checks_schema() -> None:
    """Verify non-finite CRLB uncertainties map to JSON null and mismatched schemas return 400."""
    ingest_res = client.post(
        "/api/v1/sensors/ingest/json",
        json={
            "observations": [{"x_m": 0.005, "y_m": 0.002, "t_s": 2.0, "temperature_K": 325.0}],
            "persist": True,
        },
    )
    assert ingest_res.status_code == 200
    batch_id = SensorIngestionResponse.model_validate(ingest_res.json()).batch_id
    assert batch_id is not None

    base_runtime = get_scientific_runtime()

    class _IllConditionedEngine:
        def __init__(self, schema_version: str = INTERFACE_SCHEMA_VERSION) -> None:
            self.schema_version = schema_version

        def estimate_parameters(self, *args: Any, **kwargs: Any) -> Any:
            base = base_runtime.engine.estimate_parameters(*args, **kwargs)
            return replace(
                base,
                schema_version=self.schema_version,
                uncertainties={name: float("inf") for name in base.uncertainties},
                sensitivity={**base.sensitivity, "fisher_condition_number": float("inf")},
            )

    isolated_app = create_app()
    isolated_app.dependency_overrides[get_db_session] = app.dependency_overrides[get_db_session]
    isolated_app.dependency_overrides[get_scientific_runtime] = lambda: ScientificRuntime(
        engine=_IllConditionedEngine(),  # type: ignore[arg-type]
        metadata=base_runtime.metadata,
        conditions=base_runtime.conditions,
        material=base_runtime.material,
        reference_scales=base_runtime.reference_scales,
    )
    isolated_client = TestClient(isolated_app)

    est_res = isolated_client.post(
        f"/api/v1/sensors/batches/{batch_id}/estimate",
        json={"estimate_alpha": True, "estimate_h": True},
    )
    assert est_res.status_code == 200
    parsed = ParameterEstimateResponse.model_validate(est_res.json())
    assert parsed.uncertainties == {"alpha_m2_per_s": None, "h_top_W_per_m2K": None}
    assert parsed.sensitivity["fisher_condition_number"] is None

    isolated_app.dependency_overrides[get_scientific_runtime] = lambda: ScientificRuntime(
        engine=_IllConditionedEngine(schema_version="2.0.0"),  # type: ignore[arg-type]
        metadata=base_runtime.metadata,
        conditions=base_runtime.conditions,
        material=base_runtime.material,
        reference_scales=base_runtime.reference_scales,
    )
    bad_schema_res = isolated_client.post(
        f"/api/v1/sensors/batches/{batch_id}/estimate",
        json={"estimate_alpha": True},
    )
    assert bad_schema_res.status_code == 400
    err = ErrorResponse.model_validate(bad_schema_res.json())
    assert err.error_type == "SchemaVersionError"
    assert "2.0.0" in err.detail
