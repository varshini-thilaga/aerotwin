"""API integration and validation tests for the AeroTwin FastAPI backend."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.app.dependencies import get_scientific_runtime
from backend.app.main import app
from backend.inference import EXPORT_FORMAT_VERSION, INTERFACE_SCHEMA_VERSION, FieldGridSpec
from backend.physics import UNITS

client = TestClient(app)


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
    assert "/api/v1/predict/field" in spec["paths"]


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
    """Verify Pydantic rejects non-increasing axes, short axes, bad material, and extra keys."""
    non_increasing = {
        "x_m": [0.01, 0.01],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
    }
    assert client.post("/api/v1/predict/field", json=non_increasing).status_code == 422

    too_short = {
        "x_m": [0.01],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
    }
    assert client.post("/api/v1/predict/field", json=too_short).status_code == 422

    bad_material = {
        "x_m": [0.0, 0.02],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
        "material": {
            "k_W_per_mK": -5.0,
            "rho_kg_per_m3": 8200.0,
            "cp_J_per_kgK": 500.0,
        },
    }
    assert client.post("/api/v1/predict/field", json=bad_material).status_code == 422

    extra_field = {
        "x_m": [0.0, 0.02],
        "y_m": [0.0, 0.01],
        "t_s": [0.0, 20.0],
        "unexpected": 123,
    }
    assert client.post("/api/v1/predict/field", json=extra_field).status_code == 422
