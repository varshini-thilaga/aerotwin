"""FastAPI application entrypoint and routes for AeroTwin Phase 1."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from backend.app.dependencies import ScientificRuntime, get_db_session, get_scientific_runtime
from backend.app.run_repository import (
    delete_prediction_run,
    get_prediction_run,
    list_prediction_runs,
    run_record_to_dict,
    save_prediction_run,
)
from backend.app.schemas import (
    ErrorResponse,
    FieldPredictionRequest,
    FieldPredictionResponse,
    HealthResponse,
    MaterialPropertiesRequest,
    ParameterEstimateRequest,
    ParameterEstimateResponse,
    PointPredictionRequest,
    PointPredictionResponse,
    PredictionRunDeleteResponse,
    PredictionRunListResponse,
    PredictionRunSummaryResponse,
    ReliabilityAssessmentRequest,
    ReliabilityAssessmentResponse,
    SensorBatchDeleteResponse,
    SensorBatchListResponse,
    SensorCsvIngestionRequest,
    SensorIngestionResponse,
    SensorJsonIngestionRequest,
    ThermalAnalysisRequest,
    ThermalAnalysisResponse,
)
from backend.app.sensor_ingestion import (
    parse_sensor_csv,
    parse_sensor_json,
    summarize_observation_batch,
)
from backend.app.sensor_repository import (
    batch_record_to_detail_dict,
    batch_record_to_metadata_dict,
    delete_sensor_batch_record,
    get_sensor_batch_record,
    list_sensor_batch_records,
    save_observation_batch,
    to_observation_batch,
)
from backend.inference import (
    EXPORT_FORMAT_VERSION,
    INTERFACE_SCHEMA_VERSION,
    AeroTwinError,
    ConfigurationError,
    FieldGridSpec,
    ModelMetadata,
    ObservationBatch,
    SchemaVersionError,
    ThermalThresholds,
    ValidationError,
    check_schema_compatibility,
    export_temperature_field_dict,
)
from backend.physics import MaterialProperties


def _build_ingestion_response(
    batch: ObservationBatch,
    *,
    source_format: str,
    db: Session,
    persist: bool,
    label: str | None,
) -> dict[str, object]:
    """Summarize a validated ObservationBatch and optionally persist it to SQLite."""
    summary = summarize_observation_batch(batch)
    payload: dict[str, object] = {
        "schema_version": INTERFACE_SCHEMA_VERSION,
        "source_format": source_format,
        **summary,
    }
    if persist:
        record = save_observation_batch(db, batch, source_format=source_format, label=label)
        payload["batch_id"] = record.id
        payload["label"] = record.label
        payload["created_at"] = record.created_at.isoformat()
    return payload


def _resolve_material(
    override: MaterialPropertiesRequest | None,
    default: MaterialProperties,
) -> MaterialProperties:
    """Build MaterialProperties from an optional API override or return the default."""
    if override is None:
        return default
    return MaterialProperties(
        k_W_per_mK=override.k_W_per_mK,
        rho_kg_per_m3=override.rho_kg_per_m3,
        cp_J_per_kgK=override.cp_J_per_kgK,
    )


def _verify_interface_schema(schema_version: str, metadata: ModelMetadata) -> None:
    """Verify result and engine metadata major schema versions match INTERFACE_SCHEMA_VERSION."""
    check_schema_compatibility(schema_version, INTERFACE_SCHEMA_VERSION, kind="interface")
    check_schema_compatibility(metadata.schema_version, INTERFACE_SCHEMA_VERSION, kind="interface")


def _sanitize_json_value(value: Any) -> Any:
    """Convert non-finite floats and NumPy scalars into RFC-8259-compliant JSON values."""
    if isinstance(value, Mapping):
        return {str(key): _sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _sanitize_json_value(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return value


DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
CORS_ORIGINS_ENV_VAR = "AEROTWIN_CORS_ORIGINS"
PositiveResourceId = Annotated[int, Path(ge=1, description="Positive persisted record ID")]
_LIST_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def get_cors_origins(cors_origins: Sequence[str] | None = None) -> list[str]:
    """Resolve allowed CORS origins from explicit argument, env var, or local defaults."""
    if cors_origins is not None:
        return [origin.strip() for origin in cors_origins if origin.strip()]
    raw_env = os.getenv(CORS_ORIGINS_ENV_VAR)
    if raw_env is not None:
        return [origin.strip() for origin in raw_env.split(",") if origin.strip()]
    return list(DEFAULT_CORS_ORIGINS)


def _not_found_response(resource_name: str, item_id: int) -> JSONResponse:
    """Return a standardized 404 ErrorResponse when a persisted resource ID does not exist."""
    return JSONResponse(
        status_code=404,
        content=ErrorResponse(
            detail=f"{resource_name} {item_id} not found",
            error_type="NotFoundError",
        ).model_dump(),
    )


def create_app(cors_origins: Sequence[str] | None = None) -> FastAPI:
    """Create and configure the AeroTwin FastAPI application."""
    application = FastAPI(
        title="AeroTwin Backend API",
        version="0.1.0",
        description=(
            "FastAPI integration layer exposing AeroTwin scientific engine contracts "
            "for transient 2D turbine-section thermal prediction."
        ),
    )

    allowed_origins = get_cors_origins(cors_origins)
    if allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "Accept"],
            expose_headers=["X-Time"],
        )

    @application.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        parts = []
        for err in exc.errors():
            loc = ".".join(str(item) for item in err.get("loc", ()))
            msg = str(err.get("msg", "Invalid input"))
            parts.append(f"{loc}: {msg}" if loc else msg)
        detail = "; ".join(parts) if parts else "Request validation failed"
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(detail=detail, error_type="RequestValidationError").model_dump(),
        )

    @application.exception_handler(ValidationError)
    async def handle_validation_error(_request: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(detail=str(exc), error_type="ValidationError").model_dump(),
        )

    @application.exception_handler(SchemaVersionError)
    async def handle_schema_version_error(
        _request: Request, exc: SchemaVersionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(detail=str(exc), error_type="SchemaVersionError").model_dump(),
        )

    @application.exception_handler(ConfigurationError)
    async def handle_configuration_error(
        _request: Request, exc: ConfigurationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(detail=str(exc), error_type="ConfigurationError").model_dump(),
        )

    @application.exception_handler(AeroTwinError)
    async def handle_aerotwin_error(_request: Request, exc: AeroTwinError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(detail=str(exc), error_type=type(exc).__name__).model_dump(),
        )

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check(
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
    ) -> HealthResponse:
        """Report service health and active scientific engine metadata."""
        meta = runtime.metadata
        return HealthResponse(
            status="ok",
            model_name=meta.model_name,
            model_version=meta.model_version,
            model_type=meta.model_type,
            is_dummy=meta.is_dummy,
            schema_version=meta.schema_version,
            export_format_version=EXPORT_FORMAT_VERSION,
        )

    @application.post(
        "/api/v1/predict",
        response_model=PointPredictionResponse,
        response_model_exclude_none=True,
        responses={
            400: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["prediction"],
    )
    def predict_pointwise(
        payload: PointPredictionRequest,
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object]:
        """Predict temperature and optional gradients/spread at pointwise SI coordinates."""
        material = _resolve_material(payload.material, runtime.material)
        result = runtime.engine.predict(
            np.asarray(payload.x_m, dtype=np.float64),
            np.asarray(payload.y_m, dtype=np.float64),
            np.asarray(payload.t_s, dtype=np.float64),
            runtime.conditions,
            material,
            return_gradients=payload.return_gradients,
            return_spread=payload.return_spread,
        )
        _verify_interface_schema(result.schema_version, result.metadata)
        response: dict[str, object] = {
            "schema_version": result.schema_version,
            "count": int(result.temperature_K.size),
            "temperature_K": result.temperature_K.tolist(),
            "units": dict(result.units),
            "metadata": result.metadata.to_dict(),
        }
        if result.dT_dx_K_per_m is not None:
            response["dT_dx_K_per_m"] = result.dT_dx_K_per_m.tolist()
        if result.dT_dy_K_per_m is not None:
            response["dT_dy_K_per_m"] = result.dT_dy_K_per_m.tolist()
        if result.dT_dt_K_per_s is not None:
            response["dT_dt_K_per_s"] = result.dT_dt_K_per_s.tolist()
        if result.ensemble_spread_K is not None:
            response["ensemble_spread_K"] = result.ensemble_spread_K.tolist()
        if payload.persist:
            record = save_prediction_run(
                db, result, runtime.conditions, material, label=payload.label
            )
            response["run_id"] = record.id
        return response

    @application.post(
        "/api/v1/predict/field",
        response_model=FieldPredictionResponse,
        response_model_exclude_none=True,
        responses={
            400: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["prediction"],
    )
    def predict_field(
        payload: FieldPredictionRequest,
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object]:
        """Predict temperature field over a structured (Nt, Ny, Nx) SI grid."""
        grid = FieldGridSpec(
            x_m=np.asarray(payload.x_m, dtype=np.float64),
            y_m=np.asarray(payload.y_m, dtype=np.float64),
            t_s=np.asarray(payload.t_s, dtype=np.float64),
            domain=runtime.conditions.domain,
        )
        material = _resolve_material(payload.material, runtime.material)
        field = runtime.engine.predict_field(
            grid,
            runtime.conditions,
            material,
            return_gradients=payload.return_gradients,
            return_spread=payload.return_spread,
        )
        _verify_interface_schema(field.schema_version, field.metadata)
        response = export_temperature_field_dict(field)
        if payload.persist:
            record = save_prediction_run(
                db, field, runtime.conditions, material, label=payload.label
            )
            response["run_id"] = record.id
        return response

    @application.post(
        "/api/v1/analyze/thermal",
        response_model=ThermalAnalysisResponse,
        responses={
            400: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["analysis"],
    )
    def analyze_thermal_field(
        payload: ThermalAnalysisRequest,
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
    ) -> dict[str, object]:
        """Compute hotspot coordinates, gradient maxima, and diagnostic flags on a grid."""
        grid = FieldGridSpec(
            x_m=np.asarray(payload.x_m, dtype=np.float64),
            y_m=np.asarray(payload.y_m, dtype=np.float64),
            t_s=np.asarray(payload.t_s, dtype=np.float64),
            domain=runtime.conditions.domain,
        )
        material = _resolve_material(payload.material, runtime.material)
        thresholds = (
            ThermalThresholds(
                max_temperature_K=payload.thresholds.max_temperature_K,
                max_gradient_K_per_m=payload.thresholds.max_gradient_K_per_m,
                max_deviation_K=payload.thresholds.max_deviation_K,
                max_uncertainty_K=payload.thresholds.max_uncertainty_K,
                is_illustrative=payload.thresholds.is_illustrative,
            )
            if payload.thresholds is not None
            else None
        )
        field = runtime.engine.predict_field(
            grid,
            runtime.conditions,
            material,
            return_gradients=True,
            return_spread=payload.return_spread,
        )
        analysis = runtime.engine.analyze_thermal(field, thresholds=thresholds)
        _verify_interface_schema(analysis.schema_version, analysis.metadata)
        return {
            "schema_version": analysis.schema_version,
            "t_s": field.t_s.tolist(),
            "max_temperature_K": analysis.max_temperature_K,
            "min_temperature_K": analysis.min_temperature_K,
            "max_gradient_K_per_m": analysis.max_gradient_K_per_m,
            "hotspot_coordinates_m": list(analysis.hotspot_coordinates_m),
            "max_gradient_coordinates_m": list(analysis.max_gradient_coordinates_m),
            "spatial_variation_K": analysis.spatial_variation_K.tolist(),
            "severity": analysis.severity,
            "flags": dict(analysis.flags),
            "thresholds_used": {
                "max_temperature_K": analysis.thresholds_used.max_temperature_K,
                "max_gradient_K_per_m": analysis.thresholds_used.max_gradient_K_per_m,
                "max_deviation_K": analysis.thresholds_used.max_deviation_K,
                "max_uncertainty_K": analysis.thresholds_used.max_uncertainty_K,
                "is_illustrative": analysis.thresholds_used.is_illustrative,
            },
            "units": dict(analysis.units),
            "metadata": analysis.metadata.to_dict(),
        }

    @application.post(
        "/api/v1/reliability/assess",
        response_model=ReliabilityAssessmentResponse,
        responses={
            400: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["reliability"],
    )
    def assess_reliability(
        payload: ReliabilityAssessmentRequest,
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
    ) -> dict[str, object]:
        """Evaluate pointwise prediction uncertainty and out-of-range reliability flags."""
        conditions = (
            replace(runtime.conditions, h_scale=payload.h_scale)
            if payload.h_scale is not None
            else runtime.conditions
        )
        material = _resolve_material(payload.material, runtime.material)
        assessment = runtime.engine.assess_reliability(
            np.asarray(payload.x_m, dtype=np.float64),
            np.asarray(payload.y_m, dtype=np.float64),
            np.asarray(payload.t_s, dtype=np.float64),
            conditions,
            material,
        )
        _verify_interface_schema(assessment.schema_version, assessment.metadata)
        return {
            "schema_version": assessment.schema_version,
            "count": int(assessment.uncertainty_K.size),
            "uncertainty_K": assessment.uncertainty_K.tolist(),
            "is_reliable": assessment.is_reliable.tolist(),
            "reliability_flags": {
                name: flags.tolist() for name, flags in assessment.reliability_flags.items()
            },
            "diagnostics": dict(assessment.diagnostics),
            "units": dict(assessment.units),
            "metadata": assessment.metadata.to_dict(),
        }

    @application.post(
        "/api/v1/sensors/ingest/csv",
        response_model=SensorIngestionResponse,
        response_model_exclude_none=True,
        responses={
            400: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["sensors"],
    )
    def ingest_sensors_csv(
        payload: SensorCsvIngestionRequest,
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object]:
        """Parse and validate CSV sensor observations against the ObservationBatch contract."""
        material = _resolve_material(payload.material, runtime.material)
        batch = parse_sensor_csv(
            payload.csv_content,
            runtime.conditions,
            known_material=material,
            noise_std_K=payload.noise_std_K,
        )
        return _build_ingestion_response(
            batch,
            source_format="csv",
            db=db,
            persist=payload.persist,
            label=payload.label,
        )

    @application.post(
        "/api/v1/sensors/ingest/json",
        response_model=SensorIngestionResponse,
        response_model_exclude_none=True,
        responses={
            400: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["sensors"],
    )
    def ingest_sensors_json(
        payload: SensorJsonIngestionRequest,
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object]:
        """Parse and validate JSON sensor observations against the ObservationBatch contract."""
        material = _resolve_material(payload.material, runtime.material)
        raw_payload = payload.model_dump(
            exclude={"material", "persist", "label"}, exclude_none=True
        )
        batch = parse_sensor_json(
            raw_payload,
            runtime.conditions,
            known_material=material,
            noise_std_K=payload.noise_std_K,
        )
        return _build_ingestion_response(
            batch,
            source_format="json",
            db=db,
            persist=payload.persist,
            label=payload.label,
        )

    @application.get(
        "/api/v1/sensors/batches",
        response_model=SensorBatchListResponse,
        responses=_LIST_ERROR_RESPONSES,
        tags=["sensors"],
    )
    def list_sensor_batches(
        db: Annotated[Session, Depends(get_db_session)],
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
        source_format: Annotated[Literal["csv", "json"] | None, Query()] = None,
    ) -> dict[str, object]:
        """List persisted sensor observation batches ordered from newest to oldest."""
        records = list_sensor_batch_records(
            db, limit=limit, offset=offset, source_format=source_format
        )
        return {
            "schema_version": INTERFACE_SCHEMA_VERSION,
            "batches": [batch_record_to_metadata_dict(record) for record in records],
        }

    @application.get(
        "/api/v1/sensors/batches/{batch_id}",
        response_model=SensorIngestionResponse,
        response_model_exclude_none=True,
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["sensors"],
    )
    def get_sensor_batch(
        batch_id: PositiveResourceId,
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object] | JSONResponse:
        """Retrieve a persisted sensor observation batch and its SI observations by ID."""
        record = get_sensor_batch_record(db, batch_id)
        if record is None:
            return _not_found_response("Sensor batch", batch_id)
        return batch_record_to_detail_dict(record, runtime.conditions)

    @application.delete(
        "/api/v1/sensors/batches/{batch_id}",
        response_model=SensorBatchDeleteResponse,
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["sensors"],
    )
    def delete_sensor_batch(
        batch_id: PositiveResourceId,
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object] | JSONResponse:
        """Delete a persisted sensor observation batch and its child rows by ID."""
        if not delete_sensor_batch_record(db, batch_id):
            return _not_found_response("Sensor batch", batch_id)
        return {
            "schema_version": INTERFACE_SCHEMA_VERSION,
            "deleted": True,
            "batch_id": batch_id,
        }

    @application.post(
        "/api/v1/sensors/batches/{batch_id}/estimate",
        response_model=ParameterEstimateResponse,
        responses={
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["sensors"],
    )
    def estimate_batch_parameters(
        batch_id: PositiveResourceId,
        payload: ParameterEstimateRequest,
        runtime: Annotated[ScientificRuntime, Depends(get_scientific_runtime)],
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object] | JSONResponse:
        """Estimate thermal parameters from a persisted sensor observation batch."""
        record = get_sensor_batch_record(db, batch_id)
        if record is None:
            return _not_found_response("Sensor batch", batch_id)
        material = _resolve_material(payload.material, runtime.material)
        observations = to_observation_batch(record, runtime.conditions, known_material=material)
        result = runtime.engine.estimate_parameters(
            observations,
            estimate_alpha=payload.estimate_alpha,
            estimate_h=payload.estimate_h,
        )
        _verify_interface_schema(result.schema_version, result.metadata)
        return {
            "schema_version": result.schema_version,
            "batch_id": batch_id,
            "estimates": {name: float(val) for name, val in result.estimates.items()},
            "uncertainties": {name: float(val) for name, val in result.uncertainties.items()},
            "units": dict(result.units),
            "sensitivity": _sanitize_json_value(result.sensitivity),
            "identifiability_warnings": list(result.identifiability_warnings),
            "converged": bool(result.converged),
            "metadata": result.metadata.to_dict(),
        }

    @application.get(
        "/api/v1/runs",
        response_model=PredictionRunListResponse,
        responses=_LIST_ERROR_RESPONSES,
        tags=["runs"],
    )
    def list_runs(
        db: Annotated[Session, Depends(get_db_session)],
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
        run_type: Annotated[Literal["field", "pointwise"] | None, Query()] = None,
    ) -> dict[str, object]:
        """List persisted thermal prediction runs ordered from newest to oldest."""
        records = list_prediction_runs(db, limit=limit, offset=offset, run_type=run_type)
        return {
            "schema_version": INTERFACE_SCHEMA_VERSION,
            "runs": [run_record_to_dict(record) for record in records],
        }

    @application.get(
        "/api/v1/runs/{run_id}",
        response_model=PredictionRunSummaryResponse,
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["runs"],
    )
    def get_run(
        run_id: PositiveResourceId,
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object] | JSONResponse:
        """Retrieve a persisted thermal prediction run summary by ID."""
        record = get_prediction_run(db, run_id)
        if record is None:
            return _not_found_response("Prediction run", run_id)
        return run_record_to_dict(record)

    @application.delete(
        "/api/v1/runs/{run_id}",
        response_model=PredictionRunDeleteResponse,
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["runs"],
    )
    def delete_run(
        run_id: PositiveResourceId,
        db: Annotated[Session, Depends(get_db_session)],
    ) -> dict[str, object] | JSONResponse:
        """Delete a persisted thermal prediction run by ID."""
        if not delete_prediction_run(db, run_id):
            return _not_found_response("Prediction run", run_id)
        return {
            "schema_version": INTERFACE_SCHEMA_VERSION,
            "deleted": True,
            "run_id": run_id,
        }

    return application


app = create_app()
