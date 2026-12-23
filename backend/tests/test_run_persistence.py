"""Unit tests for SQLite and SQLAlchemy prediction run history persistence."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.orm import Session

from backend.app.database import create_db_engine, create_session_factory, init_db
from backend.app.models import PredictionRunRecord
from backend.app.run_repository import (
    delete_prediction_run,
    get_prediction_run,
    list_prediction_runs,
    run_record_to_dict,
    save_prediction_run,
)
from backend.inference import DummyThermalEngine, FieldGridSpec, ValidationError
from backend.physics import UNITS, MaterialProperties, ReferenceScales, ThermalConditions

pytest_plugins = ["backend.tests.fixtures.interface_fixtures"]


@pytest.fixture
def db_session(tmp_path: Path) -> Iterator[Session]:
    """Provide an isolated temporary SQLite database session for each test."""
    db_path = tmp_path / "test_runs.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_save_and_retrieve_field_prediction_run(
    db_session: Session,
    dummy_engine: DummyThermalEngine,
    sample_grid: FieldGridSpec,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify saving and retrieving a FieldPredictionResult run summary in SQLite."""
    conditions, material, _ = default_problem
    field = dummy_engine.predict_field(sample_grid, conditions, material)

    saved = save_prediction_run(
        db_session,
        field,
        conditions,
        material,
        label="  nominal_field_run  ",
    )
    assert isinstance(saved, PredictionRunRecord)
    assert saved.id is not None
    assert saved.run_type == "field"
    assert saved.label == "nominal_field_run"
    assert saved.case_name == conditions.case_name
    assert saved.is_dummy is True
    assert saved.point_count == field.temperature_K.size
    assert saved.min_temperature_K == pytest.approx(float(np.min(field.temperature_K)))
    assert saved.max_temperature_K == pytest.approx(float(np.max(field.temperature_K)))

    loaded = get_prediction_run(db_session, saved.id)
    assert loaded is not None
    serialized = run_record_to_dict(loaded)
    assert serialized["run_id"] == saved.id
    assert serialized["run_type"] == "field"
    assert serialized["material"]["k_W_per_mK"] == material.k_W_per_mK
    assert serialized["units"]["max_temperature_K"] == UNITS["temperature"]


def test_list_filter_and_delete_prediction_runs(
    db_session: Session,
    dummy_engine: DummyThermalEngine,
    sample_grid: FieldGridSpec,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify listing, run_type filtering, pagination, and deletion of prediction runs."""
    conditions, material, _ = default_problem
    field_res = dummy_engine.predict_field(sample_grid, conditions, material)
    point_res = dummy_engine.predict(
        np.array([0.005, 0.015], dtype=np.float64),
        np.array([0.002, 0.008], dtype=np.float64),
        np.array([4.0, 12.0], dtype=np.float64),
        conditions,
        material,
    )

    first = save_prediction_run(db_session, field_res, conditions, material, label="")
    second = save_prediction_run(db_session, point_res, conditions, material, label="probe")

    assert first.label is None
    assert second.run_type == "pointwise"
    assert second.point_count == 2

    all_desc = list_prediction_runs(db_session)
    assert [row.id for row in all_desc] == [second.id, first.id]

    only_field = list_prediction_runs(db_session, run_type="field")
    assert [row.id for row in only_field] == [first.id]

    paged = list_prediction_runs(db_session, limit=1, offset=1)
    assert [row.id for row in paged] == [first.id]

    assert delete_prediction_run(db_session, second.id) is True
    assert get_prediction_run(db_session, second.id) is None
    assert delete_prediction_run(db_session, second.id) is False


def test_run_repository_validation_errors(
    db_session: Session,
    dummy_engine: DummyThermalEngine,
    sample_grid: FieldGridSpec,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify invalid result types, labels, and query filters raise ValidationError."""
    conditions, material, _ = default_problem
    field_res = dummy_engine.predict_field(sample_grid, conditions, material)

    with pytest.raises(ValidationError):
        save_prediction_run(db_session, "not-a-result", conditions, material)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        save_prediction_run(db_session, field_res, conditions, material, label="x" * 129)
    with pytest.raises(ValidationError):
        list_prediction_runs(db_session, limit=0)
    with pytest.raises(ValidationError):
        list_prediction_runs(db_session, offset=-1)
    with pytest.raises(ValidationError):
        list_prediction_runs(db_session, run_type="invalid")
