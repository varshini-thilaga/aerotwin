"""Unit tests for SQLite and SQLAlchemy sensor observation persistence."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database import create_db_engine, create_session_factory, init_db
from backend.app.models import SensorBatchRecord, SensorObservationRow
from backend.app.sensor_ingestion import parse_sensor_csv, parse_sensor_json
from backend.app.sensor_repository import (
    batch_record_to_detail_dict,
    batch_record_to_metadata_dict,
    delete_sensor_batch_record,
    get_sensor_batch_record,
    list_sensor_batch_records,
    save_observation_batch,
    to_observation_batch,
)
from backend.inference import ObservationBatch, ValidationError
from backend.physics import MaterialProperties, ReferenceScales, ThermalConditions

pytest_plugins = ["backend.tests.fixtures.interface_fixtures"]


@pytest.fixture
def db_session(tmp_path: Path) -> Iterator[Session]:
    """Provide an isolated temporary SQLite database session for each test."""
    db_path = tmp_path / "test_sensors.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_save_and_retrieve_csv_observation_batch(
    db_session: Session,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify saving and reconstructing a CSV-ingested ObservationBatch in SQLite."""
    conditions, material, _ = default_problem
    csv_text = (
        "x_m,y_m,t_s,temperature_K,noise_std_K\n"
        "0.004,0.002,2.0,315.5,0.5\n"
        "0.012,0.006,10.0,480.0,1.2\n"
    )
    batch = parse_sensor_csv(csv_text, conditions, known_material=material)

    saved = save_observation_batch(
        db_session,
        batch,
        source_format="csv",
        label="  rig_run_1  ",
    )
    assert saved.id is not None
    assert saved.source_format == "csv"
    assert saved.label == "rig_run_1"
    assert saved.case_name == conditions.case_name
    assert saved.observation_count == 2

    loaded = get_sensor_batch_record(db_session, saved.id)
    assert loaded is not None
    reconstructed = to_observation_batch(loaded, conditions, known_material=material)
    assert isinstance(reconstructed, ObservationBatch)
    assert reconstructed.known_material == material
    np.testing.assert_allclose(reconstructed.x_m, [0.004, 0.012])
    np.testing.assert_allclose(reconstructed.y_m, [0.002, 0.006])
    np.testing.assert_allclose(reconstructed.t_s, [2.0, 10.0])
    np.testing.assert_allclose(reconstructed.temperature_K, [315.5, 480.0])
    assert isinstance(reconstructed.noise_std_K, np.ndarray)
    np.testing.assert_allclose(reconstructed.noise_std_K, [0.5, 1.2])

    detail = batch_record_to_detail_dict(loaded, conditions)
    assert detail["batch_id"] == saved.id
    assert detail["observation_count"] == 2
    assert detail["summary"]["has_noise_std"] is True


def test_save_json_batch_without_noise_and_list_pagination(
    db_session: Session,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify listing batches newest-first, pagination, and optional noise_std_K=None."""
    conditions, _, _ = default_problem
    batch_one = parse_sensor_json(
        [{"x_m": 0.005, "y_m": 0.005, "t_s": 5.0, "temperature_K": 340.0}],
        conditions,
    )
    batch_two = parse_sensor_json(
        {
            "x_m": [0.005, 0.015],
            "y_m": [0.003, 0.007],
            "t_s": [4.0, 14.0],
            "temperature_K": [330.0, 610.0],
        },
        conditions,
        noise_std_K=0.75,
    )

    first = save_observation_batch(db_session, batch_one, source_format="json", label="")
    second = save_observation_batch(db_session, batch_two, source_format="json", label="second")

    assert first.label is None
    listed = list_sensor_batch_records(db_session, limit=1, offset=0)
    assert [item.id for item in listed] == [second.id]
    meta = batch_record_to_metadata_dict(listed[0])
    assert meta["batch_id"] == second.id
    assert meta["label"] == "second"
    assert meta["observation_count"] == 2

    loaded_first = get_sensor_batch_record(db_session, first.id)
    assert loaded_first is not None
    reconstructed_first = to_observation_batch(loaded_first, conditions)
    assert reconstructed_first.noise_std_K is None

    csv_batch = parse_sensor_csv(
        "x_m,y_m,t_s,temperature_K\n0.01,0.005,6.0,360.0\n",
        conditions,
    )
    saved_csv = save_observation_batch(db_session, csv_batch, source_format="csv", label="csv_only")

    only_csv = list_sensor_batch_records(db_session, source_format="csv")
    assert [item.id for item in only_csv] == [saved_csv.id]

    only_json = list_sensor_batch_records(db_session, source_format="json")
    assert [item.id for item in only_json] == [second.id, first.id]


def test_cascade_delete_and_validation_errors(
    db_session: Session,
    default_problem: tuple[ThermalConditions, MaterialProperties, ReferenceScales],
) -> None:
    """Verify cascade delete removes child rows and invalid repository inputs fail."""
    conditions, _, _ = default_problem
    batch = parse_sensor_json(
        [{"x_m": 0.01, "y_m": 0.005, "t_s": 8.0, "temperature_K": 420.0}],
        conditions,
    )

    with pytest.raises(ValidationError):
        save_observation_batch(db_session, "not-a-batch", source_format="json")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        save_observation_batch(db_session, batch, source_format="yaml")
    with pytest.raises(ValidationError):
        save_observation_batch(db_session, batch, source_format="json", label=123)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        save_observation_batch(db_session, batch, source_format="json", label="x" * 129)
    with pytest.raises(ValidationError):
        list_sensor_batch_records(db_session, limit=0)
    with pytest.raises(ValidationError):
        list_sensor_batch_records(db_session, offset=-1)
    with pytest.raises(ValidationError):
        list_sensor_batch_records(db_session, source_format="yaml")

    saved = save_observation_batch(db_session, batch, source_format="json")
    assert get_sensor_batch_record(db_session, 99999) is None
    assert delete_sensor_batch_record(db_session, 99999) is False

    assert delete_sensor_batch_record(db_session, saved.id) is True
    assert get_sensor_batch_record(db_session, saved.id) is None
    remaining_rows = list(db_session.scalars(select(SensorObservationRow)).all())
    remaining_batches = list(db_session.scalars(select(SensorBatchRecord)).all())
    assert remaining_rows == []
    assert remaining_batches == []
