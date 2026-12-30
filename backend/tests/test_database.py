"""Unit tests for SQLite/SQLAlchemy database configuration and session management."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import inspect, text

from backend.app import database, dependencies
from backend.inference.errors import ConfigurationError


def test_get_database_url_resolution_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify database URL resolution order, whitespace trimming, and blank-URL rejection."""
    monkeypatch.delenv(database.DATABASE_URL_ENV_VAR, raising=False)
    default_url = database.get_database_url()
    assert default_url.endswith(f"/{database.DEFAULT_SQLITE_FILENAME}")

    monkeypatch.setenv(database.DATABASE_URL_ENV_VAR, "   ")
    assert database.get_database_url() == default_url

    monkeypatch.setenv(database.DATABASE_URL_ENV_VAR, "  sqlite:///custom_env.db  ")
    assert database.get_database_url() == "sqlite:///custom_env.db"
    assert database.get_database_url("  sqlite:///explicit.db  ") == "sqlite:///explicit.db"

    with pytest.raises(ConfigurationError, match="must not be blank"):
        database.get_database_url("   ")


def test_create_db_engine_creates_nested_parent_dir_and_enforces_foreign_keys(
    tmp_path: Path,
) -> None:
    """Verify file-backed SQLite engine creates parent folders, tables, and FK pragma."""
    nested_db = tmp_path / "nested" / "storage" / "aerotwin.db"
    assert not nested_db.parent.exists()

    engine = database.create_db_engine(f"sqlite:///{nested_db.as_posix()}")
    try:
        assert nested_db.parent.is_dir()
        database.init_db(engine)
        database.init_db(engine)  # Idempotent schema initialization

        tables = set(inspect(engine).get_table_names())
        assert {"sensor_batches", "sensor_observations", "prediction_runs"} <= tables

        with engine.connect() as conn:
            fk_enabled = conn.execute(text("PRAGMA foreign_keys")).scalar_one()
        assert fk_enabled == 1
    finally:
        engine.dispose()


def test_create_db_engine_supports_memory_and_rejects_malformed_url() -> None:
    """Verify :memory: SQLite URLs work without disk folders and invalid URLs raise."""
    engine = database.create_db_engine("sqlite:///:memory:")
    try:
        database.init_db(engine)
        assert "sensor_batches" in inspect(engine).get_table_names()
    finally:
        engine.dispose()

    with pytest.raises(ConfigurationError, match="Invalid database URL"):
        database.create_db_engine("not-a-valid-database-url")


def test_get_db_session_rolls_back_and_closes_on_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify get_db_session uses configured URL and rolls back active transactions on error."""
    db_path = tmp_path / "session_lifecycle.db"
    monkeypatch.setenv(database.DATABASE_URL_ENV_VAR, f"sqlite:///{db_path.as_posix()}")
    database._cached_engine_and_factory.cache_clear()

    gen = dependencies.get_db_session()
    session = next(gen)
    rollback_calls = 0
    close_calls = 0
    original_rollback = session.rollback
    original_close = session.close

    def _spy_rollback() -> None:
        nonlocal rollback_calls
        rollback_calls += 1
        original_rollback()

    def _spy_close() -> None:
        nonlocal close_calls
        close_calls += 1
        original_close()

    monkeypatch.setattr(session, "rollback", _spy_rollback)
    monkeypatch.setattr(session, "close", _spy_close)

    try:
        with pytest.raises(RuntimeError, match="simulated failure"):
            gen.throw(RuntimeError("simulated failure"))
        assert rollback_calls == 1
        assert close_calls == 1
    finally:
        cached_engine, _ = database._cached_engine_and_factory(f"sqlite:///{db_path.as_posix()}")
        cached_engine.dispose()
        database._cached_engine_and_factory.cache_clear()
