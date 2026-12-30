"""SQLite and SQLAlchemy database configuration and session helpers."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.inference.errors import ConfigurationError

DEFAULT_SQLITE_FILENAME = "aerotwin.db"
DATABASE_URL_ENV_VAR = "AEROTWIN_DATABASE_URL"
REPO_ROOT = Path(__file__).resolve().parents[2]


class Base(DeclarativeBase):
    """Declarative base class for AeroTwin SQLAlchemy ORM models."""


def get_database_url(database_url: str | None = None) -> str:
    """Resolve the configured SQLAlchemy database URL, defaulting to local SQLite."""
    if database_url is not None:
        cleaned = database_url.strip()
        if not cleaned:
            raise ConfigurationError("database_url must not be blank")
        return cleaned
    env_url = os.getenv(DATABASE_URL_ENV_VAR)
    if env_url is not None:
        cleaned_env = env_url.strip()
        if cleaned_env:
            return cleaned_env
    default_db_path = REPO_ROOT / DEFAULT_SQLITE_FILENAME
    return f"sqlite:///{default_db_path.as_posix()}"


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy engine for SQLite (or compatible URLs)."""
    resolved_url = get_database_url(database_url)
    try:
        parsed_url = make_url(resolved_url)
    except ArgumentError as exc:
        raise ConfigurationError(f"Invalid database URL {resolved_url!r}: {exc}") from exc

    connect_args: dict[str, Any] = {}
    is_sqlite = parsed_url.drivername.startswith("sqlite")
    if is_sqlite:
        connect_args["check_same_thread"] = False
        db_target = parsed_url.database
        if db_target and db_target != ":memory:" and not db_target.startswith("file:"):
            Path(db_target).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(resolved_url, connect_args=connect_args, future=True)
    if is_sqlite:
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy sessionmaker bound to the provided engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all ORM tables on the target database if they do not already exist."""
    import backend.app.models  # noqa: F401  Ensure ORM models are registered on Base.metadata

    Base.metadata.create_all(bind=engine)


@lru_cache(maxsize=4)
def _cached_engine_and_factory(resolved_url: str) -> tuple[Engine, sessionmaker[Session]]:
    engine = create_db_engine(resolved_url)
    init_db(engine)
    return engine, create_session_factory(engine)


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return a cached sessionmaker initialized for the resolved database URL."""
    resolved_url = get_database_url(database_url)
    _, factory = _cached_engine_and_factory(resolved_url)
    return factory
