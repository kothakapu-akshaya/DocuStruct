"""Database engine, session factory and FastAPI dependency."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

_ENGINE_CACHE: dict[str, Engine] = {}
_FACTORY_CACHE: dict[str, sessionmaker[Session]] = {}


def _sqlite_pragmas(dbapi_connection, _record) -> None:  # pragma: no cover - driver hook
    # Disable pysqlite implicit transaction control so SQLAlchemy-managed
    # BEGIN/ROLLBACK can make DDL migrations atomic.
    dbapi_connection.isolation_level = None
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA journal_mode=WAL")
    finally:
        cursor.close()


def _sqlite_begin(conn) -> None:  # pragma: no cover - driver hook
    conn.exec_driver_sql("BEGIN")


def _ensure_sqlite_directory(url: str) -> None:
    parsed = make_url(url)
    if not parsed.drivername.startswith("sqlite"):
        return
    database = parsed.database
    if not database or database == ":memory:":
        return
    Path(database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def get_engine(url: str) -> Engine:
    """Return a cached SQLAlchemy engine for one database URL."""

    engine = _ENGINE_CACHE.get(url)
    if engine is not None:
        return engine
    _ensure_sqlite_directory(url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)
    if url.startswith("sqlite"):
        event.listen(engine, "connect", _sqlite_pragmas)
        event.listen(engine, "begin", _sqlite_begin)
    _ENGINE_CACHE[url] = engine
    return engine


def get_session_factory(url: str) -> sessionmaker[Session]:
    """Return a cached session factory for one database URL."""

    factory = _FACTORY_CACHE.get(url)
    if factory is not None:
        return factory
    factory = sessionmaker(
        bind=get_engine(url), autoflush=False, expire_on_commit=False
    )
    _FACTORY_CACHE[url] = factory
    return factory


def init_db(url: str) -> dict[str, object]:
    """Create missing tables and apply additive migrations.

    Safe to call repeatedly. Existing rows are preserved.
    """

    from app.core import config as config_module
    from app.db.migrations import LATEST_SCHEMA_VERSION, apply_migrations
    from app.db.models import Base

    engine = get_engine(url)
    Base.metadata.create_all(engine)
    if not config_module.get_settings().schema_migrations_enabled:
        return {
            "current_version": 0,
            "latest_version": LATEST_SCHEMA_VERSION,
            "applied_versions": [],
            "applied_now": [],
            "bootstrapped_versions": [],
            "pending": list(range(1, LATEST_SCHEMA_VERSION + 1)),
            "skipped": True,
        }
    return apply_migrations(engine)


def reset_db_state() -> None:
    """Dispose cached engines. Used by tests to isolate databases."""

    for engine in _ENGINE_CACHE.values():
        engine.dispose()
    _ENGINE_CACHE.clear()
    _FACTORY_CACHE.clear()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session."""

    from app.core.config import get_settings

    url = get_settings().database_url
    init_db(url)
    session = get_session_factory(url)()
    try:
        yield session
    finally:
        session.close()


__all__ = [
    "get_db",
    "get_engine",
    "get_session_factory",
    "init_db",
    "reset_db_state",
]
