"""Additive SQLite schema migrations for local DocuStruct databases.

This module provides a small, idempotent migration runner for the local
single-user SQLite database. It is intentionally minimal:

- migrations are ordered and append-only
- applied versions are recorded in ``schema_migrations``
- legacy databases (existing ``documents``/``corrections`` tables created before
  the migration table existed) are bootstrapped as baseline without data loss
- migration failures are not recorded as applied

Rollback strategy: restore a backup copy of the SQLite DB and storage files.
Migrations are forward-only and additive; no destructive downgrade is performed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from sqlalchemy import Engine, text

MigrationFn = Callable[[object], None]


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    description: str
    apply: MigrationFn


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_schema_migrations_table(conn) -> None:
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name VARCHAR(128) NOT NULL UNIQUE,
                applied_at VARCHAR(32) NOT NULL
            )
            """
        )
    )


def _table_exists(conn, name: str) -> bool:
    row = conn.execute(
        text("SELECT name FROM sqlite_master WHERE type='table' AND name=:name"),
        {"name": name},
    ).fetchone()
    return row is not None


def _applied_versions(conn) -> set[int]:
    rows = conn.execute(text("SELECT version FROM schema_migrations")).fetchall()
    return {int(row[0]) for row in rows}


def _record_migration(conn, migration: Migration) -> None:
    conn.execute(
        text(
            """
            INSERT INTO schema_migrations (version, name, applied_at)
            VALUES (:version, :name, :applied_at)
            """
        ),
        {
            "version": migration.version,
            "name": migration.name,
            "applied_at": _utc_now_iso(),
        },
    )


def _migration_001_baseline(conn) -> None:
    """Baseline marker for pre-expansion databases.

    Existing MVP tables are created by SQLAlchemy metadata/create_all; this
    migration only records that the baseline schema is recognized.
    """

    # No-op: preserve existing data/schema.
    return None


def _migration_002_expansion_foundations(conn) -> None:
    """Create additive metadata tables used by expansion foundations."""

    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS template_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                template_id VARCHAR(128) NOT NULL,
                version VARCHAR(64) NOT NULL,
                name VARCHAR(255) NOT NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'draft',
                task VARCHAR(64) NOT NULL DEFAULT 'extraction',
                schema_json TEXT NOT NULL DEFAULT '{}',
                checksum VARCHAR(64),
                description TEXT,
                created_at VARCHAR(32) NOT NULL,
                updated_at VARCHAR(32) NOT NULL,
                CONSTRAINT uq_template_versions_id_version
                    UNIQUE (template_id, version)
            )
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_template_versions_template_id
            ON template_versions (template_id)
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS model_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(128) NOT NULL,
                version VARCHAR(64) NOT NULL,
                task VARCHAR(64) NOT NULL,
                engine_family VARCHAR(64),
                artifact_path TEXT,
                artifact_hash VARCHAR(128),
                config_json TEXT NOT NULL DEFAULT '{}',
                metrics_json TEXT NOT NULL DEFAULT '{}',
                source VARCHAR(255),
                active BOOLEAN NOT NULL DEFAULT 0,
                created_at VARCHAR(32) NOT NULL,
                CONSTRAINT uq_model_artifacts_name_version_task
                    UNIQUE (name, version, task)
            )
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_model_artifacts_name
            ON model_artifacts (name)
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_model_artifacts_task
            ON model_artifacts (task)
            """
        )
    )


def _column_exists(conn, table: str, column: str) -> bool:
    rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
    return any(row[1] == column for row in rows)


def _migration_003_storage_review_v2(conn) -> None:
    """Storage/review v2 columns and tables (#22 / #23).

    Additive only: three nullable/defaulted columns on ``documents`` (with a
    full-text backfill from the stored OCR payload so existing records stay
    searchable) plus the append-only audit and confidence-observation tables.
    Column creation is guarded because fresh databases already have these
    columns through SQLAlchemy ``create_all``.
    """

    if not _column_exists(conn, "documents", "template_id"):
        conn.execute(
            text("ALTER TABLE documents ADD COLUMN template_id VARCHAR(128)")
        )
    if not _column_exists(conn, "documents", "template_version"):
        conn.execute(
            text("ALTER TABLE documents ADD COLUMN template_version VARCHAR(64)")
        )
    if not _column_exists(conn, "documents", "full_text"):
        conn.execute(text("ALTER TABLE documents ADD COLUMN full_text TEXT"))
    # Backfill persisted full text for records created before this migration.
    # Parsed in Python (page payloads) instead of SQL/JSON1 so the migration
    # works on every bundled SQLite build.
    rows = conn.execute(
        text(
            "SELECT id, original_ocr_json FROM documents "
            "WHERE full_text IS NULL OR full_text = ''"
        )
    ).fetchall()
    for document_id, raw in rows:
        text_value = ""
        try:
            payload = json.loads(raw or "{}")
            pages = payload.get("pages") or []
            text_value = "\n\n".join(
                str(page.get("ocr", {}).get("text") or "") for page in pages
            )
        except (TypeError, ValueError):  # pragma: no cover - corrupt local row
            text_value = ""
        conn.execute(
            text("UPDATE documents SET full_text = :text WHERE id = :id"),
            {"text": text_value, "id": document_id},
        )
    conn.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_documents_template_id ON documents (template_id)"
        )
    )

    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS document_audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id VARCHAR(36) NOT NULL
                    REFERENCES documents (id) ON DELETE CASCADE,
                event_type VARCHAR(32) NOT NULL,
                template_id VARCHAR(128),
                template_version VARCHAR(64),
                schema_version VARCHAR(64),
                model_version VARCHAR(64),
                actor VARCHAR(255),
                payload_json TEXT NOT NULL DEFAULT '{}',
                created_at VARCHAR(32) NOT NULL
            )
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_document_audit_events_document_id
            ON document_audit_events (document_id)
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_document_audit_events_event_type
            ON document_audit_events (event_type)
            """
        )
    )

    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS confidence_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id VARCHAR(36) REFERENCES documents (id) ON DELETE CASCADE,
                scope VARCHAR(32) NOT NULL DEFAULT 'document',
                predicted_label VARCHAR(64),
                actual_label VARCHAR(64),
                confidence REAL,
                needs_review BOOLEAN NOT NULL DEFAULT 0,
                source VARCHAR(64),
                created_at VARCHAR(32) NOT NULL
            )
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE INDEX IF NOT EXISTS ix_confidence_observations_document_id
            ON confidence_observations (document_id)
            """
        )
    )


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="001_baseline",
        description="Baseline schema marker for existing documents/corrections tables.",
        apply=_migration_001_baseline,
    ),
    Migration(
        version=2,
        name="002_expansion_foundations",
        description="Add additive template_versions and model_artifacts metadata tables.",
        apply=_migration_002_expansion_foundations,
    ),
    Migration(
        version=3,
        name="003_storage_review_v2",
        description=(
            "Add document template/full-text columns, audit events and "
            "confidence observations for #22/#23."
        ),
        apply=_migration_003_storage_review_v2,
    ),
)

LATEST_SCHEMA_VERSION = MIGRATIONS[-1].version


def _bootstrap_legacy_database(conn, applied: set[int]) -> list[int]:
    """Mark baseline as applied for pre-migration databases with existing data."""

    bootstrapped: list[int] = []
    if 1 in applied:
        return bootstrapped
    has_legacy_tables = _table_exists(conn, "documents") or _table_exists(
        conn, "corrections"
    )
    if not has_legacy_tables:
        return bootstrapped
    baseline = MIGRATIONS[0]
    _record_migration(conn, baseline)
    applied.add(baseline.version)
    bootstrapped.append(baseline.version)
    return bootstrapped


def apply_migrations(engine: Engine) -> dict[str, object]:
    """Apply pending additive migrations and return a status summary."""

    applied_now: list[int] = []
    bootstrapped: list[int] = []

    with engine.begin() as conn:
        _ensure_schema_migrations_table(conn)
        applied = _applied_versions(conn)
        bootstrapped = _bootstrap_legacy_database(conn, applied)

        for migration in MIGRATIONS:
            if migration.version in applied:
                continue
            migration.apply(conn)
            _record_migration(conn, migration)
            applied.add(migration.version)
            applied_now.append(migration.version)

        current_version = max(applied) if applied else 0

    return {
        "current_version": current_version,
        "latest_version": LATEST_SCHEMA_VERSION,
        "applied_versions": sorted(applied),
        "applied_now": applied_now,
        "bootstrapped_versions": bootstrapped,
        "pending": [],
    }


def get_migration_status(engine: Engine) -> dict[str, object]:
    """Return migration status without applying pending migrations."""

    with engine.begin() as conn:
        _ensure_schema_migrations_table(conn)
        applied = _applied_versions(conn)
        has_legacy_tables = _table_exists(conn, "documents") or _table_exists(
            conn, "corrections"
        )
        pending = [m.version for m in MIGRATIONS if m.version not in applied]
        # Legacy DBs without recorded baseline will bootstrap baseline on apply.
        if has_legacy_tables and 1 not in applied and 1 in pending:
            # Keep pending accurate for status; apply_migrations() will bootstrap.
            pass
        current_version = max(applied) if applied else 0
    return {
        "current_version": current_version,
        "latest_version": LATEST_SCHEMA_VERSION,
        "applied_versions": sorted(applied),
        "pending_versions": pending,
        "has_legacy_tables": has_legacy_tables,
    }


__all__ = [
    "LATEST_SCHEMA_VERSION",
    "MIGRATIONS",
    "apply_migrations",
    "get_migration_status",
]
