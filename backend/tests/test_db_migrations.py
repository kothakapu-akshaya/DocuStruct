"""Tests for additive SQLite migrations and expansion foundations (E02 / #11)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import text

from app.core import config as config_module
from app.db import migrations
from app.db.migrations import LATEST_SCHEMA_VERSION, apply_migrations, get_migration_status
from app.db.session import get_engine, init_db, reset_db_state


def _db_url(tmp_path: Path, name: str = "test.db") -> str:
    return f"sqlite:///{tmp_path / name}"


def _sqlite_connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _create_legacy_db(db_path: Path) -> None:
    """Create a pre-E02 database with legacy data/correction history."""

    conn = _sqlite_connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE documents (
                id VARCHAR(36) PRIMARY KEY,
                filename VARCHAR(255) NOT NULL,
                stored_name VARCHAR(128) NOT NULL,
                source_type VARCHAR(16) NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                file_size INTEGER NOT NULL,
                sha256 VARCHAR(64) NOT NULL,
                category VARCHAR(32) NOT NULL,
                category_override VARCHAR(32),
                route VARCHAR(32) NOT NULL,
                financial BOOLEAN NOT NULL DEFAULT 0,
                review_required BOOLEAN NOT NULL DEFAULT 0,
                validation_status VARCHAR(32) NOT NULL DEFAULT 'not_applicable',
                original_ocr_json TEXT NOT NULL,
                classification_json TEXT NOT NULL,
                original_extraction_json TEXT NOT NULL,
                current_extraction_json TEXT NOT NULL,
                processing_json TEXT NOT NULL DEFAULT '{}',
                search_text TEXT NOT NULL DEFAULT '',
                created_at VARCHAR(32) NOT NULL,
                updated_at VARCHAR(32) NOT NULL
            );
            CREATE TABLE corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id VARCHAR(36) NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                target_type VARCHAR(16) NOT NULL,
                target_name VARCHAR(64) NOT NULL,
                item_index INTEGER,
                old_value TEXT,
                new_value TEXT,
                reason VARCHAR(500),
                created_at VARCHAR(32) NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO documents (
                id, filename, stored_name, source_type, page_count, file_size, sha256,
                category, category_override, route, financial, review_required,
                validation_status, original_ocr_json, classification_json,
                original_extraction_json, current_extraction_json, processing_json,
                search_text, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "doc-1",
                "legacy-invoice.png",
                "doc-1.png",
                "image",
                1,
                1234,
                "abc123",
                "invoice",
                None,
                "financial_extraction",
                1,
                0,
                "ok",
                json.dumps({"text": "INVOICE TOTAL 40.70"}),
                json.dumps({"category": "invoice"}),
                json.dumps({"fields": {"total": {"value": "40.70"}}}),
                json.dumps({"fields": {"total": {"value": "40.70"}}}),
                json.dumps({"duration_ms": 10.0}),
                "legacy-invoice.png invoice total 40.70",
                "2026-12-01T10:00:00+00:00",
                "2026-12-01T10:00:00+00:00",
            ),
        )
        conn.execute(
            """
            INSERT INTO corrections (
                document_id, target_type, target_name, item_index,
                old_value, new_value, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "doc-1",
                "field",
                "total",
                None,
                "40.70",
                "41.70",
                "manual review",
                "2026-12-01T10:05:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_fresh_db_migration_is_idempotent(tmp_path: Path) -> None:
    db_url = _db_url(tmp_path)
    reset_db_state()
    try:
        first = init_db(db_url)
        second = init_db(db_url)

        assert first["current_version"] == LATEST_SCHEMA_VERSION
        assert second["current_version"] == LATEST_SCHEMA_VERSION
        assert second["applied_now"] == []

        engine = get_engine(db_url)
        with engine.begin() as conn:
            rows = conn.execute(
                text("SELECT version, name FROM schema_migrations ORDER BY version")
            ).fetchall()
        assert [int(row[0]) for row in rows] == list(
            range(1, LATEST_SCHEMA_VERSION + 1)
        )
        assert len(rows) == LATEST_SCHEMA_VERSION
    finally:
        reset_db_state()


def test_legacy_db_migrates_without_data_loss(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_legacy_db(db_path)
    db_url = f"sqlite:///{db_path}"

    reset_db_state()
    try:
        result = init_db(db_url)
        assert result["current_version"] == LATEST_SCHEMA_VERSION
        assert 1 in result["bootstrapped_versions"]
        assert 2 in result["applied_now"]

        engine = get_engine(db_url)
        with engine.begin() as conn:
            doc = conn.execute(
                text(
                    """
                    SELECT id, filename, category, original_extraction_json,
                           current_extraction_json, search_text
                    FROM documents WHERE id='doc-1'
                    """
                )
            ).fetchone()
            corrections = conn.execute(
                text(
                    """
                    SELECT target_type, target_name, old_value, new_value, reason
                    FROM corrections WHERE document_id='doc-1' ORDER BY id
                    """
                )
            ).fetchall()
            tables = {
                row[0]
                for row in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }

        assert doc is not None
        assert doc[0] == "doc-1"
        assert doc[1] == "legacy-invoice.png"
        assert doc[2] == "invoice"
        assert json.loads(doc[3])["fields"]["total"]["value"] == "40.70"
        assert json.loads(doc[4])["fields"]["total"]["value"] == "40.70"
        assert "legacy-invoice.png" in doc[5]

        assert len(corrections) == 1
        assert tuple(corrections[0]) == ("field", "total", "40.70", "41.70", "manual review")

        assert "schema_migrations" in tables
        assert "template_versions" in tables
        assert "model_artifacts" in tables
    finally:
        reset_db_state()


def test_legacy_migration_is_idempotent_and_preserves_corrections(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_legacy_db(db_path)
    db_url = f"sqlite:///{db_path}"

    reset_db_state()
    try:
        init_db(db_url)
        init_db(db_url)
        engine = get_engine(db_url)
        status = get_migration_status(engine)
        assert status["current_version"] == LATEST_SCHEMA_VERSION
        assert status["pending_versions"] == []

        with engine.begin() as conn:
            doc_count = conn.execute(text("SELECT COUNT(*) FROM documents")).scalar_one()
            correction_count = conn.execute(text("SELECT COUNT(*) FROM corrections")).scalar_one()
            migration_rows = conn.execute(text("SELECT COUNT(*) FROM schema_migrations")).scalar_one()
        assert doc_count == 1
        assert correction_count == 1
        assert migration_rows == LATEST_SCHEMA_VERSION
    finally:
        reset_db_state()


def test_migration_failure_does_not_record_version(tmp_path: Path) -> None:
    db_url = _db_url(tmp_path)
    reset_db_state()

    bad = migrations.Migration(
        version=99,
        name="999_broken",
        description="Intentional test failure",
        apply=lambda conn: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    original = migrations.MIGRATIONS
    original_latest = migrations.LATEST_SCHEMA_VERSION
    try:
        # Apply real migrations first, then inject a broken pending migration.
        init_db(db_url)
        migrations.MIGRATIONS = original + (bad,)
        migrations.LATEST_SCHEMA_VERSION = bad.version
        engine = get_engine(db_url)
        with pytest.raises(RuntimeError, match="boom"):
            apply_migrations(engine)

        status = get_migration_status(get_engine(db_url))
        assert 99 not in status["applied_versions"]
        assert status["current_version"] == LATEST_SCHEMA_VERSION

        with get_engine(db_url).begin() as conn:
            row = conn.execute(
                text("SELECT COUNT(*) FROM schema_migrations WHERE version=99")
            ).scalar_one()
        assert row == 0
    finally:
        migrations.MIGRATIONS = original
        migrations.LATEST_SCHEMA_VERSION = original_latest
        reset_db_state()


def test_partial_migration_changes_roll_back_and_retry_succeeds(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_legacy_db(db_path)
    db_url = f"sqlite:///{db_path}"
    reset_db_state()

    def partial_then_fail(conn) -> None:
        conn.execute(
            text(
                """
                CREATE TABLE temp_partial_migration (
                    id INTEGER PRIMARY KEY,
                    note TEXT
                )
                """
            )
        )
        conn.execute(
            text("INSERT INTO temp_partial_migration (id, note) VALUES (1, 'partial')")
        )
        conn.execute(text("ALTER TABLE documents ADD COLUMN temp_new_column TEXT"))
        raise RuntimeError("boom after partial changes")

    bad = migrations.Migration(
        version=99,
        name="999_partial_then_fail",
        description="Intentional failure after partial schema/data changes",
        apply=partial_then_fail,
    )

    original = migrations.MIGRATIONS
    original_latest = migrations.LATEST_SCHEMA_VERSION
    try:
        init_db(db_url)
        migrations.MIGRATIONS = original + (bad,)
        migrations.LATEST_SCHEMA_VERSION = bad.version
        engine = get_engine(db_url)

        with pytest.raises(RuntimeError, match="boom after partial changes"):
            apply_migrations(engine)

        # Failed migration is not recorded and partial schema/data changes rolled back.
        status = get_migration_status(get_engine(db_url))
        assert 99 not in status["applied_versions"]
        assert status["current_version"] == LATEST_SCHEMA_VERSION
        with engine.begin() as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }
            columns = {
                row[1]
                for row in conn.execute(text("PRAGMA table_info(documents)")).fetchall()
            }
            doc_count = conn.execute(text("SELECT COUNT(*) FROM documents")).scalar_one()
            correction_count = conn.execute(
                text("SELECT COUNT(*) FROM corrections")
            ).scalar_one()
        assert "temp_partial_migration" not in tables
        assert "temp_new_column" not in columns
        assert doc_count == 1
        assert correction_count == 1

        # Safe retry: same version can be retried after the failure is fixed.
        fixed = migrations.Migration(
            version=99,
            name="999_partial_then_fail",
            description="Fixed migration after rollback",
            apply=lambda conn: conn.execute(
                text(
                    "CREATE TABLE IF NOT EXISTS recovered_after_retry (id INTEGER PRIMARY KEY)"
                )
            ),
        )
        migrations.MIGRATIONS = original + (fixed,)
        migrations.LATEST_SCHEMA_VERSION = fixed.version
        retry = apply_migrations(get_engine(db_url))
        assert retry["current_version"] == 99
        assert retry["applied_now"] == [99]

        with get_engine(db_url).begin() as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }
        assert "recovered_after_retry" in tables
        assert "temp_partial_migration" not in tables

        with get_engine(db_url).begin() as conn:
            docs = conn.execute(
                text("SELECT id, filename FROM documents ORDER BY id")
            ).fetchall()
            corrections = conn.execute(
                text(
                    "SELECT document_id, target_type, target_name, old_value, new_value "
                    "FROM corrections ORDER BY id"
                )
            ).fetchall()
        assert [tuple(row) for row in docs] == [("doc-1", "legacy-invoice.png")]
        assert [tuple(row) for row in corrections] == [
            ("doc-1", "field", "total", "40.70", "41.70")
        ]
    finally:
        migrations.MIGRATIONS = original
        migrations.LATEST_SCHEMA_VERSION = original_latest
        reset_db_state()


def test_migration_disabling_behaves_as_documented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "legacy.db"
    _create_legacy_db(db_path)
    db_url = f"sqlite:///{db_path}"

    settings = config_module.Settings(schema_migrations_enabled=False)
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    reset_db_state()
    try:
        result = init_db(db_url)
        assert result["skipped"] is True
        assert result["current_version"] == 0
        assert result["latest_version"] == LATEST_SCHEMA_VERSION
        assert result["pending"] == list(range(1, LATEST_SCHEMA_VERSION + 1))

        engine = get_engine(db_url)
        with engine.begin() as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }
            migration_rows = conn.execute(
                text("SELECT COUNT(*) FROM schema_migrations")
            ).scalar_one()
            doc_count = conn.execute(text("SELECT COUNT(*) FROM documents")).scalar_one()
            correction_count = conn.execute(
                text("SELECT COUNT(*) FROM corrections")
            ).scalar_one()
        # Declared tables may exist (additive create_all), but migration versions are not recorded.
        assert "documents" in tables
        assert "corrections" in tables
        assert "schema_migrations" in tables
        assert migration_rows == 0
        assert doc_count == 1
        assert correction_count == 1
    finally:
        reset_db_state()


def test_metadata_tables_accept_versioned_records(tmp_path: Path) -> None:
    db_url = _db_url(tmp_path)
    reset_db_state()
    try:
        init_db(db_url)
        engine = get_engine(db_url)
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO template_versions (
                        template_id, version, name, status, task, schema_json,
                        checksum, description, created_at, updated_at
                    ) VALUES (:template_id, :version, :name, :status, :task, :schema_json,
                              :checksum, :description, :created_at, :updated_at)
                    """
                ),
                {
                    "template_id": "built_in.financial",
                    "version": "1.0.0",
                    "name": "Financial template",
                    "status": "active",
                    "task": "extraction",
                    "schema_json": json.dumps({"fields": ["total"]}),
                    "checksum": "abc",
                    "description": "Built-in financial template metadata",
                    "created_at": "2026-12-13T00:00:00+00:00",
                    "updated_at": "2026-12-13T00:00:00+00:00",
                },
            )
            conn.execute(
                text(
                    """
                    INSERT INTO model_artifacts (
                        name, version, task, engine_family, artifact_path, artifact_hash,
                        config_json, metrics_json, source, active, created_at
                    ) VALUES (:name, :version, :task, :engine_family, :artifact_path, :artifact_hash,
                              :config_json, :metrics_json, :source, :active, :created_at)
                    """
                ),
                {
                    "name": "invoice_classifier",
                    "version": "v1",
                    "task": "classification",
                    "engine_family": "sklearn",
                    "artifact_path": "model-cache/classification/model.joblib",
                    "artifact_hash": "sha256:test",
                    "config_json": json.dumps({"seed": 20261212}),
                    "metrics_json": json.dumps({"macro_f1": 1.0}),
                    "source": "local_training",
                    "active": True,
                    "created_at": "2026-12-13T00:00:00+00:00",
                },
            )

        with engine.begin() as conn:
            template = conn.execute(
                text("SELECT template_id, version, status FROM template_versions")
            ).fetchone()
            artifact = conn.execute(
                text("SELECT name, version, task, active FROM model_artifacts")
            ).fetchone()
        assert tuple(template) == ("built_in.financial", "1.0.0", "active")
        assert tuple(artifact) == ("invoice_classifier", "v1", "classification", 1)
    finally:
        reset_db_state()


def test_config_defaults_preserve_offline_localhost_behavior() -> None:
    settings = config_module.Settings()

    assert settings.host == "127.0.0.1"
    assert settings.schema_migrations_enabled is True
    assert settings.enable_template_extraction is False
    assert settings.enable_handwriting_ocr is False
    assert settings.enable_training_workflows is False
    assert "http://127.0.0.1:5173" in settings.allowed_origins
    assert "http://localhost:5173" in settings.allowed_origins
