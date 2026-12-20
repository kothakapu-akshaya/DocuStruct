"""Storage, correction, search, export, review and audit tests (#22 / #23).

Covers the v2 integration of template/generic/financial/MediScript extraction
into the persistent document library:

- additive migration 003 (template/full-text columns, audit and calibration
  tables) with legacy-record preservation and full-text backfill;
- template selection at upload with persistent full text, dynamic fields and
  tables; the legacy upload contract unchanged when no template is selected;
- full-text plus structured-field search with pagination;
- append-only dynamic field/table corrections with audit metadata;
- the review queue with reason codes, the audit trail and calibration inputs;
- all four export formats carrying the expanded records and staying
  formula-injection safe;
- medical verification enforcement on persisted documents, export paths and
  finalization, including invalidation after a relevant correction.

All fixtures are synthetic; no PHI or real documents are used.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy import create_engine, text

from app.core import config as config_module
from app.db.migrations import LATEST_SCHEMA_VERSION, apply_migrations
from app.db.session import get_session_factory, init_db, reset_db_state
from app.main import create_app
from app.services import medical as medical_service
from app.services import ocr as ocr_service
from app.services import processing as processing_service
from app.services.classification.service import ClassificationPrediction
from app.services.ocr import OcrRun, PageOcrResult
from app.services.preprocess import PreprocessResult
from app.services.quality import QualityReport
from tests.helpers import ocr_from_lines

INVOICE_LINES = [
    "ACME SUPPLIES",
    "Invoice No: INV-2026-0042",
    "Date: 2026-12-01",
    "Bill To: Blue Oak Ltd",
    "Description        Qty   Unit Price   Amount",
    "Printer paper        2       12.50      25.00",
    "Blue pens           10        1.20      12.00",
    "Subtotal: 37.00",
    "Tax: 3.70",
    "Total: 40.70",
]

LETTER_LINES = [
    "Green Field Realty",
    "Reference: RF-2026-0007",
    "Dear Customer,",
    "Thank you for your enquiry about the depot lease.",
    "We will respond by 2026-12-31.",
]

_MED_HEADER = (
    f"{'Serial':<8}{'Medicine':<12}{'Days':<6}"
    f"{'Morning':<10}{'Afternoon':<10}{'Night':<7}Quantity"
)
_MED_ROWS = [
    f"{1:<8}{'Paracetamol':<12}{5:<6}{1:<10}{0:<10}{1:<7}500 mg",
    f"{2:<8}{'ORS':<12}{3:<6}{0:<10}{1:<10}{1:<7}1 sachet",
]
MEDICAL_LINES = [
    "MEDISCRIPT CLINIC (SYNTHETIC FIXTURE)",
    "Date: 2026-12-20",
    "Time: 09:30",
    "Patient reference: SYN-PAT-0042",
    "Tests: CBC, RBS",
    "Blood pressure: 120/80",
    "Pulse: 78",
    "RBS: 96",
    "Weight: 62.5",
    "Height: 168",
    "Last food: Bread and tea",
    "Last food time: 08:00",
    "Doctor name: Dr Synthetic Test",
    "Diagnosis: Viral fever (synthetic)",
    _MED_HEADER,
    *_MED_ROWS,
]
#: A required medical value is omitted: nothing may be fabricated.
MEDICAL_MISSING_DIAGNOSIS = [
    line for line in MEDICAL_LINES if not line.startswith("Diagnosis:")
]


def _quality() -> QualityReport:
    return QualityReport(
        width=1000,
        height=1000,
        mean_brightness=200.0,
        contrast=50.0,
        blur_score=500.0,
        issues=(),
    )


def _preprocess() -> PreprocessResult:
    from PIL import Image

    return PreprocessResult(image=Image.new("RGB", (10, 10), (255, 255, 255)), steps=("noop",))


def _fake_ocr_run(lines: list[str], *, filename: str = "doc.png") -> OcrRun:
    ocr = ocr_from_lines(lines, confidence=0.96)
    page = PageOcrResult(0, 1000, 1000, _quality(), _preprocess(), ocr)
    return OcrRun(
        filename=filename,
        engine="synthetic",
        source_type="image",
        pages=[page],
        duration_ms=5.0,
    )


@pytest.fixture()
def app_ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_url = f"sqlite:///{tmp_path / 'storage_review.db'}"
    settings = config_module.Settings(
        storage_dir=str(tmp_path / "storage"),
        database_url=db_url,
        enable_template_extraction=True,
    )
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    reset_db_state()
    init_db(db_url)
    app = create_app()
    yield app, settings
    reset_db_state()


@pytest.fixture()
def client(app_ctx):
    app, _settings = app_ctx
    with TestClient(app) as test_client:
        yield test_client


def _install_pipeline(
    monkeypatch: pytest.MonkeyPatch, lines: list[str], *, category: str = "invoice"
) -> None:
    """Stub OCR and the classifier while keeping the real extraction pipeline."""

    def fake_run_ocr(data, filename, **kwargs):
        return _fake_ocr_run(lines, filename=filename)

    class _StubClassifier:
        def classify(self, text, review_threshold=0.55, margin_threshold=0.08):
            return ClassificationPrediction(
                category=category,
                model_version="test-model-1",
                confidence=0.93,
                confidence_type="calibrated_probability",
                review_required=False,
                route=(
                    "financial_extraction"
                    if category in {"invoice", "bill", "receipt"}
                    else "generic_extraction"
                ),
                alternatives=[],
                uncertainty={},
                text_length=len(text),
            )

    monkeypatch.setattr(processing_service, "run_ocr", fake_run_ocr)
    monkeypatch.setattr(processing_service, "get_classifier", lambda: _StubClassifier())


def _upload(
    client: TestClient,
    lines: list[str],
    *,
    category: str = "invoice",
    **form: Any,
) -> dict[str, Any]:
    response = client.post(
        "/api/documents",
        files={"file": ("doc.png", b"synthetic-bytes", "image/png")},
        data={"engine": "rapidocr", "preprocess": "true", **form},
    )
    assert response.status_code == 201, response.text
    return response.json()


# --------------------------------------------------------------------------- #
# Migration
# --------------------------------------------------------------------------- #

_LEGACY_DOCUMENTS_DDL = """
CREATE TABLE documents (
    id VARCHAR(36) PRIMARY KEY,
    filename VARCHAR(255) NOT NULL,
    stored_name VARCHAR(128) NOT NULL,
    source_type VARCHAR(16) NOT NULL,
    page_count INTEGER NOT NULL,
    file_size INTEGER NOT NULL,
    sha256 VARCHAR(64) NOT NULL,
    category VARCHAR(32) NOT NULL,
    category_override VARCHAR(32),
    route VARCHAR(32) NOT NULL,
    financial BOOLEAN NOT NULL,
    review_required BOOLEAN NOT NULL,
    validation_status VARCHAR(32) NOT NULL,
    original_ocr_json TEXT NOT NULL,
    classification_json TEXT NOT NULL,
    original_extraction_json TEXT NOT NULL,
    current_extraction_json TEXT NOT NULL,
    processing_json TEXT NOT NULL,
    search_text TEXT NOT NULL,
    created_at VARCHAR(32) NOT NULL,
    updated_at VARCHAR(32) NOT NULL
)
"""


def test_migration_003_preserves_legacy_records_and_backfills_full_text(
    tmp_path: Path,
) -> None:
    """Existing rows stay readable and gain persisted full text (#22)."""

    path = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{path}")
    with engine.begin() as conn:
        conn.exec_driver_sql(_LEGACY_DOCUMENTS_DDL)
        payload = json.dumps(
            {
                "pages": [
                    {"index": 0, "ocr": {"text": "Legacy invoice text ACME"}},
                    {"index": 1, "ocr": {"text": "Total 12.00"}},
                ]
            }
        )
        conn.exec_driver_sql(
            """
            INSERT INTO documents (
                id, filename, stored_name, source_type, page_count, file_size,
                sha256, category, category_override, route, financial,
                review_required, validation_status, original_ocr_json,
                classification_json, original_extraction_json,
                current_extraction_json, processing_json, search_text,
                created_at, updated_at
            ) VALUES (
                'legacy-1', 'legacy.png', 'legacy-1.png', 'image', 2, 10,
                'abc123', 'invoice', NULL, 'financial_extraction', 1, 0, 'ok',
                :ocr, '{}', '{}', '{}', '{}', 'legacy invoice text acme',
                '2026-01-01T00:00:00', '2026-01-01T00:00:00'
            )
            """,
            {"ocr": payload},
        )

    status = apply_migrations(engine)

    assert status["current_version"] == LATEST_SCHEMA_VERSION
    assert 3 in status["applied_versions"]
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT template_id, template_version, full_text FROM documents "
                "WHERE id = 'legacy-1'"
            )
        ).fetchone()
        assert row[0] is None
        assert row[1] is None
        assert row[2] == "Legacy invoice text ACME\n\nTotal 12.00"
        tables = {
            item[0]
            for item in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            )
        }
        assert {"document_audit_events", "confidence_observations"} <= tables
    engine.dispose()

    # A second run must be idempotent (no duplicate column errors).
    engine = create_engine(f"sqlite:///{path}")
    status = apply_migrations(engine)
    assert status["applied_now"] == []
    engine.dispose()


# --------------------------------------------------------------------------- #
# Template integration into the document library
# --------------------------------------------------------------------------- #


def test_template_upload_persists_dynamic_fields_tables_and_full_text(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, INVOICE_LINES)

    body = _upload(client, INVOICE_LINES, template_id="built_in.financial")

    assert body["template_id"] == "built_in.financial"
    assert body["template_version"]
    assert body["route"] == "template_extraction"
    assert body["financial"] is True
    assert body["extraction"]["fields"], "template fields must be persisted"
    assert "acme supplies" in body["full_text"].lower()
    assert body["processing"]["model_version"] == "test-model-1"
    assert body["processing"]["ocr_engine"] == "synthetic"


def test_generic_profile_upload_persists_full_text(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, LETTER_LINES, category="general_document")

    body = _upload(client, LETTER_LINES, template_id="generic")

    assert body["template_id"] == "generic"
    assert body["extraction"]["kind"] in {"generic", "profile"}
    assert "depot lease" in body["full_text"].lower()
    assert body["original_extraction"] == body["extraction"]


def test_upload_without_template_keeps_the_legacy_contract(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, INVOICE_LINES)

    body = _upload(client, INVOICE_LINES)

    assert body["template_id"] is None
    assert body["template_version"] is None
    assert body["financial"] is True
    assert body["extraction"]["fields"]["total"]["value"] == "40.70"
    assert "line_items" in body["extraction"]
    assert "tables" not in body["extraction"]


def test_template_upload_requires_the_enable_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_url = f"sqlite:///{tmp_path / 'gated.db'}"
    settings = config_module.Settings(
        storage_dir=str(tmp_path / "storage"),
        database_url=db_url,
        enable_template_extraction=False,
    )
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    reset_db_state()
    init_db(db_url)
    _install_pipeline(monkeypatch, INVOICE_LINES)
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/documents",
            files={"file": ("doc.png", b"synthetic-bytes", "image/png")},
            data={"engine": "rapidocr", "template_id": "built_in.financial"},
        )
        assert response.status_code == 404
        assert "template extraction is disabled" in response.json()["detail"]
    reset_db_state()


def test_unknown_template_is_rejected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, INVOICE_LINES)
    response = client.post(
        "/api/documents",
        files={"file": ("doc.png", b"synthetic-bytes", "image/png")},
        data={"engine": "rapidocr", "template_id": "does.not.exist"},
    )
    assert response.status_code == 404


def test_handwriting_option_routes_to_the_mixed_engine(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, INVOICE_LINES)
    if "mixed" not in ocr_service.available_engines():
        # The handwriting/mixed option is honoured by the API and fails
        # closed when the optional handwriting stack is not provisioned.
        response = client.post(
            "/api/documents",
            files={"file": ("doc.png", b"synthetic-bytes", "image/png")},
            data={"engine": "rapidocr", "handwriting": "true"},
        )
        assert response.status_code == 400
        assert "mixed" in response.json()["detail"]
    else:
        body = _upload(client, INVOICE_LINES, handwriting="true")
        assert body["processing"]["handwriting"] is True
        assert body["processing"]["ocr_engine"] == "mixed"


# --------------------------------------------------------------------------- #
# Search and pagination
# --------------------------------------------------------------------------- #


def test_search_supports_full_text_structured_fields_and_pagination(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, INVOICE_LINES)
    first = _upload(client, INVOICE_LINES, template_id="built_in.financial")
    _install_pipeline(monkeypatch, LETTER_LINES, category="general_document")
    second = _upload(client, LETTER_LINES, template_id="generic")

    # Full text (persisted OCR text) search.
    response = client.get("/api/documents", params={"q": "Printer paper"})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["items"][0]["id"] == first["id"]

    # Full text from the v2 generic profile.
    response = client.get("/api/documents", params={"q": "depot lease"})
    assert response.json()["items"][0]["id"] == second["id"]

    # Structured field filter.
    response = client.get(
        "/api/documents",
        params={"field_name": "total", "field_value": "40.70"},
    )
    assert response.json()["total"] == 1
    assert response.json()["items"][0]["id"] == first["id"]

    # Structured field existence filter.
    response = client.get("/api/documents", params={"field_name": "total"})
    assert response.json()["total"] == 1

    # Template filter.
    response = client.get(
        "/api/documents", params={"template_id": "generic"}
    )
    assert response.json()["total"] == 1
    assert response.json()["items"][0]["id"] == second["id"]

    # Pagination over the whole library.
    page = client.get("/api/documents", params={"limit": 1, "offset": 0}).json()
    assert page["total"] == 2 and page["pages"] == 2 and len(page["items"]) == 1
    page2 = client.get(
        "/api/documents", params={"limit": 1, "offset": 1}
    ).json()
    assert len(page2["items"]) == 1
    assert page2["items"][0]["id"] != page["items"][0]["id"]

    # A value filter without a field name is rejected.
    assert (
        client.get("/api/documents", params={"field_value": "40.70"}).status_code
        == 422
    )


# --------------------------------------------------------------------------- #
# Corrections for dynamic fields and tables
# --------------------------------------------------------------------------- #


def test_table_cell_and_field_corrections_are_append_only_and_audited(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, MEDICAL_LINES, category="general_document")
    body = _upload(client, MEDICAL_LINES, template_id="built_in.mediscript")
    document_id = body["id"]
    table = body["extraction"]["tables"]["medicines"]
    assert table["row_count"] == 2

    response = client.post(
        f"/api/documents/{document_id}/corrections",
        json={
            "fields": [
                {"field": "patient_ref", "value": "SYN-PAT-0099"},
            ],
            "table_cells": [
                {"table": "medicines", "row": 0, "column": "days", "value": "7"},
            ],
            "reason": "synthetic reviewer edit",
        },
    )
    assert response.status_code == 200, response.text
    updated = response.json()
    assert updated["extraction"]["fields"]["patient_ref"]["value"] == "SYN-PAT-0099"
    assert updated["extraction"]["tables"]["medicines"]["rows"][0]["cells"]["days"][
        "value"
    ] == "7"
    # Originals are untouched.
    assert (
        updated["original_extraction"]["fields"]["patient_ref"]["value"]
        == "SYN-PAT-0042"
    )

    history = client.get(f"/api/documents/{document_id}/corrections").json()
    assert history["total"] == 2
    targets = {(item["target_type"], item["target_name"]) for item in history["items"]}
    assert ("field", "patient_ref") in targets
    assert ("table_cell", "medicines:days") in targets

    audit = client.get(f"/api/documents/{document_id}/audit").json()
    events = [item["event_type"] for item in audit["items"]]
    assert events[0] == "processed"
    assert "correction" in events
    correction_event = next(
        item for item in audit["items"] if item["event_type"] == "correction"
    )
    assert correction_event["template_id"] == "built_in.mediscript"
    assert correction_event["payload"]["correction_count"] == 2
    # No human verification existed yet, so there was nothing to invalidate.
    assert correction_event["payload"]["medical_verification_invalidated"] is False

    # Unknown table/column/row are rejected without mutating anything.
    bad = client.post(
        f"/api/documents/{document_id}/corrections",
        json={"table_cells": [{"table": "nope", "row": 0, "column": "x", "value": "1"}]},
    )
    assert bad.status_code == 422
    assert client.get(f"/api/documents/{document_id}/corrections").json()[
        "total"
    ] == 2


# --------------------------------------------------------------------------- #
# Review queue and audit metadata
# --------------------------------------------------------------------------- #


def test_review_queue_returns_reason_codes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, MEDICAL_MISSING_DIAGNOSIS, category="general_document")
    flagged = _upload(
        client, MEDICAL_MISSING_DIAGNOSIS, template_id="built_in.mediscript"
    )
    _install_pipeline(monkeypatch, INVOICE_LINES)
    clean = _upload(client, INVOICE_LINES)

    response = client.get("/api/documents/review")
    assert response.status_code == 200
    body = response.json()
    ids = {item["id"] for item in body["items"]}
    assert flagged["id"] in ids
    entry = next(item for item in body["items"] if item["id"] == flagged["id"])
    assert entry["review_required"] is True
    assert "medical_verification_required" in entry["reason_codes"]
    assert "missing_required_field" in entry["reason_codes"]
    assert entry["medical"] is True
    assert entry["uncertain_entry_count"] >= 1
    assert entry["reason_codes"] and all(
        isinstance(code, str) for code in entry["reason_codes"]
    )

    # Reason filter narrows the queue.
    filtered = client.get(
        "/api/documents/review", params={"reason": "missing_required_field"}
    ).json()
    assert {item["id"] for item in filtered["items"]} == {flagged["id"]}

    # Pagination envelope.
    paged = client.get("/api/documents/review", params={"limit": 1, "offset": 0}).json()
    assert paged["total"] == body["total"] >= 1
    assert len(paged["items"]) <= 1

    # The clean invoice carries no medical/missing-required reason codes.
    clean_entry = next(
        (item for item in body["items"] if item["id"] == clean["id"]), None
    )
    if clean_entry is not None:
        assert "medical_verification_required" not in clean_entry["reason_codes"]
        assert "missing_required_field" not in clean_entry["reason_codes"]


def test_audit_trail_records_template_and_model_versions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, INVOICE_LINES)
    body = _upload(client, INVOICE_LINES, template_id="built_in.financial")

    audit = client.get(f"/api/documents/{body['id']}/audit").json()
    assert audit["total"] == 1
    event = audit["items"][0]
    assert event["event_type"] == "processed"
    assert event["template_id"] == "built_in.financial"
    assert event["template_version"]
    assert event["schema_version"]
    assert event["model_version"] == "test-model-1"
    assert event["payload"]["ocr_engine"] == "synthetic"


# --------------------------------------------------------------------------- #
# Calibration surfaces
# --------------------------------------------------------------------------- #


def test_calibration_observations_and_reliability_bins(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, INVOICE_LINES)
    body = _upload(client, INVOICE_LINES, template_id="built_in.financial")

    # Observation derived from the stored document (unlabelled).
    stored = client.post(
        "/api/processing/calibration/observations",
        json={"document_id": body["id"]},
    )
    assert stored.status_code == 201, stored.text
    assert stored.json()["observation"]["predicted_label"] == "invoice"

    # Labelled evaluation inputs.
    for predicted, actual, confidence in (
        ("invoice", "invoice", 0.9),
        ("invoice", "receipt", 0.9),
        ("general_document", "general_document", 0.4),
    ):
        response = client.post(
            "/api/processing/calibration/observations",
            json={
                "predicted_label": predicted,
                "actual_label": actual,
                "confidence": confidence,
                "source": "synthetic-eval",
            },
        )
        assert response.status_code == 201

    summary = client.get("/api/processing/calibration", params={"bins": 5}).json()
    assert summary["bins"] == 5
    assert summary["observations"] >= 4
    assert summary["labelled_observations"] == 3
    assert summary["ece_available"] is True
    assert 0.0 <= summary["ece"] <= 1.0
    assert len(summary["reliability_bins"]) == 5
    assert sum(item["count"] for item in summary["reliability_bins"]) == summary[
        "usable_observations"
    ]
    labelled_bins = [
        item for item in summary["reliability_bins"] if item["labelled_count"]
    ]
    assert labelled_bins and all(
        item["accuracy"] is not None for item in labelled_bins
    )

    # Unlabelled-only summaries never invent an ECE.
    empty = client.get(
        "/api/processing/calibration",
        params={"bins": 5, "document_id": "no-such-document"},
    ).json()
    assert empty["observations"] == 0
    assert empty["ece"] is None and empty["ece_available"] is False

    # Missing inputs are rejected.
    assert (
        client.post("/api/processing/calibration/observations", json={}).status_code
        == 422
    )


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #


def test_all_four_export_formats_include_expanded_records(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, MEDICAL_LINES, category="general_document")
    body = _upload(client, MEDICAL_LINES, template_id="built_in.mediscript")
    document_id = body["id"]
    uncertain = [
        entry["id"]
        for entry in body["extraction"]["review"]["medical"]["uncertain_entries"]
    ]
    verified = client.post(
        "/api/processing/medical/verify",
        json={
            "scope": "document",
            "document_id": document_id,
            "reviewed_by": "Synthetic Reviewer",
            "acknowledged": uncertain,
        },
    )
    assert verified.status_code == 200, verified.text

    # Category override is a value-free correction (append-only audit entry).
    patched = client.patch(
        f"/api/documents/{document_id}",
        json={"category_override": "general_document", "reason": "synthetic"},
    )
    assert patched.status_code == 200

    for fmt in ("csv", "json", "xlsx", "txt"):
        response = client.get(
            f"/api/documents/{document_id}/export", params={"format": fmt}
        )
        assert response.status_code == 200, fmt
        content = response.content
        if fmt == "csv":
            header = content.decode("utf-8").splitlines()[0]
            assert "dynamic_fields_json" in header
            assert "tables_json" in header
            assert "full_text" in header
            assert "template_id" in header
        elif fmt == "json":
            payload = json.loads(content)
            assert payload["template_id"] == "built_in.mediscript"
            assert payload["extraction"]["tables"]["medicines"]["row_count"] == 2
            assert payload["full_text"]
        elif fmt == "xlsx":
            workbook = load_workbook(io.BytesIO(content))
            assert {"Documents", "Fields", "Tables", "Corrections"} <= set(
                workbook.sheetnames
            )
            fields_sheet = workbook["Fields"]
            keys = [row[1].value for row in fields_sheet.iter_rows(min_row=2)]
            assert "patient_ref" in keys
        else:
            text_body = content.decode("utf-8")
            assert "Template fields:" in text_body
            assert "Full text:" in text_body
            assert "medicines" in text_body

    # Library export in every format also stays available.
    for fmt in ("csv", "json", "xlsx", "txt"):
        response = client.get(
            "/api/documents/export", params={"format": fmt, "template_id": "built_in.mediscript"}
        )
        assert response.status_code == 200, fmt

    # Formula injection: a user-controlled value starting with "=" (here the
    # uploaded file name) must be neutralised in spreadsheet exports.
    _install_pipeline(
        monkeypatch,
        ["Notice Board", "Reference: SEC-1", "Total: 12.00"],
        category="general_document",
    )
    response = client.post(
        "/api/documents",
        files={"file": ("=cmd_total.png", b"synthetic-bytes", "image/png")},
        data={"engine": "rapidocr", "template_id": "generic"},
    )
    assert response.status_code == 201, response.text
    doc = response.json()
    csv_body = client.get(
        f"/api/documents/{doc['id']}/export", params={"format": "csv"}
    ).content.decode("utf-8")
    rows = list(csv.reader(io.StringIO(csv_body)))
    flat = [cell for row in rows for cell in row]
    assert any(cell.startswith("'=cmd") for cell in flat)
    assert not any(cell.startswith("=cmd") for cell in flat)


# --------------------------------------------------------------------------- #
# Medical verification on persisted documents
# --------------------------------------------------------------------------- #


def test_medical_verification_gates_export_and_finalization_and_corrections_invalidate(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_pipeline(monkeypatch, MEDICAL_LINES, category="general_document")
    body = _upload(client, MEDICAL_LINES, template_id="built_in.mediscript")
    document_id = body["id"]
    uncertain = [
        entry["id"] for entry in body["extraction"]["review"]["medical"]["uncertain_entries"]
    ]

    # Export path is blocked before human verification.
    blocked = client.get(f"/api/documents/{document_id}/export", params={"format": "json"})
    assert blocked.status_code == 409
    assert blocked.json()["detail"]["error"] == "medical_verification_required"
    blocked_library = client.get(
        "/api/documents/export", params={"format": "csv", "template_id": "built_in.mediscript"}
    )
    assert blocked_library.status_code == 409

    # Finalization path is blocked for the persisted document too.
    finalize_blocked = client.post(
        "/api/processing/medical/finalize", json={"document_id": document_id}
    )
    assert finalize_blocked.status_code == 409
    assert finalize_blocked.json()["detail"]["error"] == "medical_verification_required"

    # Partial acknowledgement is refused.
    partial = client.post(
        "/api/processing/medical/verify",
        json={
            "scope": "document",
            "document_id": document_id,
            "reviewed_by": "Synthetic Reviewer",
            "acknowledged": uncertain[:1],
        },
    )
    assert partial.status_code == 422

    verified = client.post(
        "/api/processing/medical/verify",
        json={
            "scope": "document",
            "document_id": document_id,
            "reviewed_by": "Synthetic Reviewer",
            "acknowledged": uncertain,
            "notes": "synthetic fixture review",
        },
    )
    assert verified.status_code == 200

    assert (
        client.get(f"/api/documents/{document_id}/export", params={"format": "json"}).status_code
        == 200
    )
    assert client.post(
        "/api/processing/medical/finalize", json={"document_id": document_id}
    ).json()["finalized"] is True

    # A relevant correction invalidates the recorded verification.
    corrected = client.post(
        f"/api/documents/{document_id}/corrections",
        json={
            "fields": [{"field": "patient_ref", "value": "SYN-PAT-7777"}],
            "reason": "synthetic correction",
        },
    )
    assert corrected.status_code == 200
    assert corrected.json()["review_required"] is True

    after = client.get(f"/api/documents/{document_id}/export", params={"format": "json"})
    assert after.status_code == 409
    assert after.json()["detail"]["error"] == "medical_verification_required"

    status = client.get(
        "/api/processing/medical/verification",
        params={"scope": "document", "subject_id": document_id},
    )
    assert status.json()["verified"] is False

    # Re-verification is possible and unblocks export again.
    reverify = client.post(
        "/api/processing/medical/verify",
        json={
            "scope": "document",
            "document_id": document_id,
            "reviewed_by": "Synthetic Reviewer",
            "acknowledged": uncertain,
        },
    )
    assert reverify.status_code == 200
    assert (
        client.get(f"/api/documents/{document_id}/export", params={"format": "csv"}).status_code
        == 200
    )
