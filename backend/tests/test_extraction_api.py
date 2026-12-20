"""Template-driven extraction API tests (E07/E08/E09 / #16 #17 #18).

Covers the additive ``POST /api/processing/extract`` endpoint and
``GET /api/processing/profiles``: enable-flag gating, generic
classification-independent profile output, custom-template extraction with
evidence, the built-in financial template through the adapter, unknown
template 404, corrupt stored schema 422, and invalid upload rejection.

OCR is stubbed with deterministic synthetic pages so tests stay fast and
offline; ingestion validation paths run for real.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import config as config_module
from app.db.session import init_db, reset_db_state
from app.main import create_app
from app.services import ocr as ocr_service
from app.services.ocr import OcrRun, PageOcrResult
from app.services.preprocess import PreprocessResult
from app.services.quality import QualityReport
from tests.helpers import ocr_from_lines


def _quality() -> QualityReport:
    return QualityReport(
        width=1000,
        height=1000,
        mean_brightness=200.0,
        contrast=80.0,
        blur_score=500.0,
        issues=(),
    )


def _preprocess() -> PreprocessResult:
    from PIL import Image

    return PreprocessResult(
        image=Image.new("RGB", (10, 10), (255, 255, 255)),
        steps=("noop",),
    )


def _fake_ocr_run(lines: list[str], *, filename: str = "doc.png") -> OcrRun:
    ocr = ocr_from_lines(lines)
    page = PageOcrResult(0, 1000, 1000, _quality(), _preprocess(), ocr)
    return OcrRun(
        filename=filename,
        engine="synthetic",
        source_type="image",
        pages=[page],
        duration_ms=5.0,
    )


LETTER_LINES = [
    "ACME LOGISTICS",
    "Dear Mr Rao,",
    "Reference: GR-2026-77",
    "Shipment Date: 2026-11-05",
    "Contact: dispatch@acme.example",
    "Please collect the consignment.",
    "Regards,",
    "Operations Team",
]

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
    "Total Due: 40.70",
]

CUSTOM_TEMPLATE = {
    "fields": [
        {"key": "title", "label": "Title", "type": "text", "required": True},
        {"key": "reference", "label": "Reference", "type": "text"},
        {"key": "issued_on", "label": "Issued On", "type": "date"},
        {"key": "amount", "label": "Amount", "type": "currency", "rules": {"min": 0}},
    ],
    "rules": [],
}


@pytest.fixture()
def app_ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_url = f"sqlite:///{tmp_path / 'extract.db'}"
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


def _stub_ocr(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> None:
    def fake_run_ocr(data, filename, **kwargs):
        return _fake_ocr_run(lines, filename=filename)

    monkeypatch.setattr(ocr_service, "run_ocr", fake_run_ocr)


def _extract(client: TestClient, **form: Any):
    return client.post(
        "/api/processing/extract",
        files={"file": ("doc.png", b"stub-bytes", "image/png")},
        data={key: str(value) for key, value in form.items()},
    )


def test_endpoint_is_gated_by_enable_flag(tmp_path: Path, monkeypatch):
    db_url = f"sqlite:///{tmp_path / 'off.db'}"
    settings = config_module.Settings(
        storage_dir=str(tmp_path / "storage"),
        database_url=db_url,
        enable_template_extraction=False,
    )
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    reset_db_state()
    init_db(db_url)
    try:
        with TestClient(create_app()) as client:
            response = _extract(client)
            assert response.status_code == 404
            assert "disabled" in response.json()["detail"]
    finally:
        reset_db_state()


def test_profiles_endpoint_lists_expanded_labels(client):
    response = client.get("/api/processing/profiles")
    assert response.status_code == 200
    body = response.json()
    assert "letter" in body["expanded_profiles"]
    assert "memo" in body["expanded_profiles"]
    assert set(body["expanded_profiles"]).isdisjoint(body["mvp_classification_labels"])
    assert body["unknown_fallback"] == "generic"
    assert body["output_schema_version"] == "2.0"


def test_generic_profile_path_is_classification_independent(
    client, monkeypatch: pytest.MonkeyPatch
):
    _stub_ocr(monkeypatch, LETTER_LINES)
    response = _extract(client)  # no template_id, classify defaults to False
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "profile"
    assert body["schema_version"] == "2.0"
    assert "Dear Mr Rao" in body["full_text"]
    assert body["classification"] is None
    assert body["profile"]["profile"] in ("letter", "general_document", "memo")
    reference = next(
        kv for kv in body["key_values"] if kv["label"] == "Reference"
    )
    assert reference["value"] == "GR-2026-77"
    assert reference["evidence"]["bbox"]
    assert any(entity["type"] == "email" for entity in body["entities"])


def test_extract_with_custom_template_returns_versioned_evidence(
    client, monkeypatch: pytest.MonkeyPatch
):
    created = client.post(
        "/api/templates",
        json={
            "template_id": "custom.notice",
            "name": "Notice template",
            "status": "active",
            "schema": CUSTOM_TEMPLATE,
        },
    )
    assert created.status_code == 201

    _stub_ocr(
        monkeypatch,
        ["NOTICE", "Title: Service Update", "Reference: N-9", "Issued On: 2026-05-04"],
    )
    response = _extract(client, template_id="custom.notice")
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "template"
    assert body["template_id"] == "custom.notice"
    assert body["template_version"] == "1"
    assert body["schema_version"] == "2.0"
    title = body["fields"]["title"]
    assert title["value"] == "Service Update"
    assert title["evidence"][0]["bbox"]
    assert title["confidence"] is not None
    assert body["fields"]["issued_on"]["value"] == "2026-05-04"
    # Full text is always present alongside structured fields.
    assert "Service Update" in body["full_text"]
    # Optional fields that are absent stay explicitly missing.
    assert body["fields"]["amount"]["status"] == "missing"
    assert body["fields"]["amount"]["value"] is None


def test_extract_financial_template_uses_compatibility_adapter(
    client, monkeypatch: pytest.MonkeyPatch
):
    _stub_ocr(monkeypatch, INVOICE_LINES)
    response = _extract(client, template_id="built_in.financial")
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "template"
    assert body["template_id"] == "built_in.financial"
    assert body["source"] == "financial_adapter"
    assert body["fields"]["document_id"]["value"] == "INV-2026-0042"
    assert body["fields"]["total"]["value"] == "40.70"
    assert body["fields"]["merchant"]["value"] == "ACME SUPPLIES"
    assert body["tables"]["line_items"]["row_count"] >= 1
    assert body["validation"]["status"] in ("ok", "mismatch", "insufficient_data")
    assert "financial_adapter" in body["review"]["reasons"]


def test_unknown_template_returns_404(client, monkeypatch: pytest.MonkeyPatch):
    _stub_ocr(monkeypatch, LETTER_LINES)
    response = _extract(client, template_id="does.not.exist")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_corrupt_stored_schema_returns_422(
    client, monkeypatch: pytest.MonkeyPatch
):
    from app.services.templates import service as templates_service

    monkeypatch.setattr(
        templates_service,
        "get_template",
        lambda db, template_id, version=None: {
            "template_id": template_id,
            "version": "1",
            "schema": {"fields": [{"key": "ok", "type": "text"}, {"bad": 1}]},
        },
    )
    _stub_ocr(monkeypatch, LETTER_LINES)
    response = _extract(client, template_id="corrupt.one")
    assert response.status_code == 422
    errors = response.json()["detail"]["errors"]
    assert isinstance(errors, list) and errors


def test_invalid_upload_is_rejected(client):
    # Real ingestion validation (no OCR stub): garbage bytes must be a 422.
    response = client.post(
        "/api/processing/extract",
        files={"file": ("bad.png", b"not an image", "image/png")},
        data={"template_id": "built_in.financial"},
    )
    assert response.status_code == 422


def test_existing_process_endpoint_shape_is_untouched(client):
    # The legacy endpoint still exists and its schema description is intact.
    response = client.get("/api/processing/schema")
    assert response.status_code == 200
    body = response.json()
    assert {"fields", "line_items", "validation", "review", "routes"} <= set(body)
    assert body["routes"] == ["financial_extraction", "generic_extraction"]
