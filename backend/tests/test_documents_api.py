"""Phase 6 document persistence, CRUD, corrections and export tests."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.core import config as config_module
from app.db.session import get_session_factory, init_db, reset_db_state
from app.main import create_app
from app.services import processing as processing_service
from app.services.classification.service import ClassificationPrediction
from app.services.extraction.service import extract_document
from app.services.ocr import OcrRun, PageOcrResult
from app.services.ocr.types import OcrResult
from app.services.preprocess import PreprocessResult
from app.services.quality import QualityReport
from tests.helpers import make_invoice_image, ocr_from_lines, png_bytes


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


def _fake_result(filename: str = "invoice.png", *, total: str = "40.70") -> object:
    lines = [
        "ACME SUPPLIES",
        "Invoice No: INV-2026-0042",
        "Date: 2026-12-01",
        "Bill To: Blue Oak Ltd",
        "Description        Qty   Unit Price   Amount",
        "Printer paper        2       12.50      25.00",
        "Blue pens           10        1.20      12.00",
        "Subtotal: 37.00",
        "Tax: 3.70",
        f"Total: {total}",
    ]
    ocr = ocr_from_lines(lines)
    page = PageOcrResult(0, 1000, 1000, _quality(), _preprocess(), ocr)
    ocr_run = OcrRun(
        filename=filename,
        engine="rapidocr",
        source_type="image",
        pages=[page],
        duration_ms=12.0,
    )
    prediction = ClassificationPrediction(
        category="invoice",
        model_version="test-model",
        confidence=0.99,
        confidence_type="calibrated_probability",
        review_required=False,
        route="financial_extraction",
        alternatives=[
            {"category": "invoice", "probability": 0.99},
            {"category": "bill", "probability": 0.01},
        ],
        uncertainty={
            "confidence_type": "calibrated_probability",
            "top_probability": 0.99,
            "margin": 0.98,
            "review_threshold": 0.55,
            "margin_threshold": 0.08,
            "reasons": [],
        },
        text_length=len(ocr.normalized_text),
    )
    extraction = extract_document(
        [(0, ocr)],
        category="invoice",
        route="financial_extraction",
        original_text=ocr.text,
        classification_review_required=False,
        settings=config_module.Settings(),
    )
    return processing_service.ProcessingResult(
        filename=filename,
        source_type="image",
        ocr=ocr_run,
        classification=prediction,
        extraction=extraction,
        duration_ms=20.0,
        stages_ms={"ocr": 10.0, "classification": 1.0, "extraction": 2.0},
    )


@pytest.fixture()
def app_ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_url = f"sqlite:///{tmp_path / 'docustruct.db'}"
    settings = config_module.Settings(
        storage_dir=str(tmp_path / "storage"),
        database_url=db_url,
        max_export_documents=5000,
    )
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    reset_db_state()
    init_db(db_url)
    app = create_app()
    yield app, settings
    reset_db_state()


@pytest.fixture()
def api_client(app_ctx):
    app, settings = app_ctx
    with TestClient(app) as client:
        yield client, settings


def _install_fake_processing(monkeypatch: pytest.MonkeyPatch, *, total: str = "40.70"):
    def fake_process(*args, **kwargs):
        filename = args[1] if len(args) > 1 else "invoice.png"
        return _fake_result(filename=filename, total=total)

    monkeypatch.setattr(processing_service, "process_document", fake_process)


def _upload(client: TestClient, name: str = "invoice.png") -> dict:
    response = client.post(
        "/api/documents",
        files={"file": (name, png_bytes(make_invoice_image()), "image/png")},
        data={"engine": "rapidocr", "preprocess": "true"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_upload_persists_document_and_originals(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings = api_client
    _install_fake_processing(monkeypatch)

    body = _upload(client)
    assert body["id"]
    assert body["filename"] == "invoice.png"
    assert body["category"] == "invoice"
    assert body["financial"] is True
    assert body["original_extraction"]["fields"]["total"]["value"] == "40.70"
    assert body["extraction"]["fields"]["total"]["value"] == "40.70"
    assert body["ocr"]["pages"][0]["ocr"]["lines"]

    stored = Path(settings.storage_dir) / "documents"
    files = list(stored.glob("*"))
    assert len(files) == 1
    assert files[0].read_bytes().startswith(b"\x89PNG")


def test_persistence_survives_restart(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings = api_client
    _install_fake_processing(monkeypatch)
    created = _upload(client)

    # Simulate restart: dispose cached engines/sessions, keep the same DB file.
    reset_db_state()
    init_db(settings.database_url)

    listed = client.get("/api/documents")
    assert listed.status_code == 200
    payload = listed.json()
    assert payload["total"] == 1
    assert payload["items"][0]["id"] == created["id"]

    detail = client.get(f"/api/documents/{created['id']}")
    assert detail.status_code == 200
    assert detail.json()["original_extraction"]["fields"]["total"]["value"] == "40.70"


def test_search_filter_and_pagination(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = api_client
    _install_fake_processing(monkeypatch)
    first = _upload(client, "alpha.png")
    second = _upload(client, "beta.png")

    by_name = client.get("/api/documents", params={"q": "alpha"})
    assert by_name.status_code == 200
    assert by_name.json()["total"] == 1
    assert by_name.json()["items"][0]["id"] == first["id"]

    by_category = client.get("/api/documents", params={"category": "invoice"})
    assert by_category.json()["total"] == 2

    by_validation = client.get("/api/documents", params={"validation_status": "ok"})
    assert by_validation.json()["total"] == 2

    page = client.get(
        "/api/documents",
        params={"limit": 1, "offset": 1, "sort": "filename", "order": "asc"},
    )
    body = page.json()
    assert body["total"] == 2
    assert body["limit"] == 1
    assert body["offset"] == 1
    assert body["page"] == 2
    assert body["pages"] == 2
    assert body["items"][0]["filename"] == "beta.png"

    bad = client.get("/api/documents", params={"category": "nope"})
    assert bad.status_code == 422


def test_correction_preserves_original_and_revalidates(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = api_client
    _install_fake_processing(monkeypatch)
    created = _upload(client)
    doc_id = created["id"]

    corrected = client.post(
        f"/api/documents/{doc_id}/corrections",
        json={
            "fields": [
                {"field": "total", "value": "99.99"},
                {"field": "merchant", "value": "ACME SUPPLIES LTD"},
            ],
            "reason": "manual review",
        },
    )
    assert corrected.status_code == 200
    body = corrected.json()

    # Original extraction is immutable.
    assert body["original_extraction"]["fields"]["total"]["value"] == "40.70"
    assert body["original_extraction"]["fields"]["merchant"]["value"] == "ACME SUPPLIES"
    # Current extraction reflects the correction.
    assert body["extraction"]["fields"]["total"]["value"] == "99.99"
    assert body["extraction"]["fields"]["merchant"]["value"] == "ACME SUPPLIES LTD"
    # Financial validation was re-run (total now mismatches).
    assert body["extraction"]["validation"]["status"] == "mismatch"
    assert body["validation_status"] == "mismatch"
    assert body["review_required"] is True

    history = client.get(f"/api/documents/{doc_id}/corrections")
    assert history.status_code == 200
    items = history.json()["items"]
    assert len(items) == 2
    assert items[0]["target_name"] == "total"
    assert items[0]["old_value"] == "40.70"
    assert items[0]["new_value"] == "99.99"
    assert items[0]["reason"] == "manual review"


def test_category_override_and_clear(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = api_client
    _install_fake_processing(monkeypatch)
    created = _upload(client)
    doc_id = created["id"]

    patched = client.patch(
        f"/api/documents/{doc_id}",
        json={"category_override": "bill", "reason": "operator override"},
    )
    assert patched.status_code == 200
    body = patched.json()
    assert body["category"] == "bill"
    assert body["category_override"] == "bill"
    assert body["classifier_category"] == "invoice"

    cleared = client.patch(
        f"/api/documents/{doc_id}", json={"category_override": None}
    )
    assert cleared.status_code == 200
    assert cleared.json()["category"] == "invoice"
    assert cleared.json()["category_override"] is None


def test_delete_removes_record_and_file(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings = api_client
    _install_fake_processing(monkeypatch)
    created = _upload(client)
    doc_id = created["id"]
    stored = list((Path(settings.storage_dir) / "documents").glob("*"))
    assert len(stored) == 1

    response = client.delete(f"/api/documents/{doc_id}")
    assert response.status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert list((Path(settings.storage_dir) / "documents").glob("*")) == []


def test_exports_csv_json_xlsx_txt(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = api_client
    _install_fake_processing(monkeypatch)
    created = _upload(client, "report=bad.png")

    csv_response = client.get(f"/api/documents/{created['id']}/export?format=csv")
    assert csv_response.status_code == 200
    assert "text/csv" in csv_response.headers["content-type"]
    rows = list(csv.DictReader(io.StringIO(csv_response.text)))
    assert rows[0]["id"] == created["id"]
    # Filename starts with '=' in our request? no; use explicit injection case below.

    json_response = client.get(f"/api/documents/{created['id']}/export?format=json")
    assert json_response.status_code == 200
    payload = json_response.json()
    assert payload["id"] == created["id"]
    assert payload["original_extraction"]["fields"]["total"]["value"] == "40.70"

    xlsx_response = client.get(f"/api/documents/{created['id']}/export?format=xlsx")
    assert xlsx_response.status_code == 200
    workbook = load_workbook(io.BytesIO(xlsx_response.content))
    expected = {"Documents", "Line Items", "Corrections", "Fields", "Tables"}
    assert set(workbook.sheetnames) == expected
    assert workbook["Documents"]["A2"].value == created["id"]

    txt_response = client.get(f"/api/documents/{created['id']}/export?format=txt")
    assert txt_response.status_code == 200
    assert "ACME SUPPLIES" in txt_response.text
    assert "Line items:" in txt_response.text


def test_export_is_formula_safe(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = api_client
    _install_fake_processing(monkeypatch)
    created = _upload(client, "=SUM(A1:A2).png")

    response = client.get(f"/api/documents/{created['id']}/export?format=csv")
    assert response.status_code == 200
    # Formula-like filename must be neutralized in CSV.
    assert "'=SUM(A1:A2).png" in response.text

    xlsx = client.get(f"/api/documents/{created['id']}/export?format=xlsx")
    workbook = load_workbook(io.BytesIO(xlsx.content))
    # Stored as a safe text cell, not a formula.
    assert workbook["Documents"]["B2"].value == "'=SUM(A1:A2).png"


def test_collection_export_and_limit(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings = api_client
    _install_fake_processing(monkeypatch)
    _upload(client, "a.png")
    _upload(client, "b.png")

    response = client.get("/api/documents/export?format=json")
    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload, list)
    assert len(payload) == 2

    # Exceed configured export cap.
    settings.max_export_documents = 1
    limited = client.get("/api/documents/export?format=csv")
    assert limited.status_code == 413


def test_correction_transaction_is_atomic(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings = api_client
    _install_fake_processing(monkeypatch)
    created = _upload(client)
    doc_id = created["id"]

    bad = client.post(
        f"/api/documents/{doc_id}/corrections",
        json={"fields": [{"field": "not_a_field", "value": "x"}]},
    )
    assert bad.status_code == 422

    detail = client.get(f"/api/documents/{doc_id}").json()
    assert detail["extraction"]["fields"]["total"]["value"] == "40.70"
    assert detail["corrections"] == []

    # Verify DB has no correction rows either.
    session = get_session_factory(settings.database_url)()
    try:
        from app.db.models import Correction

        assert session.query(Correction).count() == 0
    finally:
        session.close()


def test_missing_document_returns_404(api_client) -> None:
    client, _settings = api_client
    response = client.get("/api/documents/does-not-exist")
    assert response.status_code == 404
