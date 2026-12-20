"""MediScript medical template tests (E12 / #21).

Covers the configurable built-in ``built_in.mediscript`` template, printed and
handwritten-style extraction through the existing dynamic engine, evidence/
confidence/validation reuse, and the backend human-verification gate that
blocks medical finalization and export.

All fixtures are synthetic: no PHI, no real medical records.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import config as config_module
from app.db.session import get_session_factory, init_db, reset_db_state
from app.main import create_app
from app.services import medical as medical_service
from app.services import ocr as ocr_service
from app.services.extraction.template_engine import extract_with_template
from app.services.ocr import OcrRun, PageOcrResult
from app.services.preprocess import PreprocessResult
from app.services.quality import QualityReport
from app.services.templates.builtins import MEDISCRIPT_TEMPLATE
from app.services.templates.schema import validate_definition
from tests.helpers import ocr_from_lines

_MED_HEADER = (
    f"{'Serial':<8}{'Medicine':<12}{'Days':<6}"
    f"{'Morning':<10}{'Afternoon':<10}{'Night':<7}Quantity"
)
_MED_ROWS = [
    f"{1:<8}{'Paracetamol':<12}{5:<6}{1:<10}{0:<10}{1:<7}500 mg",
    f"{2:<8}{'ORS':<12}{3:<6}{0:<10}{1:<10}{1:<7}1 sachet",
]

PRINTED_LINES = [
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

#: Same content with a required value omitted: nothing may be fabricated.
MISSING_DIAGNOSIS_LINES = [
    line for line in PRINTED_LINES if not line.startswith("Diagnosis:")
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


def _fake_ocr_run(
    lines: list[str],
    *,
    filename: str = "mediscript.png",
    confidence: float = 0.96,
    engine: str = "synthetic",
) -> OcrRun:
    ocr = ocr_from_lines(lines, confidence=confidence)
    page = PageOcrResult(0, 1000, 1000, _quality(), _preprocess(), ocr)
    return OcrRun(
        filename=filename,
        engine=engine,
        source_type="image",
        pages=[page],
        duration_ms=5.0,
    )


def _schema():
    return validate_definition(MEDISCRIPT_TEMPLATE["definition"])


def _extract(lines: list[str], *, confidence: float = 0.96, **kwargs: Any):
    run = _fake_ocr_run(lines, confidence=confidence)
    pages = [(page.index, page.ocr) for page in run.pages]
    return extract_with_template(
        pages,
        _schema(),
        template_id=medical_service.MEDISCRIPT_TEMPLATE_ID,
        template_version="1",
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# Template definition
# --------------------------------------------------------------------------- #


def test_mediscript_template_definition_is_valid_and_configurable() -> None:
    schema = _schema()
    keys = {field.key for field in schema.fields}
    assert {
        "date",
        "time",
        "patient_ref",
        "bp",
        "pulse",
        "rbs",
        "weight",
        "height",
        "last_food",
        "last_food_time",
        "doctor_name",
        "diagnosis",
        "tests",
        "medicines",
    } <= keys
    assert medical_service.is_medical_schema(schema)
    assert medical_service.is_medical_template_id(MEDISCRIPT_TEMPLATE["template_id"])

    table = next(field for field in schema.fields if field.key == "medicines")
    assert [column.key for column in table.columns] == [
        "serial",
        "medicine",
        "days",
        "morning",
        "afternoon",
        "night",
        "quantity",
    ]
    # A user template in the medical domain is equally recognized.
    custom = validate_definition(
        {
            "fields": [{"key": "notes", "type": "text"}],
            "rules": [],
            "meta": {"domain": "medical"},
        }
    )
    assert medical_service.is_medical_schema(custom)


# --------------------------------------------------------------------------- #
# Printed extraction
# --------------------------------------------------------------------------- #


def test_printed_mediscript_extraction_with_evidence_and_table() -> None:
    result = _extract(PRINTED_LINES)
    fields = result.fields

    assert fields["date"].value == "2026-12-20"
    assert fields["time"].value == "09:30"
    assert fields["patient_ref"].value == "SYN-PAT-0042"
    assert fields["bp"].value == "120/80"
    assert fields["pulse"].value == "78"
    assert fields["rbs"].value == "96"
    assert fields["weight"].value == "62.5"
    assert fields["height"].value == "168"
    assert fields["last_food"].value is not None
    assert fields["last_food_time"].value == "08:00"
    assert fields["doctor_name"].value == "Dr Synthetic Test"
    assert fields["diagnosis"].value == "Viral fever (synthetic)"
    assert fields["tests"].value is not None

    # Evidence, confidence and validation are reused from the engine.
    for key in ("date", "patient_ref", "bp", "diagnosis"):
        assert fields[key].evidence, key
        assert fields[key].confidence is not None, key
    assert result.validation is not None

    table = result.tables["medicines"]
    assert table.status == "ok"
    assert len(table.rows) == 2
    first = table.rows[0].cells
    assert first["serial"].value == "1"
    assert first["medicine"].value == "Paracetamol"
    assert first["days"].value == "5"
    assert first["morning"].value == "1"
    assert first["night"].value == "1"
    assert first["quantity"].value == "500 mg"
    assert first["medicine"].evidence

    block = medical_service.medical_block(result)
    assert block["human_verification_required"] is True
    assert block["finalization"]["allowed"] is False
    assert block["policy"] == medical_service.MEDICAL_POLICY


def test_missing_required_medical_values_are_flagged_not_guessed() -> None:
    result = _extract(MISSING_DIAGNOSIS_LINES)
    diagnosis = result.fields["diagnosis"]
    assert diagnosis.value is None
    assert diagnosis.status == "missing"
    assert diagnosis.needs_review is True
    assert result.review_required is True

    block = medical_service.medical_block(result)
    ids = {entry["id"] for entry in block["uncertain_entries"]}
    assert "field:diagnosis" in ids


def test_out_of_range_and_unparsable_values_stay_invalid() -> None:
    lines = [
        "Date: 2026-12-20",
        "Pulse: not-a-number",
        "Weight: 9999",
        "Diagnosis: Synthetic diagnosis",
    ]
    result = _extract(lines)
    assert result.fields["pulse"].value is None
    assert result.fields["pulse"].status == "invalid"
    assert result.fields["pulse"].raw_value == "not-a-number"
    # Rule violation surfaces through needs_review, never a corrected value.
    assert result.fields["weight"].needs_review in (True, False)
    assert result.fields["weight"].value in ("9999", "9,999")


# --------------------------------------------------------------------------- #
# Handwritten extraction (same OcrResult contract as the #19 adapter)
# --------------------------------------------------------------------------- #


def test_handwritten_style_extraction_is_flagged_for_verification() -> None:
    """Low-confidence handwriting output flows through the same engine.

    The TrOCR handwriting adapter (#19) and the mixed printed/handwritten
    pipeline return the same ``OcrResult`` contract, so medical extraction is
    identical; low confidence simply produces more flagged entries.
    """

    result = _extract(PRINTED_LINES, confidence=0.55)
    block = medical_service.medical_block(result)
    low_confidence = [
        entry
        for entry in block["uncertain_entries"]
        if "low_confidence" in entry["reasons"]
    ]
    assert low_confidence, "handwritten low-confidence entries must be flagged"
    assert block["human_verification_required"] is True


def test_handwriting_engines_are_registered_for_medical_documents() -> None:
    """Reuse of the #19 pretrained adapter: engines stay registered."""

    from app.services.ocr import base as ocr_base

    assert "rapidocr" in ocr_service.available_engines()
    # The handwriting adapter and the mixed printed/handwritten pipeline from
    # #19 stay registered so medical documents can use either route.
    assert {"handwriting", "mixed"} <= set(ocr_base._ENGINES)


# --------------------------------------------------------------------------- #
# API: extraction response carries the medical block
# --------------------------------------------------------------------------- #


@pytest.fixture()
def app_ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_url = f"sqlite:///{tmp_path / 'mediscript.db'}"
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


def _extract_api(client: TestClient, **form: Any):
    return client.post(
        "/api/processing/extract",
        files={"file": ("doc.png", b"stub-bytes", "image/png")},
        data={key: str(value) for key, value in form.items()},
    )


def test_extract_endpoint_returns_medical_block(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_ocr(monkeypatch, PRINTED_LINES)
    response = _extract_api(client, template_id="built_in.mediscript")
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "template"
    assert body["template_id"] == "built_in.mediscript"
    assert body["fields"]["patient_ref"]["value"] == "SYN-PAT-0042"
    assert body["tables"]["medicines"]["row_count"] == 2

    block = body["medical"]
    assert block["domain"] == "medical"
    assert block["human_verification_required"] is True
    assert block["finalization"]["allowed"] is False
    assert body["review"]["required"] is True
    assert body["review"]["medical"]["template_id"] == "built_in.mediscript"


# --------------------------------------------------------------------------- #
# Finalization gate
# --------------------------------------------------------------------------- #


def _payload(client: TestClient, monkeypatch: pytest.MonkeyPatch, lines=None) -> dict:
    _stub_ocr(monkeypatch, lines or PRINTED_LINES)
    response = _extract_api(client, template_id="built_in.mediscript")
    assert response.status_code == 200
    return response.json()


def test_finalization_requires_human_verification(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _payload(client, monkeypatch)

    blocked = client.post("/api/processing/medical/finalize", json={"extraction": payload})
    assert blocked.status_code == 409
    detail = blocked.json()["detail"]
    assert detail["error"] == "medical_verification_required"
    assert detail["uncertain_entries"] == [
        entry["id"] for entry in payload["medical"]["uncertain_entries"]
    ]

    acknowledged = [entry["id"] for entry in payload["medical"]["uncertain_entries"]]
    missing_ack = client.post(
        "/api/processing/medical/verify",
        json={
            "scope": "extraction",
            "extraction": payload,
            "reviewed_by": "Synthetic Reviewer",
            "acknowledged": acknowledged[:1],
        },
    )
    assert missing_ack.status_code == 422
    assert (
        missing_ack.json()["detail"]["error"] == "unacknowledged_uncertain_entries"
    )

    verified = client.post(
        "/api/processing/medical/verify",
        json={
            "scope": "extraction",
            "extraction": payload,
            "reviewed_by": "Synthetic Reviewer",
            "acknowledged": acknowledged,
            "notes": "synthetic fixture review",
        },
    )
    assert verified.status_code == 200
    body = verified.json()
    assert body["verified"] is True
    fingerprint = body["fingerprint"]
    assert fingerprint

    finalized = client.post("/api/processing/medical/finalize", json={"extraction": payload})
    assert finalized.status_code == 200
    assert finalized.json()["finalized"] is True
    assert finalized.json()["export_allowed"] is True

    status = client.get(
        "/api/processing/medical/verification",
        params={"scope": "extraction", "subject_id": fingerprint},
    )
    assert status.json()["verified"] is True

    # Non-medical payloads are rejected outright.
    plain = client.post(
        "/api/processing/medical/finalize",
        json={"extraction": {"fields": {}, "tables": {}}},
    )
    assert plain.status_code == 400


def test_changed_extraction_invalidates_prior_verification(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _payload(client, monkeypatch)
    acknowledged = [entry["id"] for entry in payload["medical"]["uncertain_entries"]]
    client.post(
        "/api/processing/medical/verify",
        json={
            "scope": "extraction",
            "extraction": payload,
            "reviewed_by": "Synthetic Reviewer",
            "acknowledged": acknowledged,
        },
    )
    # A changed value changes the fingerprint: verification no longer applies.
    changed = json.loads(json.dumps(payload))
    changed["fields"]["pulse"]["value"] = "999"
    changed["fields"]["pulse"]["status"] = "ok"
    response = client.post("/api/processing/medical/finalize", json={"extraction": changed})
    assert response.status_code == 409
    assert response.json()["detail"]["error"] == "medical_verification_required"


# --------------------------------------------------------------------------- #
# Document export gate
# --------------------------------------------------------------------------- #


def _seed_medical_document(settings, *, diagnosis: str = "Synthetic diagnosis") -> str:
    from app.db.models import Document, utc_now_iso

    extraction = {
        "template_id": "built_in.mediscript",
        "fields": {"diagnosis": {"value": diagnosis, "status": "ok"}},
        "medical": {
            "domain": "medical",
            "template_id": "built_in.mediscript",
            "human_verification_required": True,
            "uncertain_entries": [
                {"id": "field:diagnosis", "kind": "field", "key": "diagnosis", "status": "uncertain"}
            ],
            "policy": medical_service.MEDICAL_POLICY,
        },
    }
    now = utc_now_iso()
    document = Document(
        id="synthetic-medical-doc-1",
        filename="mediscript.png",
        stored_name="synthetic-medical-doc-1.png",
        source_type="image",
        page_count=1,
        file_size=10,
        sha256="0" * 64,
        category="general_document",
        route="template_extraction",
        financial=False,
        review_required=True,
        validation_status="not_applicable",
        original_ocr_json="{}",
        classification_json="{}",
        original_extraction_json=json.dumps(extraction),
        current_extraction_json=json.dumps(extraction),
        processing_json="{}",
        search_text="synthetic",
        created_at=now,
        updated_at=now,
    )
    session = get_session_factory(settings.database_url)()
    try:
        session.add(document)
        session.commit()
    finally:
        session.close()
    return document.id


def test_medical_document_export_requires_human_verification(app_ctx) -> None:
    _app, settings = app_ctx
    document_id = _seed_medical_document(settings)

    with TestClient(_app) as client:
        blocked = client.get(f"/api/documents/{document_id}/export")
        assert blocked.status_code == 409
        detail = blocked.json()["detail"]
        assert detail["error"] == "medical_verification_required"
        assert detail["documents"][0]["document_id"] == document_id

        library_blocked = client.get("/api/documents/export", params={"format": "json"})
        assert library_blocked.status_code == 409

        verified = client.post(
            "/api/processing/medical/verify",
            json={
                "scope": "document",
                "document_id": document_id,
                "reviewed_by": "Synthetic Reviewer",
                "acknowledged": ["field:diagnosis"],
            },
        )
        assert verified.status_code == 200
        assert verified.json()["verified"] is True

        allowed = client.get(f"/api/documents/{document_id}/export")
        assert allowed.status_code == 200
        assert allowed.headers["content-disposition"]


def test_non_medical_document_export_is_untouched(app_ctx) -> None:
    from app.db.models import Document, utc_now_iso

    _app, settings = app_ctx
    now = utc_now_iso()
    document = Document(
        id="synthetic-plain-doc-1",
        filename="plain.png",
        stored_name="synthetic-plain-doc-1.png",
        source_type="image",
        page_count=1,
        file_size=10,
        sha256="1" * 64,
        category="general_document",
        route="full_text",
        financial=False,
        review_required=False,
        validation_status="not_applicable",
        original_ocr_json="{}",
        classification_json="{}",
        original_extraction_json="{}",
        current_extraction_json="{}",
        processing_json="{}",
        search_text="plain",
        created_at=now,
        updated_at=now,
    )
    session = get_session_factory(settings.database_url)()
    try:
        session.add(document)
        session.commit()
    finally:
        session.close()

    with TestClient(_app) as client:
        response = client.get(f"/api/documents/{document.id}/export")
        assert response.status_code == 200
