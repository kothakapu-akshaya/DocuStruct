"""End-to-end document processing API tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.classification import service as classifier_service
from tests.helpers import make_invoice_image, png_bytes


@pytest.fixture()
def installed_model(monkeypatch: pytest.MonkeyPatch, trained_classification_model):
    directory, result, dataset = trained_classification_model
    monkeypatch.setattr(classifier_service, "default_model_directory", lambda: directory)
    classifier_service.clear_classifier_cache()
    yield directory, result, dataset
    classifier_service.clear_classifier_cache()


def test_schema_endpoint(client) -> None:
    response = client.get("/api/processing/schema")
    assert response.status_code == 200
    body = response.json()
    field_names = {item["name"] for item in body["fields"]}
    assert {"merchant", "document_id", "total", "currency"} <= field_names
    assert body["line_items"]["fields"] == [
        "description",
        "quantity",
        "unit_price",
        "amount",
    ]
    assert "mismatch" in body["validation"]["statuses"]


def test_invalid_engine_is_rejected(client, installed_model) -> None:
    response = client.post(
        "/api/processing/process",
        files={"file": ("invoice.png", png_bytes(make_invoice_image()), "image/png")},
        data={"engine": "does-not-exist"},
    )
    assert response.status_code == 400


def test_invalid_upload_is_rejected(client, installed_model) -> None:
    response = client.post(
        "/api/processing/process",
        files={"file": ("bad.png", b"not an image", "image/png")},
    )
    assert response.status_code == 422


def test_unavailable_classifier_is_reported(
    client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        classifier_service, "default_model_directory", lambda: tmp_path / "missing"
    )
    classifier_service.clear_classifier_cache()
    response = client.post(
        "/api/processing/process",
        files={"file": ("invoice.png", png_bytes(make_invoice_image()), "image/png")},
    )
    assert response.status_code == 503
    assert "model" in response.json()["detail"].lower()


def test_end_to_end_ocr_classification_and_extraction(
    client, installed_model, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core import config as config_module

    settings = config_module.Settings(
        classification_review_threshold=0.001,
        classification_margin_threshold=0.0,
    )
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    response = client.post(
        "/api/processing/process",
        files={"file": ("invoice.png", png_bytes(make_invoice_image()), "image/png")},
        data={"engine": "rapidocr", "preprocess": "true"},
    )
    assert response.status_code == 200
    body = response.json()

    # Original OCR is fully preserved.
    assert body["ocr"]["engine"] == "rapidocr"
    page_ocr = body["ocr"]["pages"][0]["ocr"]
    assert page_ocr["lines"]
    assert page_ocr["text"]

    # Classification is the trained model, not a stub.
    assert body["classification"]["category"] == "invoice"
    assert body["classification"]["model_version"]

    extraction = body["extraction"]
    assert extraction["financial"] is True
    assert extraction["original_text"] == body["ocr"]["pages"][0]["ocr"]["text"]
    assert extraction["fields"]["document_id"]["value"]
    assert "INV" in extraction["fields"]["document_id"]["value"].upper()
    assert extraction["fields"]["total"]["value"] is not None

    # The line-item table and validation are part of the same response.
    assert extraction["line_items"]
    assert extraction["validation"]["checks"]
    assert extraction["review"]["confidence_threshold"] > 0
    assert 0.0 <= extraction["confidence"] <= 1.0
    assert body["processing"]["stages_ms"]["ocr"] > 0
    assert body["processing"]["stages_ms"]["classification"] >= 0
    assert body["processing"]["stages_ms"]["extraction"] >= 0
