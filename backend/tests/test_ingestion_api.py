"""API tests for ingestion metadata and safe invalid-input handling (E03)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from app.core import config as config_module
from app.services.classification import service as classifier_service
from app.services.ocr import base as ocr_base
from app.services.ocr.types import OcrResult
from tests.helpers import make_invoice_image, make_receipt_image, ocr_from_lines, pdf_bytes, png_bytes


class _SyntheticInvoiceEngine:
    """Deterministic offline engine for fast multi-page API tests.

    Returns invoice OCR lines for the first page and empty OCR for subsequent
    pages, so multi-page ingestion can be verified without heavy inference.
    """

    name = "test-synthetic"

    def __init__(self) -> None:
        self._pages_seen = 0

    def is_available(self) -> bool:
        return True

    def recognize(self, image: Image.Image, language: str = "en") -> OcrResult:
        self._pages_seen += 1
        if self._pages_seen > 1:
            return ocr_from_lines([])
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
            "Total Due: 40.70",
        ]
        return ocr_from_lines(lines)


ocr_base.register_engine("test-synthetic", _SyntheticInvoiceEngine)


@pytest.fixture()
def installed_model(monkeypatch: pytest.MonkeyPatch, trained_classification_model):
    directory, result, dataset = trained_classification_model
    monkeypatch.setattr(classifier_service, "default_model_directory", lambda: directory)
    classifier_service.clear_classifier_cache()
    yield directory, result, dataset
    classifier_service.clear_classifier_cache()


def test_ocr_api_returns_per_page_metadata_for_multipage_pdf(client) -> None:
    page = make_receipt_image().resize((400, 500))
    response = client.post(
        "/api/ocr",
        files={"file": ("doc.pdf", pdf_bytes([page, page]), "application/pdf")},
        data={"engine": "test-synthetic", "preprocess": "false"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_type"] == "pdf"
    assert body["page_count"] == 2
    assert body["ingestion"]["format"] == "pdf"
    assert body["ingestion"]["page_count"] == 2
    assert len(body["ingestion"]["pages"]) == 2
    for index, page_payload in enumerate(body["pages"]):
        assert page_payload["index"] == index
        metadata = page_payload["metadata"]
        assert metadata["index"] == index
        assert metadata["source_type"] == "pdf"
        assert metadata["format"] == "pdf"
        assert metadata["width"] > 0 and metadata["height"] > 0
        assert metadata["dpi"] == 200
        assert metadata["render"]["dpi"] == 200
        assert metadata["render"]["scale"] == pytest.approx(200 / 72.0, abs=1e-5)
        assert body["ingestion"]["pages"][index] == metadata


def test_processing_api_multipage_document_preserves_financial_extraction(
    client, installed_model, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = config_module.Settings(
        classification_review_threshold=0.001,
        classification_margin_threshold=0.0,
    )
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    page = make_invoice_image().resize((600, 800))
    response = client.post(
        "/api/processing/process",
        files={"file": ("invoice.pdf", pdf_bytes([page, page]), "application/pdf")},
        data={"engine": "test-synthetic", "preprocess": "false"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["page_count"] == 2
    assert body["source_type"] == "pdf"
    assert len(body["ocr"]["pages"]) == 2
    assert body["ocr"]["pages"][1]["metadata"]["index"] == 1
    assert body["classification"]["category"] == "invoice"
    extraction = body["extraction"]
    assert extraction["financial"] is True
    assert extraction["fields"]["document_id"]["value"]
    assert extraction["fields"]["total"]["value"] is not None


def test_ocr_api_rejects_oversized_upload_while_reading(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = config_module.Settings(max_upload_bytes=64)
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    response = client.post(
        "/api/ocr",
        files={"file": ("scan.png", png_bytes(make_receipt_image()), "image/png")},
        data={"engine": "test-synthetic"},
    )
    assert response.status_code == 422
    assert "exceeds limit" in response.json()["detail"]


def test_ocr_api_rejects_page_limit_with_safe_error(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = config_module.Settings(max_pdf_pages=1)
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    page = make_receipt_image().resize((300, 400))
    response = client.post(
        "/api/ocr",
        files={"file": ("doc.pdf", pdf_bytes([page, page]), "application/pdf")},
        data={"engine": "test-synthetic"},
    )
    assert response.status_code == 422
    assert "page limit" in response.json()["detail"]


def test_processing_api_rejects_corrupt_and_unsupported_inputs(client) -> None:
    corrupt = client.post(
        "/api/processing/process",
        files={"file": ("bad.pdf", b"%PDF-1.7 broken", "application/pdf")},
        data={"engine": "test-synthetic"},
    )
    assert corrupt.status_code == 422

    unsupported = client.post(
        "/api/processing/process",
        files={"file": ("scan.ppm", b"P6\n2 2\n255\n" + b"\x00" * 12, "image/x-portable-pixmap")},
        data={"engine": "test-synthetic"},
    )
    assert unsupported.status_code == 422
