"""API tests for the OCR endpoint."""

from __future__ import annotations

import pytest

from app.services.ocr import available_engines
from tests.helpers import make_receipt_image, png_bytes

_HAS_RAPIDOCR = "rapidocr" in available_engines()


def test_lists_engines(client) -> None:
    response = client.get("/api/ocr/engines")
    assert response.status_code == 200
    assert "rapidocr" in response.json()["engines"]


def test_rejects_unknown_engine(client) -> None:
    response = client.post(
        "/api/ocr",
        files={"file": ("r.png", png_bytes(make_receipt_image()), "image/png")},
        data={"engine": "does-not-exist"},
    )
    assert response.status_code == 400


def test_rejects_empty_upload(client) -> None:
    response = client.post(
        "/api/ocr",
        files={"file": ("empty.png", b"", "image/png")},
        data={"engine": "rapidocr"},
    )
    assert response.status_code == 422


def test_rejects_corrupt_document(client) -> None:
    response = client.post(
        "/api/ocr",
        files={"file": ("bad.png", b"not an image", "image/png")},
        data={"engine": "rapidocr"},
    )
    assert response.status_code == 422


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
def test_ocr_endpoint_real_inference(client) -> None:
    response = client.post(
        "/api/ocr",
        files={"file": ("receipt.png", png_bytes(make_receipt_image()), "image/png")},
        data={"engine": "rapidocr"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["engine"] == "rapidocr"
    assert payload["page_count"] == 1
    page = payload["pages"][0]
    assert page["quality"]["width"] == 1654
    assert page["ocr"]["lines"]
    assert page["ocr"]["normalized_text"]
