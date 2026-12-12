"""Real CPU inference tests for the OCR engines and pipeline.

These exercise actual model inference on synthetic images with known ground
truth. They are skipped when the corresponding engine is unavailable.
"""

from __future__ import annotations

import socket

import pytest

from app.services.ocr import available_engines, get_engine, run_ocr
from tests.helpers import GROUND_TRUTH_LINES, make_receipt_image, pdf_bytes, png_bytes

_AVAILABLE = available_engines()
_HAS_RAPIDOCR = "rapidocr" in _AVAILABLE
_HAS_TESSERACT = "tesseract" in _AVAILABLE


def _contains_key_facts(text: str) -> int:
    haystack = text.upper()
    probes = ["ACME", "INV-2026-0042", "2026-12-01", "65.88"]
    return sum(1 for probe in probes if probe in haystack)


def test_rapidocr_models_are_bundled_locally() -> None:
    import pathlib

    import rapidocr

    models = pathlib.Path(rapidocr.__file__).parent / "models"
    onnx = list(models.glob("*.onnx"))
    assert onnx, "RapidOCR ONNX models should ship with the package (offline capable)"


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
def test_rapidocr_real_inference() -> None:
    engine = get_engine("rapidocr")
    result = engine.recognize(make_receipt_image())
    assert result.engine == "rapidocr"
    assert result.duration_ms > 0
    assert len(result.lines) > 0
    assert _contains_key_facts(result.text) >= 3
    line = result.lines[0]
    assert line.bbox.width > 0 and line.bbox.height > 0
    assert line.confidence is not None


@pytest.mark.skipif(not _HAS_TESSERACT, reason="Tesseract unavailable")
def test_tesseract_real_inference() -> None:
    engine = get_engine("tesseract")
    result = engine.recognize(make_receipt_image())
    assert result.engine == "tesseract"
    assert _contains_key_facts(result.text) >= 3
    assert result.tokens
    assert all(t.bbox.width >= 0 for t in result.tokens)


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
def test_rapidocr_offline_after_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = get_engine("rapidocr")
    engine.recognize(make_receipt_image())  # warm up / load local models

    def _blocked(*_args, **_kwargs):
        raise OSError("network disabled for offline test")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    result = engine.recognize(make_receipt_image())
    assert _contains_key_facts(result.text) >= 3


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
def test_pipeline_ocr_image() -> None:
    result = run_ocr(png_bytes(make_receipt_image()), "receipt.png", engine_name="rapidocr")
    assert result.source_type == "image"
    assert result.page_count == 1
    page = result.pages[0]
    assert page.preprocessing.steps
    assert _contains_key_facts(page.ocr.text) >= 3
    payload = result.to_dict()
    assert payload["pages"][0]["ocr"]["lines"]


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
def test_pipeline_ocr_multi_page_pdf() -> None:
    page = make_receipt_image().resize((1000, 1400))
    data = pdf_bytes([page, page])
    result = run_ocr(data, "invoice.pdf", engine_name="rapidocr")
    assert result.source_type == "pdf"
    assert result.page_count == 2
    for page_result in result.pages:
        assert _contains_key_facts(page_result.ocr.text) >= 2


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
def test_pipeline_without_preprocessing() -> None:
    result = run_ocr(
        png_bytes(make_receipt_image()),
        "receipt.png",
        engine_name="rapidocr",
        apply_preprocessing=False,
    )
    assert result.pages[0].preprocessing.steps == ("none",)
