"""Tests for text normalisation and OCR result types."""

from __future__ import annotations

from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken
from app.services.text import normalize_text


def test_normalize_collapses_whitespace_and_drops_blank_lines() -> None:
    assert normalize_text("  Hello\t world  \n\n  second   line ") == "Hello world\nsecond line"


def test_normalize_applies_nfkc() -> None:
    # Full-width characters normalise to ASCII equivalents.
    assert normalize_text("ＡＢＣ１２３") == "ABC123"


def test_normalize_empty() -> None:
    assert normalize_text("") == ""


def test_bbox_geometry() -> None:
    box = BBox(10, 20, 40, 60)
    assert box.width == 30
    assert box.height == 40
    assert box.area == 1200
    assert box.to_dict() == {"x0": 10.0, "y0": 20.0, "x1": 40.0, "y1": 60.0}


def test_bbox_union() -> None:
    merged = BBox(0, 0, 10, 10).union(BBox(5, 5, 20, 30))
    assert merged == BBox(0, 0, 20, 30)


def test_ocr_result_confidence_and_ratio() -> None:
    tokens = (
        OcrToken("Alpha", 0.9, BBox(0, 0, 10, 10)),
        OcrToken("Beta", 0.4, BBox(0, 10, 10, 20)),
    )
    line = OcrLine("Alpha Beta", 0.65, BBox(0, 0, 10, 20), tokens)
    result = OcrResult(engine="test", lines=[line], duration_ms=5.0)
    assert result.tokens == list(tokens)
    assert result.mean_confidence == 0.65
    assert result.low_confidence_ratio(threshold=0.6) == 0.5
    assert result.text == "Alpha Beta"
    payload = result.to_dict()
    assert payload["engine"] == "test"
    assert payload["lines"][0]["tokens"][0]["text"] == "Alpha"


def test_ocr_result_no_tokens() -> None:
    result = OcrResult(engine="test", lines=[], duration_ms=1.0)
    assert result.mean_confidence is None
    assert result.low_confidence_ratio() == 0.0
    assert result.text == ""
