"""Regression tests for non-financial printed document support (Issue #14).

Tests representative printed non-financial documents: letters, certificates,
notices and reports. Uses synthetic fixtures with known ground truth.

These tests verify:
- Ingestion (document loading/normalization)
- OCR (text recognition via RapidOCR/Tesseract)
- Full text extraction
- Layout information (bboxes, positions)
- Diagnostics (confidence, quality metrics)
"""
from __future__ import annotations

import pytest

from app.services.ocr import available_engines, run_ocr
from tests.helpers import (
    LETTER_GROUND_TRUTH,
    CERTIFICATE_GROUND_TRUTH,
    NOTICE_GROUND_TRUTH,
    REPORT_GROUND_TRUTH,
    make_certificate_image,
    make_letter_image,
    make_notice_image,
    make_report_image,
    png_bytes,
    pdf_bytes,
)


# Available OCR engines
_AVAILABLE = available_engines()
_HAS_RAPIDOCR = "rapidocr" in _AVAILABLE
_HAS_TESSERACT = "tesseract" in _AVAILABLE


def _document_probe_count(text: str, ground_truth: list[str]) -> int:
    """Count how many ground truth lines appear in the OCR output (case-insensitive)."""
    haystack = text.upper()
    return sum(1 for line in ground_truth if line.upper() in haystack)


# Document type fixtures: (name, image generator, ground truth lines, min_expected_facts)
DOCUMENT_FIXTURES = [
    (
        "letter",
        make_letter_image,
        LETTER_GROUND_TRUTH,
        3,
    ),
    (
        "certificate",
        make_certificate_image,
        CERTIFICATE_GROUND_TRUTH,
        3,
    ),
    (
        "notice",
        make_notice_image,
        NOTICE_GROUND_TRUTH,
        3,
    ),
    (
        "report",
        make_report_image,
        REPORT_GROUND_TRUTH,
        3,
    ),
]


# ---- Ingestion tests ----

@pytest.mark.skipif(
    not _HAS_RAPIDOCR and not _HAS_TESSERACT,
    reason="No OCR engine available",
)
@pytest.mark.parametrize("name,gen_fn,gt_lines,min_facts", DOCUMENT_FIXTURES)
def test_non_financial_document_ingestion(
    name, gen_fn, gt_lines, min_facts
):
    """Verify that non-financial documents can be ingested and loaded."""
    from app.services.ingestion import load_document

    image = gen_fn()
    data = png_bytes(image)

    BASE = dict(
        max_bytes=15 * 1024 * 1024,
        max_pixels=40_000_000,
        max_pdf_pages=20,
        pdf_render_dpi=150,
        max_render_dpi=300,
        normalize_max_side=1200,  # force downscaling for consistent testing
    )

    doc = load_document(data, f"test_{name}.png", **BASE)
    assert doc.source_type == "image"
    assert doc.format == "png"
    assert doc.page_count == 1
    assert len(doc.pages) == 1
    page = doc.pages[0]
    # Verify page dimensions are within bounds
    assert max(page.width, page.height) <= BASE["normalize_max_side"]


# ---- OCR tests ----

@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
@pytest.mark.parametrize("name,gen_fn,gt_lines,min_facts", DOCUMENT_FIXTURES)
def test_non_financial_ocr_rapidocr(name, gen_fn, gt_lines, min_facts):
    """Verify RapidOCR can extract text from non-financial documents."""
    image = gen_fn()
    data = png_bytes(image)

    result = run_ocr(
        data,
        f"test_{name}.png",
        engine_name="rapidocr",
        apply_preprocessing=True,
        language="en",
    )

    assert result.page_count > 0
    page = result.pages[0]
    assert page.ocr is not None
    text = page.ocr.text
    assert result.duration_ms > 0
    assert len(page.ocr.lines) > 0

    # Verify some key text was recognized
    found = _document_probe_count(text, gt_lines)
    assert found >= min_facts, (
        f"Expected at least {min_facts} ground truth lines in {name} OCR output, "
        f"found {found}. Text: {text[:200]}"
    )


@pytest.mark.skipif(not _HAS_TESSERACT, reason="Tesseract unavailable")
@pytest.mark.parametrize("name,gen_fn,gt_lines,min_facts", DOCUMENT_FIXTURES)
def test_non_financial_ocr_tesseract(name, gen_fn, gt_lines, min_facts):
    """Verify Tesseract can extract text from non-financial documents."""
    image = gen_fn()
    data = png_bytes(image)

    result = run_ocr(
        data,
        f"test_{name}.png",
        engine_name="tesseract",
        apply_preprocessing=True,
        language="en",
    )

    assert result.page_count > 0
    page = result.pages[0]
    assert page.ocr is not None
    text = page.ocr.text
    assert result.duration_ms > 0
    assert len(page.ocr.lines) > 0

    # Verify some key text was recognized
    found = _document_probe_count(text, gt_lines)
    assert found >= min_facts, (
        f"Expected at least {min_facts} ground truth lines in {name} OCR output, "
        f"found {found}. Text: {text[:200]}"
    )


# ---- Full text and layout tests ----

@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
@pytest.mark.parametrize("name,gen_fn,gt_lines,min_facts", DOCUMENT_FIXTURES)
def test_non_financial_ocr_full_text(name, gen_fn, gt_lines, min_facts):
    """Verify that OCR full text output is available for non-financial documents."""
    image = gen_fn()
    data = png_bytes(image)

    result = run_ocr(
        data,
        f"test_{name}.png",
        engine_name="rapidocr",
        apply_preprocessing=True,
        language="en",
    )

    assert result.page_count > 0
    page = result.pages[0]
    assert page.ocr is not None

    # Full text should be available
    assert page.ocr.text != ""
    assert len(page.ocr.text) > 0

    # Normalized text should also be available
    assert page.ocr.normalized_text != ""
    assert len(page.ocr.normalized_text) > 0

    # Some ground truth content should appear in the full text
    found = _document_probe_count(page.ocr.text, gt_lines)
    assert found >= min_facts, (
        f"Expected at least {min_facts} ground truth lines in full text, "
        f"found {found}. Full text: {page.ocr.text[:300]}"
    )


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
@pytest.mark.parametrize("name,gen_fn,gt_lines,min_facts", DOCUMENT_FIXTURES)
def test_non_financial_ocr_layout(name, gen_fn, gt_lines, min_facts):
    """Verify that layout information (bboxes, positions) is available."""
    image = gen_fn()
    data = png_bytes(image)

    result = run_ocr(
        data,
        f"test_{name}.png",
        engine_name="rapidocr",
        apply_preprocessing=True,
        language="en",
    )

    assert result.page_count > 0
    page = result.pages[0]
    assert page.ocr is not None

    # Each line should have a bounding box
    for line in page.ocr.lines:
        assert line.bbox is not None
        assert line.bbox.width > 0
        assert line.bbox.height > 0
        assert line.bbox.x0 >= 0
        assert line.bbox.y0 >= 0

    # Lines should have positions (sorted by y then x)
    assert len(page.ocr.lines) > 0

    # Some lines should have confidence scores
    confident_lines = [l for l in page.ocr.lines if l.confidence is not None]
    assert len(confident_lines) > 0, "Expected some lines with confidence scores"


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
@pytest.mark.parametrize("name,gen_fn,gt_lines,min_facts", DOCUMENT_FIXTURES)
def test_non_financial_ocr_diagnostics(name, gen_fn, gt_lines, min_facts):
    """Verify that OCR diagnostics are available for non-financial documents."""
    image = gen_fn()
    data = png_bytes(image)

    result = run_ocr(
        data,
        f"test_{name}.png",
        engine_name="rapidocr",
        apply_preprocessing=True,
        language="en",
    )

    assert result.page_count > 0
    page = result.pages[0]
    assert page.ocr is not None

    # Mean confidence should be available
    assert page.ocr.mean_confidence is not None, "Expected mean_confidence to be set"

    # Low confidence ratio should be calculable
    lcr = page.ocr.low_confidence_ratio()
    assert 0.0 <= lcr <= 1.0, f"Low confidence ratio should be in [0, 1], got {lcr}"

    # Tokens should be available
    assert len(page.ocr.tokens) > 0, "Expected tokens to be available"

    # Token confidence should be in valid range
    for token in page.ocr.tokens[:20]:  # check first 20
        if token.confidence is not None:
            assert 0.0 <= token.confidence <= 1.0, (
                f"Token confidence should be in [0, 1], got {token.confidence}"
            )


# ---- Multi-page PDF tests ----

@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="RapidOCR unavailable")
@pytest.mark.parametrize("name,gen_fn,gt_lines,min_facts", DOCUMENT_FIXTURES)
def test_non_financial_ocr_multi_page_pdf(name, gen_fn, gt_lines, min_facts):
    """Verify multi-page PDF processing for non-financial documents."""
    image = gen_fn()
    data = pdf_bytes([image, image])

    result = run_ocr(
        data,
        f"test_{name}.pdf",
        engine_name="rapidocr",
        apply_preprocessing=True,
        language="en",
    )

    assert result.source_type == "pdf"
    assert result.page_count == 2
    for page_result in result.pages:
        # page_result is a PageOcrResult wrapper; actual OCR data is in .ocr
        assert page_result.ocr is not None
        assert len(page_result.ocr.lines) > 0
        text = page_result.ocr.text
        assert text != ""
        found = _document_probe_count(text, gt_lines)
        assert found >= min_facts, (
            f"Expected at least {min_facts} ground truth lines per page in {name} PDF, "
            f"found {found}"
        )
