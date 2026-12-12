"""Tests for bounded document loading."""

from __future__ import annotations

import pytest

from app.services.documents import DocumentError, load_document
from tests.helpers import make_receipt_image, pdf_bytes, png_bytes

BASE = dict(
    max_bytes=15 * 1024 * 1024,
    max_pixels=40_000_000,
    max_pdf_pages=20,
    pdf_render_dpi=150,
    max_render_dpi=300,
)


def test_loads_single_image() -> None:
    data = png_bytes(make_receipt_image())
    doc = load_document(data, "receipt.png", **BASE)
    assert doc.source_type == "image"
    assert doc.page_count == 1
    assert doc.pages[0].width > 0


def test_rejects_empty_upload() -> None:
    with pytest.raises(DocumentError, match="empty"):
        load_document(b"", "empty.png", **BASE)


def test_rejects_oversized_upload() -> None:
    with pytest.raises(DocumentError, match="exceeds limit"):
        load_document(b"x" * 100, "big.png", **{**BASE, "max_bytes": 10})


def test_rejects_corrupt_image() -> None:
    with pytest.raises(DocumentError, match="unsupported or corrupt"):
        load_document(b"not really an image", "bad.png", **BASE)


def test_rejects_image_over_pixel_limit() -> None:
    data = png_bytes(make_receipt_image())
    with pytest.raises(DocumentError, match="pixel limit"):
        load_document(data, "receipt.png", **{**BASE, "max_pixels": 1000})


def test_loads_pdf_pages() -> None:
    page = make_receipt_image().resize((600, 800))
    data = pdf_bytes([page, page])
    doc = load_document(data, "doc.pdf", **BASE)
    assert doc.source_type == "pdf"
    assert doc.page_count == 2


def test_rejects_pdf_over_page_limit() -> None:
    page = make_receipt_image().resize((400, 500))
    data = pdf_bytes([page, page, page])
    with pytest.raises(DocumentError, match="page limit"):
        load_document(data, "doc.pdf", **{**BASE, "max_pdf_pages": 2})
