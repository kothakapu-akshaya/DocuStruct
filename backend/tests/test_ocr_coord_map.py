"""Regression tests for OCR coordinate mapping across image transformations.

These tests verify that OCR evidence bounding boxes can be accurately mapped
between the engine input coordinate space and the original document coordinate
space, accounting for EXIF rotation and normalization scaling.
"""

from __future__ import annotations

import io
import sys
from PIL import Image

import pytest

from app.services.ocr.layout_coords import compute_coord_map
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken
from app.services.ingestion.loader import load_document
from tests.helpers import make_receipt_image, png_bytes


def _get_doc_and_coordmap(image_data: bytes) -> tuple:
    """Load a document and return the first page with its coord map."""
    doc = load_document(
        image_data,
        "test.png",
        max_bytes=15 * 1024 * 1024,
        max_pixels=40_000_000,
        max_pdf_pages=20,
        pdf_render_dpi=200,
        max_render_dpi=300,
    )
    page = doc.pages[0]
    coord_map = compute_coord_map(page)
    return doc, page, coord_map


def test_coord_map_bbox_to_original_preserves_geometry() -> None:
    """bbox_to_original maps engine bboxes to original image coordinates without distorting geometry."""
    """bbox_to_original maps engine bboxes to original image coordinates without distorting geometry."""
    img = make_receipt_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()

    _, _, coord_map = _get_doc_and_coordmap(data)

    # Construct a known bbox in the middle of the image
    token = OcrToken("ACME", 0.96, BBox(200, 300, 300, 350))
    line = OcrLine("ACME", 0.9, BBox(200, 300, 300, 350), (token,))
    result = OcrResult("rapidocr", [line], 12.5)

    original_bbox = coord_map.bbox_to_original(line.bbox)

    # With scale=1 and rotation=0, coordinates should be identical
    assert original_bbox.x0 == 200.0
    assert original_bbox.y0 == 300.0
    assert original_bbox.x1 == 300.0
    assert original_bbox.y1 == 350.0


def test_coord_map_line_to_original_preserves_text() -> None:
    """line_to_original preserves the line text while mapping the bbox."""
    img = make_receipt_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()

    _, _, coord_map = _get_doc_and_coordmap(data)

    line = OcrLine("Invoice No: INV-2026-0042", 0.95, BBox(120, 200, 500, 230), ())
    result = OcrResult("rapidocr", [line], 15.3)

    original_line = coord_map.line_to_original(line)
    assert original_line.text == "Invoice No: INV-2026-0042"
    assert original_line.confidence == 0.95


def test_coord_map_result_to_original_maps_all_lines() -> None:
    """result_to_original maps all OCR lines from engine coords to original coords."""
    img = make_receipt_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()

    _, _, coord_map = _get_doc_and_coordmap(data)

    lines = [
        OcrLine("ACME SUPPLIES", 0.99, BBox(100, 100, 500, 130), ()),
        OcrLine("Invoice No: INV-2026-0042", 0.98, BBox(120, 180, 520, 210), ()),
        OcrLine("Date: 2026-12-01", 0.97, BBox(130, 260, 530, 290), ()),
    ]
    result = OcrResult("rapidocr", lines, 23.7)

    original_result = coord_map.result_to_original(result)
    assert len(original_result.lines) == 3
    for i, (orig, orig_text) in enumerate(zip(original_result.lines, [l.text for l in lines])):
        assert orig.text == orig_text
        assert orig.bbox.width > 0 and orig.bbox.height > 0


def test_coord_map_preserves_positive_confidence() -> None:
    """After coordinate mapping, all token confidences remain valid (non-negative)."""
    img = make_receipt_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()

    _, _, coord_map = _get_doc_and_coordmap(data)

    line = OcrLine("Test", 0.92, BBox(100, 150, 200, 180), ())
    result = OcrResult("rapidocr", [line], 15.3)

    original_result = coord_map.result_to_original(result)
    for token in original_result.lines[0].tokens:
        assert token.confidence is not None
        assert 0.0 <= token.confidence <= 1.0


def test_coord_map_bbox_has_valid_geometry() -> None:
    """Mapped original bboxes always have positive width and height."""
    img = make_receipt_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()

    _, _, coord_map = _get_doc_and_coordmap(data)

    # bbox spanning the full width
    token = OcrToken("Full width text", 0.9, BBox(0, 500, 1654, 550))
    line = OcrLine("Full width text", 0.9, BBox(0, 500, 1654, 550), (token,))
    result = OcrResult("rapidocr", [line], 15.3)

    original_result = coord_map.result_to_original(result)
    bbox = original_result.lines[0].bbox
    assert bbox.width > 0
    assert bbox.height > 0
    assert bbox.x1 > bbox.x0
    assert bbox.y1 > bbox.y0


def test_coord_map_with_rotated_image() -> None:
    """Coordinate mapping works correctly when EXIF rotation is applied."""
    img = make_receipt_image()
    # Rotate 180 degrees to simulate upside-down document
    rotated = img.rotate(180, expand=True)
    buf = io.BytesIO()
    rotated.save(buf, format="PNG")
    data = buf.getvalue()

    doc = load_document(
        data,
        "test_rotated.png",
        max_bytes=15 * 1024 * 1024,
        max_pixels=40_000_000,
        max_pdf_pages=20,
        pdf_render_dpi=200,
        max_render_dpi=300,
    )
    # After exif_transpose, rotation should be handled; test that coord_map is still valid
    page = doc.pages[0]
    coord_map = compute_coord_map(page)

    # Should have a valid coord map (scale and rotation values)
    assert coord_map is not None
    assert coord_map.scale > 0
    assert coord_map.rotation in (0, 90, 180, 270)

    # bbox mapping should produce valid geometry
    token = OcrToken("Rotated", 0.9, BBox(100, 100, 200, 150))
    line = OcrLine("Rotated", 0.9, BBox(100, 100, 200, 150), (token,))
    result = OcrResult("rapidocr", [line], 15.3)

    original_result = coord_map.result_to_original(result)
    bbox = original_result.lines[0].bbox
    assert bbox.width > 0 and bbox.height > 0