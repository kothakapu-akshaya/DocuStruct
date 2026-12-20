"""Unit tests for bounded ingestion and page normalization (E03 / #12)."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app.services.ingestion import (
    DEFAULT_MAX_TOTAL_PIXELS,
    SUPPORTED_IMAGE_FORMATS,
    DocumentError,
    detect_source_type,
    load_document,
)
from tests.helpers import make_receipt_image, pdf_bytes, png_bytes

BASE = dict(
    max_bytes=15 * 1024 * 1024,
    max_pixels=40_000_000,
    max_pdf_pages=20,
    pdf_render_dpi=150,
    max_render_dpi=300,
)


def _jpeg_with_orientation(image: Image.Image, orientation: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def _tiff_bytes(images: list[Image.Image]) -> bytes:
    buffer = io.BytesIO()
    images[0].save(
        buffer,
        format="TIFF",
        save_all=True,
        append_images=images[1:],
    )
    return buffer.getvalue()


def test_image_page_metadata() -> None:
    image = Image.new("RGB", (400, 600), (255, 255, 255))
    doc = load_document(png_bytes(image), "scan.png", **BASE)
    assert doc.source_type == "image"
    assert doc.format == "png"
    assert doc.file_size == len(png_bytes(image))
    assert doc.page_count == 1
    assert doc.limits["max_total_pixels"] == DEFAULT_MAX_TOTAL_PIXELS
    meta = doc.pages[0].to_metadata()
    assert meta["index"] == 0
    assert meta["source_type"] == "image"
    assert meta["format"] == "png"
    assert meta["width"] == 400
    assert meta["height"] == 600
    assert meta["original_size"] == {"width": 400, "height": 600}
    assert meta["dpi"] is None
    assert meta["render"] is None
    assert meta["rotation"] == 0
    assert meta["scale"] == 1.0
    assert doc.to_dict()["pages"][0] == meta


def test_image_dpi_is_recorded_when_present() -> None:
    image = Image.new("RGB", (300, 300), (255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", dpi=(300, 300))
    doc = load_document(buffer.getvalue(), "scan.png", **BASE)
    assert doc.pages[0].dpi == 300
    assert doc.pages[0].to_metadata()["dpi"] == 300


def test_exif_orientation_rotates_and_is_recorded() -> None:
    source = Image.new("RGB", (400, 200), (255, 255, 255))
    # EXIF orientation 6 = rotate 90 degrees clockwise to display upright.
    data = _jpeg_with_orientation(source, 6)
    doc = load_document(data, "rotated.jpg", **BASE)
    page = doc.pages[0]
    assert page.rotation == 90
    assert page.orientation == 6
    assert (page.width, page.height) == (200, 400)
    meta = page.to_metadata()
    assert meta["rotation"] == 90
    assert meta["original_size"] == {"width": 200, "height": 400}


def test_normalization_downscales_to_max_side() -> None:
    image = make_receipt_image()  # 1654 x 2339
    doc = load_document(png_bytes(image), "receipt.png", **{**BASE, "normalize_max_side": 1200})
    page = doc.pages[0]
    assert max(page.width, page.height) == 1200
    assert page.original_width == 1654
    assert page.original_height == 2339
    assert 0 < page.scale < 1
    meta = page.to_metadata()
    assert meta["original_size"] == {"width": 1654, "height": 2339}
    assert meta["width"] <= 1200 and meta["height"] <= 1200


def test_multipage_multiframe_image_keeps_indices_and_limit() -> None:
    frames = [Image.new("RGB", (320, 240), (255, 255, 255)) for _ in range(3)]
    data = _tiff_bytes(frames)
    doc = load_document(data, "pages.tiff", **BASE)
    assert doc.source_type == "image"
    assert doc.format == "tiff"
    assert doc.page_count == 3
    assert [page.index for page in doc.pages] == [0, 1, 2]
    assert [page.to_metadata()["index"] for page in doc.pages] == [0, 1, 2]
    assert doc.total_pixels == 3 * 320 * 240

    with pytest.raises(DocumentError, match="page limit"):
        load_document(data, "pages.tiff", **{**BASE, "max_pdf_pages": 2})


def test_image_total_pixel_limit_enforced() -> None:
    frames = [Image.new("RGB", (400, 400), (255, 255, 255)) for _ in range(2)]
    data = _tiff_bytes(frames)
    with pytest.raises(DocumentError, match="total pixel limit"):
        load_document(data, "pages.tiff", **{**BASE, "max_total_pixels": 200_000})


def test_pdf_pages_include_render_metadata() -> None:
    page = Image.new("RGB", (600, 800), (255, 255, 255))
    data = pdf_bytes([page, page])
    doc = load_document(
        data,
        "doc.pdf",
        **{**BASE, "pdf_render_dpi": 144, "max_render_dpi": 300},
    )
    assert doc.source_type == "pdf"
    assert doc.format == "pdf"
    assert doc.page_count == 2
    assert [p.index for p in doc.pages] == [0, 1]
    for index, pdf_page in enumerate(doc.pages):
        meta = pdf_page.to_metadata()
        assert meta["index"] == index
        assert meta["source_type"] == "pdf"
        assert meta["format"] == "pdf"
        # 600x800 pt rendered at 144 DPI (scale 2.0) -> 1200x1600 px.
        assert (pdf_page.width, pdf_page.height) == (1200, 1600)
        assert meta["original_size"] == {"width": 1200, "height": 1600}
        assert meta["dpi"] == 144
        assert meta["render"] == {"dpi": 144, "scale": 2.0}
    assert doc.total_pixels == 2 * 1200 * 1600
    assert doc.limits["render_dpi"] == 144
    assert doc.limits["max_render_dpi"] == 300


def test_pdf_render_dpi_is_capped_by_max_render_dpi() -> None:
    page = Image.new("RGB", (300, 300), (255, 255, 255))
    data = pdf_bytes([page])
    doc = load_document(
        data,
        "doc.pdf",
        **{**BASE, "pdf_render_dpi": 600, "max_render_dpi": 300},
    )
    pdf_page = doc.pages[0]
    assert pdf_page.dpi == 300
    assert pdf_page.render_dpi == 300
    assert pdf_page.render_scale == pytest.approx(300 / 72.0)


def test_pdf_total_pixel_limit_enforced_across_pages() -> None:
    page = Image.new("RGB", (600, 800), (255, 255, 255))
    data = pdf_bytes([page, page])
    # At 150 DPI each page is 1250x1667 (~2.08 MP): first page fits, second
    # pushes the document over a 3 MP total budget.
    with pytest.raises(DocumentError, match="total pixel limit"):
        load_document(data, "doc.pdf", **{**BASE, "max_total_pixels": 3_000_000})


def test_pdf_over_page_limit_rejected() -> None:
    page = Image.new("RGB", (400, 500), (255, 255, 255))
    data = pdf_bytes([page, page, page])
    with pytest.raises(DocumentError, match="page limit"):
        load_document(data, "doc.pdf", **{**BASE, "max_pdf_pages": 2})


def test_invalid_and_corrupt_inputs_are_rejected_safely() -> None:
    with pytest.raises(DocumentError, match="empty"):
        load_document(b"", "empty.png", **BASE)
    with pytest.raises(DocumentError, match="exceeds limit"):
        load_document(b"x" * 100, "big.png", **{**BASE, "max_bytes": 10})
    with pytest.raises(DocumentError, match="unsupported or corrupt image"):
        load_document(b"not really an image", "bad.png", **BASE)

    png = png_bytes(Image.new("RGB", (200, 200), (255, 255, 255)))
    with pytest.raises(DocumentError, match="unsupported or corrupt image"):
        load_document(png[: len(png) // 2], "truncated.png", **BASE)
    with pytest.raises(DocumentError, match="pixel limit"):
        load_document(png, "big.png", **{**BASE, "max_pixels": 1000})


def test_unsupported_image_format_is_rejected() -> None:
    image = Image.new("RGB", (200, 200), (255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PPM")
    assert detect_source_type(buffer.getvalue()) == "image"
    with pytest.raises(DocumentError, match="unsupported image format"):
        load_document(buffer.getvalue(), "scan.ppm", **BASE)


def test_supported_image_formats_are_listed() -> None:
    assert {"PNG", "JPEG", "TIFF", "BMP", "WEBP", "GIF"} <= SUPPORTED_IMAGE_FORMATS


def test_corrupt_or_truncated_pdf_is_rejected_safely() -> None:
    with pytest.raises(DocumentError, match="PDF"):
        load_document(b"%PDF-1.7\nnot a real pdf", "broken.pdf", **BASE)

    page = Image.new("RGB", (400, 500), (255, 255, 255))
    valid = pdf_bytes([page])
    with pytest.raises(DocumentError, match="PDF"):
        load_document(valid[: len(valid) // 2], "truncated.pdf", **BASE)


def test_detection_uses_content_not_filename() -> None:
    pdf_data = pdf_bytes([Image.new("RGB", (300, 300), (255, 255, 255))])
    assert detect_source_type(pdf_data) == "pdf"
    doc = load_document(pdf_data, "misleading.png", **BASE)
    assert doc.source_type == "pdf"

    png_data = png_bytes(Image.new("RGB", (300, 300), (255, 255, 255)))
    assert detect_source_type(png_data) == "image"
    doc = load_document(png_data, "misleading.pdf", **BASE)
    assert doc.source_type == "image"
