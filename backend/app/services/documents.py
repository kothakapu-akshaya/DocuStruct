"""Bounded loading of image and PDF documents into page images.

All decoding happens in memory. Uploads are checked against byte and pixel
limits before decoding, and PDFs are rendered page-by-page up to a bounded
page count and DPI so a hostile or accidental input cannot exhaust memory.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

from PIL import Image, ImageSequence, UnidentifiedImageError

_PDF_MAGIC = b"%PDF-"


class DocumentError(ValueError):
    """Raised when a document cannot be safely decoded."""


@dataclass(frozen=True)
class PageImage:
    """One decoded page with provenance metadata."""

    index: int
    image: Image.Image
    source_type: str  # "image" or "pdf"
    width: int
    height: int
    dpi: int | None = None


@dataclass
class LoadedDocument:
    """All pages extracted from a single upload."""

    filename: str
    source_type: str
    pages: list[PageImage] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)


def _sniff_type(data: bytes, filename: str) -> str:
    if data[:5] == _PDF_MAGIC:
        return "pdf"
    return "image"


def _check_pixels(width: int, height: int, max_pixels: int) -> None:
    if width <= 0 or height <= 0:
        raise DocumentError("image has invalid dimensions")
    if width * height > max_pixels:
        raise DocumentError(
            f"image exceeds pixel limit ({width * height} > {max_pixels})"
        )


def _apply_exif_orientation(image: Image.Image) -> Image.Image:
    try:
        from PIL import ImageOps

        return ImageOps.exif_transpose(image)
    except Exception:  # pragma: no cover - defensive for exotic files
        return image


def _load_image(data: bytes, max_pixels: int) -> list[PageImage]:
    try:
        image = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError) as exc:
        raise DocumentError("unsupported or corrupt image") from exc

    pages: list[PageImage] = []
    # Multi-frame images (TIFF, animated GIF) are treated as separate pages.
    for index, frame in enumerate(ImageSequence.Iterator(image)):
        frame = _apply_exif_orientation(frame).convert("RGB")
        width, height = frame.size
        _check_pixels(width, height, max_pixels)
        pages.append(
            PageImage(
                index=index,
                image=frame,
                source_type="image",
                width=width,
                height=height,
            )
        )
    if not pages:  # pragma: no cover - Pillow yields at least one frame
        raise DocumentError("image contained no pages")
    return pages


def _load_pdf(
    data: bytes,
    max_pixels: int,
    max_pages: int,
    dpi: int,
    max_dpi: int,
) -> list[PageImage]:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise DocumentError("PDF support is not installed") from exc

    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as exc:  # pdfium raises varied errors for bad files
        raise DocumentError("unsupported or corrupt PDF") from exc

    try:
        total = len(pdf)
        if total == 0:
            raise DocumentError("PDF has no pages")
        if total > max_pages:
            raise DocumentError(
                f"PDF has {total} pages, exceeding the {max_pages}-page limit"
            )
        render_dpi = min(dpi, max_dpi)
        scale = render_dpi / 72.0
        pages: list[PageImage] = []
        for index in range(total):
            page = pdf[index]
            width_pt, height_pt = page.get_size()
            est_w = int(width_pt * scale)
            est_h = int(height_pt * scale)
            _check_pixels(est_w, est_h, max_pixels)
            bitmap = page.render(scale=scale)
            frame = bitmap.to_pil().convert("RGB")
            width, height = frame.size
            _check_pixels(width, height, max_pixels)
            pages.append(
                PageImage(
                    index=index,
                    image=frame,
                    source_type="pdf",
                    width=width,
                    height=height,
                    dpi=render_dpi,
                )
            )
        return pages
    finally:
        pdf.close()


def load_document(
    data: bytes,
    filename: str,
    *,
    max_bytes: int,
    max_pixels: int,
    max_pdf_pages: int,
    pdf_render_dpi: int,
    max_render_dpi: int,
) -> LoadedDocument:
    """Decode an upload into bounded page images.

    Raises :class:`DocumentError` for empty, oversized, unsupported, corrupt or
    over-limit input.
    """

    if not data:
        raise DocumentError("empty upload")
    if len(data) > max_bytes:
        raise DocumentError(
            f"file size {len(data)} exceeds limit of {max_bytes} bytes"
        )

    source_type = _sniff_type(data, filename)
    if source_type == "pdf":
        pages = _load_pdf(
            data, max_pixels, max_pdf_pages, pdf_render_dpi, max_render_dpi
        )
    else:
        pages = _load_image(data, max_pixels)

    return LoadedDocument(filename=filename, source_type=source_type, pages=pages)
