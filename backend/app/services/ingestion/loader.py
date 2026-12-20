"""Bounded decoding and page normalization for images and scanned PDFs.

All decoding happens in memory under explicit byte, page, per-page pixel and
document-total-pixel budgets. Every page is normalized to upright RGB and
its longest side is bounded before OCR sees it; per-page provenance
(index, size, DPI, render scale, rotation, normalization scale) travels with
the normalized image.

Failure contract: empty, oversized, unsupported, corrupt or over-limit input
raises :class:`DocumentError` with a safe, non-sensitive message; partial
pages are discarded and native library details are not leaked to clients.
"""

from __future__ import annotations

import io

from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

from app.services.ingestion.detect import SUPPORTED_IMAGE_FORMATS, detect_source_type
from app.services.ingestion.limits import (
    DEFAULT_MAX_TOTAL_PIXELS,
    DEFAULT_NORMALIZE_MAX_SIDE,
)
from app.services.ingestion.types import DocumentError, LoadedDocument, PageImage

# EXIF orientation -> clockwise rotation applied by ImageOps.exif_transpose.
_ROTATION_BY_ORIENTATION = {
    1: 0,
    2: 0,
    3: 180,
    4: 180,
    5: 90,
    6: 90,
    7: 270,
    8: 270,
}


def _check_pixels(width: int, height: int, max_pixels: int) -> int:
    if width <= 0 or height <= 0:
        raise DocumentError("image has invalid dimensions")
    pixels = int(width) * int(height)
    if pixels > max_pixels:
        raise DocumentError(f"image exceeds pixel limit ({pixels} > {max_pixels})")
    return pixels


def _check_total_pixels(total_pixels: int, max_total_pixels: int) -> None:
    if total_pixels > max_total_pixels:
        raise DocumentError(
            f"document exceeds total pixel limit ({total_pixels} > {max_total_pixels})"
        )


def _exif_orientation(image: Image.Image) -> int:
    try:
        exif = image.getexif()
        value = int(exif.get(0x0112, 1)) if exif else 1
    except Exception:  # pragma: no cover - defensive for malformed EXIF
        return 1
    return value if 1 <= value <= 8 else 1


def _image_dpi(image: Image.Image) -> int | None:
    try:
        dpi = image.info.get("dpi")
        if isinstance(dpi, (tuple, list)) and dpi:
            value = float(dpi[0])
            if 1 <= value <= 2400:
                return int(round(value))
    except (TypeError, ValueError):
        return None
    return None


def _normalize_frame(
    frame: Image.Image, *, max_side: int
) -> tuple[Image.Image, float, int, int]:
    """Bound the longest side and return ``(image, scale, orig_w, orig_h)``."""

    original_width, original_height = frame.size
    longest = max(original_width, original_height)
    if max_side > 0 and longest > max_side:
        scale = max_side / longest
        new_size = (
            max(1, int(round(original_width * scale))),
            max(1, int(round(original_height * scale))),
        )
        return (
            frame.resize(new_size, Image.Resampling.LANCZOS),
            scale,
            original_width,
            original_height,
        )
    return frame, 1.0, original_width, original_height


def _load_image(
    data: bytes,
    *,
    max_pixels: int,
    max_pages: int,
    max_total_pixels: int,
    normalize_max_side: int,
) -> tuple[list[PageImage], int, str]:
    try:
        image = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise DocumentError("unsupported or corrupt image") from exc

    fmt = (image.format or "").upper()
    if fmt not in SUPPORTED_IMAGE_FORMATS:
        raise DocumentError(
            f"unsupported image format: {fmt.lower() or 'unknown'}"
        )

    try:
        header_width, header_height = image.size
    except Exception as exc:  # pragma: no cover - defensive
        raise DocumentError("unsupported or corrupt image") from exc
    _check_pixels(header_width, header_height, max_pixels)
    dpi = _image_dpi(image)

    pages: list[PageImage] = []
    total_pixels = 0
    try:
        for index, frame in enumerate(ImageSequence.Iterator(image)):
            if index >= max_pages:
                raise DocumentError(
                    f"image has more than {max_pages} pages, exceeding page limit"
                )
            orientation = _exif_orientation(frame)
            try:
                decoded = ImageOps.exif_transpose(frame).convert("RGB")
            except Exception as exc:
                raise DocumentError("unsupported or corrupt image") from exc
            width, height = decoded.size
            total_pixels += _check_pixels(width, height, max_pixels)
            _check_total_pixels(total_pixels, max_total_pixels)
            normalized, scale, original_width, original_height = _normalize_frame(
                decoded, max_side=normalize_max_side
            )
            pages.append(
                PageImage(
                    index=index,
                    image=normalized,
                    source_type="image",
                    width=normalized.width,
                    height=normalized.height,
                    dpi=dpi,
                    format=fmt.lower(),
                    original_width=original_width,
                    original_height=original_height,
                    rotation=_ROTATION_BY_ORIENTATION[orientation],
                    orientation=orientation,
                    scale=scale,
                )
            )
    except DocumentError:
        raise
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
        raise DocumentError("unsupported or corrupt image") from exc
    if not pages:  # pragma: no cover - Pillow yields at least one frame
        raise DocumentError("image contained no pages")
    return pages, total_pixels, fmt.lower()


def _load_pdf(
    data: bytes,
    *,
    max_pixels: int,
    max_pages: int,
    max_total_pixels: int,
    render_dpi: int,
    max_render_dpi: int,
    normalize_max_side: int,
) -> tuple[list[PageImage], int]:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise DocumentError("PDF support is not installed") from exc

    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as exc:  # pdfium raises varied errors for bad files
        raise DocumentError("unsupported or corrupt PDF") from exc

    try:
        try:
            total = len(pdf)
        except Exception as exc:
            raise DocumentError("unsupported or corrupt PDF") from exc
        if total == 0:
            raise DocumentError("PDF has no pages")
        if total > max_pages:
            raise DocumentError(
                f"PDF has {total} pages, exceeding the {max_pages}-page limit"
            )
        effective_dpi = min(int(render_dpi), int(max_render_dpi))
        if effective_dpi <= 0:
            raise DocumentError("invalid PDF render DPI limit")
        scale = effective_dpi / 72.0
        pages: list[PageImage] = []
        total_pixels = 0
        for index in range(total):
            page = None
            bitmap = None
            try:
                try:
                    page = pdf[index]
                    width_pt, height_pt = page.get_size()
                    try:
                        source_rotation = int(page.get_rotation())
                    except Exception:
                        source_rotation = 0
                except Exception as exc:
                    raise DocumentError(
                        f"failed to read PDF page {index + 1}"
                    ) from exc

                est_width = max(1, int(round(width_pt * scale)))
                est_height = max(1, int(round(height_pt * scale)))
                est_pixels = _check_pixels(est_width, est_height, max_pixels)
                _check_total_pixels(total_pixels + est_pixels, max_total_pixels)

                try:
                    bitmap = page.render(scale=scale)
                    frame = bitmap.to_pil().convert("RGB")
                except Exception as exc:
                    raise DocumentError(
                        f"failed to render PDF page {index + 1}"
                    ) from exc
            finally:
                for resource in (bitmap, page):
                    if resource is not None:
                        try:
                            resource.close()
                        except Exception:  # pragma: no cover - best effort
                            pass

            width, height = frame.size
            total_pixels += _check_pixels(width, height, max_pixels)
            _check_total_pixels(total_pixels, max_total_pixels)
            normalized, norm_scale, original_width, original_height = _normalize_frame(
                frame, max_side=normalize_max_side
            )
            pages.append(
                PageImage(
                    index=index,
                    image=normalized,
                    source_type="pdf",
                    width=normalized.width,
                    height=normalized.height,
                    dpi=effective_dpi,
                    format="pdf",
                    original_width=original_width,
                    original_height=original_height,
                    rotation=source_rotation,
                    orientation=1,
                    scale=norm_scale,
                    render_dpi=effective_dpi,
                    render_scale=scale,
                )
            )
        return pages, total_pixels
    finally:
        try:
            pdf.close()
        except Exception:  # pragma: no cover - best effort
            pass


def load_document(
    data: bytes,
    filename: str,
    *,
    max_bytes: int,
    max_pixels: int,
    max_pdf_pages: int,
    pdf_render_dpi: int,
    max_render_dpi: int,
    max_total_pixels: int = DEFAULT_MAX_TOTAL_PIXELS,
    normalize_max_side: int = DEFAULT_NORMALIZE_MAX_SIDE,
) -> LoadedDocument:
    """Decode an upload into bounded, orientation-corrected RGB page images.

    Raises :class:`DocumentError` for empty, oversized, unsupported, corrupt or
    over-limit input (including documents whose total decoded pixels exceed
    ``max_total_pixels``).
    """

    if not data:
        raise DocumentError("empty upload")
    if len(data) > max_bytes:
        raise DocumentError(
            f"file size {len(data)} exceeds limit of {max_bytes} bytes"
        )

    source_type = detect_source_type(data)
    if source_type == "pdf":
        pages, total_pixels = _load_pdf(
            data,
            max_pixels=max_pixels,
            max_pages=max_pdf_pages,
            max_total_pixels=max_total_pixels,
            render_dpi=pdf_render_dpi,
            max_render_dpi=max_render_dpi,
            normalize_max_side=normalize_max_side,
        )
        doc_format = "pdf"
    else:
        pages, total_pixels, doc_format = _load_image(
            data,
            max_pixels=max_pixels,
            max_pages=max_pdf_pages,
            max_total_pixels=max_total_pixels,
            normalize_max_side=normalize_max_side,
        )

    limits = {
        "max_bytes": int(max_bytes),
        "max_pixels": int(max_pixels),
        "max_pages": int(max_pdf_pages),
        "max_total_pixels": int(max_total_pixels),
        "render_dpi": int(pdf_render_dpi),
        "max_render_dpi": int(max_render_dpi),
        "normalize_max_side": int(normalize_max_side),
    }
    return LoadedDocument(
        filename=filename,
        source_type=source_type,
        pages=pages,
        format=doc_format,
        file_size=len(data),
        total_pixels=total_pixels,
        limits=limits,
    )


__all__ = ["load_document"]
