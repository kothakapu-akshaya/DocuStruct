"""Content-based format detection for uploaded documents.

Detection never trusts the client filename or MIME type; it inspects the
bytes so that a PDF renamed to ``.png`` still routes to the PDF renderer and
a corrupt/unknown payload cannot trigger the wrong decoder.
"""

from __future__ import annotations

_PDF_MAGIC = b"%PDF-"
# Only these raster formats are accepted. Vector/other formats are rejected.
SUPPORTED_IMAGE_FORMATS = frozenset(
    {"PNG", "JPEG", "TIFF", "BMP", "WEBP", "GIF"}
)


def detect_source_type(data: bytes) -> str:
    """Return ``"pdf"`` or ``"image"`` based on leading document bytes."""

    if data[:1024].lstrip().startswith(_PDF_MAGIC):
        return "pdf"
    return "image"


__all__ = ["SUPPORTED_IMAGE_FORMATS", "detect_source_type"]
