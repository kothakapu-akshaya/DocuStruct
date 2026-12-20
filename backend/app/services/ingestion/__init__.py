"""Universal document ingestion and page normalization (E03 / #12).

The package owns format detection, bounded decoding/rendering, orientation and
scale normalization, and per-page provenance metadata. OCR consumes the
normalized pages produced here via :func:`load_document`.
"""

from __future__ import annotations

from app.services.ingestion.detect import (
    SUPPORTED_IMAGE_FORMATS,
    detect_source_type,
)
from app.services.ingestion.limits import (
    DEFAULT_MAX_TOTAL_PIXELS,
    DEFAULT_NORMALIZE_MAX_SIDE,
    UPLOAD_READ_CHUNK_BYTES,
)
from app.services.ingestion.loader import load_document
from app.services.ingestion.types import DocumentError, LoadedDocument, PageImage
from app.services.ingestion.upload import read_upload_bounded

__all__ = [
    "DEFAULT_MAX_TOTAL_PIXELS",
    "DEFAULT_NORMALIZE_MAX_SIDE",
    "SUPPORTED_IMAGE_FORMATS",
    "UPLOAD_READ_CHUNK_BYTES",
    "DocumentError",
    "LoadedDocument",
    "PageImage",
    "detect_source_type",
    "load_document",
    "read_upload_bounded",
]
