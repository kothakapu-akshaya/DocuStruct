"""Backward-compatible facade for bounded document loading.

The implementation moved to :mod:`app.services.ingestion` (E03 / #12). This
module keeps the existing import path working for callers and tests.
"""

from __future__ import annotations

from app.services.ingestion import (
    DocumentError,
    LoadedDocument,
    PageImage,
    load_document,
)

__all__ = ["DocumentError", "LoadedDocument", "PageImage", "load_document"]
