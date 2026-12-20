"""Default resource limits for bounded, offline CPU-only ingestion.

These defaults match the MVP limits and are passed explicitly by callers
(``run_ocr`` reads the matching settings). They are documented in
``docs/API.md`` and ``docs/ARCHITECTURE.md``.
"""

from __future__ import annotations

# Total decoded/rendered pixels across all pages of one upload. Bounds peak
# RGB memory to roughly ``max_total_pixels * 3`` bytes plus one working page.
DEFAULT_MAX_TOTAL_PIXELS = 100_000_000

# Longest side after orientation correction/PDF render. Larger pages are
# downscaled with Lanczos so OCR never receives an unbounded bitmap.
DEFAULT_NORMALIZE_MAX_SIDE = 3000

# Chunk size used when reading an upload into memory with an upper bound.
UPLOAD_READ_CHUNK_BYTES = 1024 * 1024


__all__ = [
    "DEFAULT_MAX_TOTAL_PIXELS",
    "DEFAULT_NORMALIZE_MAX_SIDE",
    "UPLOAD_READ_CHUNK_BYTES",
]
