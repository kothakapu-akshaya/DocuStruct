"""Optional handwriting OCR adapter and mixed printed/handwritten pipeline."""

from __future__ import annotations

from app.services.handwriting.engine import TrOcrEngine
from app.services.handwriting.mixed import (
    LineDecision,
    MixedOcrEngine,
    decide_line_source,
)
from app.services.handwriting.segmentation import segment_text_lines

__all__ = [
    "LineDecision",
    "MixedOcrEngine",
    "TrOcrEngine",
    "decide_line_source",
    "segment_text_lines",
]
