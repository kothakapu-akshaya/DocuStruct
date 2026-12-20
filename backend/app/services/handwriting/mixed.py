"""Mixed printed/handwritten OCR pipeline.

Each segmented text-line region is evaluated by both the printed engine and
the handwriting adapter. Printed output is preferred when its confidence is
high; otherwise the handwriting adapter is used and its output is labelled
``handwritten`` with review flags when confidence is low. This preserves the
printed OCR path (the default engine remains ``rapidocr``) while producing
line-level source-type metadata for mixed documents.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from PIL import Image

from app.services.handwriting.segmentation import segment_text_lines
from app.services.ocr.base import OcrEngine, OcrEngineError
from app.services.ocr.types import OcrLine, OcrResult, OcrToken


@dataclass(frozen=True)
class LineDecision:
    text: str
    confidence: float | None
    source_type: str
    needs_review: bool = False
    review_reasons: tuple[str, ...] = ()


def decide_line_source(
    *,
    printed_text: str,
    printed_confidence: float | None,
    handwritten_text: str,
    handwritten_confidence: float | None,
    printed_confidence_threshold: float = 0.80,
    handwriting_confidence_threshold: float = 0.65,
) -> LineDecision | None:
    """Choose printed vs handwritten text for one segmented line region."""

    p_text = " ".join(printed_text.split())
    h_text = " ".join(handwritten_text.split())
    printed_ok = (
        bool(p_text)
        and printed_confidence is not None
        and printed_confidence >= printed_confidence_threshold
    )
    if printed_ok:
        return LineDecision(
            text=p_text,
            confidence=printed_confidence,
            source_type="printed",
        )
    if h_text:
        low_confidence = (
            handwritten_confidence is None
            or handwritten_confidence < handwriting_confidence_threshold
        )
        reasons: tuple[str, ...] = ()
        if handwritten_confidence is None:
            reasons = ("missing_handwriting_confidence",)
        elif low_confidence:
            reasons = ("low_confidence_handwriting",)
        return LineDecision(
            text=h_text,
            confidence=handwritten_confidence,
            source_type="handwritten",
            needs_review=low_confidence,
            review_reasons=reasons,
        )
    if p_text:
        return LineDecision(
            text=p_text,
            confidence=printed_confidence,
            source_type="printed",
        )
    return None


class MixedOcrEngine:
    """Line-level routing between printed OCR and handwriting recognition."""

    name = "mixed"

    def __init__(
        self,
        *,
        printed_engine: OcrEngine | None = None,
        handwriting_engine=None,
        printed_confidence_threshold: float | None = None,
        enabled: bool | None = None,
        max_lines: int | None = None,
    ) -> None:
        from app.core.config import get_settings
        from app.services.handwriting.engine import TrOcrEngine
        from app.services.ocr.rapidocr_engine import RapidOcrEngine

        cfg = get_settings()
        self._printed = printed_engine or RapidOcrEngine()
        self._handwriting = handwriting_engine or TrOcrEngine(
            enabled=cfg.enable_handwriting_ocr
        )
        self._printed_confidence_threshold = (
            cfg.handwriting_printed_confidence_threshold
            if printed_confidence_threshold is None
            else printed_confidence_threshold
        )
        self._handwriting_confidence_threshold = cfg.handwriting_confidence_threshold
        self._max_lines = (
            cfg.handwriting_max_lines if max_lines is None else max_lines
        )
        self._enabled = (
            bool(cfg.enable_handwriting_ocr) if enabled is None else bool(enabled)
        )

    def is_available(self) -> bool:
        if not self._enabled:
            return False
        try:
            return bool(
                self._printed.is_available() and self._handwriting.is_available()
            )
        except Exception:
            return False

    @staticmethod
    def _printed_summary(result: OcrResult) -> tuple[str, float | None]:
        text = " ".join(line.text.strip() for line in result.lines if line.text.strip())
        confidences = [
            line.confidence for line in result.lines if line.confidence is not None
        ]
        if not confidences:
            confidences = [
                token.confidence
                for line in result.lines
                for token in line.tokens
                if token.confidence is not None
            ]
        # Use the weakest printed fragment: a confident fragment must not mask
        # a low-confidence fragment that likely came from handwriting.
        confidence = round(min(confidences), 4) if confidences else None
        return text, confidence

    def recognize(self, image: Image.Image, language: str = "en") -> OcrResult:
        if not self.is_available():
            raise OcrEngineError(
                "mixed engine is unavailable (enable handwriting OCR, install "
                "optional dependencies, and provision the local model directory)"
            )
        start = time.perf_counter()
        boxes = segment_text_lines(image, max_lines=self._max_lines)
        lines: list[OcrLine] = []
        for box in boxes:
            crop = image.crop(
                (
                    int(box.x0),
                    int(box.y0),
                    max(int(box.x1), int(box.x0) + 1),
                    max(int(box.y1), int(box.y0) + 1),
                )
            )
            try:
                printed_result = self._printed.recognize(crop, language=language)
                printed_text, printed_confidence = self._printed_summary(
                    printed_result
                )
            except OcrEngineError:
                printed_text, printed_confidence = "", None
            try:
                handwritten_text, handwritten_confidence = (
                    self._handwriting.recognize_line(crop)
                )
            except OcrEngineError:
                raise
            except Exception as exc:  # pragma: no cover - runtime failures
                raise OcrEngineError(f"handwriting inference failed: {exc}") from exc

            decision = decide_line_source(
                printed_text=printed_text,
                printed_confidence=printed_confidence,
                handwritten_text=handwritten_text,
                handwritten_confidence=handwritten_confidence,
                printed_confidence_threshold=self._printed_confidence_threshold,
                handwriting_confidence_threshold=(
                    self._handwriting_confidence_threshold
                ),
            )
            if decision is None:
                continue
            token = OcrToken(
                text=decision.text,
                confidence=decision.confidence,
                bbox=box,
            )
            lines.append(
                OcrLine(
                    text=decision.text,
                    confidence=decision.confidence,
                    bbox=box,
                    tokens=(token,),
                    source_type=decision.source_type,
                    needs_review=decision.needs_review,
                    review_reasons=decision.review_reasons,
                )
            )
        duration_ms = (time.perf_counter() - start) * 1000.0
        return OcrResult(
            engine=self.name, lines=lines, duration_ms=duration_ms, language=language
        )


__all__ = ["LineDecision", "MixedOcrEngine", "decide_line_source"]
