"""RapidOCR engine (ONNX Runtime backend).

RapidOCR ships PP-OCR models as ONNX files and runs on CPU through ONNX
Runtime. It was chosen as the default because PaddleOCR's native Paddle
runtime is currently broken on this host (see the Phase 3 report).
"""

from __future__ import annotations

import time

import numpy as np
from PIL import Image

from app.services.ocr.base import OcrEngineError
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken


def _bbox_from_points(points) -> BBox:
    arr = np.asarray(points, dtype=float).reshape(-1, 2)
    return BBox(
        x0=float(arr[:, 0].min()),
        y0=float(arr[:, 1].min()),
        x1=float(arr[:, 0].max()),
        y1=float(arr[:, 1].max()),
    )


def _normalise_points(points) -> list[list[float]]:
    arr = np.asarray(points, dtype=float).reshape(-1, 2)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in arr]


class RapidOcrEngine:
    name = "rapidocr"

    def __init__(self) -> None:
        self._engine = None
        self._error: str | None = None

    def is_available(self) -> bool:
        try:
            import rapidocr  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    def _get_engine(self):
        if self._engine is None:
            from rapidocr import RapidOCR

            try:
                self._engine = RapidOCR()
            except Exception as exc:  # pragma: no cover - model load failures
                self._error = str(exc)
                raise OcrEngineError(f"failed to initialise RapidOCR: {exc}") from exc
        return self._engine

    def recognize(self, image: Image.Image, language: str = "en") -> OcrResult:
        engine = self._get_engine()
        start = time.perf_counter()
        try:
            output = engine(np.asarray(image.convert("RGB")))
        except Exception as exc:  # pragma: no cover - runtime failures
            raise OcrEngineError(f"RapidOCR inference failed: {exc}") from exc
        duration_ms = (time.perf_counter() - start) * 1000.0

        texts = getattr(output, "txts", None)
        scores = getattr(output, "scores", None)
        boxes = getattr(output, "boxes", None)

        lines: list[OcrLine] = []
        if texts is not None and boxes is not None:
            for text, score, box in zip(texts, scores or [], boxes):
                bbox = _bbox_from_points(box)
                token = OcrToken(
                    text=str(text),
                    confidence=float(score),
                    bbox=bbox,
                )
                lines.append(
                    OcrLine(
                        text=str(text),
                        confidence=float(score),
                        bbox=bbox,
                        tokens=(token,),
                    )
                )
        return OcrResult(
            engine=self.name,
            lines=lines,
            duration_ms=duration_ms,
            language=language,
        )
