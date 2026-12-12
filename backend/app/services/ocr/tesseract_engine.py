"""Tesseract OCR engine via pytesseract.

Tesseract is the long-standing open-source baseline. It is retained as a
verifiable fallback and cross-check against the primary engine.
"""

from __future__ import annotations

import time

from PIL import Image

from app.services.ocr.base import OcrEngineError
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken

_LANG_MAP = {"en": "eng"}


class TesseractEngine:
    name = "tesseract"

    def __init__(self, tesseract_cmd: str = "tesseract") -> None:
        self._tesseract_cmd = tesseract_cmd

    def is_available(self) -> bool:
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd
            pytesseract.get_tesseract_version()
        except Exception:
            return False
        return True

    def recognize(self, image: Image.Image, language: str = "en") -> OcrResult:
        try:
            import pytesseract
        except ImportError as exc:  # pragma: no cover - pinned dependency
            raise OcrEngineError("pytesseract is not installed") from exc

        pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd
        lang = _LANG_MAP.get(language, language)
        start = time.perf_counter()
        try:
            data = pytesseract.image_to_data(
                image.convert("L"),
                lang=lang,
                config="--psm 6",
                output_type=pytesseract.Output.DICT,
            )
        except Exception as exc:
            raise OcrEngineError(f"Tesseract inference failed: {exc}") from exc
        duration_ms = (time.perf_counter() - start) * 1000.0

        grouped: dict[tuple[int, int, int], list[OcrToken]] = {}
        n = len(data.get("text", []))
        for i in range(n):
            text = str(data["text"][i]).strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if conf < 0:
                continue
            left = int(data["left"][i])
            top = int(data["top"][i])
            width = int(data["width"][i])
            height = int(data["height"][i])
            key = (
                int(data["block_num"][i]),
                int(data["par_num"][i]),
                int(data["line_num"][i]),
            )
            grouped.setdefault(key, []).append(
                OcrToken(
                    text=text,
                    confidence=conf / 100.0,
                    bbox=BBox(left, top, left + width, top + height),
                )
            )

        lines: list[OcrLine] = []
        for tokens in grouped.values():
            tokens.sort(key=lambda t: t.bbox.x0)
            bbox = tokens[0].bbox
            for token in tokens[1:]:
                bbox = bbox.union(token.bbox)
            confs = [t.confidence for t in tokens if t.confidence is not None]
            lines.append(
                OcrLine(
                    text=" ".join(t.text for t in tokens),
                    confidence=(sum(confs) / len(confs)) if confs else None,
                    bbox=bbox,
                    tokens=tuple(tokens),
                )
            )

        lines.sort(key=lambda line: (round(line.bbox.y0), line.bbox.x0))
        return OcrResult(
            engine=self.name, lines=lines, duration_ms=duration_ms, language=language
        )
