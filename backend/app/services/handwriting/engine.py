"""Optional pretrained handwriting OCR adapter (TrOCR, CPU/offline).

Model: ``microsoft/trocr-small-handwritten`` executed through PyTorch CPU and
Transformers. Dependencies are optional and supplied by
``backend/requirements-handwriting.txt``; model weights live in the local,
ignored ``model-cache/handwriting/`` directory and are never committed.
"""

from __future__ import annotations

import time

from PIL import Image

from app.services.handwriting.segmentation import segment_text_lines
from app.services.ocr.base import OcrEngineError
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken


class TrOcrEngine:
    """Line-level handwriting OCR engine using TrOCR small handwritten."""

    name = "handwriting"

    def __init__(
        self,
        *,
        model_dir: str | None = None,
        confidence_threshold: float | None = None,
        max_new_tokens: int | None = None,
        max_lines: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        from app.core.config import get_settings

        cfg = get_settings()
        self._model_dir = model_dir or cfg.handwriting_model_dir
        self._confidence_threshold = (
            cfg.handwriting_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        self._max_new_tokens = (
            cfg.handwriting_max_new_tokens
            if max_new_tokens is None
            else max_new_tokens
        )
        self._max_lines = (
            cfg.handwriting_max_lines if max_lines is None else max_lines
        )
        self._enabled = (
            bool(cfg.enable_handwriting_ocr) if enabled is None else bool(enabled)
        )
        self._processor = None
        self._model = None
        self._load_error: str | None = None

    def _model_files_present(self) -> bool:
        from pathlib import Path

        root = Path(self._model_dir)
        if not root.is_dir():
            return False
        has_config = (root / "config.json").is_file()
        has_weights = (root / "model.safetensors").is_file() or (
            root / "pytorch_model.bin"
        ).is_file()
        has_tokenizer = (root / "sentencepiece.bpe.model").is_file() or (
            root / "vocab.json"
        ).is_file()
        return has_config and has_weights and has_tokenizer

    def is_available(self) -> bool:
        if not self._enabled:
            return False
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return self._model_files_present()

    def _get_model(self):
        if self._model is not None and self._processor is not None:
            return self._processor, self._model
        if self._load_error is not None:
            raise OcrEngineError(self._load_error)
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            # Keep CPU thread usage bounded and deterministic when possible.
            try:
                torch.set_num_threads(min(2, max(1, torch.get_num_threads())))
            except Exception:  # pragma: no cover - defensive
                pass
            processor = TrOCRProcessor.from_pretrained(
                self._model_dir, local_files_only=True
            )
            model = VisionEncoderDecoderModel.from_pretrained(
                self._model_dir, local_files_only=True
            )
            model.eval()
        except Exception as exc:  # pragma: no cover - model load failures
            self._load_error = f"failed to initialise handwriting model: {exc}"
            raise OcrEngineError(self._load_error) from exc
        self._processor = processor
        self._model = model
        return processor, model

    def recognize_line(self, image: Image.Image) -> tuple[str, float | None]:
        """Recognise one cropped text line and return ``(text, confidence)``."""

        import torch

        processor, model = self._get_model()
        rgb = image.convert("RGB")
        pixel_values = processor(images=rgb, return_tensors="pt").pixel_values
        with torch.no_grad():
            output = model.generate(
                pixel_values,
                max_new_tokens=self._max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
            )
        sequences = output.sequences
        text = processor.batch_decode(sequences, skip_special_tokens=True)[0].strip()
        probabilities: list[float] = []
        scores = getattr(output, "scores", None) or ()
        for index, step_scores in enumerate(scores):
            if index + 1 >= sequences.shape[1]:
                break
            token_id = int(sequences[0, index + 1].item())
            if token_id in (0, 1, 2):  # pad / unknown / decoder start-eos
                continue
            probs = torch.softmax(step_scores[0], dim=-1)
            probabilities.append(float(probs[token_id].item()))
        confidence = (
            round(sum(probabilities) / len(probabilities), 4)
            if probabilities
            else None
        )
        return text, confidence

    def recognize(self, image: Image.Image, language: str = "en") -> OcrResult:
        if not self.is_available():
            raise OcrEngineError(
                "handwriting engine is unavailable (enable it, install optional "
                "dependencies, and provision the local model directory)"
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
                text, confidence = self.recognize_line(crop)
            except OcrEngineError:
                raise
            except Exception as exc:  # pragma: no cover - runtime failures
                raise OcrEngineError(f"handwriting inference failed: {exc}") from exc
            if not text:
                continue
            needs_review = (
                confidence is None or confidence < self._confidence_threshold
            )
            reasons = (
                ("low_confidence_handwriting",)
                if confidence is not None and confidence < self._confidence_threshold
                else ("missing_handwriting_confidence",)
                if confidence is None
                else ()
            )
            token = OcrToken(text=text, confidence=confidence, bbox=box)
            lines.append(
                OcrLine(
                    text=text,
                    confidence=confidence,
                    bbox=box,
                    tokens=(token,),
                    source_type="handwritten",
                    needs_review=needs_review,
                    review_reasons=reasons,
                )
            )
        duration_ms = (time.perf_counter() - start) * 1000.0
        return OcrResult(
            engine=self.name, lines=lines, duration_ms=duration_ms, language=language
        )


__all__ = ["TrOcrEngine"]
