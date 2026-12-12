"""End-to-end document processing service.

Chains the existing OCR pipeline, the trained document classifier and the
Phase 5 structured extractor into one request.  The original OCR output is
kept in the response unchanged so a reviewer can always compare the structured
record with the recognised text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from app.services.classification.service import (
    ClassificationPrediction,
    DocumentClassifier,
    get_classifier,
)
from app.services.extraction.service import extract_document
from app.services.extraction.types import ExtractionResult
from app.services.ocr import OcrRun, run_ocr


@dataclass
class ProcessingResult:
    filename: str
    source_type: str
    ocr: OcrRun
    classification: ClassificationPrediction
    extraction: ExtractionResult
    duration_ms: float
    stages_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "source_type": self.source_type,
            "page_count": self.ocr.page_count,
            "ocr": self.ocr.to_dict(),
            "classification": self.classification.to_dict(),
            "extraction": self.extraction.to_dict(),
            "processing": {
                "duration_ms": round(self.duration_ms, 2),
                "stages_ms": {
                    key: round(value, 2) for key, value in self.stages_ms.items()
                },
            },
        }


def process_document(
    data: bytes,
    filename: str,
    *,
    engine_name: str = "rapidocr",
    apply_preprocessing: bool = True,
    language: str = "en",
    classifier: DocumentClassifier | None = None,
    settings=None,
) -> ProcessingResult:
    """Run OCR, classification and extraction for one uploaded document."""

    from app.core.config import get_settings

    cfg = settings or get_settings()
    start = time.perf_counter()

    stage_start = time.perf_counter()
    ocr_run = run_ocr(
        data,
        filename,
        engine_name=engine_name,
        settings=cfg,
        apply_preprocessing=apply_preprocessing,
        language=language,
    )
    ocr_ms = (time.perf_counter() - stage_start) * 1000.0

    combined_text = "\n\n".join(page.ocr.text for page in ocr_run.pages)

    stage_start = time.perf_counter()
    model = classifier or get_classifier()
    prediction = model.classify(
        combined_text,
        review_threshold=cfg.classification_review_threshold,
        margin_threshold=cfg.classification_margin_threshold,
    )
    classification_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    extraction = extract_document(
        [(page.index, page.ocr) for page in ocr_run.pages],
        category=prediction.category,
        route=prediction.route,
        original_text=combined_text,
        classification_review_required=prediction.review_required,
        settings=cfg,
    )
    extraction_ms = (time.perf_counter() - stage_start) * 1000.0

    return ProcessingResult(
        filename=filename,
        source_type=ocr_run.source_type,
        ocr=ocr_run,
        classification=prediction,
        extraction=extraction,
        duration_ms=(time.perf_counter() - start) * 1000.0,
        stages_ms={
            "ocr": ocr_ms,
            "classification": classification_ms,
            "extraction": extraction_ms,
        },
    )


__all__ = ["ProcessingResult", "process_document"]
