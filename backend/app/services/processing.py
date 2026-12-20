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
class TemplateSelection:
    """Template/schema choice resolved by the API before processing (#22).

    The schema is loaded on the request thread (SQLite sessions are not
    cross-thread safe) and passed into the worker unchanged.
    """

    template_id: str
    template_version: str | None = None
    schema: Any = None
    record: dict[str, Any] | None = None
    generic: bool = False


class DictExtraction:
    """Adapter letting template/generic payloads ride the legacy result slot."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def to_dict(self) -> dict[str, Any]:
        return self.payload


@dataclass
class ProcessingResult:
    filename: str
    source_type: str
    ocr: OcrRun
    classification: ClassificationPrediction
    extraction: Any
    duration_ms: float
    stages_ms: dict[str, float] = field(default_factory=dict)
    # v2 storage metadata (#22/#23): template selection, persistent full text
    # and the versions that produced this record.
    template_id: str | None = None
    template_version: str | None = None
    schema_version: str | None = None
    model_version: str | None = None
    full_text: str = ""
    handwriting: bool = False
    financial_template: bool = False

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
    template: TemplateSelection | None = None,
    handwriting: bool = False,
) -> ProcessingResult:
    """Run OCR, classification and extraction for one uploaded document.

    With ``template`` the record is produced by the v2 template engine (or the
    generic profile), otherwise the original Phase 5 extractor runs exactly as
    before, keeping the MVP contract byte-for-byte identical.
    """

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
    if template is None:
        extraction = extract_document(
            [(page.index, page.ocr) for page in ocr_run.pages],
            category=prediction.category,
            route=prediction.route,
            original_text=combined_text,
            classification_review_required=prediction.review_required,
            settings=cfg,
        )
        template_id = None
        template_version = None
        schema_version = None
        financial_template = False
        full_text = combined_text
    else:
        extraction, meta = _extract_with_template(
            template,
            [(page.index, page.ocr) for page in ocr_run.pages],
            combined_text=combined_text,
            prediction=prediction,
            settings=cfg,
        )
        template_id = template.template_id
        template_version = meta.get("template_version")
        schema_version = meta.get("schema_version")
        financial_template = bool(meta.get("financial"))
        full_text = meta.get("full_text") or combined_text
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
        template_id=template_id,
        template_version=template_version,
        schema_version=schema_version,
        model_version=prediction.model_version,
        full_text=full_text,
        handwriting=bool(handwriting),
        financial_template=financial_template,
    )


def _extract_with_template(
    template: TemplateSelection,
    pages,
    *,
    combined_text: str,
    prediction: ClassificationPrediction,
    settings,
) -> tuple[DictExtraction, dict[str, Any]]:
    """Run the selected v2 extraction path and return payload + metadata."""

    from app.services.extraction.financial_adapter import (
        FINANCIAL_TEMPLATE_ID,
        extract_financial_template,
    )
    from app.services.extraction.profiles import detect_profile, generic_profile_result
    from app.services.extraction.service import FINANCIAL_CATEGORIES
    from app.services.extraction.template_engine import (
        OUTPUT_SCHEMA_VERSION,
        extract_with_template,
    )
    from app.services import medical as medical_service

    cfg = settings
    decision = detect_profile(
        combined_text, classification_category=prediction.category
    )

    if template.generic:
        payload = generic_profile_result(
            pages,
            original_text=combined_text,
            classification=prediction.to_dict(),
            settings=cfg,
        )
        payload.setdefault("kind", "generic")
        return DictExtraction(payload), {
            "template_version": template.template_version,
            "schema_version": OUTPUT_SCHEMA_VERSION,
            "full_text": payload.get("full_text") or combined_text,
        }

    if template.template_id == FINANCIAL_TEMPLATE_ID:
        financial_category = (
            decision.profile
            if decision.profile in FINANCIAL_CATEGORIES
            else "invoice"
        )
        unconfirmed = decision.profile not in FINANCIAL_CATEGORIES
        result = extract_financial_template(
            pages,
            category=financial_category,
            route="financial_extraction",
            original_text=combined_text,
            classification_review_required=prediction.review_required or unconfirmed,
            template_version=template.template_version,
            settings=cfg,
        )
        result.profile = decision.to_dict()
        if unconfirmed:
            review = dict(result.review)
            reasons = list(review.get("reasons", []))
            if "financial_route_unconfirmed" not in reasons:
                reasons.append("financial_route_unconfirmed")
            review["reasons"] = reasons
            review["required"] = True
            result.review = review
            result.review_required = True
        payload = {"kind": "template", **result.to_dict()}
        return DictExtraction(payload), {
            "template_version": template.template_version,
            "schema_version": result.schema_version,
            "full_text": result.full_text or combined_text,
            "financial": True,
        }

    schema = template.schema
    if schema is None:  # pragma: no cover - guarded by the API layer
        raise ValueError("a template schema is required for template extraction")
    result = extract_with_template(
        pages,
        schema,
        template_id=template.template_id,
        template_version=template.template_version,
        original_text=combined_text,
        settings=cfg,
    )
    result.profile = decision.to_dict()
    if medical_service.is_medical_schema(schema):
        medical_service.annotate_medical_result(
            result, schema, template_id=template.template_id
        )
        block = dict(result.review["medical"])
        payload = {
            "kind": "template",
            **result.to_dict(),
            "medical": block,
        }
    else:
        payload = {"kind": "template", **result.to_dict()}
    return DictExtraction(payload), {
        "template_version": template.template_version,
        "schema_version": result.schema_version,
        "full_text": result.full_text or combined_text,
    }


__all__ = ["DictExtraction", "ProcessingResult", "TemplateSelection", "process_document"]
