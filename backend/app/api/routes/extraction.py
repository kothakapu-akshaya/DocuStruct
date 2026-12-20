"""Schema/template-driven extraction endpoint (E07/E08/E09 / #16 #17 #18).

Additive endpoint only: ``POST /api/processing/process`` and every existing
MVP endpoint keep their exact contracts. This route exposes the dynamic
extraction engine behind the ``enable_template_extraction`` config flag
(default off, preserving the E02 compatibility baseline):

- with ``template_id``: schema-driven extraction over OCR output (the
  ``built_in.financial`` template is served by the compatibility adapter so
  financial behavior is byte-for-byte the legacy extractor's);
- without ``template_id``: the generic document profile — full text plus
  detected sections/key-values/entities/tables — computed **independently of
  classification** (classification is optional advisory metadata only).

``GET /api/processing/profiles`` lists the built-in document profiles.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core import config as config_module
from app.db.session import get_db
from app.services import classification as classifier
from app.services import medical as medical_service
from app.services import ocr as ocr_service
from app.services.extraction.financial_adapter import (
    FINANCIAL_TEMPLATE_ID,
    extract_financial_template,
)
from app.services.extraction.profiles import (
    EXPANDED_PROFILE_KEYS,
    MVP_CLASSIFICATION_LABELS,
    PROFILE_KEYS,
    detect_profile,
    generic_profile_result,
)
from app.services.extraction.service import FINANCIAL_CATEGORIES
from app.services.extraction.template_engine import (
    OUTPUT_SCHEMA_VERSION,
    extract_with_template,
    load_template_schema,
)
from app.services.templates import TemplateNotFoundError, TemplateValidationError
from app.services.templates import service as templates_service

router = APIRouter(tags=["processing"])


def _require_enabled() -> None:
    if not config_module.get_settings().enable_template_extraction:
        raise HTTPException(
            status_code=404,
            detail=(
                "template extraction is disabled; set "
                "DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION=true to enable it"
            ),
        )


def _validation_http(exc: TemplateValidationError) -> HTTPException:
    return HTTPException(status_code=422, detail={"errors": exc.errors})


@router.get(
    "/processing/profiles",
    summary="List built-in document profiles and expanded labels",
)
def list_profiles() -> dict[str, Any]:
    return {
        "profiles": list(PROFILE_KEYS),
        "mvp_classification_labels": list(MVP_CLASSIFICATION_LABELS),
        "expanded_profiles": list(EXPANDED_PROFILE_KEYS),
        "unknown_fallback": "generic",
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "detection": "rule-based keyword scoring with unknown/review fallback",
    }


@router.post(
    "/processing/extract",
    summary="Run template-driven or generic-profile extraction over a document",
)
async def extract(
    file: UploadFile = File(...),
    template_id: str | None = Form(default=None, max_length=128),
    template_version: str | None = Form(default=None),
    engine: str = Form("rapidocr"),
    preprocess: bool = Form(True),
    language: str = Form("en"),
    classify: bool = Form(False),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Extract structured output from one uploaded document.

    Full text is always returned. ``classify=true`` attaches classification
    metadata (advisory); the generic profile path does not depend on it.
    """

    _require_enabled()

    available = ocr_service.available_engines()
    if engine not in available:
        raise HTTPException(
            status_code=400,
            detail=f"engine {engine!r} is not available; choose from {available}",
        )

    cfg = config_module.get_settings()
    try:
        data = await read_upload(file, cfg)
        ocr_run = await run_in_threadpool(
            ocr_service.run_ocr,
            data,
            file.filename or "upload",
            engine_name=engine,
            settings=cfg,
            apply_preprocessing=preprocess,
            language=language,
        )
    except ocr_service.DocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ocr_service.OcrEngineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    pages = [(page.index, page.ocr) for page in ocr_run.pages]
    combined_text = "\n\n".join(page.ocr.text for page in ocr_run.pages)

    classification_meta: dict[str, Any] | None = None
    if classify:
        try:
            model = await run_in_threadpool(classifier.get_classifier)
            prediction = await run_in_threadpool(
                model.classify,
                combined_text,
                review_threshold=cfg.classification_review_threshold,
                margin_threshold=cfg.classification_margin_threshold,
            )
            classification_meta = prediction.to_dict()
        except classifier.InvalidTextError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except classifier.ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    classification_category = (
        classification_meta.get("category") if classification_meta else None
    )
    classification_review = bool(
        classification_meta and classification_meta.get("review_required")
    )

    if template_id is None:
        # Classification-independent generic profile path.
        output = await run_in_threadpool(
            generic_profile_result,
            pages,
            original_text=combined_text,
            classification=classification_meta,
            settings=cfg,
        )
        return output

    # DB access stays on the event-loop thread (SQLite sessions are not
    # cross-thread safe); the read itself is cheap. Built-in templates are
    # registered idempotently so the financial adapter is reachable on a
    # fresh database without a prior CRUD call.
    try:
        templates_service.ensure_builtin_templates(db)
        schema, record = load_template_schema(db, template_id, template_version)
    except TemplateNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except TemplateValidationError as exc:
        raise _validation_http(exc) from None

    decision = detect_profile(
        combined_text, classification_category=classification_category
    )

    if template_id == FINANCIAL_TEMPLATE_ID:
        # Compatibility adapter: legacy financial extractor, template output.
        financial_category = (
            decision.profile
            if decision.profile in FINANCIAL_CATEGORIES
            else "invoice"
        )
        unconfirmed = decision.profile not in FINANCIAL_CATEGORIES
        result = await run_in_threadpool(
            extract_financial_template,
            pages,
            category=financial_category,
            route="financial_extraction",
            original_text=combined_text,
            classification_review_required=classification_review or unconfirmed,
            template_version=record["version"],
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
        return {"kind": "template", **result.to_dict()}

    result = await run_in_threadpool(
        extract_with_template,
        pages,
        schema,
        template_id=template_id,
        template_version=record["version"],
        original_text=combined_text,
        settings=cfg,
    )
    result.profile = decision.to_dict()
    if classification_meta is not None:
        review = dict(result.review)
        reasons = list(review.get("reasons", []))
        if classification_review and "classification_review_required" not in reasons:
            reasons.append("classification_review_required")
            review["required"] = True
            result.review_required = True
        review["reasons"] = reasons
        review["classification"] = classification_meta
        result.review = review

    if medical_service.is_medical_schema(schema):
        # MediScript/medical templates always carry an explicit verification
        # block: uncertain entries are listed and finalization/export stay
        # blocked until a human records verification (#21).
        medical_service.annotate_medical_result(result, schema, template_id=template_id)
        block = dict(result.review["medical"])
        return {"kind": "template", **result.to_dict(), "medical": block}

    return {"kind": "template", **result.to_dict()}


async def read_upload(file: UploadFile, cfg) -> bytes:
    from app.services.ingestion import read_upload_bounded

    return await read_upload_bounded(file, max_bytes=cfg.max_upload_bytes)


__all__ = ["router"]
