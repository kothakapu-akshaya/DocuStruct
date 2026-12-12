"""Structured extraction orchestration.

The extractor is deliberately independent of OCR and the API: it consumes
normalised OCR pages plus a routing decision, and returns a fully evidence-
backed result.  This makes the extraction logic testable without images and
keeps the end-to-end processing pipeline thin.
"""

from __future__ import annotations

from decimal import Decimal
from statistics import mean

from app.services.extraction.fields import (
    CRITICAL_FIELDS,
    FIELD_NAMES,
    LABELS,
    MONEY_FIELDS,
    extract_financial_fields,
    mark_field_review,
)
from app.services.extraction.generic import extract_generic
from app.services.extraction.layout import reconstruct_layout
from app.services.extraction.line_items import (
    extract_line_items,
    mark_line_item_review,
)
from app.services.extraction.numbers import detect_number_format
from app.services.extraction.types import ExtractionResult
from app.services.extraction.validation import validate_financials
from app.services.ocr.types import OcrResult

FINANCIAL_CATEGORIES = frozenset({"invoice", "bill", "receipt"})


def _mean_confidence(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return round(mean(present), 4) if present else None


def extract_document(
    pages: list[tuple[int, OcrResult]],
    *,
    category: str,
    route: str,
    original_text: str | None = None,
    classification_review_required: bool = False,
    settings=None,
) -> ExtractionResult:
    """Extract structured fields and line items from OCR pages."""

    from app.core.config import get_settings

    cfg = settings or get_settings()
    layouts = reconstruct_layout(pages)
    combined_text = (
        original_text
        if original_text is not None
        else "\n\n".join(ocr.text for _, ocr in pages)
    )
    financial = route == "financial_extraction" and category in FINANCIAL_CATEGORIES
    confidence_threshold = cfg.extraction_confidence_threshold
    tolerance = Decimal(str(cfg.extraction_money_tolerance))

    if not financial:
        generic = extract_generic(layouts)
        confidences: list[float | None] = [
            item.get("confidence") for item in generic["key_values"]
        ]
        confidences.extend(item.get("confidence") for item in generic["dates"])
        confidences.extend(item.get("confidence") for item in generic["amounts"])
        confidence = _mean_confidence(confidences)
        reasons: list[str] = []
        if classification_review_required:
            reasons.append("classification_review_required")
        if confidence is not None and confidence < confidence_threshold:
            reasons.append("low_confidence_generic_extraction")
        return ExtractionResult(
            category=category,
            route=route,
            financial=False,
            fields={},
            line_items=[],
            validation=_not_applicable(),
            generic=generic,
            currency={},
            confidence=confidence,
            review_required=bool(reasons),
            review={
                "required": bool(reasons),
                "reasons": reasons,
                "fields_needing_review": [],
                "line_items_needing_review": [],
                "confidence_threshold": confidence_threshold,
                "validation_status": "not_applicable",
            },
            original_text=combined_text,
            page_count=len(layouts),
        )

    fields, tax_ids, currency_info = extract_financial_fields(layouts, combined_text)
    fmt = detect_number_format(combined_text)
    line_items = extract_line_items(
        layouts, fmt, max_items=cfg.extraction_max_line_items
    )
    validation, affected = validate_financials(
        fields, line_items, money_tolerance=tolerance
    )
    mark_field_review(
        fields,
        confidence_threshold=confidence_threshold,
        validation_failed=affected,
    )
    mark_line_item_review(line_items, confidence_threshold=confidence_threshold)

    reasons: list[str] = []
    if classification_review_required:
        reasons.append("classification_review_required")
    if validation.status == "mismatch":
        reasons.append("validation_mismatch")
    elif validation.status == "insufficient_data":
        reasons.append("validation_insufficient_data")
    missing_critical = [
        name
        for name in CRITICAL_FIELDS
        if fields.get(name) is None or fields[name].status == "missing"
    ]
    if missing_critical:
        reasons.append("missing_critical_field")
    low_confidence = [
        name
        for name, item in fields.items()
        if item.confidence is not None
        and item.confidence < confidence_threshold
        and item.status != "missing"
    ]
    if low_confidence:
        reasons.append("low_confidence_field")
    if currency_info.ambiguous:
        reasons.append("ambiguous_currency")

    fields_needing_review = [
        name for name, item in fields.items() if item.needs_review
    ]
    items_needing_review = [
        item.index for item in line_items if item.needs_review
    ]
    confidences = [item.confidence for item in fields.values()]
    confidences.extend(item.confidence for item in line_items)
    confidence = _mean_confidence(confidences)
    review_required = bool(reasons)

    return ExtractionResult(
        category=category,
        route=route,
        financial=True,
        fields=fields,
        tax_ids=tax_ids,
        line_items=line_items,
        validation=validation,
        generic={},
        currency={
            "code": currency_info.code,
            "symbol": currency_info.symbol,
            "ambiguous": currency_info.ambiguous,
            "variants": list(currency_info.variants),
        },
        confidence=confidence,
        review_required=review_required,
        review={
            "required": review_required,
            "reasons": reasons,
            "missing_critical_fields": missing_critical,
            "low_confidence_fields": low_confidence,
            "fields_needing_review": fields_needing_review,
            "line_items_needing_review": items_needing_review,
            "confidence_threshold": confidence_threshold,
            "validation_status": validation.status,
        },
        original_text=combined_text,
        page_count=len(layouts),
    )


def _not_applicable():
    from app.services.extraction.types import ValidationReport

    return ValidationReport(
        status="not_applicable",
        checks=[],
        summary="financial validation does not apply to this document route",
    )


def extraction_schema() -> dict[str, object]:
    """Describe supported fields, line items, validation and review reasons."""

    return {
        "fields": [
            {
                "name": name,
                "type": "money" if name in MONEY_FIELDS else "text",
                "critical": name in CRITICAL_FIELDS,
                "labels": [pattern.regex for pattern in LABELS.get(name, ())],
            }
            for name in FIELD_NAMES
        ],
        "line_items": {
            "fields": ["description", "quantity", "unit_price", "amount"],
            "column_assignment": [
                "header_sequential",
                "header_nearest",
                "positional",
                "reassigned_by_math",
            ],
        },
        "validation": {
            "statuses": ["ok", "mismatch", "insufficient_data", "not_applicable"],
            "checks": [
                "quantity * unit_price = amount",
                "sum(line item amounts) = subtotal",
                "subtotal + tax - discount + adjustments = total",
            ],
        },
        "review": {
            "reasons": [
                "classification_review_required",
                "validation_mismatch",
                "validation_insufficient_data",
                "missing_critical_field",
                "low_confidence_field",
                "ambiguous_currency",
                "low_confidence_generic_extraction",
            ],
            "field_statuses": ["ok", "missing", "uncertain", "invalid"],
        },
        "routes": ["financial_extraction", "generic_extraction"],
    }


__all__ = [
    "FINANCIAL_CATEGORIES",
    "extract_document",
    "extraction_schema",
]
