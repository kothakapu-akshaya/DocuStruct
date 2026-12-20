"""Financial extraction compatibility adapter (E09 / #18).

Ports the existing MVP financial extractor to the template-driven system
**without changing its behavior**: the legacy ``extract_document`` pipeline
remains the single source of truth for financial documents, and this adapter
maps its evidence-backed result onto the ``built_in.financial`` template
schema (#15) so template consumers receive one uniform, versioned output
shape.

Guarantees:

- No missing value is ever invented: legacy ``missing`` fields stay missing
  with no evidence.
- Math/validation mismatches produced by the legacy validator are carried
  through unchanged (same ``ValidationCheck`` records, same statuses); no
  value is silently replaced.
- The legacy ``ExtractionResult`` is available unchanged through
  :func:`extract_financial_template_legacy` and through
  ``/api/processing/process`` (untouched), so existing consumers keep the
  exact pre-expansion contract.
"""

from __future__ import annotations

from typing import Any

from app.services.extraction.numbers import format_money
from app.services.extraction.profiles import detect_profile
from app.services.extraction.template_engine import (
    OUTPUT_SCHEMA_VERSION,
    TableCell,
    TemplateExtractionResult,
    TemplateFieldValue,
    TemplateTable,
    TableRow,
)
from app.services.extraction.types import ExtractedField, ExtractionResult
from app.services.ocr.types import OcrResult
from app.services.templates.builtins import FINANCIAL_TEMPLATE
from app.services.templates.schema import FieldDef, TemplateSchema, validate_definition

FINANCIAL_TEMPLATE_ID: str = FINANCIAL_TEMPLATE["template_id"]

#: legacy field name -> template field key (identity for the MVP field set).
_LEGACY_FIELD_KEYS: tuple[str, ...] = (
    "merchant",
    "customer",
    "document_id",
    "document_date",
    "subtotal",
    "discount",
    "tax",
    "adjustments",
    "total",
    "currency",
)

_LEGACY_LINE_ITEM_COLUMNS: tuple[str, ...] = (
    "description",
    "quantity",
    "unit_price",
    "amount",
)


def financial_schema() -> TemplateSchema:
    """Validated schema of the built-in financial template."""

    return validate_definition(FINANCIAL_TEMPLATE["definition"])


def _schema_field_map(schema: TemplateSchema) -> dict[str, FieldDef]:
    return {field_def.key: field_def for field_def in schema.fields}


def _adapt_scalar(
    source: ExtractedField, field_def: FieldDef | None
) -> TemplateFieldValue:
    return TemplateFieldValue(
        key=field_def.key if field_def else source.name,
        label=field_def.label if field_def else None,
        type=field_def.type if field_def else "text",
        group=field_def.group if field_def else None,
        value=source.value,
        raw_value=source.raw_value,
        normalized=source.normalized,
        status=source.status,
        required=bool(field_def.required) if field_def else False,
        confidence=source.confidence,
        confidence_reasons=list(source.confidence_reasons),
        flags=list(source.flags),
        evidence=list(source.evidence),
        needs_review=source.needs_review,
    )


def _adapt_tax_id(
    sources: list[ExtractedField], field_def: FieldDef | None
) -> TemplateFieldValue | None:
    """Map legacy tax identifiers onto the scalar ``tax_id`` template field."""

    if not sources:
        if field_def is None:
            return None
        return TemplateFieldValue(
            key=field_def.key,
            label=field_def.label,
            type=field_def.type,
            group=field_def.group,
            value=None,
            raw_value=None,
            status="missing",
            required=field_def.required,
            confidence=None,
            confidence_reasons=["no_tax_id_found"],
            flags=[],
            evidence=[],
            needs_review=field_def.required,
        )
    values = [item.value for item in sources if item.value]
    evidence = [ev for item in sources for ev in item.evidence]
    flags = [flag for item in sources for flag in item.flags]
    if len(values) > 1:
        flags.append("multiple_tax_ids")
    confidences = [item.confidence for item in sources if item.confidence is not None]
    return TemplateFieldValue(
        key=field_def.key if field_def else "tax_id",
        label=field_def.label if field_def else None,
        type=field_def.type if field_def else "text",
        group=field_def.group if field_def else None,
        value=values[0] if values else None,
        raw_value="; ".join(
            item.raw_value or item.value or "" for item in sources
        )
        or None,
        status="ok" if values else "missing",
        required=bool(field_def.required) if field_def else False,
        confidence=min(confidences) if confidences else None,
        confidence_reasons=(
            list(sources[0].confidence_reasons) if sources else []
        ),
        flags=flags,
        evidence=evidence,
        needs_review=any(item.needs_review for item in sources),
    )


def _adapt_line_items(
    result: ExtractionResult, field_def: FieldDef | None
) -> TemplateTable:
    columns = []
    if field_def and field_def.columns:
        columns = [
            {"key": c.key, "label": c.label, "type": c.type, "required": c.required}
            for c in field_def.columns
        ]
    else:
        columns = [
            {"key": key, "label": key, "type": "text", "required": False}
            for key in _LEGACY_LINE_ITEM_COLUMNS
        ]

    rows: list[TableRow] = []
    for item in result.line_items:
        values: dict[str, str | None] = {
            "description": item.description,
            "quantity": format_money(item.quantity) if item.quantity is not None else None,
            "unit_price": (
                format_money(item.unit_price) if item.unit_price is not None else None
            ),
            "amount": format_money(item.amount) if item.amount is not None else None,
        }
        cells: dict[str, TableCell] = {}
        for key in _LEGACY_LINE_ITEM_COLUMNS:
            cells[key] = TableCell(
                column=key,
                value=values[key],
                raw_value=values[key],
                status="ok" if values[key] is not None else "missing",
                confidence=item.confidence,
                evidence=list(item.evidence),
                flags=[],
            )
        rows.append(
            TableRow(
                index=item.index,
                cells=cells,
                confidence=item.confidence,
                needs_review=item.needs_review,
            )
        )

    status = "ok" if rows else "empty"
    flags = [] if rows else ["no_line_items_detected"]
    return TemplateTable(
        key=field_def.key if field_def else "line_items",
        label=field_def.label if field_def else None,
        columns=columns,
        rows=rows,
        status=status,
        flags=flags,
    )


def adapt_financial_result(
    result: ExtractionResult,
    *,
    template_id: str = FINANCIAL_TEMPLATE_ID,
    template_version: str | None = None,
    schema: TemplateSchema | None = None,
) -> TemplateExtractionResult:
    """Map a legacy financial ``ExtractionResult`` onto template output."""

    resolved_schema = schema or financial_schema()
    field_map = _schema_field_map(resolved_schema)
    full_text = result.original_text

    fields: dict[str, TemplateFieldValue] = {}
    for key in _LEGACY_FIELD_KEYS:
        source = result.fields.get(key)
        if source is None:
            field_def = field_map.get(key)
            if field_def is None:
                continue
            fields[key] = TemplateFieldValue(
                key=key,
                label=field_def.label,
                type=field_def.type,
                group=field_def.group,
                value=None,
                raw_value=None,
                status="missing",
                required=field_def.required,
                confidence=None,
                confidence_reasons=["not_extracted"],
                flags=[],
                evidence=[],
                needs_review=field_def.required,
            )
            continue
        fields[key] = _adapt_scalar(source, field_map.get(key))

    tax_field = _adapt_tax_id(result.tax_ids, field_map.get("tax_id"))
    if tax_field is not None:
        fields["tax_id"] = tax_field

    tables: dict[str, TemplateTable] = {}
    line_item_def = field_map.get("line_items")
    tables["line_items"] = _adapt_line_items(result, line_item_def)

    profile = detect_profile(full_text)
    review = dict(result.review)
    reasons = list(review.get("reasons", []))
    if "financial_adapter" not in reasons:
        reasons.append("financial_adapter")
    review["reasons"] = reasons
    review["schema_version"] = OUTPUT_SCHEMA_VERSION

    return TemplateExtractionResult(
        template_id=template_id,
        template_version=template_version,
        schema_version=OUTPUT_SCHEMA_VERSION,
        full_text=full_text,
        page_count=result.page_count,
        fields=fields,
        tables=tables,
        entities=[],
        validation=result.validation,
        source="financial_adapter",
        profile=profile.to_dict(),
        confidence=result.confidence,
        review_required=result.review_required,
        review=review,
    )


def extract_financial_template(
    pages: list[tuple[int, OcrResult]],
    *,
    category: str,
    route: str = "financial_extraction",
    original_text: str | None = None,
    classification_review_required: bool = False,
    template_version: str | None = None,
    settings=None,
) -> TemplateExtractionResult:
    """Run the legacy financial extractor and adapt it to template output."""

    from app.services.extraction.service import extract_document

    legacy = extract_document(
        pages,
        category=category,
        route=route,
        original_text=original_text,
        classification_review_required=classification_review_required,
        settings=settings,
    )
    return adapt_financial_result(legacy, template_version=template_version)


def extract_financial_template_legacy(
    pages: list[tuple[int, OcrResult]],
    *,
    category: str,
    route: str = "financial_extraction",
    original_text: str | None = None,
    classification_review_required: bool = False,
    settings=None,
) -> ExtractionResult:
    """Unchanged legacy financial extraction (compatibility reference)."""

    from app.services.extraction.service import extract_document

    return extract_document(
        pages,
        category=category,
        route=route,
        original_text=original_text,
        classification_review_required=classification_review_required,
        settings=settings,
    )


def financial_template_summary() -> dict[str, Any]:
    """Describe the built-in financial template mapping (for API discovery)."""

    schema = financial_schema()
    return {
        "template_id": FINANCIAL_TEMPLATE_ID,
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "source": "financial_adapter",
        "fields": [
            {
                "key": field_def.key,
                "type": field_def.type,
                "required": field_def.required,
                "legacy_field": (
                    field_def.key if field_def.key in _LEGACY_FIELD_KEYS else None
                ),
            }
            for field_def in schema.fields
        ],
        "compatibility": {
            "legacy_endpoint": "/api/processing/process",
            "legacy_contract": "unchanged",
            "notes": (
                "Financial extraction runs through the legacy extractor and is "
                "adapted to template output; values, evidence, confidence and "
                "validation checks are preserved without replacement."
            ),
        },
    }


__all__ = [
    "FINANCIAL_TEMPLATE_ID",
    "adapt_financial_result",
    "extract_financial_template",
    "extract_financial_template_legacy",
    "financial_schema",
    "financial_template_summary",
]
