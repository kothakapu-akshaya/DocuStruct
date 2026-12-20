"""Derive the effective extraction from immutable originals + corrections.

The original extraction is never changed.  Every manual correction is stored
as an append-only row, and the effective payload is recomputed from the
original plus all corrections in order.  Financial validation is re-run on the
corrected values with the same ``Decimal`` rules used by the extractor.
"""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation
from statistics import mean
from typing import Any, Iterable

from app.services.extraction.fields import CRITICAL_FIELDS, MONEY_FIELDS
from app.services.extraction.numbers import format_money
from app.services.extraction.types import (
    Evidence,
    ExtractedField,
    LineItem,
    ValidationReport,
)
from app.services.extraction.validation import validate_financials
from app.services.ocr.types import BBox

CORRECTION_TARGETS = ("field", "tax_id", "line_item", "category", "table_cell")
LINE_ITEM_FIELDS = ("description", "quantity", "unit_price", "amount")


def _set_cell_value(cell: dict[str, Any], value: str | None) -> None:
    """Set one dynamic table cell and clear its review flag."""

    if value is None or not str(value).strip():
        cell.update({"value": None, "raw_value": None, "status": "missing", "confidence": None})
        flags = [flag for flag in cell.get("flags") or [] if flag != "manual_correction"]
        cell["flags"] = flags
        return
    cleaned = str(value).strip()
    cell.update({"value": cleaned, "raw_value": cleaned, "status": "ok", "confidence": 1.0})
    flags = [flag for flag in cell.get("flags") or [] if flag != "manual_correction"]
    flags.append("manual_correction")
    cell["flags"] = flags


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value).strip().replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def _evidence_from_dict(raw: dict[str, Any]) -> Evidence:
    bbox = raw.get("bbox") or {}
    return Evidence(
        page=int(raw.get("page", 0)),
        line=int(raw.get("line", 0)),
        text=str(raw.get("text", "")),
        bbox=BBox(
            float(bbox.get("x0", 0.0)),
            float(bbox.get("y0", 0.0)),
            float(bbox.get("x1", 0.0)),
            float(bbox.get("y1", 0.0)),
        ),
        method=str(raw.get("method", "manual")),
        label=raw.get("label"),
        ocr_confidence=raw.get("ocr_confidence"),
    )


def _field_from_dict(raw: dict[str, Any]) -> ExtractedField:
    return ExtractedField(
        name=str(raw.get("name", "")),
        value=raw.get("value"),
        raw_value=raw.get("raw_value"),
        status=str(raw.get("status", "missing")),
        confidence=raw.get("confidence"),
        confidence_reasons=list(raw.get("confidence_reasons") or []),
        flags=list(raw.get("flags") or []),
        evidence=[_evidence_from_dict(item) for item in raw.get("evidence") or []],
        needs_review=bool(raw.get("needs_review", False)),
        normalized=raw.get("normalized"),
    )


def _line_item_from_dict(raw: dict[str, Any]) -> LineItem:
    return LineItem(
        index=int(raw.get("index", 0)),
        description=raw.get("description"),
        quantity=_to_decimal(raw.get("quantity")),
        unit_price=_to_decimal(raw.get("unit_price")),
        amount=_to_decimal(raw.get("amount")),
        confidence=raw.get("confidence"),
        flags=list(raw.get("flags") or []),
        evidence=[_evidence_from_dict(item) for item in raw.get("evidence") or []],
        needs_review=bool(raw.get("needs_review", False)),
        column_assignment=str(raw.get("column_assignment", "header")),
    )


def _set_field_value(
    target: dict[str, Any], field_name: str, value: str | None
) -> None:
    if value is None or not value.strip():
        target.update(
            {
                "value": None,
                "raw_value": None,
                "normalized": None,
                "status": "missing",
                "needs_review": field_name in CRITICAL_FIELDS,
                "confidence": None,
            }
        )
        flags = [flag for flag in target.get("flags") or [] if flag != "manual_correction"]
        target["flags"] = flags
        return

    cleaned = value.strip()
    if field_name in MONEY_FIELDS:
        amount = _to_decimal(cleaned)
        if amount is None:
            raise ValueError(f"{field_name} must be a valid number")
        cleaned = format_money(amount)
    target.update(
        {
            "value": cleaned,
            "raw_value": cleaned,
            "normalized": None,
            "status": "ok",
            "needs_review": False,
            "confidence": 1.0,
        }
    )
    flags = [flag for flag in target.get("flags") or [] if flag != "manual_correction"]
    flags.append("manual_correction")
    target["flags"] = flags


def _apply_line_item_correction(
    item: dict[str, Any], field: str, value: str | None
) -> None:
    if field not in LINE_ITEM_FIELDS:
        raise ValueError(f"unsupported line item field {field!r}")
    if field == "description":
        cleaned = value.strip() if value and value.strip() else None
    elif value is None or not value.strip():
        cleaned = None
    else:
        amount = _to_decimal(value.strip())
        if amount is None:
            raise ValueError(f"line item {field} must be a valid number")
        cleaned = format_money(amount)
    item[field] = cleaned
    item["needs_review"] = False
    item["confidence"] = 1.0
    flags = [
        flag for flag in item.get("flags") or [] if flag != "manual_correction"
    ]
    flags.append("manual_correction")
    item["flags"] = flags


def _review(
    extraction: dict[str, Any],
    *,
    effective_category: str,
    category_override: bool,
    confidence_threshold: float,
) -> None:
    fields = extraction.get("fields") or {}
    items = extraction.get("line_items") or []
    validation = extraction.get("validation") or {}
    financial = bool(extraction.get("financial"))
    reasons: list[str] = []

    original_reasons = (extraction.get("review") or {}).get("reasons") or []
    if not category_override and "classification_review_required" in original_reasons:
        reasons.append("classification_review_required")
    if financial and validation.get("status") == "mismatch":
        reasons.append("validation_mismatch")
    elif financial and validation.get("status") == "insufficient_data":
        reasons.append("validation_insufficient_data")

    missing_critical: list[str] = []
    low_confidence: list[str] = []
    if financial:
        for name in CRITICAL_FIELDS:
            field = fields.get(name)
            if field is None or field.get("status") == "missing" or not field.get(
                "value"
            ):
                missing_critical.append(name)
        if missing_critical:
            reasons.append("missing_critical_field")
        for name, field in fields.items():
            confidence = field.get("confidence")
            if (
                confidence is not None
                and confidence < confidence_threshold
                and field.get("status") != "missing"
            ):
                low_confidence.append(name)
        if low_confidence:
            reasons.append("low_confidence_field")
        if (extraction.get("currency") or {}).get("ambiguous"):
            reasons.append("ambiguous_currency")
    else:
        confidence = extraction.get("confidence")
        if confidence is not None and confidence < confidence_threshold:
            reasons.append("low_confidence_generic_extraction")

    fields_needing_review = [
        name for name, field in fields.items() if field.get("needs_review")
    ]
    items_needing_review = [
        int(item.get("index", index))
        for index, item in enumerate(items)
        if item.get("needs_review")
    ]

    confidences: list[float] = []
    for field in fields.values():
        if field.get("confidence") is not None:
            confidences.append(float(field["confidence"]))
    for item in items:
        if item.get("confidence") is not None:
            confidences.append(float(item["confidence"]))
    if confidences:
        extraction["confidence"] = round(mean(confidences), 4)

    required = bool(reasons)
    # Preserve review metadata owned by other services (medical verification
    # block, classification enrichment): only managed keys are rewritten.
    managed_keys = {
        "required",
        "reasons",
        "missing_critical_fields",
        "low_confidence_fields",
        "fields_needing_review",
        "line_items_needing_review",
        "confidence_threshold",
        "validation_status",
    }
    review = {
        key: value
        for key, value in (extraction.get("review") or {}).items()
        if key not in managed_keys
    }
    if isinstance(review.get("medical"), dict):
        # A stored medical block always keeps human verification mandatory.
        required = True
        if "medical_verification_required" not in reasons:
            reasons.append("medical_verification_required")
    review.update(
        {
            "required": required,
            "reasons": reasons,
            "missing_critical_fields": missing_critical,
            "low_confidence_fields": low_confidence,
            "fields_needing_review": fields_needing_review,
            "line_items_needing_review": items_needing_review,
            "confidence_threshold": confidence_threshold,
            "validation_status": validation.get("status", "not_applicable"),
        }
    )
    extraction["category"] = effective_category
    extraction["review_required"] = required
    extraction["review"] = review


def apply_corrections(
    original: dict[str, Any],
    corrections: Iterable[dict[str, Any]],
    *,
    category_override: str | None = None,
    money_tolerance: Decimal = Decimal("0.02"),
    confidence_threshold: float = 0.60,
) -> dict[str, Any]:
    """Return the effective extraction after applying corrections in order."""

    effective = deepcopy(original)
    effective.setdefault("fields", {})
    effective.setdefault("tax_ids", [])
    effective.setdefault("line_items", [])

    for correction in corrections:
        target_type = correction.get("target_type")
        target_name = correction.get("target_name") or ""
        value = correction.get("new_value")
        if target_type == "category":
            continue  # the document column holds the current override
        if target_type == "field":
            field = effective["fields"].get(target_name)
            if field is None:
                raise ValueError(f"unknown field {target_name!r}")
            _set_field_value(field, target_name, value)
        elif target_type == "tax_id":
            match = next(
                (
                    field
                    for field in effective["tax_ids"]
                    if field.get("name") == target_name
                ),
                None,
            )
            if match is None:
                raise ValueError(f"unknown tax id {target_name!r}")
            _set_field_value(match, "tax_ids", value)
        elif target_type == "line_item":
            index = correction.get("item_index")
            item = next(
                (
                    item
                    for item in effective["line_items"]
                    if int(item.get("index", -1)) == int(index)
                ),
                None,
            )
            if item is None:
                raise ValueError(f"unknown line item {index!r}")
            _apply_line_item_correction(item, target_name, value)
        elif target_type == "table_cell":
            table_key, separator, column = str(target_name).partition(":")
            if not separator:
                raise ValueError(f"invalid table cell target {target_name!r}")
            tables = effective.get("tables") or {}
            table = tables.get(table_key)
            if table is None:
                raise ValueError(f"unknown table {table_key!r}")
            row = next(
                (
                    row
                    for row in table.get("rows") or []
                    if int(row.get("index", -1)) == int(correction.get("item_index", -1))
                ),
                None,
            )
            if row is None:
                raise ValueError(f"unknown table row {correction.get('item_index')!r}")
            cell = (row.get("cells") or {}).get(column)
            if cell is None:
                raise ValueError(f"unknown table column {column!r} in {table_key!r}")
            _set_cell_value(cell, value)
            cells = (row.get("cells") or {}).values()
            if all(item.get("value") for item in cells):
                row["needs_review"] = False
                row["confidence"] = 1.0

    financial = bool(effective.get("financial"))
    if financial:
        fields = {
            name: _field_from_dict(field)
            for name, field in effective["fields"].items()
        }
        items = [
            _line_item_from_dict(item) for item in effective["line_items"]
        ]
        report, affected = validate_financials(
            fields, items, money_tolerance=money_tolerance
        )
        effective["validation"] = report.to_dict()
        for name, field in effective["fields"].items():
            if name in affected:
                field["needs_review"] = True
        if "line_items" in affected:
            for item in effective["line_items"]:
                item["needs_review"] = True
    else:
        report = ValidationReport(
            status="not_applicable",
            checks=[],
            summary="financial validation does not apply to this document route",
        )
        effective["validation"] = report.to_dict()

    _review(
        effective,
        effective_category=category_override or str(effective.get("category", "")),
        category_override=bool(category_override),
        confidence_threshold=confidence_threshold,
    )
    return effective


__all__ = [
    "CORRECTION_TARGETS",
    "LINE_ITEM_FIELDS",
    "apply_corrections",
]
