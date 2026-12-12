"""Structured extraction result types.

Every value carries its source evidence and its confidence.  Missing values
are represented explicitly and are never filled with guesses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.services.extraction.numbers import format_money
from app.services.ocr.types import BBox

FIELD_STATUSES = ("ok", "missing", "uncertain", "invalid")
VALIDATION_STATUSES = ("ok", "mismatch", "insufficient_data", "not_applicable")


@dataclass(frozen=True)
class Evidence:
    """Where a value came from in the OCR layout."""

    page: int
    line: int
    text: str
    bbox: BBox
    method: str
    label: str | None = None
    ocr_confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "line": self.line,
            "text": self.text,
            "bbox": self.bbox.to_dict(),
            "method": self.method,
            "label": self.label,
            "ocr_confidence": (
                round(self.ocr_confidence, 4)
                if self.ocr_confidence is not None
                else None
            ),
        }


@dataclass
class ExtractedField:
    """One structured field, with provenance and review state."""

    name: str
    value: str | None
    raw_value: str | None = None
    status: str = "missing"
    confidence: float | None = None
    confidence_reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    needs_review: bool = False
    normalized: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "raw_value": self.raw_value,
            "status": self.status,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "confidence_reasons": list(self.confidence_reasons),
            "flags": list(self.flags),
            "evidence": [item.to_dict() for item in self.evidence],
            "needs_review": self.needs_review,
            "normalized": self.normalized,
        }


@dataclass
class LineItem:
    """One reconstructed table row."""

    index: int
    description: str | None
    quantity: Decimal | None
    unit_price: Decimal | None
    amount: Decimal | None
    confidence: float | None = None
    flags: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    needs_review: bool = False
    column_assignment: str = "header"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "description": self.description,
            "quantity": format_money(self.quantity) if self.quantity is not None else None,
            "unit_price": (
                format_money(self.unit_price) if self.unit_price is not None else None
            ),
            "amount": format_money(self.amount) if self.amount is not None else None,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "flags": list(self.flags),
            "evidence": [item.to_dict() for item in self.evidence],
            "needs_review": self.needs_review,
            "column_assignment": self.column_assignment,
        }


@dataclass
class ValidationCheck:
    """One arithmetic check with explicit tolerances and outcomes."""

    name: str
    status: str
    formula: str
    expected: str | None = None
    actual: str | None = None
    difference: str | None = None
    tolerance: str | None = None
    basis: str | None = None
    assumptions: list[str] = field(default_factory=list)
    message: str = ""
    evidence: list[Evidence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "formula": self.formula,
            "expected": self.expected,
            "actual": self.actual,
            "difference": self.difference,
            "tolerance": self.tolerance,
            "basis": self.basis,
            "assumptions": list(self.assumptions),
            "message": self.message,
            "evidence": [item.to_dict() for item in self.evidence],
        }


@dataclass
class ValidationReport:
    status: str = "not_applicable"
    checks: list[ValidationCheck] = field(default_factory=list)
    tolerance: str = "0.02"
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "checks": [check.to_dict() for check in self.checks],
            "tolerance": self.tolerance,
            "summary": self.summary,
        }


@dataclass
class ExtractionResult:
    """Complete structured extraction for one document."""

    category: str
    route: str
    financial: bool
    fields: dict[str, ExtractedField] = field(default_factory=dict)
    tax_ids: list[ExtractedField] = field(default_factory=list)
    line_items: list[LineItem] = field(default_factory=list)
    validation: ValidationReport = field(default_factory=ValidationReport)
    generic: dict[str, Any] = field(default_factory=dict)
    currency: dict[str, Any] = field(default_factory=dict)
    confidence: float | None = None
    review_required: bool = False
    review: dict[str, Any] = field(default_factory=dict)
    original_text: str = ""
    page_count: int = 0

    def field(self, name: str) -> ExtractedField | None:
        return self.fields.get(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "route": self.route,
            "financial": self.financial,
            "fields": {name: item.to_dict() for name, item in self.fields.items()},
            "tax_ids": [item.to_dict() for item in self.tax_ids],
            "line_items": [item.to_dict() for item in self.line_items],
            "validation": self.validation.to_dict(),
            "generic": self.generic,
            "currency": self.currency,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "review_required": self.review_required,
            "review": self.review,
            "original_text": self.original_text,
            "page_count": self.page_count,
        }


__all__ = [
    "Evidence",
    "ExtractedField",
    "ExtractionResult",
    "FIELD_STATUSES",
    "LineItem",
    "ValidationCheck",
    "ValidationReport",
    "VALIDATION_STATUSES",
]
