"""Document profiles and classification-independent full text (E08 / #17).

Provides:

- An expanded, built-in set of document *profiles* beyond the four MVP
  classification labels (invoice/bill/receipt/general_document): ``letter``,
  ``memo``, ``notice``, ``report``, ``form`` and ``table_document``, plus the
  ``generic`` unknown fallback.
- Deterministic profile detection (rule-based keyword scoring) with explicit
  confidence and a review fallback. This is **not** a learned classifier; the
  MVP ML classifier remains available and is used only as advisory metadata.
- The generic document profile output: full text plus detected sections,
  key/value candidates, entity signals and tables where possible — all with
  evidence and confidence.
- Classification independence: ``generic_profile_result`` never requires a
  classification decision. When classification metadata is supplied it is
  attached as enrichment and never gates full-text output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from app.services.extraction.entities import detect_entities
from app.services.extraction.generic import extract_generic
from app.services.extraction.layout import (
    PageLayout,
    reconstruct_layout,
)
from app.services.extraction.template_engine import (
    OUTPUT_SCHEMA_VERSION,
    extract_table,
    is_heading_line,
)
from app.services.extraction.types import Evidence
from app.services.ocr.types import OcrResult
from app.services.templates.schema import ColumnDef, FieldDef

PROFILE_KEYS = (
    "invoice",
    "bill",
    "receipt",
    "letter",
    "memo",
    "notice",
    "report",
    "form",
    "table_document",
    "general_document",
    "generic",
)

#: Profiles produced by expanded profile detection beyond the MVP 4 labels.
EXPANDED_PROFILE_KEYS = (
    "letter",
    "memo",
    "notice",
    "report",
    "form",
    "table_document",
)

#: MVP classification labels, kept as advisory metadata.
MVP_CLASSIFICATION_LABELS = ("invoice", "bill", "receipt", "general_document")

_GENERIC_TABLE_FIELD = FieldDef(
    key="detected_table",
    label="Detected table",
    type="table",
    columns=[
        ColumnDef(key="description", label="Description", type="text"),
        ColumnDef(key="quantity", label="Qty", type="number"),
        ColumnDef(key="unit_price", label="Price", type="currency"),
        ColumnDef(key="amount", label="Amount", type="currency"),
    ],
)

# Deterministic keyword weights. Honest rule-based heuristics: a profile is
# claimed only when the weighted score clears the threshold, otherwise the
# document falls back to ``generic`` with review_required.
_PROFILE_KEYWORDS: dict[str, tuple[tuple[str, int], ...]] = {
    "invoice": (
        ("tax invoice", 5),
        ("invoice", 4),
        ("invoice no", 4),
        ("invoice number", 4),
        ("bill to", 2),
        ("gst", 2),
        ("vat", 1),
    ),
    "bill": (
        ("amount due", 4),
        ("billing period", 4),
        ("payment due", 3),
        ("utility bill", 4),
        ("bill", 2),
        ("account number", 2),
    ),
    "receipt": (
        ("proof of purchase", 5),
        ("payment receipt", 5),
        ("receipt", 3),
        ("transaction", 2),
        ("change", 1),
        ("paid", 1),
    ),
    "letter": (
        ("dear ", 5),
        ("sincerely", 5),
        ("yours faithfully", 5),
        ("yours sincerely", 5),
        ("regards", 3),
        ("dear ", 2),
    ),
    "memo": (
        ("memorandum", 5),
        ("memo", 4),
        ("subject:", 3),
        ("to:", 2),
        ("from:", 2),
    ),
    "notice": (
        ("notice", 4),
        ("please note", 4),
        ("attention:", 3),
        ("hereby", 3),
        ("is hereby", 3),
    ),
    "report": (
        ("executive summary", 5),
        ("report", 4),
        ("findings", 3),
        ("conclusion", 3),
        ("recommendations", 3),
    ),
    "form": (
        ("application form", 5),
        ("form no", 5),
        ("signature", 3),
        ("date of birth", 4),
        ("please fill", 4),
        ("applicant", 3),
    ),
    "table_document": (
        ("description", 3),
        ("quantity", 3),
        ("unit price", 3),
        ("sl.", 2),
        ("sr. no", 2),
        ("amount", 2),
    ),
}

_TABLE_HEADER_HINTS = frozenset(
    {
        "description",
        "item",
        "qty",
        "quantity",
        "price",
        "rate",
        "amount",
        "total",
        "sl",
        "sr",
        "date",
        "particulars",
        "units",
        "value",
    }
)

_REVIEW_CONFIDENCE = 0.55


@dataclass
class ProfileDecision:
    """Which profile a document maps to, and why."""

    profile: str
    confidence: float | None
    method: str
    source: str
    review_required: bool
    reasons: list[str] = field(default_factory=list)
    candidates: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "method": self.method,
            "source": self.source,
            "review_required": self.review_required,
            "reasons": list(self.reasons),
            "candidates": dict(self.candidates),
            "known_profiles": list(PROFILE_KEYS),
        }


def _score_profiles(text: str) -> dict[str, int]:
    haystack = text[:8000].lower()
    scores: dict[str, int] = {}
    for profile, keywords in _PROFILE_KEYWORDS.items():
        score = 0
        for keyword, weight in keywords:
            if keyword in haystack:
                score += weight
        if score:
            scores[profile] = score
    return scores


def detect_profile(
    text: str,
    *,
    classification_category: str | None = None,
    classification_confidence: float | None = None,
    template_profile: str | None = None,
) -> ProfileDecision:
    """Select a document profile deterministically.

    Precedence: explicit template metadata, then advisory classification
    metadata (when it names a known profile), then keyword scoring. Any
    unresolved case falls back to ``generic`` with ``review_required=True``.
    """

    if template_profile is not None:
        if template_profile in PROFILE_KEYS:
            return ProfileDecision(
                profile=template_profile,
                confidence=1.0,
                method="template_meta",
                source="template",
                review_required=False,
                reasons=["profile_from_template_meta"],
            )
        return ProfileDecision(
            profile="generic",
            confidence=None,
            method="template_meta",
            source="template",
            review_required=True,
            reasons=["unknown_template_profile"],
        )

    if (
        classification_category is not None
        and classification_category in PROFILE_KEYS
        and classification_category != "generic"
    ):
        confidence = classification_confidence
        return ProfileDecision(
            profile=classification_category,
            confidence=confidence,
            method="classifier_metadata",
            source="classifier",
            review_required=confidence is not None and confidence < _REVIEW_CONFIDENCE,
            reasons=["profile_from_classification_metadata"],
        )

    scores = _score_profiles(text)
    if not scores:
        return ProfileDecision(
            profile="generic",
            confidence=None,
            method="keyword_fallback",
            source="rule_based",
            review_required=True,
            reasons=["no_profile_keywords_matched"],
            candidates={},
        )

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_profile, top_score = ordered[0]
    runner_up = ordered[1][1] if len(ordered) > 1 else 0
    confidence = min(0.95, 0.55 + 0.08 * top_score)
    review_reasons: list[str] = []
    review = False
    if confidence < _REVIEW_CONFIDENCE:
        review = True
        review_reasons.append("low_profile_confidence")
    if top_score - runner_up < 2:
        review = True
        review_reasons.append("ambiguous_profile_match")

    return ProfileDecision(
        profile=top_profile,
        confidence=round(confidence, 4),
        method="keyword_scoring",
        source="rule_based",
        review_required=review,
        reasons=review_reasons or ["keyword_score_cleared_threshold"],
        candidates=dict(ordered),
    )


def detect_sections(layouts: list[PageLayout]) -> list[dict[str, Any]]:
    """Split layouts into sections at heading lines, with evidence."""

    sections: list[dict[str, Any]] = []
    for layout in sorted(layouts, key=lambda item: item.index):
        current: dict[str, Any] | None = None
        for line in layout.lines:
            if is_heading_line(line):
                if current is not None:
                    sections.append(current)
                current = {
                    "heading": line.text.strip(),
                    "page": line.page,
                    "lines": 0,
                    "evidence": Evidence(
                        page=line.page,
                        line=line.index,
                        text=line.text,
                        bbox=line.bbox,
                        method="section_heading",
                        label=line.text.strip(),
                        ocr_confidence=line.confidence,
                    ).to_dict(),
                }
                continue
            if current is not None:
                current["lines"] += 1
        if current is not None:
            sections.append(current)
    return [section for section in sections if section["lines"] > 0]


def _detect_tables(layouts: list[PageLayout], fmt, threshold: float) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    table = extract_table(_GENERIC_TABLE_FIELD, layouts, fmt, threshold)
    if table.status != "not_detected" and table.rows:
        tables.append(
            {
                "key": "detected_table",
                "label": "Detected table",
                "status": table.status,
                "flags": list(table.flags),
                "row_count": len(table.rows),
                "columns": [col["key"] for col in table.columns],
                "rows": [row.to_dict() for row in table.rows],
            }
        )
    return tables


def generic_profile_result(
    pages: list[tuple[int, OcrResult]],
    *,
    original_text: str | None = None,
    classification: dict[str, Any] | None = None,
    settings=None,
) -> dict[str, Any]:
    """Build the generic document profile output for any supported document.

    Full text is always produced. Classification metadata (when present) is
    attached as enrichment only; missing or unknown classification never
    suppresses full-text or structured output.
    """

    from app.core.config import get_settings
    from app.services.extraction.numbers import detect_number_format

    cfg = settings or get_settings()
    layouts = reconstruct_layout(pages)
    full_text = (
        original_text
        if original_text is not None
        else "\n\n".join(ocr.text for _, ocr in pages)
    )
    fmt = detect_number_format(full_text)

    category = classification.get("category") if classification else None
    decision = detect_profile(full_text, classification_category=category)
    generic = extract_generic(layouts)
    entities = detect_entities(layouts)
    sections = detect_sections(layouts)
    tables = _detect_tables(layouts, fmt, cfg.extraction_confidence_threshold)

    confidences: list[float | None] = [
        item.get("confidence") for item in generic["key_values"]
    ]
    confidences.extend(item.get("confidence") for item in generic["dates"])
    confidences.extend(item.get("confidence") for item in generic["amounts"])
    confidences.extend(item.confidence for item in entities if item.confidence)
    present = [value for value in confidences if value is not None]
    confidence = round(mean(present), 4) if present else None

    reasons: list[str] = []
    if classification and classification.get("review_required"):
        reasons.append("classification_review_required")
    if decision.review_required:
        reasons.append("profile_review_required")
    if confidence is not None and confidence < cfg.extraction_confidence_threshold:
        reasons.append("low_confidence_generic_extraction")

    return {
        "kind": "profile",
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "profile": decision.to_dict(),
        "full_text": full_text,
        "page_count": len(layouts),
        "classification": classification,
        "sections": sections,
        "key_values": generic["key_values"],
        "dates": generic["dates"],
        "amounts": generic["amounts"],
        "emails": generic["emails"],
        "phones": generic["phones"],
        "urls": generic["urls"],
        "text_blocks": generic["text_blocks"],
        "entities": [item.to_dict() for item in entities],
        "tables": tables,
        "line_count": generic["line_count"],
        "confidence": confidence,
        "review_required": bool(reasons),
        "review": {
            "required": bool(reasons),
            "reasons": reasons,
            "confidence_threshold": cfg.extraction_confidence_threshold,
            "profile": decision.profile,
        },
    }


__all__ = [
    "EXPANDED_PROFILE_KEYS",
    "MVP_CLASSIFICATION_LABELS",
    "PROFILE_KEYS",
    "ProfileDecision",
    "detect_profile",
    "detect_sections",
    "generic_profile_result",
]
