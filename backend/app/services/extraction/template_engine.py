"""Schema/template-driven dynamic extraction engine (E07 / #16).

Consumes a validated :class:`~app.services.templates.schema.TemplateSchema`
(#15) plus normalised OCR pages and produces evidence-backed structured
output: scalar fields (text/number/date/currency/boolean/select), repeating
table fields, deterministic validation checks, and assistive rule-based
entity signals.

Design contract:

- Deterministic and layout-aware: label proximity, same-line/below-line
  association and section context drive field resolution. No learned model,
  no network access, no new dependency.
- Nothing is fabricated: missing values are ``status="missing"`` with no
  value and no evidence; unparsable values are ``status="invalid"`` with the
  raw text preserved.
- Entity signals assist only as a fallback: when label/context extraction
  produced no candidate, an entity signal may fill the field, but it is
  flagged ``entity_signal_assist`` and marked ``needs_review`` so it can
  never silently override an evidence-backed value.
- Every value carries evidence (page/line/bbox/source text), a confidence
  with human-readable reasons, and validation status.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from statistics import mean
from typing import Any

from app.services.extraction.entities import (
    EntitySignal,
    detect_entities,
    entity_hint_for,
    select_entity_signal,
)
from app.services.extraction.layout import (
    LayoutLine,
    PageLayout,
    is_table_header,
    median_line_height,
    reconstruct_layout,
)
from app.services.extraction.numbers import (
    NumberFormat,
    detect_number_format,
    format_money,
    money_amounts,
    parse_date,
    parse_decimal,
)
from app.services.extraction.types import Evidence, ValidationCheck, ValidationReport
from app.services.ocr.types import OcrResult
from app.services.templates.schema import (
    ColumnDef,
    FieldDef,
    FieldRules,
    TemplateSchema,
)

#: Version of the template-extraction output contract produced by this module.
OUTPUT_SCHEMA_VERSION = "2.0"

FIELD_STATUSES = ("ok", "missing", "uncertain", "invalid")
TABLE_STATUSES = ("ok", "empty", "not_detected")

_DATE_SEARCH_RE = re.compile(
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{2,4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
)
_BOOL_TRUE = {"true", "yes", "y", "1"}
_BOOL_FALSE = {"false", "no", "n", "0"}
_HEADING_RE = re.compile(r"^[A-Z][A-Za-z0-9 /&'()-]{1,59}$")
_FOOTER_RE = re.compile(
    r"^\s*(?:grand\s+)?(?:total|balance\s+due|amount\s+due|subtotal|"
    r"tax\s+summary|page\s+\d+(?:\s+of\s+\d+)?)\b",
    re.IGNORECASE,
)
_MONEYISH_TYPES = frozenset({"currency", "number"})


# --------------------------------------------------------------------------
# Output model
# --------------------------------------------------------------------------


@dataclass
class TemplateFieldValue:
    """One scalar template field with provenance and review state."""

    key: str
    label: str | None
    type: str
    group: str | None
    value: str | None
    raw_value: str | None
    status: str
    required: bool = False
    confidence: float | None = None
    confidence_reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    needs_review: bool = False
    normalized: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "type": self.type,
            "group": self.group,
            "value": self.value,
            "raw_value": self.raw_value,
            "normalized": self.normalized,
            "status": self.status,
            "required": self.required,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "confidence_reasons": list(self.confidence_reasons),
            "flags": list(self.flags),
            "evidence": [item.to_dict() for item in self.evidence],
            "needs_review": self.needs_review,
        }


@dataclass
class TableCell:
    """One table cell with its own value, status and evidence."""

    column: str
    value: str | None
    raw_value: str | None
    status: str
    confidence: float | None = None
    evidence: list[Evidence] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "value": self.value,
            "raw_value": self.raw_value,
            "status": self.status,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "evidence": [item.to_dict() for item in self.evidence],
            "flags": list(self.flags),
        }


@dataclass
class TableRow:
    """One reconstructed table row."""

    index: int
    cells: dict[str, TableCell]
    confidence: float | None = None
    needs_review: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "cells": {key: cell.to_dict() for key, cell in self.cells.items()},
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "needs_review": self.needs_review,
        }


@dataclass
class TemplateTable:
    """One repeating table field."""

    key: str
    label: str | None
    columns: list[dict[str, Any]]
    rows: list[TableRow]
    status: str
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "columns": list(self.columns),
            "rows": [row.to_dict() for row in self.rows],
            "status": self.status,
            "flags": list(self.flags),
            "row_count": len(self.rows),
        }


@dataclass
class TemplateExtractionResult:
    """Versioned output of one template-driven extraction run."""

    template_id: str
    template_version: str | None
    schema_version: str
    full_text: str
    page_count: int
    fields: dict[str, TemplateFieldValue]
    tables: dict[str, TemplateTable]
    entities: list[EntitySignal]
    validation: ValidationReport
    source: str = "template_engine"
    profile: dict[str, Any] | None = None
    confidence: float | None = None
    review_required: bool = False
    review: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "template_id": self.template_id,
            "template_version": self.template_version,
            "schema_version": self.schema_version,
            "source": self.source,
            "full_text": self.full_text,
            "page_count": self.page_count,
            "fields": {key: item.to_dict() for key, item in self.fields.items()},
            "tables": {key: item.to_dict() for key, item in self.tables.items()},
            "entities": [item.to_dict() for item in self.entities],
            "validation": self.validation.to_dict(),
            "profile": self.profile,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "review_required": self.review_required,
            "review": self.review,
        }


# --------------------------------------------------------------------------
# Value parsing
# --------------------------------------------------------------------------


@dataclass
class _ParsedValue:
    value: str | None
    raw_value: str | None
    normalized: str | None = None
    status: str = "ok"
    flags: list[str] = field(default_factory=list)


def _decimal_str(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _clean_text(raw: str) -> str | None:
    cleaned = " ".join(raw.strip(" \t:;|,-–—").split())
    if not cleaned or len(cleaned) > 500:
        return None
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return None
    return cleaned


def _parse_by_type(
    raw: str,
    field_type: str,
    fmt: NumberFormat,
    options: list[str] | None,
) -> _ParsedValue:
    """Parse a raw text span into a typed value without guessing."""

    text = raw.strip()
    if not text:
        return _ParsedValue(None, None, status="invalid", flags=["empty_value"])

    if field_type == "date":
        match = _DATE_SEARCH_RE.search(text)
        if not match:
            return _ParsedValue(None, text, status="invalid", flags=["value_unparsed"])
        date_raw = match.group(0)
        iso, ambiguous = parse_date(date_raw)
        flags = []
        if iso is None:
            flags.append("unparsed_date")
        elif ambiguous:
            flags.append("ambiguous_date")
        return _ParsedValue(
            date_raw,
            date_raw,
            normalized=iso,
            status="ok" if iso and not ambiguous else "uncertain",
            flags=flags,
        )

    if field_type in ("number", "currency"):
        amounts = money_amounts(text, fmt)
        parsed = next((a for a in amounts if a.value is not None), None)
        if parsed is None:
            decimal_value = parse_decimal(text, fmt)
            if decimal_value is None:
                return _ParsedValue(None, text, status="invalid", flags=["value_unparsed"])
            parsed_value = decimal_value
            ambiguous = False
            raw_value = text
        else:
            parsed_value = parsed.value
            ambiguous = parsed.ambiguous
            raw_value = parsed.raw
        flags = ["ambiguous_number_format"] if ambiguous else []
        if parsed_value < 0:
            flags.append("negative_in_source")
        display = (
            format_money(parsed_value)
            if field_type == "currency"
            else _decimal_str(parsed_value)
        )
        return _ParsedValue(
            display,
            raw_value,
            normalized=_decimal_str(parsed_value),
            status="uncertain" if ambiguous else "ok",
            flags=flags,
        )

    if field_type == "boolean":
        token = text.split()[0].strip(".,;:").lower()
        if token in _BOOL_TRUE:
            return _ParsedValue("true", text)
        if token in _BOOL_FALSE:
            return _ParsedValue("false", text)
        return _ParsedValue(None, text, status="invalid", flags=["value_unparsed"])

    if field_type == "select":
        cleaned = _clean_text(text)
        if cleaned is None:
            return _ParsedValue(None, text, status="invalid", flags=["empty_value"])
        wanted = cleaned.lower()
        for option in options or []:
            if option.lower() == wanted:
                return _ParsedValue(option, cleaned)
        return _ParsedValue(
            None, cleaned, status="invalid", flags=["option_not_in_options"]
        )

    cleaned = _clean_text(text)
    if cleaned is None:
        return _ParsedValue(None, text, status="invalid", flags=["empty_value"])
    return _ParsedValue(cleaned, cleaned)


def _rules_violations(value: TemplateFieldValue, rules: FieldRules | None) -> list[str]:
    """Return rule violation messages for a present, parseable value."""

    if rules is None or value.value is None or value.status in ("missing", "invalid"):
        return []
    problems: list[str] = []
    if rules.pattern is not None and value.type == "text":
        if not re.search(rules.pattern, value.value):
            problems.append(f"pattern '{rules.pattern}' not matched")
    if rules.min_length is not None and len(value.value) < rules.min_length:
        problems.append(f"length below min_length {rules.min_length}")
    if rules.max_length is not None and len(value.value) > rules.max_length:
        problems.append(f"length above max_length {rules.max_length}")
    if rules.min is not None or rules.max is not None:
        try:
            number = Decimal(value.normalized or value.value)
        except (InvalidOperation, ValueError):
            number = None
        if number is not None:
            if rules.min is not None and number < Decimal(str(rules.min)):
                problems.append(f"value below min {rules.min}")
            if rules.max is not None and number > Decimal(str(rules.max)):
                problems.append(f"value above max {rules.max}")
    return problems


# --------------------------------------------------------------------------
# Label / section context
# --------------------------------------------------------------------------


def _label_patterns(field_def: FieldDef) -> list[tuple[int, re.Pattern[str]]]:
    """Ordered (priority, regex) label matchers built from label and key."""

    patterns: list[tuple[int, re.Pattern[str]]] = []
    if field_def.label:
        patterns.append(
            (100, re.compile(rf"\b{re.escape(field_def.label.strip())}\b", re.IGNORECASE))
        )
    key_phrase = field_def.key.replace("_", " ")
    patterns.append((82, re.compile(rf"\b{re.escape(key_phrase)}\b", re.IGNORECASE)))
    patterns.sort(key=lambda item: item[0], reverse=True)
    return patterns


def is_heading_line(line: LayoutLine) -> bool:
    """Return True when a line looks like a section heading (public helper)."""

    return _is_heading(line)


def _is_heading(line: LayoutLine) -> bool:
    text = line.text.strip()
    if not text or len(text) > 60 or ":" in text:
        return False
    if text.endswith((".", "-", ":", ";", ",")):
        return False
    if re.search(r"\d", text):
        return False
    if len(text.split()) > 7:
        return False
    if not _HEADING_RE.match(text):
        return False
    if is_table_header(text):
        return False
    return text.isupper() or text.istitle()


def _build_sections(layout: PageLayout) -> dict[int, str]:
    """Map line index -> nearest heading text above it on the same page."""

    sections: dict[int, str] = {}
    current = ""
    for line in layout.lines:
        if _is_heading(line):
            current = line.text.strip()
        sections[line.index] = current
    return sections


def _section_boost(section: str, field_def: FieldDef) -> tuple[int, str | None]:
    """Small deterministic priority boost when the section words fit the field."""

    if not section:
        return 0, None
    haystack = f"{field_def.key} {field_def.label or ''}".lower()
    words = [w for w in re.split(r"[^a-z]+", section.lower()) if len(w) > 3]
    for word in words:
        if word in haystack:
            return 12, section
    return 0, None


# --------------------------------------------------------------------------
# Scalar field extraction
# --------------------------------------------------------------------------


@dataclass
class _Candidate:
    value: str
    raw_value: str
    normalized: str | None
    method: str
    priority: int
    order: int
    confidence: float
    reasons: list[str]
    flags: list[str]
    evidence: Evidence


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _confidence_for(
    line: LayoutLine, priority: int, method: str, ocr_factor: float = 1.0
) -> tuple[float, list[str]]:
    base = line.confidence if line.confidence is not None else 0.90
    association = {
        "label_same_line": 1.0,
        "label_below": 0.84,
        "section_context": 0.80,
        "entity_signal": 0.70,
    }.get(method, 0.80)
    strength = 0.90 + min(priority, 100) / 1000.0
    score = _clamp(base * association * strength * ocr_factor)
    reasons = [
        f"ocr_confidence={base:.4f}",
        f"association={method}",
        f"label_priority={priority}",
    ]
    return score, reasons


def _evidence(line: LayoutLine, method: str, label: str | None) -> Evidence:
    return Evidence(
        page=line.page,
        line=line.index,
        text=line.text,
        bbox=line.bbox,
        method=method,
        label=label,
        ocr_confidence=line.confidence,
    )


def _looks_like_label_line(text: str) -> bool:
    """Heuristic: a line that itself introduces a label (``Key:`` or heading)."""

    if is_table_header(text):
        return True
    stripped = text.strip()
    if ":" in stripped:
        before = stripped.split(":", 1)[0]
        if 0 < len(before) <= 40 and re.match(r"^[A-Za-z][A-Za-z0-9 /&().'-]*$", before):
            return True
    return False


def _value_from_below(
    field_def: FieldDef,
    layout: PageLayout,
    start_index: int,
    fmt: NumberFormat,
) -> tuple[LayoutLine, str, _ParsedValue] | None:
    lines = layout.lines
    if start_index < 0:
        return None
    height = median_line_height(layout)
    for candidate in lines[start_index + 1 : start_index + 4]:
        if candidate.bbox.y0 > lines[start_index].bbox.y1 + height * 3.2:
            break
        if _looks_like_label_line(candidate.text):
            continue
        parsed = _parse_by_type(candidate.text, field_def.type, fmt, field_def.options)
        if parsed.value is not None and parsed.status in ("ok", "uncertain"):
            return candidate, candidate.text, parsed
    return None


def _extract_scalar(
    field_def: FieldDef,
    layouts: list[PageLayout],
    sections: dict[int, dict[int, str]],
    fmt: NumberFormat,
    entities: list[EntitySignal],
) -> TemplateFieldValue:
    patterns = _label_patterns(field_def)
    candidates: list[_Candidate] = []
    order = 0

    for layout in layouts:
        page_sections = sections.get(layout.index, {})
        for line_index, line in enumerate(layout.lines):
            if is_table_header(line.text):
                continue
            order += 1
            match_priority: int | None = None
            match: re.Match[str] | None = None
            label_text: str | None = None
            for priority, pattern in patterns:
                found = pattern.search(line.text)
                if found:
                    match_priority = priority
                    match = found
                    label_text = found.group(0)
                    break
            section = page_sections.get(line.index, "")
            if match is None:
                continue

            boost, section_match = _section_boost(section, field_def)
            priority = match_priority + boost
            remainder = line.text[match.end() :].lstrip(" \t:;=|#.-")
            parsed = _parse_by_type(remainder, field_def.type, fmt, field_def.options)
            method = "label_same_line"
            source_line = line
            raw_source = remainder

            if parsed.value is None or parsed.status == "invalid":
                below = _value_from_below(
                    field_def, layout, line_index, fmt
                )
                if below is None:
                    if not remainder:
                        # Label present but no value anywhere: not a candidate;
                        # fall through to entity-assist/missing handling.
                        continue
                    # Label matched but the value could not be parsed: keep the
                    # raw text and report the field as invalid rather than
                    # dropping the evidence or guessing.
                    confidence, reasons = _confidence_for(
                        line, priority, "label_same_line"
                    )
                    candidates.append(
                        _Candidate(
                            value=None,
                            raw_value=parsed.raw_value or remainder,
                            normalized=None,
                            method="label_same_line",
                            priority=priority,
                            order=order,
                            confidence=confidence,
                            reasons=reasons,
                            flags=list(parsed.flags) + ["value_unparsed"],
                            evidence=_evidence(line, "label_same_line", label_text),
                        )
                    )
                    continue
                source_line, raw_source, parsed = below
                method = "label_below"

            confidence, reasons = _confidence_for(source_line, priority, method)
            if section_match:
                reasons.append(f"section_context={section_match}")
            candidates.append(
                _Candidate(
                    value=parsed.value,
                    raw_value=parsed.raw_value or parsed.value,
                    normalized=parsed.normalized,
                    method=method,
                    priority=priority,
                    order=order,
                    confidence=confidence,
                    reasons=reasons,
                    flags=list(parsed.flags),
                    evidence=_evidence(source_line, method, label_text),
                )
            )

    if not candidates:
        return _entity_fallback(field_def, entities)

    prefer_later = field_def.type in _MONEYISH_TYPES
    chosen = sorted(
        candidates,
        key=lambda item: (item.priority, item.order if prefer_later else -item.order),
        reverse=True,
    )[0]

    status = "ok"
    if chosen.value is None:
        status = "invalid"
    elif chosen.flags:
        status = "uncertain"
    return TemplateFieldValue(
        key=field_def.key,
        label=field_def.label,
        type=field_def.type,
        group=field_def.group,
        value=chosen.value,
        raw_value=chosen.raw_value,
        normalized=chosen.normalized,
        status=status,
        required=field_def.required,
        confidence=chosen.confidence,
        confidence_reasons=chosen.reasons,
        flags=chosen.flags,
        evidence=[chosen.evidence],
        needs_review=status != "ok",
    )


def _entity_fallback(
    field_def: FieldDef, entities: list[EntitySignal]
) -> TemplateFieldValue:
    """Last-resort, explicitly flagged entity-signal assist (never silent)."""

    hint = entity_hint_for(field_def.key, field_def.label)
    missing = TemplateFieldValue(
        key=field_def.key,
        label=field_def.label,
        type=field_def.type,
        group=field_def.group,
        value=None,
        raw_value=None,
        normalized=None,
        status="missing",
        required=field_def.required,
        confidence=None,
        confidence_reasons=["no_label_or_context_match"],
        flags=[],
        evidence=[],
        needs_review=field_def.required,
    )
    if hint is None:
        return missing
    signal = select_entity_signal(entities, hint)
    if signal is None:
        return missing

    value = signal.normalized or signal.text
    if field_def.type == "select":
        wanted = value.lower()
        match = next(
            (opt for opt in (field_def.options or []) if opt.lower() == wanted), None
        )
        if match is None:
            return missing
        value = match
    if field_def.type == "boolean" and value not in ("true", "false"):
        return missing
    if field_def.type in ("number", "currency") and hint != "money":
        return missing

    confidence = round(_clamp((signal.confidence or 0.7) * 0.75), 4)
    reasons = [
        f"entity_type={signal.type}",
        "association=entity_signal",
        "rule_based_signal",
        "fallback_only_no_label_match",
    ]
    return TemplateFieldValue(
        key=field_def.key,
        label=field_def.label,
        type=field_def.type,
        group=field_def.group,
        value=value,
        raw_value=signal.text,
        normalized=signal.normalized if field_def.type != "text" else None,
        status="uncertain",
        required=field_def.required,
        confidence=confidence,
        confidence_reasons=reasons,
        flags=["entity_signal_assist"],
        evidence=list(signal.evidence),
        needs_review=True,
    )


# --------------------------------------------------------------------------
# Table extraction
# --------------------------------------------------------------------------


@dataclass
class _ColumnPosition:
    spec: ColumnDef
    x: float
    tolerance: float


def _phrase_tokens(text: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def _find_header(
    layout: PageLayout, specs: list[ColumnDef]
) -> tuple[int, dict[str, float]] | None:
    """Locate the header line that names at least two schema columns."""

    for line_index, line in enumerate(layout.lines):
        if not line.words:
            continue
        tokens = [w.text.strip(".:").lower() for w in line.words]
        positions: dict[str, float] = {}
        for spec in specs:
            phrases: list[list[str]] = []
            if spec.label:
                phrases.append(_phrase_tokens(spec.label))
            key_phrase = _phrase_tokens(spec.key.replace("_", " "))
            if key_phrase and key_phrase not in phrases:
                phrases.append(key_phrase)
            for phrase in phrases:
                if not phrase:
                    continue
                for i in range(len(tokens) - len(phrase) + 1):
                    if tokens[i : i + len(phrase)] == phrase:
                        span = line.words[i : i + len(phrase)]
                        center = sum(
                            (w.bbox.x0 + w.bbox.x1) / 2 for w in span
                        ) / len(span)
                        positions[spec.key] = center
                        break
                if spec.key in positions:
                    break
        needed = min(2, len(specs))
        if len(positions) >= needed and positions:
            return line_index, positions
    return None


def _column_positions(
    specs: list[ColumnDef], positions: dict[str, float]
) -> list[_ColumnPosition]:
    ordered = sorted(positions.items(), key=lambda item: item[1])
    result: list[_ColumnPosition] = []
    xs = [x for _, x in ordered]
    for index, (key, x) in enumerate(ordered):
        neighbours = []
        if index > 0:
            neighbours.append(x - xs[index - 1])
        if index < len(xs) - 1:
            neighbours.append(xs[index + 1] - x)
        gap = min(neighbours) if neighbours else max(60.0, x * 0.4)
        spec = next(s for s in specs if s.key == key)
        result.append(_ColumnPosition(spec=spec, x=x, tolerance=max(24.0, gap / 2)))
    return result


def _cell_from_words(
    words: list,
    spec: ColumnDef,
    line: LayoutLine,
    fmt: NumberFormat,
) -> TableCell:
    raw = " ".join(w.text for w in words)
    bbox = words[0].bbox
    for word in words[1:]:
        bbox = bbox.union(word.bbox)
    confs = [w.confidence for w in words if w.confidence is not None]
    confidence = round(mean(confs), 4) if confs else line.confidence
    evidence = Evidence(
        page=line.page,
        line=line.index,
        text=raw,
        bbox=bbox,
        method="table_cell",
        label=spec.label,
        ocr_confidence=confidence,
    )
    parsed = _parse_by_type(raw, spec.type, fmt, spec.options)
    if parsed.value is None and parsed.status == "ok":
        parsed.status = "missing"
    return TableCell(
        column=spec.key,
        value=parsed.value,
        raw_value=parsed.raw_value,
        status=parsed.status if parsed.value is not None else "missing",
        confidence=confidence,
        evidence=[evidence],
        flags=list(parsed.flags),
    )


def extract_table(
    field_def: FieldDef,
    layouts: list[PageLayout],
    fmt: NumberFormat,
    confidence_threshold: float,
) -> TemplateTable:
    specs = list(field_def.columns or [])
    columns_meta = [
        {
            "key": spec.key,
            "label": spec.label,
            "type": spec.type,
            "required": spec.required,
        }
        for spec in specs
    ]
    table = TemplateTable(
        key=field_def.key,
        label=field_def.label,
        columns=columns_meta,
        rows=[],
        status="not_detected",
    )
    if not specs:
        table.flags.append("no_columns_defined")
        return table

    rows: list[TableRow] = []
    for layout in layouts:
        header = _find_header(layout, specs)
        if header is None:
            continue
        header_index, positions = header
        column_positions = _column_positions(specs, positions)
        table.status = "ok"
        for line in layout.lines[header_index + 1 :]:
            if not line.text.strip():
                continue
            if _FOOTER_RE.match(line.text.strip()):
                break
            if _is_heading(line):
                continue
            cells: dict[str, TableCell] = {}
            for position in column_positions:
                owning = [
                    word
                    for word in line.words
                    if abs(
                        ((word.bbox.x0 + word.bbox.x1) / 2) - position.x
                    )
                    <= position.tolerance
                ]
                if not owning:
                    cells[position.spec.key] = TableCell(
                        column=position.spec.key,
                        value=None,
                        raw_value=None,
                        status="missing",
                        confidence=None,
                        evidence=[],
                    )
                    continue
                owning.sort(key=lambda word: word.bbox.x0)
                cells[position.spec.key] = _cell_from_words(
                    owning, position.spec, line, fmt
                )
            present = [c for c in cells.values() if c.value is not None]
            if not present:
                continue
            confidences = [c.confidence for c in present if c.confidence is not None]
            row_confidence = round(mean(confidences), 4) if confidences else None
            needs_review = any(
                c.status != "ok" for c in present
            ) or (
                row_confidence is not None and row_confidence < confidence_threshold
            )
            rows.append(
                TableRow(
                    index=len(rows),
                    cells=cells,
                    confidence=row_confidence,
                    needs_review=needs_review,
                )
            )

    if table.status == "ok" and not rows:
        table.status = "empty"
        table.flags.append("header_found_no_rows")
    if table.status == "not_detected":
        table.flags.append("table_header_not_detected")

    if field_def.max_rows is not None and len(rows) > field_def.max_rows:
        rows = rows[: field_def.max_rows]
        table.flags.append("max_rows_exceeded")
    table.rows = rows
    return table


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _check(name: str, status: str, message: str, **kwargs: Any) -> ValidationCheck:
    return ValidationCheck(
        name=name, status=status, formula="template_rule", message=message, **kwargs
    )


def _validate(
    schema: TemplateSchema,
    fields: dict[str, TemplateFieldValue],
    tables: dict[str, TemplateTable],
    tolerance: Decimal,
) -> ValidationReport:
    checks: list[ValidationCheck] = []

    for field_def in schema.fields:
        if field_def.type == "table":
            table = tables.get(field_def.key)
            if table is None:
                continue
            if table.status == "not_detected":
                checks.append(
                    _check(
                        f"table:{field_def.key}",
                        "not_applicable",
                        f"table '{field_def.key}' not detected in this document",
                    )
                )
            elif field_def.min_rows is not None and len(table.rows) < field_def.min_rows:
                checks.append(
                    _check(
                        f"table:{field_def.key}:min_rows",
                        "mismatch",
                        f"table '{field_def.key}' has {len(table.rows)} rows; "
                        f"min_rows is {field_def.min_rows}",
                    )
                )
            elif (
                field_def.max_rows is not None and len(table.rows) > field_def.max_rows
            ):
                checks.append(
                    _check(
                        f"table:{field_def.key}:max_rows",
                        "mismatch",
                        f"table '{field_def.key}' exceeds max_rows "
                        f"{field_def.max_rows}",
                    )
                )
            else:
                checks.append(
                    _check(
                        f"table:{field_def.key}",
                        "ok",
                        f"table '{field_def.key}' satisfied row constraints",
                    )
                )
            continue

        value = fields.get(field_def.key)
        if value is None:
            continue

        if field_def.required and value.value is None:
            checks.append(
                _check(
                    f"required:{field_def.key}",
                    "mismatch",
                    f"required field '{field_def.key}' is missing",
                )
            )
            continue
        if value.status == "invalid":
            checks.append(
                _check(
                    f"type:{field_def.key}",
                    "mismatch",
                    f"field '{field_def.key}' value could not be parsed as "
                    f"{field_def.type}; raw value preserved",
                )
            )
            continue
        if value.value is None:
            checks.append(
                _check(
                    f"required:{field_def.key}",
                    "not_applicable",
                    f"optional field '{field_def.key}' not present",
                )
            )
            continue

        violations = _rules_violations(value, field_def.rules)
        if violations:
            checks.append(
                _check(
                    f"rules:{field_def.key}",
                    "mismatch",
                    f"field '{field_def.key}': " + "; ".join(violations),
                )
            )
        else:
            checks.append(
                _check(
                    f"rules:{field_def.key}",
                    "ok",
                    f"field '{field_def.key}' satisfies its rules",
                )
            )

    for rule in schema.rules:
        if rule.type == "equals":
            left = fields.get(rule.field_a)
            right = fields.get(rule.field_b)
            if left is None or right is None:
                continue
            if left.value is None or right.value is None:
                checks.append(
                    _check(
                        f"rule:equals:{rule.field_a}:{rule.field_b}",
                        "insufficient_data",
                        rule.message
                        or f"cannot compare {rule.field_a} and {rule.field_b}",
                    )
                )
            elif left.value == right.value:
                checks.append(
                    _check(
                        f"rule:equals:{rule.field_a}:{rule.field_b}",
                        "ok",
                        rule.message or f"{rule.field_a} equals {rule.field_b}",
                    )
                )
            else:
                checks.append(
                    _check(
                        f"rule:equals:{rule.field_a}:{rule.field_b}",
                        "mismatch",
                        rule.message
                        or f"{rule.field_a} ({left.value}) does not equal "
                        f"{rule.field_b} ({right.value})",
                        expected=left.value,
                        actual=right.value,
                    )
                )
            continue

        # sum_equals
        table = tables.get(rule.table)
        target = fields.get(rule.target_field)
        if table is None or target is None:
            continue
        values: list[Decimal] = []
        parse_failed = False
        for row in table.rows:
            cell = row.cells.get(rule.column)
            if cell is None or cell.value is None:
                continue
            try:
                values.append(Decimal(cell.value))
            except InvalidOperation:
                parse_failed = True
        if parse_failed or not values or target.value is None:
            checks.append(
                _check(
                    f"rule:sum_equals:{rule.table}:{rule.target_field}",
                    "insufficient_data",
                    rule.message
                    or (
                        f"cannot verify sum({rule.table}.{rule.column}) against "
                        f"{rule.target_field}"
                    ),
                )
            )
            continue
        total = sum(values, Decimal("0"))
        try:
            target_value = Decimal(target.value)
        except InvalidOperation:
            checks.append(
                _check(
                    f"rule:sum_equals:{rule.table}:{rule.target_field}",
                    "insufficient_data",
                    f"target field {rule.target_field} is not numeric",
                )
            )
            continue
        diff = abs(total - target_value)
        tolerance_value = Decimal(str(rule.tolerance))
        if diff <= tolerance_value:
            checks.append(
                _check(
                    f"rule:sum_equals:{rule.table}:{rule.target_field}",
                    "ok",
                    rule.message
                    or f"sum of {rule.table}.{rule.column} matches {rule.target_field}",
                    expected=format_money(target_value),
                    actual=format_money(total),
                    tolerance=str(rule.tolerance),
                )
            )
        else:
            checks.append(
                _check(
                    f"rule:sum_equals:{rule.table}:{rule.target_field}",
                    "mismatch",
                    rule.message
                    or (
                        f"sum of {rule.table}.{rule.column} "
                        f"({format_money(total)}) does not match "
                        f"{rule.target_field} ({format_money(target_value)})"
                    ),
                    expected=format_money(target_value),
                    actual=format_money(total),
                    difference=format_money(diff),
                    tolerance=str(rule.tolerance),
                )
            )

    statuses = {check.status for check in checks}
    if not checks:
        status = "not_applicable"
        summary = "no template validation rules applied"
    elif "mismatch" in statuses:
        status = "mismatch"
        summary = f"{sum(1 for c in checks if c.status == 'mismatch')} check(s) failed"
    elif "insufficient_data" in statuses:
        status = "insufficient_data"
        summary = "one or more checks could not be evaluated"
    else:
        status = "ok"
        summary = f"all {len(checks)} check(s) passed"

    return ValidationReport(status=status, checks=checks, summary=summary)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def extract_with_template(
    pages: list[tuple[int, OcrResult]],
    schema: TemplateSchema,
    *,
    template_id: str,
    template_version: str | None = None,
    original_text: str | None = None,
    settings=None,
) -> TemplateExtractionResult:
    """Run schema-driven extraction over OCR pages.

    Raises :class:`TemplateValidationError`-style failures only through
    schema validation performed by the caller; this function expects a
    validated :class:`TemplateSchema`.
    """

    from app.core.config import get_settings

    cfg = settings or get_settings()
    layouts = reconstruct_layout(pages)
    full_text = (
        original_text
        if original_text is not None
        else "\n\n".join(ocr.text for _, ocr in pages)
    )
    fmt = detect_number_format(full_text)
    entities = detect_entities(layouts)
    sections = {layout.index: _build_sections(layout) for layout in layouts}
    threshold = cfg.extraction_confidence_threshold
    tolerance = Decimal(str(cfg.extraction_money_tolerance))

    fields: dict[str, TemplateFieldValue] = {}
    for field_def in schema.fields:
        if field_def.type == "table":
            continue
        fields[field_def.key] = _extract_scalar(
            field_def, layouts, sections, fmt, entities
        )

    tables: dict[str, TemplateTable] = {}
    for field_def in schema.fields:
        if field_def.type != "table":
            continue
        tables[field_def.key] = extract_table(field_def, layouts, fmt, threshold)

    validation = _validate(schema, fields, tables, tolerance)

    reasons: list[str] = []
    missing_required = [
        key
        for key, item in fields.items()
        if item.required and item.value is None
    ]
    if missing_required:
        reasons.append("missing_required_field")
    invalid_fields = [key for key, item in fields.items() if item.status == "invalid"]
    if invalid_fields:
        reasons.append("invalid_field_value")
    low_confidence = [
        key
        for key, item in fields.items()
        if item.value is not None
        and item.confidence is not None
        and item.confidence < threshold
    ]
    if low_confidence:
        reasons.append("low_confidence_field")
    entity_assisted = [
        key for key, item in fields.items() if "entity_signal_assist" in item.flags
    ]
    if entity_assisted:
        reasons.append("entity_signal_assist")
    tables_needing_review = [
        key
        for key, table in tables.items()
        if table.status == "not_detected"
        or any(row.needs_review for row in table.rows)
        or "max_rows_exceeded" in table.flags
    ]
    if tables_needing_review:
        reasons.append("table_needs_review")
    if validation.status == "mismatch":
        reasons.append("validation_mismatch")
    elif validation.status == "insufficient_data":
        reasons.append("validation_insufficient_data")

    for item in fields.values():
        if item.value is None:
            item.needs_review = item.required or item.status == "invalid"
            continue
        item_flags = list(item.flags)
        if item.confidence is not None and item.confidence < threshold:
            item_flags.append("low_confidence")
        if item.status == "uncertain":
            item_flags.append("uncertain_value")
        item.needs_review = bool(item_flags) or item.status != "ok"

    confidences = [
        item.confidence
        for item in fields.values()
        if item.value is not None and item.confidence is not None
    ]
    for table in tables.values():
        confidences.extend(row.confidence for row in table.rows if row.confidence)
    confidence = round(mean(confidences), 4) if confidences else None

    review_required = bool(reasons)
    return TemplateExtractionResult(
        template_id=template_id,
        template_version=template_version,
        schema_version=OUTPUT_SCHEMA_VERSION,
        full_text=full_text,
        page_count=len(layouts),
        fields=fields,
        tables=tables,
        entities=entities,
        validation=validation,
        source="template_engine",
        confidence=confidence,
        review_required=review_required,
        review={
            "required": review_required,
            "reasons": reasons,
            "missing_required_fields": missing_required,
            "invalid_fields": invalid_fields,
            "low_confidence_fields": low_confidence,
            "entity_assisted_fields": entity_assisted,
            "tables_needing_review": tables_needing_review,
            "confidence_threshold": threshold,
            "validation_status": validation.status,
        },
    )


def load_template_schema(
    db, template_id: str, version: str | None = None
) -> tuple[TemplateSchema, dict[str, Any]]:
    """Load and (re)validate a stored template definition for extraction.

    Raises ``TemplateNotFoundError`` / ``TemplateValidationError`` from the
    templates service/schema modules so callers can map them to HTTP errors.
    """

    from app.services.templates.schema import validate_definition
    from app.services.templates import service as templates_service

    record = templates_service.get_template(db, template_id, version)
    schema = validate_definition(record["schema"])
    return schema, record


__all__ = [
    "FIELD_STATUSES",
    "OUTPUT_SCHEMA_VERSION",
    "TABLE_STATUSES",
    "TableCell",
    "TemplateExtractionResult",
    "TemplateFieldValue",
    "TemplateTable",
    "TableRow",
    "extract_table",
    "extract_with_template",
    "is_heading_line",
    "load_template_schema",
]
