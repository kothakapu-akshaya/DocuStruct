"""Layout-aware label/value association for financial fields.

The dictionary below is intentionally explicit and inspectable: this is a
rule/geometry contribution, not a learned model.  Every candidate records the
line it came from, the association method and the OCR confidence used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dataclass_field, replace
from decimal import Decimal
from statistics import mean

from app.services.extraction.layout import (
    LayoutLine,
    PageLayout,
    all_lines,
    is_table_header,
    median_line_height,
)
from app.services.extraction.numbers import (
    CurrencyInfo,
    NumberFormat,
    detect_currency,
    format_money,
    money_amounts,
    parse_date,
)
from app.services.extraction.types import Evidence, ExtractedField

FIELD_NAMES = (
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
CRITICAL_FIELDS = ("merchant", "document_id", "document_date", "total")
MONEY_FIELDS = frozenset({"subtotal", "discount", "tax", "adjustments", "total"})


@dataclass(frozen=True)
class LabelPattern:
    regex: str
    priority: int
    compiled: re.Pattern[str] = dataclass_field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "compiled", re.compile(self.regex, re.IGNORECASE))


def _patterns(*items: tuple[str, int]) -> tuple[LabelPattern, ...]:
    return tuple(LabelPattern(regex, priority) for regex, priority in items)


LABELS: dict[str, tuple[LabelPattern, ...]] = {
    "customer": _patterns(
        (r"\bbill(?:ed)?\s+to\b", 100),
        (r"\bsold\s+to\b", 100),
        (r"\bship\s+to\b", 90),
        (r"\bcustomer\s+name\b", 96),
        (r"\bcustomer\b", 85),
        (r"\bclient\s+name\b", 96),
        (r"\bclient\b", 85),
        (r"\bprepared\s+for\b", 95),
        (r"\baccount\s+holder\b", 90),
        (r"\bpolicy\s+holder\b", 90),
        (r"\btenant\b", 80),
    ),
    "document_id": _patterns(
        (r"\binvoice\s*(?:no\.?|number|num|id)\b", 100),
        (r"\binvoice\s*#", 100),
        (r"\breceipt\s*(?:no\.?|number|num|id)\b", 100),
        (r"\breceipt\s*#", 100),
        (r"\btransaction\s*(?:no\.?|number|num|id|reference)\b", 96),
        (r"\btransaction\s*#", 96),
        (r"\bdocument\s*(?:no\.?|number|num|reference|id)\b", 96),
        (r"\bdocument\s*#", 96),
        (r"\bstatement\s*(?:no\.?|number|num|id)\b", 94),
        (r"\bstatement\s*#", 94),
        (r"\baccount\s*(?:no\.?|number|num)\b", 90),
        (r"\baccount\s*#", 90),
        (r"\bpolicy\s*(?:no\.?|number|num)\b", 86),
        (r"\bpolicy\s*#", 86),
        (r"\border\s*(?:no\.?|number|num|id)\b", 80),
        (r"\border\s*#", 80),
        (r"\breference\s*(?:no\.?|number|num|#)?\b", 74),
    ),
    "document_date": _patterns(
        (r"\binvoice\s+date\b", 100),
        (r"\breceipt\s+date\b", 100),
        (r"\bdocument\s+date\b", 100),
        (r"\bstatement\s+date\b", 96),
        (r"\bbilling\s+date\b", 92),
        (r"\bissue\s+date\b", 90),
        (r"\bdate\s+issued\b", 90),
        (r"\bissued\b", 84),
        (r"\btax\s+point\b", 84),
        (r"\btransaction\s+date\b", 82),
        (r"\bpurchase\s+date\b", 80),
        (r"\bdate\b", 60),
    ),
    "subtotal": _patterns(
        (r"\bsub\s*total\b", 100),
        (r"\bnet\s+total\b", 94),
        (r"\bnet\s+amount\b", 90),
        (r"\bgoods\s+total\b", 92),
        (r"\bcharges\s+total\b", 90),
        (r"\bcurrent\s+charges\b", 82),
        (r"\btaxable\s+amount\b", 70),
    ),
    "discount": _patterns(
        (r"\bdiscount\s+amount\b", 100),
        (r"\bless\s+discount\b", 100),
        (r"\bdiscount\b", 96),
        (r"\brebate\b", 80),
    ),
    "tax": _patterns(
        (r"\bsales\s+tax\b", 100),
        (r"\bservice\s+tax\b", 100),
        (r"\bvat\b", 96),
        (r"\bgst\b", 96),
        (r"\btax\b", 70),
    ),
    "adjustments": _patterns(
        (r"\badjustments?\b", 94),
        (r"\bsurcharge\b", 74),
    ),
    "total": _patterns(
        (r"\bgrand\s+total\b", 100),
        (r"\btotal\s+(?:due|payable|amount)\b", 99),
        (r"\bamount\s+due\b", 98),
        (r"\bbalance\s+due\b", 97),
        (r"\btotal\s+paid\b", 97),
        (r"\bamount\s+paid\b", 97),
        (r"\btotal\s+charges\b", 92),
        (r"\bbalance\b", 72),
        (r"\btotal\b", 62),
    ),
}

_TAX_ID_PATTERNS = _patterns(
    (r"\bvat\s*(?:id|no\.?|number|registration|reg\.?)\b", 100),
    (r"\btax\s*(?:id|no\.?|number|registration|reg\.?)\b", 100),
    (r"\bgstin\b", 100),
    (r"\bgst\s*(?:no\.?|number|id)\b", 100),
    (r"\bein\b", 90),
    (r"\babn\b", 90),
    (r"\btin\b", 85),
)

_SKIP_BY_FIELD = {
    "document_date": re.compile(
        r"\b(due|payment|expiry|expires|valid\s+until|next|delivery|birth)\b",
        re.IGNORECASE,
    ),
    "tax": re.compile(
        r"\b(tax\s*(?:id|invoice|point|breakdown|registration)|vat\s*(?:id|no\.?|number|reg))\b",
        re.IGNORECASE,
    ),
    "customer": re.compile(r"\bcustomer\s+services?\b", re.IGNORECASE),
    "total": re.compile(r"\b(line\s+total|total\s+items?|items?\s+total)\b", re.IGNORECASE),
    "subtotal": re.compile(r"\bsubtotal\s+items?\b", re.IGNORECASE),
}

_TITLE_RE = re.compile(
    r"^(?:tax\s+)?(?:invoice|bill|receipt|statement(?:\s+of\s+account)?|"
    r"sales\s+receipt|cash\s+sale|payment\s+receipt|order\s+receipt|"
    r"proof\s+of\s+purchase|proof\s+of\s+payment|transaction\s+summary|"
    r"customer\s+copy|commercial\s+invoice|service\s+invoice|"
    r"utility\s+bill|electricity\s+bill|monthly\s+bill|rent\s+bill|"
    r"premium\s+notice|subscription\s+bill|account\s+statement|"
    r"amount\s+due(?:\s+notice)?|statement\s+of\s+charges|"
    r"payment\s+request|account\s+summary)\s*$",
    re.IGNORECASE,
)
_ADDRESS_RE = re.compile(
    r"(?:^\s*\d{1,5}\s+\w|\b(?:street|lane|road|avenue|drive|boulevard|way|"
    r"close|court|place|terrace|highway|suite|floor|level)\b|,\s*[A-Z][a-z]+)",
    re.IGNORECASE,
)
_CONTACT_RE = re.compile(
    r"(@|https?://|www\.|\+?\d[\d\s().-]{7,}\d)", re.IGNORECASE
)
_DATE_SEARCH_RE = re.compile(
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{2,4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
)


@dataclass
class _Candidate:
    value: str
    raw: str
    priority: int
    order: int
    method: str
    confidence: float
    evidence: Evidence
    reasons: list[str] = dataclass_field(default_factory=list)
    flags: list[str] = dataclass_field(default_factory=list)
    normalized: str | None = None


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _line_has_label(line: LayoutLine) -> bool:
    for patterns in LABELS.values():
        for pattern in patterns:
            if pattern.compiled.search(line.text):
                return True
    return False


def _skip_line(field: str, line: LayoutLine) -> bool:
    if is_table_header(line.text):
        return True
    pattern = _SKIP_BY_FIELD.get(field)
    if pattern and pattern.search(line.text):
        return True
    return False


def _best_match(field: str, text: str) -> tuple[int, LabelPattern, re.Match[str]] | None:
    best: tuple[int, LabelPattern, re.Match[str]] | None = None
    for pattern in LABELS[field]:
        match = pattern.compiled.search(text)
        if not match:
            continue
        if best is None or pattern.priority > best[0]:
            best = (pattern.priority, pattern, match)
    return best


def _strip_remainder(text: str, match: re.Match[str]) -> str:
    remainder = text[match.end() :]
    return remainder.lstrip(" \t:;=|#.").strip()


def _clean_text_value(value: str) -> str | None:
    cleaned = " ".join(value.strip(" :;|,-–—").split())
    if len(cleaned) < 2 or len(cleaned) > 120:
        return None
    if not re.search(r"[A-Za-z]", cleaned):
        return None
    return cleaned


def _date_value(value: str) -> tuple[str | None, str | None]:
    match = _DATE_SEARCH_RE.search(value or "")
    if not match:
        return None, None
    raw = match.group(0)
    iso, _ = parse_date(raw)
    return raw, iso


def _evidence(line: LayoutLine, label: str | None, method: str) -> Evidence:
    return Evidence(
        page=line.page,
        line=line.index,
        text=line.text,
        bbox=line.bbox,
        method=method,
        label=label,
        ocr_confidence=line.confidence,
    )


def _confidence(line: LayoutLine, priority: int, method: str) -> tuple[float, list[str]]:
    base = line.confidence if line.confidence is not None else 0.90
    association = 1.0 if method == "same_line" else 0.84 if method == "below" else 0.78
    strength = 0.90 + min(priority, 100) / 1000.0
    score = _clamp(base * association * strength)
    reasons = [
        f"ocr_confidence={base:.4f}",
        f"association={method}",
        f"label_priority={priority}",
    ]
    return score, reasons


def _search_below(
    field: str,
    layout: PageLayout,
    line: LayoutLine,
    fmt: NumberFormat,
) -> tuple[str, str, str | None] | None:
    """Find a value on one of the next few lines on the same page."""

    height = median_line_height(layout)
    lines = layout.lines
    start = next((i for i, item in enumerate(lines) if item.index == line.index), -1)
    if start < 0:
        return None
    for candidate in lines[start + 1 : start + 4]:
        if candidate.bbox.y0 > line.bbox.y1 + height * 3.2:
            break
        if _line_has_label(candidate) or is_table_header(candidate.text):
            if candidate.bbox.y0 > line.bbox.y1 + height * 0.5:
                continue
        if field in MONEY_FIELDS:
            amounts = money_amounts(candidate.text, fmt)
            if not amounts or amounts[0].value is None:
                continue
            value = amounts[-1]
            raw = candidate.text.strip()
            return raw, format_money(value.value), None
        if field == "document_date":
            raw, iso = _date_value(candidate.text)
            if raw:
                return raw, raw, iso
            continue
        cleaned = _clean_text_value(candidate.text)
        if cleaned:
            return cleaned, cleaned, None
    return None


def _find_candidates(
    field: str,
    layouts: list[PageLayout],
    fmt: NumberFormat,
) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    for order, (layout, line) in enumerate(all_lines(layouts)):
        if _skip_line(field, line):
            continue
        best = _best_match(field, line.text)
        if best is None:
            continue
        priority, pattern, match = best
        label = match.group(0)
        remainder = _strip_remainder(line.text, match)
        value: str | None = None
        raw = remainder
        normalized: str | None = None
        flags: list[str] = []
        method = "same_line"

        if field in MONEY_FIELDS:
            amounts = money_amounts(remainder, fmt)
            if amounts:
                amount = amounts[-1]
                if amount.value is not None:
                    if field == "discount" and amount.value < 0:
                        value = format_money(abs(amount.value))
                        flags.append("negative_in_source")
                    else:
                        value = format_money(amount.value)
                    raw = amount.raw
                    if amount.ambiguous:
                        flags.append("ambiguous_number_format")
                    if len(amounts) > 1 and field not in {"tax", "discount", "adjustments"}:
                        flags.append("multiple_amounts_on_line")
        elif field == "document_date":
            date_raw, iso = _date_value(remainder)
            if date_raw:
                value = date_raw
                raw = date_raw
                normalized = iso
                if iso is None:
                    flags.append("unparsed_date")
                else:
                    _, date_ambiguous = parse_date(date_raw)
                    if date_ambiguous:
                        flags.append("ambiguous_date")
        else:
            cleaned = _clean_text_value(remainder)
            if cleaned:
                value = cleaned
                raw = cleaned

        if value is None:
            below = _search_below(field, layout, line, fmt)
            if below is not None:
                raw, value, normalized = below
                method = "below"
                if field == "discount" and raw.startswith("-"):
                    flags.append("negative_in_source")
                if normalized is None and field == "document_date":
                    _, iso = _date_value(raw)
                    normalized = iso

        if value is None:
            continue
        if field == "document_date":
            iso, date_ambiguous = parse_date(value)
            normalized = None if date_ambiguous else iso
            if date_ambiguous and "ambiguous_date" not in flags:
                flags.append("ambiguous_date")

        confidence, reasons = _confidence(line, priority, method)
        if flags:
            reasons.extend(flags)
        candidates.append(
            _Candidate(
                value=value,
                raw=raw or value,
                priority=priority,
                order=order,
                method=method,
                confidence=confidence,
                evidence=_evidence(line, label, method),
                reasons=reasons,
                flags=flags,
                normalized=normalized,
            )
        )
    return candidates


def _field_from_candidate(name: str, candidate: _Candidate) -> ExtractedField:
    return ExtractedField(
        name=name,
        value=candidate.value,
        raw_value=candidate.raw,
        status="ok" if not candidate.flags else "uncertain",
        confidence=candidate.confidence,
        confidence_reasons=candidate.reasons,
        flags=candidate.flags,
        evidence=[candidate.evidence],
        normalized=candidate.normalized,
    )


def _choose(candidates: list[_Candidate], *, prefer_later: bool) -> _Candidate | None:
    if not candidates:
        return None
    ordered = sorted(
        candidates,
        key=lambda item: (item.priority, item.order if prefer_later else -item.order),
        reverse=True,
    )
    return ordered[0]


def _merchant(layouts: list[PageLayout]) -> ExtractedField:
    fallback: _Candidate | None = None
    for layout in layouts:
        height = median_line_height(layout)
        for line in layout.lines[:10]:
            text = line.text.strip()
            if not text:
                continue
            if _line_has_label(line) or is_table_header(text):
                break
            if _TITLE_RE.match(text):
                continue
            if _ADDRESS_RE.search(text) or _CONTACT_RE.search(text):
                continue
            if len(text) > 80 or len(text) < 2:
                continue
            if text.upper() == text and len(text.split()) > 6:
                continue
            confidence = _clamp((line.confidence if line.confidence is not None else 0.9) * 0.80)
            candidate = _Candidate(
                value=text,
                raw=text,
                priority=50,
                order=line.index,
                method="header_heuristic",
                confidence=confidence,
                evidence=_evidence(line, None, "header_heuristic"),
                reasons=[
                    f"ocr_confidence={line.confidence or 0.9:.4f}",
                    "association=header_heuristic",
                    "first_non_title_header_line",
                ],
            )
            if fallback is None:
                fallback = candidate
            # Prefer a header line that is visually in the top band of the page.
            if line.bbox.y0 <= height * 8 or layout.index == 0:
                return _field_from_candidate("merchant", candidate)
    if fallback is not None:
        return _field_from_candidate("merchant", fallback)
    return ExtractedField(name="merchant", value=None, status="missing")


def _currency_field(original_text: str, layouts: list[PageLayout]) -> tuple[ExtractedField, CurrencyInfo]:
    info = detect_currency(original_text)
    if info.code is None:
        return ExtractedField(name="currency", value=None, status="missing"), info
    evidence: list[Evidence] = []
    for layout in layouts:
        for line in layout.lines:
            if (info.symbol and info.symbol in line.text) or (
                info.code and re.search(rf"\b{re.escape(info.code)}\b", line.text, re.IGNORECASE)
            ):
                evidence.append(_evidence(line, None, "document_scan"))
                break
        if evidence:
            break
    flags = ["ambiguous_currency"] if info.ambiguous else []
    return (
        ExtractedField(
            name="currency",
            value=info.code,
            raw_value=info.code,
            status="uncertain" if info.ambiguous else "ok",
            confidence=0.70 if info.ambiguous else 0.94,
            confidence_reasons=[
                "detected_currency_symbol_or_code",
                "multiple_currencies_seen" if info.ambiguous else "single_currency_seen",
            ],
            flags=flags,
            evidence=evidence,
        ),
        info,
    )


def _tax_ids(layouts: list[PageLayout], fmt: NumberFormat) -> list[ExtractedField]:
    results: list[ExtractedField] = []
    seen: set[str] = set()
    for layout, line in all_lines(layouts):
        for pattern in _TAX_ID_PATTERNS:
            match = pattern.compiled.search(line.text)
            if not match:
                continue
            label = match.group(0)
            remainder = _strip_remainder(line.text, match)
            value = _clean_text_value(remainder)
            method = "same_line"
            raw = remainder
            if value is None:
                below = _search_below("document_id", layout, line, fmt)
                if below is not None:
                    raw, value, _ = below
                    method = "below"
            if value is None or value.lower() in seen:
                continue
            seen.add(value.lower())
            confidence, reasons = _confidence(line, pattern.priority, method)
            results.append(
                ExtractedField(
                    name="tax_id",
                    value=value,
                    raw_value=raw or value,
                    status="ok",
                    confidence=confidence,
                    confidence_reasons=reasons,
                    flags=[f"label={label.lower()}"],
                    evidence=[_evidence(line, label, method)],
                )
            )
            break
    return results


def extract_financial_fields(
    layouts: list[PageLayout],
    original_text: str,
) -> tuple[dict[str, ExtractedField], list[ExtractedField], CurrencyInfo]:
    """Extract all financial fields (missing ones are kept as ``missing``)."""

    fmt = _format_from(layouts)
    fields: dict[str, ExtractedField] = {}
    for name in FIELD_NAMES:
        if name == "merchant":
            fields[name] = _merchant(layouts)
            continue
        if name == "currency":
            currency_field, info = _currency_field(original_text, layouts)
            fields[name] = currency_field
            continue
        candidates = _find_candidates(name, layouts, fmt)
        prefer_later = name in {"subtotal", "discount", "tax", "adjustments", "total"}
        chosen = _choose(candidates, prefer_later=prefer_later)
        if chosen is None:
            fields[name] = ExtractedField(name=name, value=None, status="missing")
        elif name == "tax" and len(candidates) > 1:
            # Multiple tax lines: aggregate explicitly, never silently drop one.
            distinct = {(c.raw, c.value) for c in candidates}
            if len(distinct) > 1:
                total = sum(Decimal(c.value or "0") for c in candidates)
                evidence = [c.evidence for c in candidates]
                fields[name] = ExtractedField(
                    name=name,
                    value=format_money(total),
                    raw_value=" + ".join(c.raw for c in candidates),
                    status="uncertain",
                    confidence=min(c.confidence for c in candidates),
                    confidence_reasons=[
                        "aggregated_multiple_tax_lines",
                        *[reason for c in candidates for reason in c.reasons],
                    ],
                    flags=["aggregated_tax_lines"],
                    evidence=evidence,
                )
            else:
                fields[name] = _field_from_candidate(name, chosen)
        else:
            fields[name] = _field_from_candidate(name, chosen)

    # Currency is extracted above; keep the info for the result envelope.
    currency_info = detect_currency(original_text)
    tax_ids = _tax_ids(layouts, fmt)
    return fields, tax_ids, currency_info


def _format_from(layouts: list[PageLayout]) -> NumberFormat:
    from app.services.extraction.numbers import detect_number_format

    text = "\n".join(layout.text for layout in layouts)
    return detect_number_format(text)


def mark_field_review(
    fields: dict[str, ExtractedField],
    *,
    confidence_threshold: float,
    validation_failed: set[str] | None = None,
) -> None:
    """Set ``needs_review`` on fields using confidence, status and validation."""

    failed = validation_failed or set()
    for name, item in fields.items():
        reasons = list(item.flags)
        if item.status != "ok":
            reasons.append(item.status)
        if item.confidence is not None and item.confidence < confidence_threshold:
            reasons.append("low_confidence")
        if name in failed:
            reasons.append("validation_mismatch")
        item.needs_review = bool(reasons) and item.status != "missing"
    for item in fields.values():
        if item.status == "missing" and item.name in CRITICAL_FIELDS:
            item.needs_review = True


__all__ = [
    "CRITICAL_FIELDS",
    "FIELD_NAMES",
    "LABELS",
    "MONEY_FIELDS",
    "extract_financial_fields",
    "mark_field_review",
]
