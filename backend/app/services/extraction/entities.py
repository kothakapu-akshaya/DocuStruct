"""Deterministic entity/NER signals for contextual extraction (E07/E08 / #16 #17).

This is a **rule-based** assistive signal layer, not a trained NER model. It
detects common entity shapes (dates, money, emails, phones, URLs, identifiers,
labelled person/organisation names and organisation suffixes) with regular
expressions and label patterns, and records page/line/bbox evidence plus a
confidence for every hit.

Contract:

- Entity signals are *assistive*: the template engine only consults them when
  label/context extraction found no evidence-backed value, and any value taken
  from an entity signal is flagged (``entity_signal_assist``) and marked for
  review so it can never silently override a labelled value.
- Every signal carries ``source="rule_based"`` so downstream consumers can
  distinguish rule-based detection from learned models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.services.extraction.layout import LayoutLine, PageLayout, all_lines
from app.services.extraction.numbers import (
    detect_number_format,
    format_money,
    money_amounts,
    parse_date,
)
from app.services.extraction.types import Evidence

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<![\w.])(?:\+?\d[\d\s().-]{7,}\d)(?![\w.])")
URL_RE = re.compile(r"https?://\S+|www\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*")
DATE_RE = re.compile(
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{2,4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
)
IDENTIFIER_RE = re.compile(
    r"\b[A-Z][A-Z0-9]{1,11}[-/#][A-Z0-9][-A-Z0-9/]{2,24}\b"
    r"|\b[A-Z0-9]{6,}\b"
)
ORG_SUFFIX_RE = re.compile(
    r"\b[\w&.,' -]+?\s(?:Inc|Incorporated|Ltd|Limited|LLC|L\.L\.C|Corp|Corporation|"
    r"GmbH|plc|Pvt|Private Limited|Co|Company|Group|Enterprises|Solutions|Services)\b",
    re.IGNORECASE,
)
_LABELLED_RE = re.compile(
    r"^\s*(?P<label>Name|Full Name|Patient|Customer|Client|Vendor|Supplier|"
    r"Company|Organization|Organisation|Author|Recipient|From|To|Subject|"
    r"Account Holder|Policy Holder)\s*:\s*(?P<value>.+)$",
    re.IGNORECASE,
)

PERSON_LABELS = {
    "name",
    "full name",
    "patient",
    "author",
    "recipient",
    "customer",
    "client",
    "account holder",
    "policy holder",
}
ORG_LABELS = {
    "company",
    "organization",
    "organisation",
    "vendor",
    "supplier",
    "from",
}

ENTITY_TYPES = (
    "person",
    "organization",
    "date",
    "money",
    "email",
    "phone",
    "url",
    "identifier",
)


@dataclass
class EntitySignal:
    """One rule-detected entity with evidence and confidence."""

    type: str
    text: str
    normalized: str | None = None
    confidence: float | None = None
    evidence: list[Evidence] = field(default_factory=list)
    method: str = "rule_pattern"
    source: str = "rule_based"
    label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "text": self.text,
            "normalized": self.normalized,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "evidence": [item.to_dict() for item in self.evidence],
            "method": self.method,
            "source": self.source,
            "label": self.label,
        }


def _evidence(line: LayoutLine, method: str, label: str | None = None) -> Evidence:
    return Evidence(
        page=line.page,
        line=line.index,
        text=line.text,
        bbox=line.bbox,
        method=method,
        label=label,
        ocr_confidence=line.confidence,
    )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _confidence(line: LayoutLine, base: float) -> float:
    ocr = line.confidence if line.confidence is not None else 0.90
    return round(_clamp(ocr * base), 4)


def _clean(value: str) -> str:
    return " ".join(value.strip(" \t:;|,-–—").split())


def detect_entities(layouts: list[PageLayout]) -> list[EntitySignal]:
    """Detect rule-based entity signals across reconstructed page layouts."""

    fmt = detect_number_format("\n".join(layout.text for layout in layouts))
    signals: list[EntitySignal] = []
    seen: set[tuple[str, str]] = set()

    def add(signal: EntitySignal) -> None:
        key = (signal.type, (signal.normalized or signal.text).lower())
        if key in seen:
            return
        seen.add(key)
        signals.append(signal)

    for _, line in all_lines(layouts):
        text = line.text.strip()
        if not text:
            continue

        labelled = _LABELLED_RE.match(text)
        if labelled:
            value = _clean(labelled.group("value"))
            label = labelled.group("label")
            low = label.lower()
            if value:
                if low in PERSON_LABELS:
                    add(
                        EntitySignal(
                            type="person",
                            text=value,
                            normalized=value,
                            confidence=_confidence(line, 0.90),
                            evidence=[_evidence(line, "labelled_entity", label)],
                            method="labelled_entity",
                            label=label,
                        )
                    )
                elif low in ORG_LABELS:
                    add(
                        EntitySignal(
                            type="organization",
                            text=value,
                            normalized=value,
                            confidence=_confidence(line, 0.90),
                            evidence=[_evidence(line, "labelled_entity", label)],
                            method="labelled_entity",
                            label=label,
                        )
                    )

        for match in EMAIL_RE.finditer(text):
            email = match.group(0)
            add(
                EntitySignal(
                    type="email",
                    text=email,
                    normalized=email.lower(),
                    confidence=_confidence(line, 0.95),
                    evidence=[_evidence(line, "email_pattern")],
                    method="regex_pattern",
                )
            )

        for match in URL_RE.finditer(text):
            url = match.group(0)
            add(
                EntitySignal(
                    type="url",
                    text=url,
                    normalized=url.lower(),
                    confidence=_confidence(line, 0.95),
                    evidence=[_evidence(line, "url_pattern")],
                    method="regex_pattern",
                )
            )

        date_spans = [m.span() for m in DATE_RE.finditer(text)]
        for match in DATE_RE.finditer(text):
            raw = match.group(0)
            iso, ambiguous = parse_date(raw)
            if iso is None and ambiguous:
                continue
            add(
                EntitySignal(
                    type="date",
                    text=raw,
                    normalized=iso,
                    confidence=_confidence(line, 0.88 if iso else 0.70),
                    evidence=[_evidence(line, "date_pattern")],
                    method="regex_pattern",
                )
            )

        for amount in money_amounts(text, fmt):
            if amount.value is None:
                continue
            if any(
                amount.start < end and amount.end > start for start, end in date_spans
            ):
                continue
            # Only money-shaped tokens become signals: a bare integer that is
            # part of an identifier (e.g. "N-9") is not evidence of money.
            if not re.search(r"[.,]|[$€£₹]|\d{3,}", amount.raw):
                continue
            add(
                EntitySignal(
                    type="money",
                    text=amount.raw,
                    normalized=format_money(amount.value),
                    confidence=_confidence(line, 0.86 if not amount.ambiguous else 0.70),
                    evidence=[_evidence(line, "money_pattern")],
                    method="regex_pattern",
                )
            )

        for match in PHONE_RE.finditer(text):
            phone = match.group(0)
            if any(match.start() < end and match.end() > start for start, end in date_spans):
                continue
            digits = re.sub(r"\D", "", phone)
            if len(digits) < 8 or len(digits) > 15:
                continue
            add(
                EntitySignal(
                    type="phone",
                    text=phone.strip(),
                    normalized=digits,
                    confidence=_confidence(line, 0.85),
                    evidence=[_evidence(line, "phone_pattern")],
                    method="regex_pattern",
                )
            )

        if not _LABELLED_RE.match(text):
            org_match = ORG_SUFFIX_RE.search(text)
            if org_match and len(_clean(org_match.group(0))) >= 4:
                org = _clean(org_match.group(0))
                add(
                    EntitySignal(
                        type="organization",
                        text=org,
                        normalized=org,
                        confidence=_confidence(line, 0.72),
                        evidence=[_evidence(line, "organization_suffix")],
                        method="suffix_heuristic",
                    )
                )

        for match in IDENTIFIER_RE.finditer(text):
            ident = match.group(0)
            if not re.search(r"\d", ident) or not re.search(r"[A-Za-z]", ident):
                continue
            if any(match.start() < end and match.end() > start for start, end in date_spans):
                continue
            add(
                EntitySignal(
                    type="identifier",
                    text=ident,
                    normalized=ident.upper(),
                    confidence=_confidence(line, 0.75),
                    evidence=[_evidence(line, "identifier_pattern")],
                    method="regex_pattern",
                )
            )

    return signals


def entity_hint_for(key: str, label: str | None) -> str | None:
    """Map a field key/label to the entity type it most plausibly wants.

    Returns ``None`` when no confident mapping exists; callers must not guess
    beyond this table.
    """

    haystack = f"{key} {label or ''}".lower()
    if "date" in haystack or haystack.strip().endswith("on"):
        return "date"
    if "email" in haystack or "mail" in haystack:
        return "email"
    if "phone" in haystack or "mobile" in haystack or "telephone" in haystack:
        return "phone"
    if "url" in haystack or "website" in haystack or "web" in haystack:
        return "url"
    if "amount" in haystack or "price" in haystack or "total" in haystack or "fee" in haystack:
        return "money"
    if any(word in haystack for word in ("id", "number", "reference", "ref", "code")):
        return "identifier"
    if any(
        word in haystack
        for word in ("company", "organization", "organisation", "vendor", "supplier", "merchant")
    ):
        return "organization"
    if any(word in haystack for word in ("name", "person", "patient", "customer", "client")):
        return "person"
    return None


def select_entity_signal(
    entities: list[EntitySignal], entity_type: str
) -> EntitySignal | None:
    """Return the strongest signal of one type, or ``None``."""

    candidates = [item for item in entities if item.type == entity_type]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda item: (
            item.confidence if item.confidence is not None else 0.0,
            len(item.text),
        ),
    )


__all__ = [
    "ENTITY_TYPES",
    "EntitySignal",
    "detect_entities",
    "entity_hint_for",
    "select_entity_signal",
]
