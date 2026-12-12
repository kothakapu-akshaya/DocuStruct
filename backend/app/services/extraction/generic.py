"""Generic extraction fallback for non-financial documents.

No financial schema is enforced.  The output is a safe, evidence-backed set of
key/value pairs, dates, amounts, contacts and text blocks.
"""

from __future__ import annotations

import re
from typing import Any

from app.services.extraction.layout import LayoutLine, PageLayout, all_lines, median_line_height
from app.services.extraction.numbers import (
    detect_number_format,
    format_money,
    money_amounts,
    parse_date,
)
from app.services.extraction.types import Evidence

_KV_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9 /&().'#-]{1,40})\s*[:=]\s*(.+)$"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<![\w.])(?:\+?\d[\d\s().-]{7,}\d)(?![\w.])")
_URL_RE = re.compile(r"https?://\S+|www\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*")
_DATE_RE = re.compile(
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{2,4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
)


def _evidence(line: LayoutLine, method: str) -> Evidence:
    return Evidence(
        page=line.page,
        line=line.index,
        text=line.text,
        bbox=line.bbox,
        method=method,
        label=None,
        ocr_confidence=line.confidence,
    )


def extract_generic(layouts: list[PageLayout]) -> dict[str, Any]:
    text = "\n".join(layout.text for layout in layouts)
    fmt = detect_number_format(text)
    key_values: list[dict[str, Any]] = []
    dates: list[dict[str, Any]] = []
    amounts: list[dict[str, Any]] = []
    emails: list[dict[str, Any]] = []
    phones: list[dict[str, Any]] = []
    urls: list[dict[str, Any]] = []
    seen: dict[str, set[str]] = {
        "key_values": set(),
        "dates": set(),
        "amounts": set(),
        "emails": set(),
        "phones": set(),
        "urls": set(),
    }

    for _, line in all_lines(layouts):
        text_line = line.text.strip()
        if not text_line:
            continue
        confidence = line.confidence
        match = _KV_RE.match(text_line)
        if match:
            label = match.group(1).strip()
            value = match.group(2).strip()
            key = f"{label.lower()}={value.lower()}"
            if value and key not in seen["key_values"]:
                seen["key_values"].add(key)
                key_values.append(
                    {
                        "label": label,
                        "value": value,
                        "confidence": round(confidence, 4) if confidence is not None else None,
                        "evidence": _evidence(line, "key_value_regex").to_dict(),
                    }
                )
        date_spans = [date_match.span() for date_match in _DATE_RE.finditer(text_line)]
        for date_match in _DATE_RE.finditer(text_line):
            raw = date_match.group(0)
            iso, ambiguous = parse_date(raw)
            key = f"{raw.lower()}|{iso}"
            if key in seen["dates"]:
                continue
            seen["dates"].add(key)
            dates.append(
                {
                    "value": raw,
                    "normalized": iso,
                    "ambiguous": ambiguous,
                    "confidence": round(confidence, 4) if confidence is not None else None,
                    "evidence": _evidence(line, "date_regex").to_dict(),
                }
            )
        for amount in money_amounts(text_line, fmt):
            if amount.value is None:
                continue
            if any(
                amount.start < end and amount.end > start for start, end in date_spans
            ):
                continue
            raw_digits = re.sub(r"[^\d]", "", amount.raw)
            if (
                "," not in amount.raw
                and "." not in amount.raw
                and len(raw_digits) == 4
                and 1900 <= int(raw_digits) <= 2100
            ):
                continue
            key = format_money(amount.value)
            if key in seen["amounts"]:
                continue
            seen["amounts"].add(key)
            amounts.append(
                {
                    "value": format_money(amount.value),
                    "raw": amount.raw,
                    "ambiguous": amount.ambiguous,
                    "confidence": round(confidence, 4) if confidence is not None else None,
                    "evidence": _evidence(line, "amount_regex").to_dict(),
                }
            )
        for email in _EMAIL_RE.findall(text_line):
            if email.lower() not in seen["emails"]:
                seen["emails"].add(email.lower())
                emails.append(
                    {
                        "value": email,
                        "confidence": round(confidence, 4) if confidence is not None else None,
                        "evidence": _evidence(line, "email_regex").to_dict(),
                    }
                )
        for phone_match in _PHONE_RE.finditer(text_line):
            phone = phone_match.group(0)
            if any(
                phone_match.start() < end and phone_match.end() > start
                for start, end in date_spans
            ):
                continue
            digits = re.sub(r"\D", "", phone)
            if len(digits) < 8 or len(digits) > 15 or digits in seen["phones"]:
                continue
            seen["phones"].add(digits)
            phones.append(
                {
                    "value": phone.strip(),
                    "confidence": round(confidence, 4) if confidence is not None else None,
                    "evidence": _evidence(line, "phone_regex").to_dict(),
                }
            )
        for url in _URL_RE.findall(text_line):
            if url.lower() not in seen["urls"]:
                seen["urls"].add(url.lower())
                urls.append(
                    {
                        "value": url,
                        "confidence": round(confidence, 4) if confidence is not None else None,
                        "evidence": _evidence(line, "url_regex").to_dict(),
                    }
                )

    blocks: list[str] = []
    current: list[str] = []
    previous: LayoutLine | None = None
    for layout in sorted(layouts, key=lambda item: item.index):
        height = median_line_height(layout)
        for line in layout.lines:
            if previous is not None and (
                previous.page != line.page
                or line.bbox.y0 - previous.bbox.y1 > height * 1.7
            ):
                if current:
                    blocks.append(" ".join(current))
                current = []
            current.append(line.text.strip())
            previous = line
    if current:
        blocks.append(" ".join(current))

    return {
        "key_values": key_values,
        "dates": dates,
        "amounts": amounts,
        "emails": emails,
        "phones": phones,
        "urls": urls,
        "text_blocks": blocks,
        "line_count": sum(len(layout.lines) for layout in layouts),
    }


__all__ = ["extract_generic"]
