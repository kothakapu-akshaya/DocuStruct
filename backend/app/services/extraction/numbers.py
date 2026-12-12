"""Conservative number, money, currency and date parsing.

Financial documents mix locales (``1,234.56`` vs ``1.234,56``) and OCR often
confuses digits and separators.  Parsing here is deliberately explicit: an
ambiguous token is still parsed with a documented rule but is marked, and no
value is ever silently corrected or invented.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

_NUMBER_RE = re.compile(r"[-+]?\(?\d(?:[\d.,]*\d)?\)?")
_CURRENCY_SYMBOLS = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "₹": "INR",
    "¥": "JPY",
}
_CURRENCY_CODES = ("USD", "EUR", "GBP", "INR", "JPY", "CAD", "AUD", "CHF")
_CURRENCY_CODE_RE = re.compile(
    r"\b(" + "|".join(_CURRENCY_CODES) + r")\b", re.IGNORECASE
)
_PARENS_RE = re.compile(r"\([^)]*\)")


@dataclass(frozen=True)
class NumberFormat:
    """Document-level decimal/thousands separators detected from samples."""

    decimal_separator: str | None = None
    thousands_separator: str | None = None
    ambiguous: bool = False


@dataclass(frozen=True)
class ParsedAmount:
    """One numeric token found in text."""

    raw: str
    value: Decimal | None
    start: int
    end: int
    ambiguous: bool = False
    is_percent: bool = False
    currency: str | None = None


@dataclass(frozen=True)
class CurrencyInfo:
    code: str | None
    symbol: str | None
    ambiguous: bool
    variants: tuple[str, ...]


def _strip_wrapping(raw: str) -> tuple[str, bool]:
    text = raw.strip()
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    if text.startswith("-"):
        negative = True
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()
    return text, negative


def _separator_rule(text: str, fmt: NumberFormat | None) -> tuple[str | None, str | None, bool]:
    """Return ``(decimal, thousands, ambiguous)`` for one cleaned number."""

    has_comma = "," in text
    has_dot = "." in text
    if has_comma and has_dot:
        if text.rfind(",") > text.rfind("."):
            return ",", ".", False
        return ".", ",", False
    if fmt is not None and fmt.decimal_separator and fmt.decimal_separator in text:
        return (
            fmt.decimal_separator,
            fmt.thousands_separator,
            fmt.ambiguous,
        )
    if has_comma:
        groups = text.split(",")
        if len(groups) > 2:
            return None, ",", False
        tail = groups[-1]
        if len(tail) in (1, 2):
            # ``12,5`` / ``12,50`` are decimal commas in many locales.
            return ",", None, len(tail) == 1 and len(groups[0]) > 3
        return None, ",", False
    if has_dot:
        groups = text.split(".")
        if len(groups) > 2:
            # ``1.234.567`` is unambiguously thousands-grouped.
            return None, ".", False
        if len(groups[-1]) == 3 and len(groups[0]) > 3:
            return ".", None, True
        return ".", None, False
    return None, None, False


def parse_decimal(raw: str, fmt: NumberFormat | None = None) -> Decimal | None:
    """Parse one number, returning ``None`` when it is not well formed."""

    if not raw or not isinstance(raw, str):
        return None
    text, negative = _strip_wrapping(raw)
    text = text.replace("\u00a0", "").replace(" ", "")
    text = re.sub(r"[$€£₹¥]", "", text)
    text = re.sub(
        r"(?i)\b(?:USD|EUR|GBP|INR|JPY|CAD|AUD|CHF)\b", "", text
    )
    if not re.fullmatch(r"[\d.,]+", text):
        return None
    decimal, thousands, _ = _separator_rule(text, fmt)
    if decimal is not None:
        text = text.replace(thousands, "") if thousands else text
        if text.count(decimal) != 1:
            return None
        text = text.replace(decimal, ".")
    else:
        if thousands:
            groups = text.split(thousands)
            if any(len(group) != 3 for group in groups[1:]):
                return None
            text = "".join(groups)
        if text.count(".") > 1:
            return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return -value if negative else value


def detect_number_format(text: str) -> NumberFormat:
    """Infer the dominant locale from numeric samples in a document."""

    decimal_commas = 0
    thousand_commas = 0
    decimal_dots = 0
    for match in _NUMBER_RE.finditer(text or ""):
        token = match.group(0)
        if "," in token and "." in token:
            if token.rfind(",") > token.rfind("."):
                decimal_commas += 1
            else:
                decimal_dots += 1
        elif "," in token:
            tail = token.rsplit(",", 1)[-1]
            if len(tail) in (1, 2):
                decimal_commas += 1
            elif len(tail) == 3:
                thousand_commas += 1
        elif "." in token:
            decimal_dots += 1
    comma_votes = decimal_commas
    dot_votes = decimal_dots + thousand_commas
    if comma_votes and dot_votes:
        if comma_votes == dot_votes:
            return NumberFormat(",", ".", True)
        return NumberFormat(",", ".", False) if comma_votes > dot_votes else NumberFormat(".", ",", False)
    if comma_votes:
        return NumberFormat(",", ".", False)
    if dot_votes:
        return NumberFormat(".", ",", False)
    return NumberFormat()


def extract_amounts(
    text: str,
    fmt: NumberFormat | None = None,
    *,
    include_percent: bool = False,
) -> list[ParsedAmount]:
    """Find numeric tokens in text with positions and parsed values."""

    if not text:
        return []
    results: list[ParsedAmount] = []
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(0)
        end = match.end()
        while end < len(text) and text[end] == "%":
            break
        is_percent = end < len(text) and text[end] == "%"
        if is_percent and not include_percent:
            continue
        value = parse_decimal(raw, fmt)
        _, _, ambiguous = _separator_rule(_strip_wrapping(raw)[0].replace(" ", ""), fmt)
        results.append(
            ParsedAmount(
                raw=raw,
                value=value,
                start=match.start(),
                end=end,
                ambiguous=ambiguous or (fmt.ambiguous if fmt else False),
                is_percent=is_percent,
            )
        )
    return results


def money_amounts(text: str, fmt: NumberFormat | None = None) -> list[ParsedAmount]:
    """Return non-percentage amounts, ignoring parenthesised annotations.

    Parentheses frequently carry rates such as ``Tax (10.0%)``; only the
    actual amount outside parentheses is a monetary value.
    """

    cleaned = _PARENS_RE.sub(" ", text or "")
    return extract_amounts(cleaned, fmt)


def detect_currency(text: str) -> CurrencyInfo:
    """Detect a single currency symbol/code from the document text."""

    counts: dict[str, int] = {}
    symbols: dict[str, str] = {}
    for symbol, code in _CURRENCY_SYMBOLS.items():
        count = (text or "").count(symbol)
        if count:
            counts[code] = counts.get(code, 0) + count
            symbols[code] = symbol
    for match in _CURRENCY_CODE_RE.finditer(text or ""):
        code = match.group(1).upper()
        counts[code] = counts.get(code, 0) + 1
    variants = tuple(sorted(counts))
    if not variants:
        return CurrencyInfo(None, None, False, ())
    if len(variants) == 1:
        code = variants[0]
        return CurrencyInfo(code, symbols.get(code), False, variants)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    dominant = ranked[0][0]
    return CurrencyInfo(dominant, symbols.get(dominant), True, variants)


_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_DATE_YMD_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$")
_DATE_DMY_RE = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$")
_DATE_TEXT_RE = re.compile(
    r"^(\d{1,2})\s+([A-Za-z]{3,9})\.?,?\s+(\d{2,4})$"
)
_DATE_TEXT_REV_RE = re.compile(
    r"^([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})$"
)


def _valid(year: int, month: int, day: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def parse_date(raw: str) -> tuple[str | None, bool]:
    """Return ``(iso_date, ambiguous)`` for a recognised date expression.

    ``ambiguous`` is true for ``03/04/2026``-style values where month and day
    could be transposed.  The raw text is always preserved on the field.
    """

    text = " ".join((raw or "").strip().split())
    if not text:
        return None, False
    match = _DATE_YMD_RE.match(text)
    if match:
        year, month, day = (int(value) for value in match.groups())
        return (f"{year:04d}-{month:02d}-{day:02d}", False) if _valid(year, month, day) else (None, False)
    match = _DATE_DMY_RE.match(text)
    if match:
        first, second, year = (int(value) for value in match.groups())
        year = year + 2000 if year < 100 else year
        ambiguous = first <= 12 and second <= 12 and first != second
        if first > 12 and second <= 12:
            day, month = first, second
        elif second > 12 and first <= 12:
            month, day = first, second
        else:
            month, day = first, second
        return (f"{year:04d}-{month:02d}-{day:02d}", ambiguous) if _valid(year, month, day) else (None, False)
    match = _DATE_TEXT_RE.match(text)
    if match:
        day = int(match.group(1))
        month = _MONTHS.get(match.group(2).lower()[:4].rstrip("."))
        year = int(match.group(3))
        year = year + 2000 if year < 100 else year
        if month and _valid(year, month, day):
            return f"{year:04d}-{month:02d}-{day:02d}", False
    match = _DATE_TEXT_REV_RE.match(text)
    if match:
        month = _MONTHS.get(match.group(1).lower()[:4].rstrip("."))
        day = int(match.group(2))
        year = int(match.group(3))
        if month and _valid(year, month, day):
            return f"{year:04d}-{month:02d}-{day:02d}", False
    return None, False


def format_money(value: Decimal) -> str:
    """Format a Decimal as a plain two-decimal money string."""

    return str(value.quantize(Decimal("0.01")))


__all__ = [
    "CurrencyInfo",
    "NumberFormat",
    "ParsedAmount",
    "detect_currency",
    "detect_number_format",
    "extract_amounts",
    "format_money",
    "money_amounts",
    "parse_date",
    "parse_decimal",
]
