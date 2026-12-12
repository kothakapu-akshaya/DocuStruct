"""Financial line-item table reconstruction.

Rows are assembled from geometry: a detected column header supplies column
positions, each row is split into description and numeric columns, and
continuation lines are attached to the previous item.  ``quantity × unit
price`` is evaluated to sanity-check the column assignment, but a mismatch is
only flagged — values are never rewritten.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dataclass_field
from decimal import Decimal
from statistics import mean

from app.services.extraction.layout import (
    LayoutLine,
    PageLayout,
    Word,
    is_table_header,
    median_line_height,
)
from app.services.extraction.numbers import NumberFormat, parse_decimal, parse_date
from app.services.extraction.types import Evidence, LineItem

_DESCRIPTION_WORDS = {
    "description",
    "item",
    "items",
    "service",
    "product",
    "particulars",
    "charge",
    "goods",
}
_QTY_WORDS = {
    "qty",
    "quantity",
    "units",
    "hours",
    "hrs",
    "seats",
    "consumption",
    "usage",
    "count",
}
_UNIT_WORDS = {"price", "rate", "cost", "tariff", "net"}
_AMOUNT_WORDS = {"amount", "total", "value", "charge"}
_STOP_RE = re.compile(
    r"^(?:sub\s*total|net\s+(?:total|amount)|grand\s+total|tax|vat|gst|"
    r"discount|total|amount\s+due|balance|current\s+charges|adjustments?|"
    r"payment|tendered|change)\b",
    re.IGNORECASE,
)
_FOOTER_RE = re.compile(
    r"^(?:thank|www\.|https?://|please|return|keep|order\s+number|pump|"
    r"store\s+\d|vehicle|exit\s+ticket|items?\s*:|authorised|authorized|"
    r"remit|bank\s+transfer|pay\s+online|payment\s+terms|late\s+payment|"
    r"this\s+is\s+not|auto-renew|meter\s+reading|next\s+reading|your\s+plan|"
    r"use\s+the\s+payment|quote\s+reference|cancel\s+before)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Column:
    name: str
    x0: float
    x1: float
    center: float


@dataclass
class _Row:
    description: str | None
    quantity: Decimal | None
    unit_price: Decimal | None
    amount: Decimal | None
    confidence: float | None
    evidence: Evidence
    flags: list[str] = dataclass_field(default_factory=list)
    assignment: str = "header"


def _norm(text: str) -> str:
    return text.strip(".:;,").lower()


def _columns_from_header(line: LayoutLine) -> dict[str, Column]:
    words = list(line.words)
    consumed: set[int] = set()
    spans: dict[str, tuple[int, int]] = {}

    for index in range(len(words) - 1):
        left = _norm(words[index].text)
        right = _norm(words[index + 1].text)
        if left == "unit" and right in {"price", "cost", "charge"}:
            spans.setdefault("unit", (index, index + 1))
            consumed.update({index, index + 1})
        elif left == "line" and right == "total":
            spans.setdefault("amount", (index, index + 1))
            consumed.update({index, index + 1})

    for index, word in enumerate(words):
        if index in consumed:
            continue
        token = _norm(word.text)
        if token in _DESCRIPTION_WORDS:
            spans.setdefault("description", (index, index))
        elif token in _QTY_WORDS or token == "unit":
            spans.setdefault("qty", (index, index))
        elif token in _UNIT_WORDS:
            spans.setdefault("unit", (index, index))
        elif token in _AMOUNT_WORDS:
            spans.setdefault("amount", (index, index))

    columns: dict[str, Column] = {}
    for name, (start, end) in spans.items():
        group = words[start : end + 1]
        x0 = min(word.bbox.x0 for word in group)
        x1 = max(word.bbox.x1 for word in group)
        columns[name] = Column(name=name, x0=x0, x1=x1, center=(x0 + x1) / 2.0)
    return columns


def _valid_header(columns: dict[str, Column]) -> bool:
    numeric = sum(1 for name in ("qty", "unit", "amount") if name in columns)
    return "description" in columns and numeric >= 2


def _find_header(layout: PageLayout) -> tuple[int, dict[str, Column]] | None:
    for index, line in enumerate(layout.lines):
        if not is_table_header(line.text):
            continue
        columns = _columns_from_header(line)
        if _valid_header(columns):
            return index, columns
    return None


def _numeric_words(line: LayoutLine, columns: dict[str, Column]) -> tuple[list[Word], str]:
    starting = min(
        (columns[name].x0 for name in ("qty", "unit", "amount") if name in columns),
        default=line.bbox.x0,
    )
    tolerance = max(6.0, median_line_height(PageLayout(line.page, [line], line.bbox.x1, line.bbox.y1)) * 0.35)
    description_words: list[str] = []
    numbers: list[Word] = []
    for word in line.words:
        if word.bbox.x1 <= starting + tolerance:
            description_words.append(word.text)
            continue
        if "%" in word.text:
            continue
        if parse_decimal(word.text) is not None:
            numbers.append(word)
        elif word.bbox.x0 < starting + tolerance * 2:
            description_words.append(word.text)
    return numbers, " ".join(description_words).strip()


def _numeric_words_without_header(line: LayoutLine) -> tuple[list[Word], str]:
    numeric = [
        word
        for word in line.words
        if "%" not in word.text and parse_decimal(word.text) is not None
    ]
    if not numeric:
        return [], line.text.strip()
    if len(numeric) > 3:
        numeric = numeric[-3:]
    first = numeric[0]
    description = " ".join(word.text for word in line.words if word.bbox.x1 <= first.bbox.x0).strip()
    if not description:
        description = " ".join(
            word.text for word in line.words if word not in numeric
        ).strip()
    return numeric, description


def _assign_columns(
    numbers: list[Word],
    columns: dict[str, Column],
    fmt: NumberFormat,
) -> tuple[dict[str, Decimal], str]:
    numeric_columns = sorted(
        (columns[name] for name in ("qty", "unit", "amount") if name in columns),
        key=lambda column: column.center,
    )
    values: dict[str, Decimal] = {}
    if not numbers:
        return values, "header"
    if len(numbers) >= len(numeric_columns):
        for column, word in zip(numeric_columns, numbers):
            value = parse_decimal(word.text, fmt)
            if value is not None:
                values[column.name] = value
        return values, "header_sequential"

    remaining = list(numeric_columns)
    for word in numbers:
        center = (word.bbox.x0 + word.bbox.x1) / 2.0
        if not remaining:
            break
        best = min(remaining, key=lambda column: abs(column.center - center))
        value = parse_decimal(word.text, fmt)
        if value is not None:
            values[best.name] = value
        remaining.remove(best)
    return values, "header_nearest"


def _math_matches(quantity: Decimal | None, unit: Decimal | None, amount: Decimal | None) -> bool:
    if quantity is None or unit is None or amount is None:
        return True
    difference = abs(quantity * unit - amount)
    return difference <= Decimal("0.02") + abs(quantity) * Decimal("0.005")


def _parse_row(
    line: LayoutLine,
    columns: dict[str, Column] | None,
    fmt: NumberFormat,
) -> _Row:
    if columns is None:
        numbers, description = _numeric_words_without_header(line)
        values: dict[str, Decimal] = {}
        if len(numbers) >= 3:
            values["qty"] = parse_decimal(numbers[-3].text, fmt)
            values["unit"] = parse_decimal(numbers[-2].text, fmt)
            values["amount"] = parse_decimal(numbers[-1].text, fmt)
        elif len(numbers) == 2:
            values["unit"] = parse_decimal(numbers[-2].text, fmt)
            values["amount"] = parse_decimal(numbers[-1].text, fmt)
        elif len(numbers) == 1:
            values["amount"] = parse_decimal(numbers[-1].text, fmt)
        assignment = "positional"
        confidence = line.confidence
    else:
        numbers, description = _numeric_words(line, columns)
        values, assignment = _assign_columns(numbers, columns, fmt)
        confidence = line.confidence

    flags: list[str] = []
    quantity = values.get("qty")
    unit = values.get("unit")
    amount = values.get("amount")
    if quantity is not None and quantity != quantity.to_integral_value():
        flags.append("non_integer_quantity")
    if amount is None and numbers:
        if "qty" not in values and "unit" not in values:
            # A single unassigned number is more likely an amount when no
            # numeric column received it.
            amount = parse_decimal(numbers[-1].text, fmt)
            flags.append("assumed_amount_column")
    if not _math_matches(quantity, unit, amount):
        flags.append("line_math_mismatch")
        if len(numbers) >= 3:
            # Try the straightforward left-to-right assignment and keep it only
            # if it agrees with the arithmetic; the original values are flagged.
            alternative = {
                "qty": parse_decimal(numbers[0].text, fmt),
                "unit": parse_decimal(numbers[1].text, fmt),
                "amount": parse_decimal(numbers[2].text, fmt),
            }
            if _math_matches(
                alternative["qty"], alternative["unit"], alternative["amount"]
            ):
                quantity = alternative["qty"]
                unit = alternative["unit"]
                amount = alternative["amount"]
                assignment = "reassigned_by_math"
                flags.append("reassigned_columns")
                flags = [flag for flag in flags if flag != "line_math_mismatch"]
                if not _math_matches(quantity, unit, amount):
                    flags.append("line_math_mismatch")

    if description:
        description = re.sub(r"\s{2,}", " ", description).strip(" .;:")
    evidence = Evidence(
        page=line.page,
        line=line.index,
        text=line.text,
        bbox=line.bbox,
        method="table_row",
        label=None,
        ocr_confidence=line.confidence,
    )
    return _Row(
        description=description or None,
        quantity=quantity,
        unit_price=unit,
        amount=amount,
        confidence=confidence,
        evidence=evidence,
        flags=flags,
        assignment=assignment,
    )


def extract_line_items(
    layouts: list[PageLayout],
    fmt: NumberFormat,
    *,
    max_items: int = 500,
) -> list[LineItem]:
    items: list[LineItem] = []
    for layout in sorted(layouts, key=lambda item: item.index):
        header = _find_header(layout)
        if header is None:
            continue
        header_index, columns = header
        previous: LineItem | None = None
        for line in layout.lines[header_index + 1 :]:
            text = line.text.strip()
            if not text:
                continue
            if is_table_header(text):
                continue
            if _STOP_RE.match(text) or _FOOTER_RE.match(text):
                break
            if _STOP_RE.search(text) and re.search(r"\d", text):
                break
            row = _parse_row(line, columns, fmt)
            if (
                row.quantity is None
                and row.unit_price is None
                and row.amount is None
            ):
                if previous is not None and text:
                    previous.description = (
                        (previous.description + " " + text).strip()
                        if previous.description
                        else text
                    )
                    previous.evidence = [
                        *previous.evidence,
                        Evidence(
                            page=line.page,
                            line=line.index,
                            text=line.text,
                            bbox=line.bbox,
                            method="table_continuation",
                            label=None,
                            ocr_confidence=line.confidence,
                        ),
                    ]
                continue
            if (
                row.description is None
                and row.amount is None
                and previous is not None
            ):
                continue
            item = LineItem(
                index=len(items),
                description=row.description,
                quantity=row.quantity,
                unit_price=row.unit_price,
                amount=row.amount,
                confidence=row.confidence,
                flags=list(row.flags),
                evidence=[row.evidence],
                column_assignment=row.assignment,
            )
            items.append(item)
            previous = item
            if len(items) >= max_items:
                return items
    return items


def mark_line_item_review(items: list[LineItem], *, confidence_threshold: float) -> None:
    for item in items:
        reasons = list(item.flags)
        if item.amount is None:
            reasons.append("missing_amount")
        if item.description is None:
            reasons.append("missing_description")
        if item.confidence is not None and item.confidence < confidence_threshold:
            reasons.append("low_confidence")
        item.needs_review = bool(reasons)


__all__ = [
    "Column",
    "extract_line_items",
    "mark_line_item_review",
]
