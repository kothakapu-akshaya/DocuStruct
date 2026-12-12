"""Line-item table reconstruction tests."""

from __future__ import annotations

from decimal import Decimal

from app.services.extraction import extract_document
from tests.helpers import ocr_from_lines


def extract(lines, category="invoice", route="financial_extraction"):
    ocr = ocr_from_lines(lines)
    return extract_document(
        [(0, ocr)], category=category, route=route, original_text=ocr.text
    )


def test_line_items_are_reconstructed_with_columns() -> None:
    result = extract(
        [
            "ACME SUPPLIES",
            "Invoice No: INV-1",
            "Date: 2026-12-01",
            "Description        Qty   Unit Price   Amount",
            "Printer paper        2       12.50      25.00",
            "Blue pens           10        1.20      12.00",
            "Subtotal: 37.00",
            "Tax: 3.70",
            "Total Due: 40.70",
        ]
    )
    items = result.line_items
    assert len(items) == 2
    assert items[0].description == "Printer paper"
    assert items[0].quantity == Decimal("2")
    assert items[0].unit_price == Decimal("12.50")
    assert items[0].amount == Decimal("25.00")
    assert items[1].description == "Blue pens"
    assert items[1].amount == Decimal("12.00")
    assert items[0].evidence[0].method == "table_row"


def test_continuation_lines_attach_to_previous_item() -> None:
    result = extract(
        [
            "SHOP",
            "Receipt No: TX-1",
            "Date: 2026-12-01",
            "Item            Qty    Price    Amount",
            "Premium coffee    1     8.00      8.00",
            "  extra shot",
            "Subtotal: 8.00",
            "Total Paid: 8.00",
        ],
        category="receipt",
    )
    assert len(result.line_items) == 1
    assert "extra shot" in (result.line_items[0].description or "")


def test_line_math_mismatch_is_flagged_not_corrected() -> None:
    result = extract(
        [
            "SHOP",
            "Receipt No: TX-1",
            "Date: 2026-12-01",
            "Item          Qty    Price    Amount",
            "Odd item        3     2.00      9.00",
            "Subtotal: 9.00",
            "Total Paid: 9.00",
        ],
        category="receipt",
    )
    item = result.line_items[0]
    assert item.quantity == Decimal("3")
    assert item.unit_price == Decimal("2.00")
    assert item.amount == Decimal("9.00")
    assert "line_math_mismatch" in item.flags
    assert item.needs_review is True
    check = next(
        check for check in result.validation.checks if check.name == "line_item_math_1"
    )
    assert check.status == "mismatch"
    assert check.actual == "9.00"


def test_table_does_not_include_totals_rows() -> None:
    result = extract(
        [
            "ACME",
            "Invoice No: INV-1",
            "Date: 2026-12-01",
            "Item        Qty    Price    Amount",
            "Widget        1     5.00      5.00",
            "Subtotal: 5.00",
            "Tax: 0.50",
            "Total Due: 5.50",
        ]
    )
    assert len(result.line_items) == 1
    assert result.line_items[0].description == "Widget"


def test_receipt_two_column_variant() -> None:
    result = extract(
        [
            "CAFE",
            "Receipt No: TX-3",
            "Date: 2026-12-01",
            "Item               Qty      Price      Amount",
            "Flat white           1       3.50       3.50",
            "Blueberry muffin     2       2.25       4.50",
            "Subtotal: 8.00",
            "TOTAL PAID: 8.00",
        ],
        category="receipt",
    )
    assert len(result.line_items) == 2
    assert result.line_items[1].quantity == Decimal("2")
    assert result.line_items[1].amount == Decimal("4.50")


def test_item_without_arithmetic_is_kept_and_flagged() -> None:
    result = extract(
        [
            "ACME",
            "Invoice No: INV-1",
            "Date: 2026-12-01",
            "Description       Qty    Price    Amount",
            "Consulting hours    4",
            "Subtotal: 100.00",
            "Total Due: 100.00",
        ]
    )
    item = result.line_items[0]
    assert item.description == "Consulting hours"
    assert item.quantity == Decimal("4")
    assert item.unit_price is None
    assert item.amount is None
    assert "missing_amount" in item.flags or item.needs_review
