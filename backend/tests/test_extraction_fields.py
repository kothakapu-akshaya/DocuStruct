"""Layout-aware financial field extraction tests."""

from __future__ import annotations

from app.services.extraction import extract_document
from tests.helpers import ocr_from_lines


def extract(lines, category="invoice", route="financial_extraction", confidence=0.96):
    ocr = ocr_from_lines(lines, confidence=confidence)
    return extract_document(
        [(0, ocr)], category=category, route=route, original_text=ocr.text
    )


def test_same_line_label_value_association() -> None:
    result = extract(
        [
            "ACME SUPPLIES",
            "Invoice No: INV-2026-0042",
            "Invoice Date: 2026-12-01",
            "Bill To: Blue Oak Ltd",
            "Subtotal: 37.00",
            "Tax (10.0%): 3.70",
            "Total Due: 40.70",
        ]
    )
    fields = result.fields
    assert fields["merchant"].value == "ACME SUPPLIES"
    assert fields["document_id"].value == "INV-2026-0042"
    assert fields["document_date"].value == "2026-12-01"
    assert fields["customer"].value == "Blue Oak Ltd"
    assert fields["subtotal"].value == "37.00"
    assert fields["tax"].value == "3.70"
    assert fields["total"].value == "40.70"
    assert fields["total"].evidence[0].method == "same_line"
    assert fields["total"].evidence[0].text == "Total Due: 40.70"


def test_below_line_association_for_customer() -> None:
    result = extract(
        [
            "ACME SUPPLIES",
            "Invoice No: INV-1",
            "Date: 2026-12-01",
            "Bill To:",
            "Blue Oak Ltd",
            "Total Due: 10.00",
        ]
    )
    assert result.fields["customer"].value == "Blue Oak Ltd"
    assert result.fields["customer"].evidence[0].method == "below"


def test_missing_fields_are_not_fabricated() -> None:
    result = extract(["ACME SUPPLIES", "Thanks for your business"], category="invoice")
    for name in ("document_id", "document_date", "subtotal", "tax", "total", "currency"):
        assert result.fields[name].value is None
        assert result.fields[name].status == "missing"
    assert "missing_critical_field" in result.review["reasons"]


def test_more_specific_total_label_wins() -> None:
    result = extract(
        [
            "SHOP",
            "Receipt No: TX-1",
            "Date: 2026-12-01",
            "Subtotal: 100.00",
            "Total Due: 100.00",
            "Balance Due: 999.00",
        ]
    )
    # "Balance Due" (priority 97) loses to "Total Due" (priority 99).
    assert result.fields["total"].value == "100.00"


def test_due_date_is_not_used_as_document_date() -> None:
    result = extract(
        [
            "CITY WATER",
            "Account Number: AC-100",
            "Statement Date: 2026-11-01",
            "Due Date: 2026-11-20",
            "Amount Due: 44.20",
        ],
        category="bill",
    )
    assert result.fields["document_date"].value == "2026-11-01"
    assert result.fields["document_id"].value == "AC-100"


def test_title_is_skipped_for_merchant() -> None:
    result = extract(
        [
            "RECEIPT",
            "Bean & Brew Cafe",
            "Receipt No: TX-2",
            "Date: 2026-12-01",
            "Total Paid: 9.50",
        ],
        category="receipt",
    )
    assert result.fields["merchant"].value == "Bean & Brew Cafe"
    assert result.fields["total"].value == "9.50"


def test_currency_detection_and_ambiguity() -> None:
    result = extract(
        ["ACME", "Invoice No: INV-7", "Date: 2026-12-01", "Total Due: $12.00"]
    )
    assert result.fields["currency"].value == "USD"
    assert result.fields["currency"].status == "ok"
    assert result.currency["code"] == "USD"

    ambiguous = extract(
        [
            "ACME",
            "Invoice No: INV-7",
            "Date: 2026-12-01",
            "Subtotal: $10.00",
            "Tax: £1.00",
            "Total Due: €11.00",
        ]
    )
    assert ambiguous.fields["currency"].status == "uncertain"
    assert "ambiguous_currency" in ambiguous.review["reasons"]


def test_tax_identifiers_are_collected() -> None:
    result = extract(
        [
            "ATLAS TAX",
            "Invoice No: INV-5",
            "Invoice Date: 2026-12-01",
            "VAT ID: VAT-12345",
            "Tax ID: TAX-9988",
            "Total Due: 20.00",
        ]
    )
    values = {item.value for item in result.tax_ids}
    assert values == {"VAT-12345", "TAX-9988"}


def test_multiple_tax_lines_are_aggregated_and_flagged() -> None:
    result = extract(
        [
            "ACME",
            "Invoice No: INV-1",
            "Date: 2026-12-01",
            "Subtotal: 100.00",
            "VAT: 10.00",
            "Sales Tax: 5.00",
            "Total Due: 115.00",
        ]
    )
    assert result.fields["tax"].value == "15.00"
    assert "aggregated_tax_lines" in result.fields["tax"].flags
    assert result.fields["tax"].status == "uncertain"


def test_ambiguous_date_is_flagged_but_preserved() -> None:
    result = extract(
        ["SHOP", "Receipt No: TX-1", "Date: 03/04/2026", "Total Paid: 4.00"],
        category="receipt",
    )
    field = result.fields["document_date"]
    assert field.value == "03/04/2026"
    assert "ambiguous_date" in field.flags
    assert field.status == "uncertain"


def test_low_ocr_confidence_lowers_field_confidence_and_requests_review() -> None:
    result = extract(
        [
            "SHOP",
            "Receipt No: TX-1",
            "Date: 2026-12-01",
            "Total Paid: 4.00",
        ],
        category="receipt",
        confidence=0.4,
    )
    assert result.fields["total"].confidence is not None
    assert result.fields["total"].confidence < 0.6
    assert result.review_required is True
    assert "low_confidence_field" in result.review["reasons"]
    assert "total" in result.review["low_confidence_fields"]
