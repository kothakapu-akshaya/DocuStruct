"""Decimal financial validation tests."""

from __future__ import annotations

from decimal import Decimal

from app.services.extraction.types import ExtractedField, LineItem
from app.services.extraction.validation import validate_financials


def field(name: str, value: str | None, status: str = "ok") -> ExtractedField:
    return ExtractedField(name=name, value=value, raw_value=value, status=status)


def item(qty: str | None, unit: str | None, amount: str | None) -> LineItem:
    return LineItem(
        index=0,
        description="Item",
        quantity=Decimal(qty) if qty is not None else None,
        unit_price=Decimal(unit) if unit is not None else None,
        amount=Decimal(amount) if amount is not None else None,
    )


def test_consistent_totals_pass() -> None:
    fields = {
        "subtotal": field("subtotal", "100.00"),
        "tax": field("tax", "10.00"),
        "discount": field("discount", "5.00"),
        "adjustments": field("adjustments", "1.00"),
        "total": field("total", "106.00"),
    }
    report, affected = validate_financials(fields, [])
    totals = next(check for check in report.checks if check.name == "totals_reconciliation")
    assert totals.status == "ok"
    assert report.status == "ok"
    assert affected == set()


def test_mismatch_is_flagged_and_values_are_unchanged() -> None:
    fields = {
        "subtotal": field("subtotal", "100.00"),
        "tax": field("tax", "10.00"),
        "total": field("total", "120.00"),
    }
    report, affected = validate_financials(fields, [])
    totals = next(check for check in report.checks if check.name == "totals_reconciliation")
    assert totals.status == "mismatch"
    assert totals.difference == "10.00"
    assert report.status == "mismatch"
    assert affected == {"total"}
    assert fields["total"].value == "120.00"


def test_rounding_within_tolerance_passes() -> None:
    fields = {
        "subtotal": field("subtotal", "33.33"),
        "tax": field("tax", "3.33"),
        "total": field("total", "36.67"),
    }
    report, _ = validate_financials(fields, [])
    totals = next(check for check in report.checks if check.name == "totals_reconciliation")
    assert totals.status == "ok"


def test_difference_above_tolerance_fails() -> None:
    fields = {
        "subtotal": field("subtotal", "33.33"),
        "tax": field("tax", "3.33"),
        "total": field("total", "36.70"),
    }
    report, _ = validate_financials(fields, [])
    totals = next(check for check in report.checks if check.name == "totals_reconciliation")
    assert totals.status == "mismatch"


def test_missing_total_is_insufficient_data() -> None:
    report, _ = validate_financials({"subtotal": field("subtotal", "10.00")}, [])
    assert report.status == "insufficient_data"
    assert any(check.status == "insufficient_data" for check in report.checks)


def test_missing_tax_is_an_explicit_assumption() -> None:
    fields = {
        "subtotal": field("subtotal", "10.00"),
        "total": field("total", "10.00"),
    }
    report, _ = validate_financials(fields, [])
    totals = next(check for check in report.checks if check.name == "totals_reconciliation")
    assert totals.status == "ok"
    assert "missing tax treated as 0.00" in totals.assumptions


def test_line_item_math_and_sum_to_subtotal() -> None:
    fields = {
        "subtotal": field("subtotal", "25.00"),
        "total": field("total", "25.00"),
    }
    items = [item("2", "10.00", "20.00"), item("1", "5.00", "5.00")]
    report, affected = validate_financials(fields, items)
    assert [check.status for check in report.checks[:2]] == ["ok", "ok"]
    assert report.status == "ok"
    assert affected == set()


def test_line_item_sum_mismatch_flags_subtotal() -> None:
    fields = {
        "subtotal": field("subtotal", "30.00"),
        "total": field("total", "30.00"),
    }
    items = [item("2", "10.00", "20.00"), item("1", "5.00", "5.00")]
    report, affected = validate_financials(fields, items)
    assert report.status == "mismatch"
    assert "subtotal" in affected


def test_line_item_math_insufficient_without_all_three_values() -> None:
    fields = {
        "subtotal": field("subtotal", "20.00"),
        "total": field("total", "20.00"),
    }
    report, _ = validate_financials(fields, [item("2", None, "20.00")])
    first = report.checks[0]
    assert first.status == "insufficient_data"
    assert "unit_price" in first.message


def test_line_items_can_stand_in_for_missing_subtotal() -> None:
    fields = {"total": field("total", "20.00")}
    items = [item("2", "10.00", "20.00")]
    report, _ = validate_financials(fields, items)
    totals = next(check for check in report.checks if check.name == "totals_reconciliation")
    assert totals.status == "ok"
    assert "line items" in (totals.basis or "")
