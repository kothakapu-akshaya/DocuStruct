"""Decimal-based financial consistency validation.

Checks are explicit formulas with a tolerance and a status of ``ok``,
``mismatch`` or ``insufficient_data``.  A failed check never changes an
extracted value; it only produces a flag for human review.
"""

from __future__ import annotations

from decimal import Decimal

from app.services.extraction.numbers import format_money
from app.services.extraction.types import (
    ExtractedField,
    LineItem,
    ValidationCheck,
    ValidationReport,
)


def _decimal(field: ExtractedField | None) -> Decimal | None:
    if field is None or field.value is None or field.status == "missing":
        return None
    try:
        return Decimal(field.value)
    except Exception:
        return None


def _tolerance(base: Decimal, count: int = 0) -> Decimal:
    return base + Decimal("0.01") * max(0, count)


def _check_line_math(item: LineItem, tolerance: Decimal) -> ValidationCheck:
    name = f"line_item_math_{item.index + 1}"
    if item.quantity is None or item.unit_price is None or item.amount is None:
        missing = [
            label
            for label, value in (
                ("quantity", item.quantity),
                ("unit_price", item.unit_price),
                ("amount", item.amount),
            )
            if value is None
        ]
        return ValidationCheck(
            name=name,
            status="insufficient_data",
            formula="quantity * unit_price = amount",
            tolerance=str(tolerance),
            message=f"missing {', '.join(missing)}",
            evidence=item.evidence,
        )
    expected = item.quantity * item.unit_price
    difference = item.amount - expected
    status = "ok" if abs(difference) <= tolerance else "mismatch"
    return ValidationCheck(
        name=name,
        status=status,
        formula="quantity * unit_price = amount",
        expected=format_money(expected),
        actual=format_money(item.amount),
        difference=format_money(difference),
        tolerance=str(tolerance),
        message=(
            "line arithmetic is consistent"
            if status == "ok"
            else "line arithmetic does not match; value preserved for review"
        ),
        evidence=item.evidence,
    )


def validate_financials(
    fields: dict[str, ExtractedField],
    line_items: list[LineItem],
    *,
    money_tolerance: Decimal = Decimal("0.02"),
) -> tuple[ValidationReport, set[str]]:
    """Run all checks and return the report plus affected field names."""

    checks: list[ValidationCheck] = []
    affected: set[str] = set()

    for item in line_items:
        check = _check_line_math(item, money_tolerance)
        checks.append(check)
        if check.status == "mismatch":
            affected.add("line_items")

    item_amounts = [item.amount for item in line_items if item.amount is not None]
    subtotal_field = fields.get("subtotal")
    subtotal = _decimal(subtotal_field)
    if item_amounts:
        items_total = sum(item_amounts, Decimal("0"))
        if subtotal is not None:
            tolerance = _tolerance(money_tolerance, len(item_amounts))
            difference = subtotal - items_total
            status = "ok" if abs(difference) <= tolerance else "mismatch"
            checks.append(
                ValidationCheck(
                    name="line_items_sum_to_subtotal",
                    status=status,
                    formula="sum(line item amounts) = subtotal",
                    expected=format_money(items_total),
                    actual=format_money(subtotal),
                    difference=format_money(difference),
                    tolerance=str(tolerance),
                    basis=f"{len(item_amounts)} reconstructed line items",
                    message=(
                        "line items sum to the stated subtotal"
                        if status == "ok"
                        else "line items do not sum to the stated subtotal; values preserved"
                    ),
                    evidence=[e for item in line_items for e in item.evidence][:12]
                    + (subtotal_field.evidence if subtotal_field else []),
                )
            )
            if status == "mismatch":
                affected.add("subtotal")
        else:
            checks.append(
                ValidationCheck(
                    name="line_items_sum_to_subtotal",
                    status="insufficient_data",
                    formula="sum(line item amounts) = subtotal",
                    expected=format_money(items_total),
                    tolerance=str(_tolerance(money_tolerance, len(item_amounts))),
                    basis=f"{len(item_amounts)} reconstructed line items",
                    message="subtotal was not found",
                )
            )

    total_field = fields.get("total")
    total = _decimal(total_field)
    tax = _decimal(fields.get("tax"))
    discount = _decimal(fields.get("discount"))
    adjustments = _decimal(fields.get("adjustments"))
    assumptions: list[str] = []
    tolerance = _tolerance(money_tolerance, len(item_amounts))

    if total is None:
        checks.append(
            ValidationCheck(
                name="totals_reconciliation",
                status="insufficient_data",
                formula="base + tax - discount + adjustments = total",
                tolerance=str(tolerance),
                message="total was not found",
            )
        )
    else:
        if subtotal is not None:
            base = subtotal
            basis = "subtotal"
        elif item_amounts:
            base = sum(item_amounts, Decimal("0"))
            basis = "sum of line items (subtotal missing)"
            assumptions.append("subtotal treated as the sum of reconstructed line items")
        else:
            base = None
            basis = None
        if base is None:
            checks.append(
                ValidationCheck(
                    name="totals_reconciliation",
                    status="insufficient_data",
                    formula="base + tax - discount + adjustments = total",
                    actual=format_money(total),
                    tolerance=str(tolerance),
                    message="no subtotal or line-item amounts were found",
                )
            )
        else:
            tax_value = tax if tax is not None else Decimal("0")
            discount_value = discount if discount is not None else Decimal("0")
            adjustments_value = (
                adjustments if adjustments is not None else Decimal("0")
            )
            if tax is None:
                assumptions.append("missing tax treated as 0.00")
            if discount is None:
                assumptions.append("missing discount treated as 0.00")
            if adjustments is None:
                assumptions.append("missing adjustments treated as 0.00")
            expected = base + tax_value - discount_value + adjustments_value
            difference = total - expected
            status = "ok" if abs(difference) <= tolerance else "mismatch"
            checks.append(
                ValidationCheck(
                    name="totals_reconciliation",
                    status=status,
                    formula="subtotal + tax - discount + adjustments = total",
                    expected=format_money(expected),
                    actual=format_money(total),
                    difference=format_money(difference),
                    tolerance=str(tolerance),
                    basis=basis,
                    assumptions=assumptions,
                    message=(
                        "totals reconcile"
                        if status == "ok"
                        else "totals do not reconcile; extracted values are not altered"
                    ),
                    evidence=(total_field.evidence if total_field else []),
                )
            )
            if status == "mismatch":
                affected.add("total")

    statuses = [check.status for check in checks]
    if "mismatch" in statuses:
        overall = "mismatch"
    elif "ok" in statuses:
        overall = "ok"
    elif "insufficient_data" in statuses:
        overall = "insufficient_data"
    else:
        overall = "not_applicable"
    passed = statuses.count("ok")
    failed = statuses.count("mismatch")
    insufficient = statuses.count("insufficient_data")
    summary = (
        f"{passed} check(s) passed, {failed} mismatch(es), "
        f"{insufficient} with insufficient data"
    )
    return (
        ValidationReport(
            status=overall,
            checks=checks,
            tolerance=str(money_tolerance),
            summary=summary,
        ),
        affected,
    )


__all__ = ["validate_financials"]
