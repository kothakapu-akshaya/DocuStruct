"""Number, currency and date parsing tests."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.services.extraction.numbers import (
    detect_currency,
    detect_number_format,
    extract_amounts,
    money_amounts,
    parse_date,
    parse_decimal,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("12.50", Decimal("12.50")),
        ("1,234.56", Decimal("1234.56")),
        ("1.234,56", Decimal("1234.56")),
        ("1.234.567,89", Decimal("1234567.89")),
        ("(12.50)", Decimal("-12.50")),
        ("-3.00", Decimal("-3.00")),
        ("$ 1,200", Decimal("1200")),
        ("12,5", Decimal("12.5")),
    ],
)
def test_parse_decimal_variants(raw: str, expected: Decimal) -> None:
    assert parse_decimal(raw) == expected


@pytest.mark.parametrize("raw", ["", "abc", "12.3.4.5", "1,2,3,4", "..12"])
def test_parse_decimal_rejects_malformed(raw: str) -> None:
    assert parse_decimal(raw) is None


def test_detect_number_format_for_european_document() -> None:
    fmt = detect_number_format("Subtotal 1.234,56\nTax 123,46\nTotal 1.358,02")
    assert fmt.decimal_separator == ","
    assert fmt.thousands_separator == "."
    assert fmt.ambiguous is False


def test_detect_number_format_for_anglo_document() -> None:
    fmt = detect_number_format("Subtotal 1,234.56\nTax 123.46\nTotal 1,358.02")
    assert fmt.decimal_separator == "."
    assert fmt.thousands_separator == ","


def test_percentages_are_not_money() -> None:
    amounts = money_amounts("Tax (10.0%): 3.70")
    assert [amount.raw for amount in amounts] == ["3.70"]


def test_extract_amounts_keeps_positions_and_ambiguity() -> None:
    amounts = extract_amounts("Total 1,234.56")
    assert len(amounts) == 1
    assert amounts[0].value == Decimal("1234.56")
    assert amounts[0].start == 6


@pytest.mark.parametrize(
    ("text", "code", "ambiguous"),
    [
        ("Total $12.00", "USD", False),
        ("Total 12.00 EUR", "EUR", False),
        ("Total £12.00 and $5.00", "GBP", True),
        ("Total 12.00", None, False),
    ],
)
def test_detect_currency(text: str, code: str | None, ambiguous: bool) -> None:
    info = detect_currency(text)
    assert info.code == code
    assert info.ambiguous is ambiguous


@pytest.mark.parametrize(
    ("raw", "iso", "ambiguous"),
    [
        ("2026-12-01", "2026-12-01", False),
        ("31/01/2026", "2026-01-31", False),
        ("01/31/2026", "2026-01-31", False),
        ("03/04/2026", "2026-03-04", True),
        ("01 Dec 2026", "2026-12-01", False),
        ("Dec 1, 2026", "2026-12-01", False),
        ("not a date", None, False),
    ],
)
def test_parse_date(raw: str, iso: str | None, ambiguous: bool) -> None:
    assert parse_date(raw) == (iso, ambiguous)
