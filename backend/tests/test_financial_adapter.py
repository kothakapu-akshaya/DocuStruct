"""Financial template adapter tests (E09 / #18).

The financial adapter is a non-regression surface: it must expose the MVP
field set through the built-in financial template while producing values,
evidence, confidence, line items and validation checks that are identical to
the legacy extractor, and while flagging math mismatches without replacing
any value.
"""

from __future__ import annotations

from app.services.extraction.fields import FIELD_NAMES
from app.services.extraction.financial_adapter import (
    FINANCIAL_TEMPLATE_ID,
    adapt_financial_result,
    extract_financial_template,
    extract_financial_template_legacy,
    financial_schema,
    financial_template_summary,
)
from app.services.extraction.numbers import format_money
from app.services.extraction.template_engine import OUTPUT_SCHEMA_VERSION
from tests.helpers import ocr_from_lines

INVOICE_LINES = [
    "ACME SUPPLIES",
    "Invoice No: INV-2026-0042",
    "Date: 2026-12-01",
    "Bill To: Blue Oak Ltd",
    "Description        Qty   Unit Price   Amount",
    "Printer paper        2       12.50      25.00",
    "Blue pens           10        1.20      12.00",
    "Subtotal: 37.00",
    "Tax: 3.70",
    "Total Due: 40.70",
]


def _pages(lines=INVOICE_LINES):
    return [(1, ocr_from_lines(lines))]


def _legacy(**kwargs):
    kwargs.setdefault("category", "invoice")
    kwargs.setdefault("route", "financial_extraction")
    return extract_financial_template_legacy(_pages(), **kwargs)


def _adapted(**kwargs):
    kwargs.setdefault("category", "invoice")
    kwargs.setdefault("route", "financial_extraction")
    return extract_financial_template(_pages(), **kwargs)


def test_financial_template_covers_mvp_fields_and_line_items():
    schema = financial_schema()
    keys = {field.key for field in schema.fields}
    # Every MVP scalar field of the legacy extractor is covered, plus tax_id.
    assert set(FIELD_NAMES) <= keys
    assert "tax_id" in keys
    line_items = next(field for field in schema.fields if field.key == "line_items")
    column_keys = {column.key for column in line_items.columns or []}
    assert {"description", "quantity", "unit_price", "amount"} <= column_keys
    assert FINANCIAL_TEMPLATE_ID == "built_in.financial"


def test_adapter_field_parity_with_legacy_extractor():
    legacy = _legacy()
    adapted = _adapted()

    assert set(legacy.fields) <= set(adapted.fields)
    for name, source in legacy.fields.items():
        mapped = adapted.fields[name]
        assert mapped.value == source.value, name
        assert mapped.raw_value == source.raw_value, name
        assert mapped.status == source.status, name
        assert mapped.confidence == source.confidence, name
        assert mapped.normalized == source.normalized, name
        assert mapped.flags == source.flags, name
        assert mapped.evidence == source.evidence, name
        assert mapped.needs_review == source.needs_review, name

    assert adapted.confidence == legacy.confidence
    assert adapted.review_required == legacy.review_required
    assert adapted.full_text == legacy.original_text
    assert adapted.schema_version == OUTPUT_SCHEMA_VERSION
    assert adapted.source == "financial_adapter"
    assert adapted.template_id == FINANCIAL_TEMPLATE_ID


def test_adapter_line_item_parity_with_legacy_extractor():
    legacy = _legacy()
    adapted = _adapted()
    table = adapted.tables["line_items"]
    assert len(table.rows) == len(legacy.line_items)
    assert {column["key"] for column in table.columns} >= {
        "description",
        "quantity",
        "unit_price",
        "amount",
    }
    for source, row in zip(legacy.line_items, table.rows):
        assert row.index == source.index
        assert row.cells["description"].value == source.description
        assert (
            row.cells["quantity"].value
            == (format_money(source.quantity) if source.quantity is not None else None)
        )
        assert (
            row.cells["unit_price"].value
            == (
                format_money(source.unit_price)
                if source.unit_price is not None
                else None
            )
        )
        assert (
            row.cells["amount"].value
            == (format_money(source.amount) if source.amount is not None else None)
        )
        assert row.confidence == source.confidence
        assert row.needs_review == source.needs_review
        # Row-level evidence is reused for cells: the legacy extractor records
        # row boxes, and the adapter does not invent cell geometry.
        assert [ev.to_dict() for ev in row.cells["description"].evidence] == [
            ev.to_dict() for ev in source.evidence
        ]


def test_adapter_validation_and_review_are_carried_through():
    legacy = _legacy()
    adapted = _adapted()
    assert adapted.validation.to_dict() == legacy.validation.to_dict()
    assert adapted.review["reasons"]  # includes legacy reasons
    for reason in legacy.review.get("reasons", []):
        assert reason in adapted.review["reasons"]
    assert "financial_adapter" in adapted.review["reasons"]
    assert adapted.review["validation_status"] == legacy.validation.status


def test_math_mismatch_is_flagged_without_silent_replacement():
    lines = [line for line in INVOICE_LINES if not line.startswith("Total")]
    lines.append("Total Due: 99.99")  # inconsistent with 37.00 + 3.70
    legacy = extract_financial_template_legacy(
        _pages(lines), category="invoice", route="financial_extraction"
    )
    adapted = extract_financial_template(
        _pages(lines), category="invoice", route="financial_extraction"
    )
    # The mismatch is flagged by the legacy validator and carried through.
    assert legacy.validation.status == "mismatch"
    assert adapted.validation.status == "mismatch"
    assert "validation_mismatch" in adapted.review["reasons"]
    # The stated total is preserved exactly, never rewritten.
    assert adapted.fields["total"].value == "99.99"
    assert adapted.fields["total"].value == legacy.fields["total"].value
    mismatch = next(
        check for check in adapted.validation.checks if check.status == "mismatch"
    )
    assert mismatch.expected is not None and mismatch.actual is not None


def test_missing_values_are_never_fabricated():
    lines = ["SOME HEADER TEXT", "Nothing structured on this page at all"]
    legacy = extract_financial_template_legacy(
        _pages(lines), category="invoice", route="financial_extraction"
    )
    adapted = extract_financial_template(
        _pages(lines), category="invoice", route="financial_extraction"
    )
    for name in ("document_id", "document_date", "total", "tax_id"):
        field = adapted.fields[name]
        assert field.value is None, name
        assert field.status == "missing", name
        assert field.evidence == [], name
        assert field.confidence is None, name
    # Merchant may be filled by the legacy header heuristic; that behavior is
    # the baseline's and the adapter must reproduce it exactly, not invent a
    # different value.
    assert (
        adapted.fields["merchant"].value == legacy.fields["merchant"].value
    )
    assert adapted.fields["merchant"].evidence[0].method == "header_heuristic"
    assert adapted.tables["line_items"].rows == []
    assert adapted.tables["line_items"].status == "empty"


def test_legacy_extraction_contract_is_unchanged():
    # Compatibility reference: the legacy result object keeps its shape.
    legacy = _legacy()
    payload = legacy.to_dict()
    assert payload["financial"] is True
    assert payload["route"] == "financial_extraction"
    assert payload["category"] == "invoice"
    assert set(FIELD_NAMES) <= set(payload["fields"])
    assert isinstance(payload["line_items"], list)
    assert payload["validation"]["status"] in (
        "ok",
        "mismatch",
        "insufficient_data",
        "not_applicable",
    )
    assert payload["original_text"]


def test_adapt_explicitly_missing_legacy_fields_are_marked_missing():
    legacy = _legacy()
    # Simulate a legacy result without one field: it must surface as missing,
    # not as a fabricated default.
    del legacy.fields["total"]
    adapted = adapt_financial_result(legacy, template_version="3")
    total = adapted.fields["total"]
    assert total.value is None
    assert total.status == "missing"
    assert total.evidence == []
    assert adapted.template_version == "3"


def test_financial_template_summary_describes_compatibility():
    summary = financial_template_summary()
    assert summary["template_id"] == FINANCIAL_TEMPLATE_ID
    assert summary["schema_version"] == OUTPUT_SCHEMA_VERSION
    assert summary["compatibility"]["legacy_endpoint"] == "/api/processing/process"
    assert summary["compatibility"]["legacy_contract"] == "unchanged"
    field_keys = {item["key"] for item in summary["fields"]}
    assert set(FIELD_NAMES) <= field_keys
