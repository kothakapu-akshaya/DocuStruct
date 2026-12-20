"""Dynamic template-driven extraction engine tests (E07 / #16).

Covers field mapping, contextual (label/section/below-line) extraction,
entity-signal fallbacks, tables with per-cell evidence, missing/invalid
values, validation rules and output versioning. Uses synthetic OCR geometry
only — no OCR engine, no network, no model.
"""

from __future__ import annotations

import pytest

from app.services.extraction.template_engine import (
    OUTPUT_SCHEMA_VERSION,
    extract_with_template,
    load_template_schema,
)
from app.services.templates.schema import (
    TemplateValidationError,
    validate_definition,
)
from tests.helpers import ocr_from_lines


def _schema():
    return validate_definition(
        {
            "fields": [
                {"key": "title", "label": "Title", "type": "text", "required": True},
                {"key": "reference", "label": "Reference No", "type": "text"},
                {"key": "issued_on", "label": "Issued On", "type": "date"},
                {
                    "key": "amount",
                    "label": "Amount",
                    "type": "currency",
                    "rules": {"min": 10},
                },
                {
                    "key": "priority",
                    "label": "Priority",
                    "type": "select",
                    "options": ["standard", "express"],
                },
                {"key": "active", "label": "Active", "type": "boolean"},
                {"key": "subtotal", "label": "Subtotal", "type": "currency"},
                {
                    "key": "items",
                    "label": "Items",
                    "type": "table",
                    "min_rows": 1,
                    "max_rows": 10,
                    "columns": [
                        {"key": "name", "label": "Name", "type": "text"},
                        {"key": "qty", "label": "Qty", "type": "number"},
                        {"key": "price", "label": "Price", "type": "currency"},
                    ],
                },
            ],
            "rules": [
                {
                    "type": "sum_equals",
                    "table": "items",
                    "column": "price",
                    "target_field": "subtotal",
                    "tolerance": 0.01,
                }
            ],
        }
    )


def _extract(lines, schema=None):
    pages = [(1, ocr_from_lines(lines))]
    return extract_with_template(
        pages, schema or _schema(), template_id="t.demo", template_version="1"
    )


def test_scalar_fields_extracted_with_evidence_and_confidence():
    result = _extract(
        [
            "NOTICE",
            "Title: Quarterly Report",
            "Reference No: REF-2026-9",
            "Issued On: 2026-12-01",
            "Amount: 1,250.00",
            "Priority: express",
            "Active: yes",
        ]
    )
    title = result.fields["title"]
    assert title.value == "Quarterly Report"
    assert title.status == "ok"
    assert title.confidence is not None and title.confidence >= 0.6
    assert title.evidence and title.evidence[0].page == 1
    assert title.evidence[0].bbox.x0 >= 0
    assert title.evidence[0].method == "label_same_line"
    assert "ocr_confidence" in title.confidence_reasons[0]

    reference = result.fields["reference"]
    assert reference.value == "REF-2026-9"
    issued = result.fields["issued_on"]
    assert issued.value == "2026-12-01"
    assert issued.normalized == "2026-12-01"
    amount = result.fields["amount"]
    assert amount.value == "1250.00"
    assert amount.normalized == "1250"  # canonical decimal, no padding
    assert result.fields["priority"].value == "express"
    assert result.fields["active"].value == "true"


def test_contextual_extraction_uses_below_line_values():
    # Label line carries no value; the value sits on the next line.
    result = _extract(
        [
            "Title",
            "Annual Statement",
            "Reference No",
            "REF-77",
        ]
    )
    assert result.fields["title"].value == "Annual Statement"
    assert result.fields["title"].evidence[0].method == "label_below"
    assert result.fields["reference"].value == "REF-77"


def test_key_based_match_when_label_absent():
    schema = validate_definition(
        {"fields": [{"key": "reference_no", "type": "text"}]}
    )
    pages = [(1, ocr_from_lines(["Reference No: ABC-123"]))]
    result = extract_with_template(pages, schema, template_id="t.key")
    field = result.fields["reference_no"]
    assert field.value == "ABC-123"
    assert field.evidence[0].method == "label_same_line"


def test_entity_signal_assist_fallback_is_flagged_for_review():
    # No "Contact Email" label anywhere; an email entity fills the field and
    # must be explicitly flagged, never silent.
    result = _extract(
        [
            "Title: Newsletter",
            "Email: billing@example.com",
        ]
    )
    field = result.fields["reference"]  # no reference label -> no label match
    assert field.value is None
    assert field.status == "missing"

    schema = validate_definition(
        {"fields": [{"key": "contact_email", "label": "Contact Email", "type": "text"}]}
    )
    pages = [(1, ocr_from_lines(["Email: billing@example.com"]))]
    assisted = extract_with_template(pages, schema, template_id="t.entity")
    field = assisted.fields["contact_email"]
    assert field.value == "billing@example.com"
    assert "entity_signal_assist" in field.flags
    assert field.needs_review is True
    assert field.status == "uncertain"
    assert field.evidence and field.evidence[0].method in (
        "email_pattern",
        "labelled_entity",
    )
    assert "entity_signal_assist" in assisted.review["reasons"]
    assert "contact_email" in assisted.review["entity_assisted_fields"]


def test_entity_signal_never_overrides_label_backed_value():
    schema = validate_definition(
        {"fields": [{"key": "contact_email", "label": "Email", "type": "text"}]}
    )
    pages = [
        (
            1,
            ocr_from_lines(
                ["Email: official@example.com", "Other: stray@example.com"]
            ),
        )
    ]
    result = extract_with_template(pages, schema, template_id="t.entity2")
    field = result.fields["contact_email"]
    assert field.value == "official@example.com"
    assert "entity_signal_assist" not in field.flags
    assert field.evidence[0].method == "label_same_line"


def test_missing_values_are_explicit_and_never_fabricated():
    result = _extract(["Title: Only A Title"])
    reference = result.fields["reference"]
    assert reference.value is None
    assert reference.raw_value is None
    assert reference.status == "missing"
    assert reference.evidence == []
    assert reference.confidence is None
    assert reference.needs_review is False  # optional field

    title = result.fields["title"]
    assert title.value == "Only A Title"
    # Required-but-absent fields are reviewed.
    assert result.fields["issued_on"].status == "missing"
    assert "missing_required_field" not in result.review["reasons"]  # title present

    bare = _extract(["Something unrelated entirely"])
    assert bare.fields["title"].value is None
    assert bare.fields["title"].needs_review is True  # required missing
    assert "missing_required_field" in bare.review["reasons"]


def test_invalid_typed_value_keeps_raw_and_is_flagged():
    result = _extract(
        ["Title: Report", "Issued On: sometime last spring maybe"]
    )
    issued = result.fields["issued_on"]
    assert issued.value is None
    assert issued.status == "invalid"
    assert issued.raw_value  # raw text preserved
    assert "type:issued_on" in [check.name for check in result.validation.checks]
    assert result.validation.status == "mismatch"
    assert "invalid_field_value" in result.review["reasons"]


def test_select_option_not_in_options_is_invalid_not_guessed():
    result = _extract(["Title: Report", "Priority: urgent"])
    priority = result.fields["priority"]
    assert priority.value is None
    assert priority.status == "invalid"
    assert "option_not_in_options" in priority.flags
    assert priority.raw_value == "urgent"


def test_table_extraction_returns_cells_with_evidence_and_confidence():
    result = _extract(
        [
            "Title: Order",
            "Name Qty Price",
            "Widgets 5 2.50",
            "Gadgets 2 10.00",
            "Subtotal: 12.50",
        ]
    )
    table = result.tables["items"]
    assert table.status == "ok"
    assert len(table.rows) == 2
    first = table.rows[0]
    assert first.cells["name"].value == "Widgets"
    assert first.cells["qty"].value == "5"
    assert first.cells["price"].value == "2.50"
    for cell in first.cells.values():
        assert cell.evidence and cell.evidence[0].method == "table_cell"
        assert cell.confidence is not None
    assert first.needs_review is False
    # sum_equals rule satisfied by the table.
    names = [check.name for check in result.validation.checks]
    assert "rule:sum_equals:items:subtotal" in names
    sum_check = next(
        check for check in result.validation.checks
        if check.name == "rule:sum_equals:items:subtotal"
    )
    assert sum_check.status == "ok"


def test_table_sum_mismatch_is_flagged_without_replacing_values():
    result = _extract(
        [
            "Title: Order",
            "Name Qty Price",
            "Widgets 5 2.50",
            "Subtotal: 99.99",
        ]
    )
    sum_check = next(
        check for check in result.validation.checks
        if check.name == "rule:sum_equals:items:subtotal"
    )
    assert sum_check.status == "mismatch"
    assert sum_check.expected == "99.99"
    assert sum_check.actual == "2.50"
    # The stated subtotal is preserved, not rewritten.
    assert result.fields["subtotal"].value == "99.99"
    assert "validation_mismatch" in result.review["reasons"]


def test_table_without_header_is_reported_not_detected():
    result = _extract(["Title: Free Text", "no tabular data here at all"])
    table = result.tables["items"]
    assert table.status == "not_detected"
    assert table.rows == []
    assert "table_header_not_detected" in table.flags
    assert "table_needs_review" in result.review["reasons"]
    check = next(
        check for check in result.validation.checks if check.name == "table:items"
    )
    assert check.status == "not_applicable"


def test_table_min_rows_violation_is_reported():
    result = _extract(
        ["Title: Order", "Name Qty Price"]
    )
    table = result.tables["items"]
    assert table.status == "empty"
    check = next(
        check for check in result.validation.checks
        if check.name == "table:items:min_rows"
    )
    assert check.status == "mismatch"


def test_required_rule_and_rules_violations_are_reported():
    result = _extract(
        [
            "Title: Report",
            "Amount: 5.00",  # below min 10
        ]
    )
    amount_check = next(
        check for check in result.validation.checks if check.name == "rules:amount"
    )
    assert amount_check.status == "mismatch"
    assert "min" in amount_check.message
    # Value itself is preserved despite the violation.
    assert result.fields["amount"].value == "5.00"


def test_output_is_versioned_and_carries_full_text():
    lines = ["Title: Report", "Reference No: R-1"]
    result = _extract(lines)
    payload = result.to_dict()
    assert payload["schema_version"] == OUTPUT_SCHEMA_VERSION == "2.0"
    assert "Title: Report" in payload["full_text"]
    assert payload["template_id"] == "t.demo"
    assert payload["template_version"] == "1"
    assert payload["review"]["required"] is not None
    assert payload["confidence"] is not None


def test_invalid_schema_definitions_are_rejected():
    with pytest.raises(TemplateValidationError) as excinfo:
        validate_definition({"fields": [{"key": "x", "type": "nope"}]})
    assert excinfo.value.errors

    with pytest.raises(TemplateValidationError):
        validate_definition(
            {
                "fields": [
                    {"key": "dup", "type": "text"},
                    {"key": "dup", "type": "text"},
                ]
            }
        )

    with pytest.raises(TemplateValidationError):
        validate_definition(
            {
                "fields": [
                    {"key": "a", "type": "text"},
                    {"key": "b", "type": "text"},
                ],
                "rules": [{"type": "equals", "field_a": "a", "field_b": "missing"}],
            }
        )


def test_load_template_schema_validates_corrupt_stored_definition(
    monkeypatch: pytest.MonkeyPatch,
):
    from app.services.templates import service as templates_service

    monkeypatch.setattr(
        templates_service,
        "get_template",
        lambda db, template_id, version=None: {
            "template_id": template_id,
            "version": "1",
            "schema": {"fields": [{"key": "ok", "type": "text"}, {"bad": 1}]},
        },
    )
    with pytest.raises(TemplateValidationError):
        load_template_schema(object(), "t.corrupt")
