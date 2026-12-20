"""Unit tests for template schema validation and checksums (E06 / #15)."""

from __future__ import annotations

import json

import pytest

from app.services.templates.builtins import FINANCIAL_TEMPLATE
from app.services.templates.schema import (
    TemplateValidationError,
    compute_checksum,
    dump_schema,
    validate_definition,
)


def _base_schema() -> dict:
    return {
        "fields": [
            {"key": "title", "type": "text", "required": True},
            {"key": "amount", "type": "currency", "rules": {"min": 0}},
            {"key": "rows", "type": "table", "columns": [
                {"key": "label", "type": "text"},
                {"key": "qty", "type": "number"},
            ]},
        ],
        "rules": [
            {
                "type": "sum_equals",
                "table": "rows",
                "column": "qty",
                "target_field": "amount",
                "tolerance": 0.05,
            }
        ],
    }


def test_valid_definition_normalizes_defaults() -> None:
    schema = validate_definition(_base_schema())
    dump = json.loads(dump_schema(schema))

    assert dump["fields"][0]["required"] is True
    assert dump["fields"][1]["required"] is False  # default materialized
    assert dump["fields"][1]["label"] is None
    assert dump["fields"][2]["min_rows"] is None
    assert dump["rules"][0]["tolerance"] == 0.05
    assert dump["rules"][0]["message"] is None


def test_checksum_is_stable_across_key_order() -> None:
    raw_a = _base_schema()
    raw_b = {
        "rules": _base_schema()["rules"],
        "fields": [
            {"required": True, "type": "text", "key": "title"},
            {"rules": {"min": 0}, "type": "currency", "key": "amount"},
            {"type": "table", "key": "rows", "columns": [
                {"key": "label", "type": "text"},
                {"key": "qty", "type": "number"},
            ]},
        ],
    }
    assert compute_checksum(validate_definition(raw_a)) == compute_checksum(
        validate_definition(raw_b)
    )


def test_checksum_changes_when_column_order_changes() -> None:
    swapped_raw = _base_schema()
    swapped_raw["fields"][2]["columns"] = [
        {"key": "qty", "type": "number"},
        {"key": "label", "type": "text"},
    ]
    assert compute_checksum(validate_definition(_base_schema())) != compute_checksum(
        validate_definition(swapped_raw)
    )


def test_checksum_changes_when_content_changes() -> None:
    base = validate_definition(_base_schema())
    changed_raw = _base_schema()
    changed_raw["fields"][0]["label"] = "Document title"
    changed = validate_definition(changed_raw)

    assert compute_checksum(base) != compute_checksum(changed)
    assert len(compute_checksum(base)) == 64


def test_non_object_definition_is_rejected() -> None:
    with pytest.raises(TemplateValidationError) as excinfo:
        validate_definition(["not", "an", "object"])
    assert excinfo.value.errors[0]["path"] == "schema"


def test_errors_always_carry_path_and_message() -> None:
    with pytest.raises(TemplateValidationError) as excinfo:
        validate_definition({"fields": [{"key": "a", "type": "nope"}]})
    for error in excinfo.value.errors:
        assert set(error) == {"path", "message"}
        assert error["path"]
        assert error["message"]


def test_free_form_meta_is_accepted() -> None:
    raw = _base_schema()
    raw["meta"] = {"locale": "en", "profile": "purchase_order", "nested": {"a": 1}}
    schema = validate_definition(raw)
    assert schema.meta == {"locale": "en", "profile": "purchase_order", "nested": {"a": 1}}


def test_unknown_top_level_keys_are_rejected() -> None:
    raw = _base_schema()
    raw["extraction_settings"] = {"engine": "fast"}
    with pytest.raises(TemplateValidationError) as excinfo:
        validate_definition(raw)
    assert any(e["path"] == "extraction_settings" for e in excinfo.value.errors)


def test_built_in_financial_definition_validates() -> None:
    schema = validate_definition(FINANCIAL_TEMPLATE["definition"])
    dump = json.loads(dump_schema(schema))

    field_keys = {field["key"] for field in dump["fields"]}
    # Mirrors the MVP financial field set without hardcoding it in code paths.
    assert {"merchant", "document_id", "document_date", "total", "currency"} <= field_keys
    table = next(f for f in dump["fields"] if f["type"] == "table")
    assert {c["key"] for c in table["columns"]} == {
        "description",
        "quantity",
        "unit_price",
        "amount",
    }
    assert dump["rules"][0]["type"] == "sum_equals"


def test_duplicate_field_keys_rejected_with_indexed_path() -> None:
    raw = {
        "fields": [
            {"key": "total", "type": "currency"},
            {"key": "total", "type": "text"},
        ]
    }
    with pytest.raises(TemplateValidationError) as excinfo:
        validate_definition(raw)
    assert excinfo.value.errors[0]["path"] == "fields[1].key"
    assert "duplicate" in excinfo.value.errors[0]["message"]
