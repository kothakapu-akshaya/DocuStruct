"""Built-in template definitions (E06 / #15).

Built-in templates are plain data registered through exactly the same model,
validation and versioning as user templates. The financial definition below
mirrors the MVP financial extraction field set (see
``app.services.extraction.fields.FIELD_NAMES`` and line-item columns) but it
contains no extraction logic: it is a schema document like any other.

The ``built_in.`` id prefix is reserved; user-created templates may not use
it. Registration is idempotent (see ``service.ensure_builtin_templates``).
"""

from __future__ import annotations

from typing import Any

FINANCIAL_TEMPLATE: dict[str, Any] = {
    "template_id": "built_in.financial",
    "name": "Financial document (invoice/bill/receipt)",
    "description": (
        "Built-in template mirroring the MVP financial extraction field set: "
        "merchant, customer, document id/date, tax id, money fields, currency "
        "and line items. Defined as data through the standard template model."
    ),
    "task": "extraction",
    "definition": {
        "fields": [
            {
                "key": "merchant",
                "label": "Merchant / vendor name",
                "type": "text",
                "group": "header",
            },
            {
                "key": "customer",
                "label": "Customer",
                "type": "text",
                "group": "parties",
            },
            {
                "key": "document_id",
                "label": "Document ID",
                "type": "text",
                "group": "header",
            },
            {
                "key": "document_date",
                "label": "Document date",
                "type": "date",
                "group": "header",
            },
            {
                "key": "tax_id",
                "label": "Tax identifier",
                "type": "text",
                "group": "parties",
            },
            {
                "key": "subtotal",
                "label": "Subtotal",
                "type": "currency",
                "group": "amounts",
                "rules": {"min": 0},
            },
            {
                "key": "discount",
                "label": "Discount",
                "type": "currency",
                "group": "amounts",
                "rules": {"min": 0},
            },
            {
                "key": "tax",
                "label": "Tax",
                "type": "currency",
                "group": "amounts",
                "rules": {"min": 0},
            },
            {
                "key": "adjustments",
                "label": "Adjustments",
                "type": "currency",
                "group": "amounts",
            },
            {
                "key": "total",
                "label": "Total amount",
                "type": "currency",
                "required": True,
                "group": "amounts",
                "rules": {"min": 0},
            },
            {
                "key": "currency",
                "label": "Currency code",
                "type": "text",
                "group": "amounts",
                "help": "ISO 4217 alphabetic code, for example USD or EUR.",
                "rules": {"pattern": "^[A-Z]{3}$", "min_length": 3, "max_length": 3},
            },
            {
                "key": "line_items",
                "label": "Line items",
                "type": "table",
                "required": False,
                "group": "tables",
                "min_rows": 0,
                "max_rows": 500,
                "columns": [
                    {
                        "key": "description",
                        "label": "Description",
                        "type": "text",
                        "required": True,
                        "rules": {"max_length": 500},
                    },
                    {
                        "key": "quantity",
                        "label": "Quantity",
                        "type": "number",
                        "rules": {"min": 0},
                    },
                    {
                        "key": "unit_price",
                        "label": "Unit price",
                        "type": "currency",
                        "rules": {"min": 0},
                    },
                    {
                        "key": "amount",
                        "label": "Amount",
                        "type": "currency",
                        "rules": {"min": 0},
                    },
                ],
            },
        ],
        "rules": [
            {
                "type": "sum_equals",
                "table": "line_items",
                "column": "amount",
                "target_field": "subtotal",
                "tolerance": 0.02,
                "message": "Sum of line-item amounts should match the subtotal.",
            }
        ],
        "meta": {"locale": "en", "source": "built_in"},
    },
}

BUILTIN_TEMPLATES: tuple[dict[str, Any], ...] = (FINANCIAL_TEMPLATE,)

__all__ = ["BUILTIN_TEMPLATES", "FINANCIAL_TEMPLATE"]
