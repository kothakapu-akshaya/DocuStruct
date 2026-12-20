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

MEDISCRIPT_TEMPLATE: dict[str, Any] = {
    "template_id": "built_in.mediscript",
    "name": "MediScript medical consultation note",
    "description": (
        "Configurable MediScript-style medical note template: encounter date/"
        "time and patient reference, vitals (BP, pulse, RBS, weight, height), "
        "last food/time, doctor name, diagnosis, requested tests and a "
        "repeating medicine table (serial, medicine, days, morning, afternoon, "
        "night, quantity). Medical values are never guessed: unparsable or "
        "missing entries are flagged for mandatory human verification."
    ),
    "task": "extraction",
    "definition": {
        "fields": [
            {
                "key": "date",
                "label": "Encounter date",
                "type": "date",
                "required": True,
                "group": "header",
            },
            {
                "key": "time",
                "label": "Encounter time",
                "type": "text",
                "group": "header",
                "help": "24-hour or am/pm clock time, for example 09:30.",
                "rules": {"pattern": r"^\d{1,2}:\d{2}(\s?[AaPp][Mm])?$"},
            },
            {
                "key": "patient_ref",
                "label": "Patient reference",
                "type": "text",
                "required": True,
                "group": "header",
                "help": "Local synthetic patient reference/ID only; never real PHI.",
                "rules": {"max_length": 64},
            },
            {
                "key": "bp",
                "label": "Blood pressure",
                "type": "text",
                "group": "vitals",
                "help": "Systolic/diastolic in mmHg, for example 120/80.",
                "rules": {"pattern": r"^\d{2,3}\s?/\s?\d{2,3}$"},
            },
            {
                "key": "pulse",
                "label": "Pulse (bpm)",
                "type": "number",
                "group": "vitals",
                "rules": {"min": 20, "max": 300},
            },
            {
                "key": "rbs",
                "label": "RBS",
                "type": "number",
                "group": "vitals",
                "help": "Random blood sugar in mg/dL.",
                "rules": {"min": 0, "max": 2000},
            },
            {
                "key": "weight",
                "label": "Weight (kg)",
                "type": "number",
                "group": "vitals",
                "rules": {"min": 0, "max": 700},
            },
            {
                "key": "height",
                "label": "Height (cm)",
                "type": "number",
                "group": "vitals",
                "rules": {"min": 0, "max": 260},
            },
            {
                "key": "last_food",
                "label": "Last food",
                "type": "text",
                "group": "history",
                "rules": {"max_length": 255},
            },
            {
                "key": "last_food_time",
                "label": "Last food time",
                "type": "text",
                "group": "history",
                "rules": {"pattern": r"^\d{1,2}:\d{2}(\s?[AaPp][Mm])?$"},
            },
            {
                "key": "doctor_name",
                "label": "Doctor name",
                "type": "text",
                "group": "provider",
                "rules": {"max_length": 255},
            },
            {
                "key": "diagnosis",
                "label": "Diagnosis",
                "type": "text",
                "required": True,
                "group": "assessment",
                "rules": {"max_length": 1000},
            },
            {
                "key": "tests",
                "label": "Requested tests",
                "type": "text",
                "group": "assessment",
                "rules": {"max_length": 1000},
            },
            {
                "key": "medicines",
                "label": "Medicine table",
                "type": "table",
                "required": False,
                "group": "tables",
                "min_rows": 0,
                "max_rows": 100,
                "columns": [
                    {
                        "key": "serial",
                        "label": "Serial",
                        "type": "number",
                        "required": True,
                        "rules": {"min": 1},
                    },
                    {
                        "key": "medicine",
                        "label": "Medicine",
                        "type": "text",
                        "required": True,
                        "rules": {"max_length": 255},
                    },
                    {
                        "key": "days",
                        "label": "Days",
                        "type": "number",
                        "rules": {"min": 0, "max": 365},
                    },
                    {
                        "key": "morning",
                        "label": "Morning",
                        "type": "select",
                        "options": ["0", "1", "2", "3"],
                        "help": "Dose count in the morning; 0 means no morning dose.",
                    },
                    {
                        "key": "afternoon",
                        "label": "Afternoon",
                        "type": "select",
                        "options": ["0", "1", "2", "3"],
                        "help": "Dose count in the afternoon; 0 means no afternoon dose.",
                    },
                    {
                        "key": "night",
                        "label": "Night",
                        "type": "select",
                        "options": ["0", "1", "2", "3"],
                        "help": "Dose count at night; 0 means no night dose.",
                    },
                    {
                        "key": "quantity",
                        "label": "Quantity",
                        "type": "text",
                        "rules": {"max_length": 64},
                    },
                ],
            },
        ],
        "rules": [],
        "meta": {
            "locale": "en",
            "source": "built_in",
            "domain": "medical",
            "layout": "mediscript",
        },
    },
}

BUILTIN_TEMPLATES: tuple[dict[str, Any], ...] = (
    FINANCIAL_TEMPLATE,
    MEDISCRIPT_TEMPLATE,
)

__all__ = ["BUILTIN_TEMPLATES", "FINANCIAL_TEMPLATE", "MEDISCRIPT_TEMPLATE"]
