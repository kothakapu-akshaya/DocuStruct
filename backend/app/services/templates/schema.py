"""Versioned template/schema definitions and validation (E06 / #15).

A template definition is a JSON object describing flexible scalar fields,
table (line-item) fields and generic cross-field validation rules. Nothing in
this module hardcodes financial document structures: field types, keys,
labels, rules and tables are all data supplied by the caller (or by a
built-in definition registered through the same model).

Validation happens in two layers:

1. Structural: Pydantic models reject unknown keys, wrong value types and
   malformed shapes with a precise error path.
2. Semantic: cross-field checks reject duplicate keys, rules that do not fit
   the field type, invalid regular expressions, out-of-range limits and rule
   references to fields/columns that do not exist.

Both layers raise :class:`TemplateValidationError` carrying a list of
``{"path", "message"}`` error objects so API clients get one consistent
error shape.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

FieldType = Literal["text", "number", "date", "currency", "boolean", "select", "table"]
ScalarFieldType = Literal["text", "number", "date", "currency", "boolean", "select"]

#: All supported field types (for documentation and client discovery).
FIELD_TYPES = ("text", "number", "date", "currency", "boolean", "select", "table")

#: Lifecycle statuses for a template version record.
TEMPLATE_STATUSES = ("draft", "active", "deprecated", "disabled")

#: Statuses that may be requested when creating the first version.
CREATE_STATUSES = ("draft", "active")

#: Prefix reserved for definitions shipped with the application.
BUILTIN_PREFIX = "built_in."

#: Machine key format for fields, columns, groups and rule references.
KEY_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"

#: Identifier format for ``template_id`` (allows dots for built-in ids).
TEMPLATE_ID_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,127}$"

#: Rule keys allowed per scalar field type.
_ALLOWED_RULES: dict[str, frozenset[str]] = {
    "text": frozenset({"pattern", "min_length", "max_length"}),
    "number": frozenset({"min", "max"}),
    "currency": frozenset({"min", "max"}),
    "date": frozenset(),
    "boolean": frozenset(),
    "select": frozenset(),
}

_RULE_KEYS = ("pattern", "min_length", "max_length", "min", "max")


class TemplateValidationError(Exception):
    """Raised when a template definition fails validation."""

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = errors
        super().__init__("; ".join(f"{e['path']}: {e['message']}" for e in errors))


class FieldRules(BaseModel):
    """Type-dependent validation rules attached to one field or column."""

    model_config = ConfigDict(extra="forbid")

    pattern: str | None = Field(default=None, description="Regex for text fields.")
    min_length: int | None = Field(default=None, ge=0)
    max_length: int | None = Field(default=None, ge=0)
    min: float | None = Field(default=None, description="Lower bound for number/currency.")
    max: float | None = Field(default=None, description="Upper bound for number/currency.")


class ColumnDef(BaseModel):
    """One column of a table (line-item) field."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=KEY_PATTERN)
    label: str | None = Field(default=None, max_length=255)
    type: ScalarFieldType
    required: bool = Field(default=False, strict=True)
    help: str | None = Field(default=None, max_length=500)
    default: Any = None
    options: list[str] | None = Field(default=None, max_length=200)
    rules: FieldRules | None = None


class FieldDef(BaseModel):
    """One field of a template: scalar, select or table."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=KEY_PATTERN)
    label: str | None = Field(default=None, max_length=255)
    type: FieldType
    required: bool = Field(default=False, strict=True)
    group: str | None = Field(
        default=None, pattern=KEY_PATTERN, description="Optional grouping key."
    )
    help: str | None = Field(default=None, max_length=500)
    default: Any = None
    options: list[str] | None = Field(default=None, max_length=200)
    rules: FieldRules | None = None
    # Table-only attributes.
    columns: list[ColumnDef] | None = Field(default=None, max_length=100)
    min_rows: int | None = Field(default=None, ge=0)
    max_rows: int | None = Field(default=None, ge=0)


class EqualsRule(BaseModel):
    """Document rule: two scalar fields must carry the same value."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["equals"]
    field_a: str = Field(pattern=KEY_PATTERN)
    field_b: str = Field(pattern=KEY_PATTERN)
    message: str | None = Field(default=None, max_length=500)


class SumEqualsRule(BaseModel):
    """Document rule: a table column sums to a scalar field within tolerance."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["sum_equals"]
    table: str = Field(pattern=KEY_PATTERN)
    column: str = Field(pattern=KEY_PATTERN)
    target_field: str = Field(pattern=KEY_PATTERN)
    tolerance: float = Field(default=0.01, ge=0)
    message: str | None = Field(default=None, max_length=500)


TemplateRule = Annotated[EqualsRule | SumEqualsRule, Field(discriminator="type")]


class TemplateSchema(BaseModel):
    """Full schema definition stored in ``template_versions.schema_json``."""

    model_config = ConfigDict(extra="forbid")

    fields: list[FieldDef] = Field(min_length=1, max_length=200)
    rules: list[TemplateRule] = Field(default_factory=list, max_length=50)
    meta: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Free-form, forward-compatible metadata (for example locale or "
            "profile hints). Must be JSON-serializable."
        ),
    )


def _format_loc(loc: tuple[Any, ...]) -> str:
    """Turn a Pydantic error location into a dotted/bracketed path string."""

    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            parts.append(str(item))
    return ".".join(parts)


def _error(path: str, message: str) -> dict[str, str]:
    return {"path": path, "message": message}


def _check_rules(rules: FieldRules | None, field_type: str, path: str) -> list[dict[str, str]]:
    if rules is None:
        return []
    errors: list[dict[str, str]] = []
    allowed = _ALLOWED_RULES[field_type]
    present = {name: getattr(rules, name) for name in _RULE_KEYS}
    for name, value in present.items():
        if value is None:
            continue
        if name not in allowed:
            errors.append(
                _error(f"{path}.{name}", f"rule '{name}' is not valid for {field_type} fields")
            )
    if rules.pattern is not None:
        try:
            re.compile(rules.pattern)
        except re.error as exc:
            errors.append(_error(f"{path}.pattern", f"invalid regular expression: {exc}"))
    if rules.min is not None and rules.max is not None and rules.min > rules.max:
        errors.append(_error(f"{path}.max", "max must be greater than or equal to min"))
    if (
        rules.min_length is not None
        and rules.max_length is not None
        and rules.min_length > rules.max_length
    ):
        errors.append(
            _error(f"{path}.max_length", "max_length must be greater than or equal to min_length")
        )
    return errors


def _check_default(default: Any, field_type: str, path: str) -> list[dict[str, str]]:
    if default is None:
        return []
    if field_type == "boolean":
        if not isinstance(default, bool):
            return [_error(path, "default must be a boolean")]
    elif field_type in ("number", "currency"):
        if isinstance(default, bool) or not isinstance(default, (int, float)):
            return [_error(path, "default must be a number")]
    elif field_type == "date":
        if not isinstance(default, str):
            return [_error(path, "default must be an ISO date string (YYYY-MM-DD)")]
        try:
            date.fromisoformat(default)
        except ValueError:
            return [_error(path, "default must be an ISO date string (YYYY-MM-DD)")]
    elif field_type in ("text", "select"):
        if not isinstance(default, str):
            return [_error(path, "default must be a string")]
    return []


def _check_options(options: list[str] | None, field_type: str, path: str) -> list[dict[str, str]]:
    if field_type == "select":
        if not options:
            return [_error(path, "select fields require at least one option")]
        seen: set[str] = set()
        for option in options:
            if option in seen:
                return [_error(path, f"duplicate option {option!r}")]
            seen.add(option)
        return []
    if options is not None:
        return [_error(path, "options are only valid for select fields")]
    return []


def _check_default_membership(
    default: Any, options: list[str] | None, path: str
) -> list[dict[str, str]]:
    if default is not None and options and isinstance(default, str) and default not in options:
        return [_error(path, f"default {default!r} is not one of the options")]
    return []


def _check_field(field: FieldDef, path: str) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    if field.type == "table":
        if not field.columns:
            errors.append(_error(f"{path}.columns", "table fields require at least one column"))
        if field.rules is not None:
            errors.append(
                _error(
                    f"{path}.rules",
                    "table fields do not take scalar rules; use document rules instead",
                )
            )
        if field.default is not None:
            errors.append(_error(f"{path}.default", "table fields cannot declare a default value"))
        if field.options is not None:
            errors.append(_error(f"{path}.options", "options are only valid for select fields"))
        if (
            field.min_rows is not None
            and field.max_rows is not None
            and field.min_rows > field.max_rows
        ):
            errors.append(
                _error(f"{path}.min_rows", "min_rows must be less than or equal to max_rows")
            )
        seen: set[str] = set()
        for index, column in enumerate(field.columns or []):
            cpath = f"{path}.columns[{index}]"
            if column.key in seen:
                errors.append(_error(f"{cpath}.key", f"duplicate column key {column.key!r}"))
            seen.add(column.key)
            errors.extend(_check_options(column.options, column.type, f"{cpath}.options"))
            errors.extend(_check_rules(column.rules, column.type, f"{cpath}.rules"))
            errors.extend(_check_default(column.default, column.type, f"{cpath}.default"))
            errors.extend(
                _check_default_membership(column.default, column.options, f"{cpath}.default")
            )
        return errors

    if field.columns is not None:
        errors.append(_error(f"{path}.columns", "columns are only valid for table fields"))
    for attr in ("min_rows", "max_rows"):
        if getattr(field, attr) is not None:
            errors.append(
                _error(f"{path}.{attr}", "row limits are only valid for table fields")
            )
    errors.extend(_check_options(field.options, field.type, f"{path}.options"))
    errors.extend(_check_rules(field.rules, field.type, f"{path}.rules"))
    errors.extend(_check_default(field.default, field.type, f"{path}.default"))
    errors.extend(_check_default_membership(field.default, field.options, f"{path}.default"))
    return errors


def _check_rule(
    rule: TemplateRule,
    path: str,
    scalar_fields: dict[str, FieldDef],
    table_fields: dict[str, FieldDef],
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    if isinstance(rule, EqualsRule):
        known: dict[str, bool] = {}
        for attr in ("field_a", "field_b"):
            ref = getattr(rule, attr)
            exists = ref in scalar_fields
            known[attr] = exists
            if not exists:
                errors.append(_error(f"{path}.{attr}", f"unknown field {ref!r}"))
        if all(known.values()) and rule.field_a == rule.field_b:
            errors.append(
                _error(f"{path}.field_b", "field_a and field_b must be different fields")
            )
        return errors

    table = table_fields.get(rule.table)
    if table is None:
        errors.append(_error(f"{path}.table", f"unknown table field {rule.table!r}"))
    else:
        column = next((c for c in (table.columns or []) if c.key == rule.column), None)
        if column is None:
            errors.append(
                _error(f"{path}.column", f"unknown column {rule.column!r} in table {rule.table!r}")
            )
        elif column.type not in ("number", "currency"):
            errors.append(
                _error(
                    f"{path}.column",
                    f"column {rule.column!r} must be a number or currency column",
                )
            )
    target = scalar_fields.get(rule.target_field)
    if target is None:
        errors.append(_error(f"{path}.target_field", f"unknown field {rule.target_field!r}"))
    elif target.type not in ("number", "currency"):
        errors.append(
            _error(
                f"{path}.target_field",
                f"field {rule.target_field!r} must be a number or currency field",
            )
        )
    return errors


def _semantic_errors(schema: TemplateSchema) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    scalar_fields: dict[str, FieldDef] = {}
    table_fields: dict[str, FieldDef] = {}
    seen: set[str] = set()

    for index, field in enumerate(schema.fields):
        path = f"fields[{index}]"
        if field.key in seen:
            errors.append(_error(f"{path}.key", f"duplicate field key {field.key!r}"))
        seen.add(field.key)
        if field.type == "table":
            table_fields[field.key] = field
        else:
            scalar_fields[field.key] = field
        errors.extend(_check_field(field, path))

    for index, rule in enumerate(schema.rules):
        errors.extend(_check_rule(rule, f"rules[{index}]", scalar_fields, table_fields))
    return errors


def validate_definition(raw: object) -> TemplateSchema:
    """Validate a raw template definition and return the normalized model.

    Raises :class:`TemplateValidationError` with a list of ``{path, message}``
    objects describing every problem found.
    """

    if not isinstance(raw, dict):
        raise TemplateValidationError(
            [_error("schema", "schema must be a JSON object")]
        )
    try:
        model = TemplateSchema.model_validate(raw)
    except ValidationError as exc:
        errors = [
            _error(_format_loc(item["loc"]), item["msg"]) for item in exc.errors()
        ]
        raise TemplateValidationError(errors) from None

    errors = _semantic_errors(model)
    if errors:
        raise TemplateValidationError(errors)
    return model


def dump_schema(schema: TemplateSchema) -> str:
    """Serialize the normalized schema for storage (sorted, stable JSON)."""

    return json.dumps(
        schema.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, indent=2
    )


def compute_checksum(schema: TemplateSchema) -> str:
    """SHA-256 over the canonical (compact, key-sorted) normalized schema."""

    payload = json.dumps(
        schema.model_dump(mode="json"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "BUILTIN_PREFIX",
    "CREATE_STATUSES",
    "ColumnDef",
    "EqualsRule",
    "FIELD_TYPES",
    "FieldDef",
    "FieldRules",
    "KEY_PATTERN",
    "TEMPLATE_ID_PATTERN",
    "TEMPLATE_STATUSES",
    "TemplateRule",
    "TemplateSchema",
    "TemplateValidationError",
    "SumEqualsRule",
    "compute_checksum",
    "dump_schema",
    "validate_definition",
]
