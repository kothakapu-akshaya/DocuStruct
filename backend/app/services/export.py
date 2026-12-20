"""Safe CSV, JSON, XLSX and TXT export of stored document records.

Spreadsheet exports neutralise formula injection (cells beginning with
``=``, ``+``, ``-`` or ``@`` are prefixed with an apostrophe), strip control
characters that break XLSX XML, and truncate to the spreadsheet cell limit.
"""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from typing import Any, Iterable

from openpyxl import Workbook

EXPORT_FORMATS = ("csv", "json", "xlsx", "txt")
_MAX_CELL = 32_767
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

DOCUMENT_COLUMNS = (
    "id",
    "filename",
    "source_type",
    "page_count",
    "category",
    "classifier_category",
    "category_override",
    "route",
    "template_id",
    "template_version",
    "financial",
    "validation_status",
    "review_required",
    "merchant",
    "customer",
    "document_id",
    "document_date",
    "total",
    "currency",
    "line_item_count",
    "table_count",
    "correction_count",
    "full_text",
    "created_at",
    "updated_at",
)

LINE_ITEM_COLUMNS = (
    "document_id",
    "line_index",
    "description",
    "quantity",
    "unit_price",
    "amount",
    "flags",
    "needs_review",
)

CORRECTION_COLUMNS = (
    "document_id",
    "correction_id",
    "target_type",
    "target_name",
    "item_index",
    "old_value",
    "new_value",
    "reason",
    "created_at",
)

FIELD_COLUMNS = (
    "document_id",
    "key",
    "label",
    "type",
    "value",
    "status",
    "required",
    "confidence",
    "needs_review",
)

TABLE_COLUMNS = (
    "document_id",
    "table",
    "row_index",
    "column",
    "value",
    "status",
)


def _plain(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return _CONTROL.sub("", str(value))


def _spreadsheet_safe(value: Any, *, max_length: int = _MAX_CELL) -> str:
    text = _plain(value)[:max_length]
    if text.lstrip()[:1] in {"=", "+", "-", "@", "\t", "\r"}:
        return "'" + text
    return text


def _document_row(record: dict[str, Any]) -> dict[str, Any]:
    summary = record.get("extraction_summary") or {}
    extraction = record.get("extraction") or {}
    return {
        "id": record.get("id"),
        "filename": record.get("filename"),
        "source_type": record.get("source_type"),
        "page_count": record.get("page_count"),
        "category": record.get("category"),
        "classifier_category": record.get("classifier_category"),
        "category_override": record.get("category_override"),
        "route": record.get("route"),
        "template_id": record.get("template_id"),
        "template_version": record.get("template_version"),
        "financial": record.get("financial"),
        "validation_status": record.get("validation_status"),
        "review_required": record.get("review_required"),
        "merchant": summary.get("merchant"),
        "customer": summary.get("customer"),
        "document_id": summary.get("document_id"),
        "document_date": summary.get("document_date"),
        "total": summary.get("total"),
        "currency": summary.get("currency"),
        "line_item_count": record.get("line_item_count"),
        "table_count": record.get("table_count"),
        "correction_count": record.get("correction_count"),
        "full_text": record.get("full_text"),
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "line_items": extraction.get("line_items") or [],
        "fields": extraction.get("fields") or {},
        "tables": extraction.get("tables") or {},
    }


def _csv_bytes(records: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(
        DOCUMENT_COLUMNS + ("line_items_json", "dynamic_fields_json", "tables_json")
    )
    for record in records:
        row = _document_row(record)
        values = [_spreadsheet_safe(row.get(column)) for column in DOCUMENT_COLUMNS]
        values.append(_spreadsheet_safe(row["line_items"]))
        values.append(_spreadsheet_safe(row["fields"]))
        values.append(_spreadsheet_safe(row["tables"]))
        writer.writerow(values)
    return buffer.getvalue().encode("utf-8")


def _json_bytes(records: list[dict[str, Any]]) -> bytes:
    payload = records[0] if len(records) == 1 else records
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def _xlsx_bytes(records: list[dict[str, Any]]) -> bytes:
    workbook = Workbook()
    documents = workbook.active
    documents.title = "Documents"
    documents.append(list(DOCUMENT_COLUMNS))
    line_items_sheet = workbook.create_sheet("Line Items")
    line_items_sheet.append(list(LINE_ITEM_COLUMNS))
    corrections_sheet = workbook.create_sheet("Corrections")
    corrections_sheet.append(list(CORRECTION_COLUMNS))
    fields_sheet = workbook.create_sheet("Fields")
    fields_sheet.append(list(FIELD_COLUMNS))
    tables_sheet = workbook.create_sheet("Tables")
    tables_sheet.append(list(TABLE_COLUMNS))

    for record in records:
        row = _document_row(record)
        documents.append(
            [_spreadsheet_safe(row.get(column)) for column in DOCUMENT_COLUMNS]
        )
        for key, field in row["fields"].items():
            if not isinstance(field, dict):
                continue
            fields_sheet.append(
                [
                    _spreadsheet_safe(record.get("id")),
                    _spreadsheet_safe(key),
                    _spreadsheet_safe(field.get("label")),
                    _spreadsheet_safe(field.get("type")),
                    _spreadsheet_safe(field.get("value")),
                    _spreadsheet_safe(field.get("status")),
                    _spreadsheet_safe(field.get("required")),
                    _spreadsheet_safe(field.get("confidence")),
                    _spreadsheet_safe(field.get("needs_review")),
                ]
            )
        for table_key, table in row["tables"].items():
            if not isinstance(table, dict):
                continue
            for table_row in table.get("rows") or []:
                for column, cell in (table_row.get("cells") or {}).items():
                    if not isinstance(cell, dict):
                        continue
                    tables_sheet.append(
                        [
                            _spreadsheet_safe(record.get("id")),
                            _spreadsheet_safe(table_key),
                            _spreadsheet_safe(table_row.get("index")),
                            _spreadsheet_safe(column),
                            _spreadsheet_safe(cell.get("value")),
                            _spreadsheet_safe(cell.get("status")),
                        ]
                    )
        for item in row["line_items"]:
            line_items_sheet.append(
                [
                    _spreadsheet_safe(record.get("id")),
                    _spreadsheet_safe(item.get("index")),
                    _spreadsheet_safe(item.get("description")),
                    _spreadsheet_safe(item.get("quantity")),
                    _spreadsheet_safe(item.get("unit_price")),
                    _spreadsheet_safe(item.get("amount")),
                    _spreadsheet_safe(item.get("flags")),
                    _spreadsheet_safe(item.get("needs_review")),
                ]
            )
        for correction in record.get("corrections") or []:
            corrections_sheet.append(
                [
                    _spreadsheet_safe(record.get("id")),
                    _spreadsheet_safe(correction.get("id")),
                    _spreadsheet_safe(correction.get("target_type")),
                    _spreadsheet_safe(correction.get("target_name")),
                    _spreadsheet_safe(correction.get("item_index")),
                    _spreadsheet_safe(correction.get("old_value")),
                    _spreadsheet_safe(correction.get("new_value")),
                    _spreadsheet_safe(correction.get("reason")),
                    _spreadsheet_safe(correction.get("created_at")),
                ]
            )

    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _txt_bytes(records: list[dict[str, Any]]) -> bytes:
    blocks: list[str] = []
    for record in records:
        row = _document_row(record)
        summary = record.get("extraction_summary") or {}
        lines = [
            f"Document: {_plain(record.get('filename'))}",
            f"Record ID: {record.get('id')}",
            f"Category: {record.get('category')} (classifier: {record.get('classifier_category')})",
            f"Route: {record.get('route')} | Financial: {record.get('financial')}",
            f"Template: {_plain(record.get('template_id'))} "
            f"(version {_plain(record.get('template_version'))})",
            f"Validation: {record.get('validation_status')} | Review required: {record.get('review_required')}",
            f"Created: {record.get('created_at')} | Updated: {record.get('updated_at')}",
            "",
            "Fields:",
            f"  Merchant: {_plain(summary.get('merchant'))}",
            f"  Customer: {_plain(summary.get('customer'))}",
            f"  Document ID: {_plain(summary.get('document_id'))}",
            f"  Document date: {_plain(summary.get('document_date'))}",
            f"  Total: {_plain(summary.get('total'))} {_plain(summary.get('currency'))}",
            "",
            "Line items:",
        ]
        items = row["line_items"]
        if not items:
            lines.append("  (none)")
        for item in items:
            lines.append(
                f"  {item.get('index')}. {_plain(item.get('description'))} | "
                f"qty {_plain(item.get('quantity'))} | "
                f"unit {_plain(item.get('unit_price'))} | "
                f"amount {_plain(item.get('amount'))}"
            )
        lines.extend(["", "Template fields:"])
        fields = row["fields"]
        if not fields:
            lines.append("  (none)")
        for key, field in fields.items():
            if isinstance(field, dict):
                lines.append(
                    f"  {key}: {_plain(field.get('value'))} "
                    f"[{_plain(field.get('status'))}]"
                )
        lines.extend(["", "Tables:"])
        tables = row["tables"]
        if not tables:
            lines.append("  (none)")
        for table_key, table in tables.items():
            if not isinstance(table, dict):
                continue
            lines.append(f"  {table_key}:")
            for table_row in table.get("rows") or []:
                cells = table_row.get("cells") or {}
                rendered = " | ".join(
                    f"{column}={_plain(cell.get('value'))}"
                    for column, cell in cells.items()
                    if isinstance(cell, dict)
                )
                lines.append(f"    row {table_row.get('index')}: {rendered}")
        lines.extend(
            ["", "Full text:", str(record.get("full_text") or "") or "(none)"]
        )
        validation = (record.get("extraction") or {}).get("validation") or {}
        lines.extend(
            [
                "",
                f"Validation: {validation.get('status')} — {_plain(validation.get('summary'))}",
                f"Corrections: {len(record.get('corrections') or [])}",
                "",
                "-" * 72,
            ]
        )
        blocks.append("\n".join(lines))
    return ("\n".join(blocks) + "\n").encode("utf-8")


def export_records(
    records: Iterable[dict[str, Any]], export_format: str
) -> tuple[bytes, str, str]:
    """Return ``(payload, media_type, extension)`` for the requested format."""

    normalized = export_format.lower().strip()
    if normalized not in EXPORT_FORMATS:
        raise ValueError(f"unsupported export format {export_format!r}")
    items = list(records)
    if normalized == "csv":
        return _csv_bytes(items), "text/csv; charset=utf-8", "csv"
    if normalized == "json":
        return _json_bytes(items), "application/json; charset=utf-8", "json"
    if normalized == "xlsx":
        return (
            _xlsx_bytes(items),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "xlsx",
        )
    return _txt_bytes(items), "text/plain; charset=utf-8", "txt"


def export_filename(extension: str, document_id: str | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    if document_id:
        return f"docustruct-{document_id[:8]}-{stamp}.{extension}"
    return f"docustruct-documents-{stamp}.{extension}"


__all__ = [
    "DOCUMENT_COLUMNS",
    "EXPORT_FORMATS",
    "export_filename",
    "export_records",
]
