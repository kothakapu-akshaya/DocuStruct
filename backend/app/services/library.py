"""Persistent document library service.

Stores uploads and processing results, serves searchable read models, applies
manual corrections atomically, and revalidates financial values without
mutating the original OCR or extraction evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.db import repository
from app.db.models import Document, utc_now_iso
from app.services.classification.labels import LABELS
from app.services.corrections import LINE_ITEM_FIELDS, apply_corrections
from app.services import medical as medical_service
from app.services.processing import ProcessingResult

_SAFE_EXTENSION = re.compile(r"^\.[a-z0-9]{1,10}$")
_IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}


class LibraryError(ValueError):
    """Raised when a library operation is invalid."""


def _documents_dir(storage_dir: str) -> Path:
    directory = (Path(storage_dir).expanduser().resolve() / "documents")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _safe_extension(filename: str, source_type: str) -> str:
    suffix = Path(filename).suffix.lower()
    if _SAFE_EXTENSION.match(suffix):
        return suffix
    return ".pdf" if source_type == "pdf" else ".bin"


def stored_path(storage_dir: str, stored_name: str) -> Path:
    """Resolve a stored file name with path-containment checking."""

    base = _documents_dir(storage_dir)
    candidate = (base / stored_name).resolve()
    if candidate.parent != base:
        raise LibraryError("invalid stored file reference")
    return candidate


def _write_upload(directory: Path, stored_name: str, data: bytes) -> None:
    target = directory / stored_name
    temporary = directory / f".{stored_name}.tmp"
    temporary.write_bytes(data)
    os.replace(temporary, target)


def _extraction_search_text(extraction: dict[str, Any]) -> list[str]:
    parts: list[str] = [
        str(extraction.get("category") or ""),
        str(extraction.get("route") or ""),
        str(extraction.get("original_text") or ""),
        str(extraction.get("full_text") or ""),
    ]
    for name, field in (extraction.get("fields") or {}).items():
        parts.extend([name, str(field.get("value") or ""), str(field.get("raw_value") or "")])
    for field in extraction.get("tax_ids") or []:
        parts.extend([str(field.get("name") or ""), str(field.get("value") or "")])
    for item in extraction.get("line_items") or []:
        parts.append(str(item.get("description") or ""))
    for item in (extraction.get("generic") or {}).get("key_values") or []:
        parts.extend([str(item.get("key") or ""), str(item.get("value") or "")])
    for table in (extraction.get("tables") or {}).values():
        if not isinstance(table, dict):
            continue
        parts.extend([str(table.get("key") or ""), str(table.get("label") or "")])
        for row in table.get("rows") or []:
            for column, cell in (row.get("cells") or {}).items():
                parts.extend([str(column), str(cell.get("value") or "")])
    for entity in extraction.get("entities") or []:
        parts.extend(
            [
                str(entity.get("label") or entity.get("type") or ""),
                str(entity.get("text") or entity.get("value") or ""),
            ]
        )
    return parts


def build_search_text(
    filename: str, ocr: dict[str, Any], extraction: dict[str, Any], full_text: str = ""
) -> str:
    parts = [filename, str(ocr.get("text") or ""), str(full_text)] + _extraction_search_text(
        extraction
    )
    return " ".join(part for part in parts if part).lower()


def create_document(
    session: Session,
    result: ProcessingResult,
    data: bytes,
    *,
    storage_dir: str,
    settings=None,
) -> Document:
    """Persist one processed upload and its immutable originals."""

    document_id = str(uuid.uuid4())
    source_type = result.source_type
    stored_name = f"{document_id}{_safe_extension(result.filename, source_type)}"
    directory = _documents_dir(storage_dir)
    _write_upload(directory, stored_name, data)

    ocr = result.ocr.to_dict()
    classification = result.classification.to_dict()
    extraction = result.extraction.to_dict()
    now = utc_now_iso()
    template_id = getattr(result, "template_id", None)
    full_text = getattr(result, "full_text", "") or str(ocr.get("text") or "")
    if not full_text:
        full_text = "\n\n".join(
            str(page.get("ocr", {}).get("text") or "") for page in ocr.get("pages") or []
        )
    financial = bool(extraction.get("financial")) or bool(
        getattr(result, "financial_template", False)
    )

    document = Document(
        id=document_id,
        filename=result.filename[:255] or "upload",
        stored_name=stored_name,
        source_type=source_type,
        page_count=result.ocr.page_count,
        file_size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        category=extraction.get("category") or classification.get("category") or "general_document",
        category_override=None,
        route=extraction.get("route")
        or ("template_extraction" if template_id else ""),
        financial=financial,
        review_required=bool(extraction.get("review_required")),
        validation_status=str(
            (extraction.get("validation") or {}).get("status", "not_applicable")
        ),
        original_ocr_json=json.dumps(ocr, ensure_ascii=False),
        classification_json=json.dumps(classification, ensure_ascii=False),
        original_extraction_json=json.dumps(extraction, ensure_ascii=False),
        current_extraction_json=json.dumps(extraction, ensure_ascii=False),
        processing_json=json.dumps(
            {
                "duration_ms": round(result.duration_ms, 2),
                "stages_ms": {
                    key: round(value, 2)
                    for key, value in result.stages_ms.items()
                },
                "template_id": template_id,
                "template_version": getattr(result, "template_version", None),
                "schema_version": getattr(result, "schema_version", None),
                "model_version": getattr(result, "model_version", None),
                "ocr_engine": ocr.get("engine"),
                "handwriting": bool(getattr(result, "handwriting", False)),
            },
            ensure_ascii=False,
        ),
        template_id=template_id,
        template_version=getattr(result, "template_version", None),
        full_text=full_text,
        search_text=build_search_text(result.filename, ocr, extraction, full_text),
        created_at=now,
        updated_at=now,
    )
    try:
        session.add(document)
        # The child rows reference the document by id, so the parent row must
        # exist first (SQLite enforces foreign keys immediately).
        session.flush()
        # Audit provenance and calibration input for the stored record (#23).
        repository.add_audit_event(
            session,
            document_id=document_id,
            event_type="processed",
            template_id=template_id,
            template_version=getattr(result, "template_version", None),
            schema_version=getattr(result, "schema_version", None),
            model_version=getattr(result, "model_version", None),
            payload={
                "ocr_engine": ocr.get("engine"),
                "handwriting": bool(getattr(result, "handwriting", False)),
                "page_count": result.ocr.page_count,
                "category": document.category,
                "review_required": document.review_required,
            },
            created_at=now,
        )
        repository.add_confidence_observation(
            session,
            document_id=document_id,
            scope="document",
            predicted_label=document.category,
            confidence=extraction.get("confidence"),
            needs_review=document.review_required,
            source="processing",
            created_at=now,
        )
        session.commit()
    except Exception:
        session.rollback()
        (directory / stored_name).unlink(missing_ok=True)
        raise
    session.refresh(document)
    return document


def _load_json(value: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except (TypeError, ValueError):  # pragma: no cover - corrupt local row
        return {}
    return payload if isinstance(payload, dict) else {}


def _field_value(extraction: dict[str, Any], name: str) -> str | None:
    field = (extraction.get("fields") or {}).get(name)
    return field.get("value") if field else None


def document_summary(document: Document) -> dict[str, Any]:
    """Return the compact read model used by lists and exports."""

    extraction = _load_json(document.current_extraction_json)
    return {
        "id": document.id,
        "filename": document.filename,
        "source_type": document.source_type,
        "page_count": document.page_count,
        "file_size": document.file_size,
        "category": document.effective_category,
        "classifier_category": document.category,
        "category_override": document.category_override,
        "route": document.route,
        "financial": document.financial,
        "validation_status": document.validation_status,
        "review_required": document.review_required,
        "extraction_summary": {
            "merchant": _field_value(extraction, "merchant"),
            "customer": _field_value(extraction, "customer"),
            "document_id": _field_value(extraction, "document_id"),
            "document_date": _field_value(extraction, "document_date"),
            "total": _field_value(extraction, "total"),
            "currency": _field_value(extraction, "currency")
            or (extraction.get("currency") or {}).get("code"),
        },
        "line_item_count": len(extraction.get("line_items") or []),
        "table_count": len(extraction.get("tables") or {}),
        "template_id": document.template_id,
        "template_version": document.template_version,
        "correction_count": len(document.corrections),
        "created_at": document.created_at,
        "updated_at": document.updated_at,
    }


def document_detail(document: Document) -> dict[str, Any]:
    """Return the full read model including immutable originals."""

    summary = document_summary(document)
    summary.update(
        {
            "sha256": document.sha256,
            "classification": _load_json(document.classification_json),
            "ocr": _load_json(document.original_ocr_json),
            "original_extraction": _load_json(document.original_extraction_json),
            "extraction": _load_json(document.current_extraction_json),
            "processing": _load_json(document.processing_json),
            "full_text": document.full_text or "",
            "corrections": [item.to_dict() for item in document.corrections],
        }
    )
    return summary


def export_record(document: Document, *, include_ocr: bool = False) -> dict[str, Any]:
    """Return one self-contained export record."""

    summary = document_summary(document)
    summary.update(
        {
            "sha256": document.sha256,
            "classification": _load_json(document.classification_json),
            "original_extraction": _load_json(document.original_extraction_json),
            "extraction": _load_json(document.current_extraction_json),
            "full_text": document.full_text or "",
            "corrections": [item.to_dict() for item in document.corrections],
        }
    )
    if include_ocr:
        summary["ocr"] = _load_json(document.original_ocr_json)
        summary["processing"] = _load_json(document.processing_json)
    return summary


def _old_field_value(extraction: dict[str, Any], name: str) -> str | None:
    return _field_value(extraction, name)


def _old_line_item_value(
    extraction: dict[str, Any], index: int, field: str
) -> str | None:
    item = next(
        (
            item
            for item in extraction.get("line_items") or []
            if int(item.get("index", -1)) == index
        ),
        None,
    )
    return item.get(field) if item else None


def _old_cell_value(
    extraction: dict[str, Any], table_key: str, column: str, index: int
) -> str | None:
    table = (extraction.get("tables") or {}).get(table_key)
    if not isinstance(table, dict):
        return None
    row = next(
        (
            row
            for row in table.get("rows") or []
            if int(row.get("index", -1)) == index
        ),
        None,
    )
    if row is None:
        return None
    cell = (row.get("cells") or {}).get(column)
    return cell.get("value") if isinstance(cell, dict) else None


def apply_correction_request(
    session: Session,
    document: Document,
    *,
    category: str | None,
    category_provided: bool,
    fields: list[dict[str, Any]],
    line_items: list[dict[str, Any]],
    reason: str | None,
    table_cells: list[dict[str, Any]] | None = None,
    settings=None,
) -> tuple[Document, dict[str, Any]]:
    """Validate and persist a correction batch in one transaction."""

    from app.core.config import get_settings

    cfg = settings or get_settings()
    try:
        original = _load_json(document.original_extraction_json)
        effective = _load_json(document.current_extraction_json)
        existing = [
            item.to_dict() for item in repository.list_corrections(session, document.id)
        ]
        table_cells = table_cells or []

        if category_provided and category is not None and category not in LABELS:
            raise LibraryError(f"unsupported category {category!r}")
        if not fields and not line_items and not table_cells and not category_provided:
            raise LibraryError("no corrections were provided")

        prospective: list[dict[str, Any]] = []
        now = utc_now_iso()
        new_override = document.category_override
        if category_provided:
            prospective.append(
                {
                    "target_type": "category",
                    "target_name": "category",
                    "item_index": None,
                    "old_value": document.category_override,
                    "new_value": category,
                }
            )
            new_override = category

        for correction in fields:
            name = correction["field"]
            value = correction.get("value")
            if name not in (original.get("fields") or {}):
                raise LibraryError(f"unknown field {name!r}")
            prospective.append(
                {
                    "target_type": "field",
                    "target_name": name,
                    "item_index": None,
                    "old_value": _old_field_value(effective, name),
                    "new_value": value,
                }
            )

        original_items = original.get("line_items") or []
        valid_indexes = {int(item.get("index", -1)) for item in original_items}
        for correction in line_items:
            index = int(correction["index"])
            if index not in valid_indexes:
                raise LibraryError(f"unknown line item index {index}")
            for field in LINE_ITEM_FIELDS:
                if field not in correction:
                    continue
                prospective.append(
                    {
                        "target_type": "line_item",
                        "target_name": field,
                        "item_index": index,
                        "old_value": _old_line_item_value(effective, index, field),
                        "new_value": correction[field],
                    }
                )

        original_tables = original.get("tables") or {}
        for correction in table_cells:
            table_key = str(correction.get("table") or "")
            column = str(correction.get("column") or "")
            index = int(correction.get("row", -1))
            table = original_tables.get(table_key)
            if not isinstance(table, dict):
                raise LibraryError(f"unknown table {table_key!r}")
            row = next(
                (
                    row
                    for row in table.get("rows") or []
                    if int(row.get("index", -1)) == index
                ),
                None,
            )
            if row is None:
                raise LibraryError(f"unknown table row {index} for table {table_key!r}")
            if column not in (row.get("cells") or {}):
                raise LibraryError(
                    f"unknown table column {column!r} for table {table_key!r}"
                )
            prospective.append(
                {
                    "target_type": "table_cell",
                    "target_name": f"{table_key}:{column}",
                    "item_index": index,
                    "old_value": _old_cell_value(effective, table_key, column, index),
                    "new_value": correction.get("value"),
                }
            )

        value_targets = {
            item["target_type"]
            for item in prospective
            if item["target_type"] != "category"
        }

        candidate = existing + prospective
        new_extraction = apply_corrections(
            original,
            candidate,
            category_override=new_override,
            money_tolerance=Decimal(str(cfg.extraction_money_tolerance)),
            confidence_threshold=cfg.extraction_confidence_threshold,
        )

        for correction in prospective:
            repository.add_correction(
                session,
                document,
                target_type=correction["target_type"],
                target_name=correction["target_name"],
                item_index=correction["item_index"],
                old_value=correction["old_value"],
                new_value=correction["new_value"],
                reason=reason,
                created_at=now,
            )
        if category_provided:
            document.category_override = category
        document.current_extraction_json = json.dumps(new_extraction, ensure_ascii=False)
        document.validation_status = str(
            (new_extraction.get("validation") or {}).get("status", "not_applicable")
        )
        document.review_required = bool(new_extraction.get("review_required"))
        document.updated_at = now
        document.search_text = build_search_text(
            document.filename,
            _load_json(document.original_ocr_json),
            new_extraction,
            document.full_text or "",
        )

        invalidated_verification = False
        if value_targets and medical_service.document_requires_verification(document):
            # A relevant correction changes the extracted values, so the human
            # sign-off recorded for the previous payload no longer applies.
            invalidated_verification = repository.delete_medical_verification(
                session, "document", document.id
            )
        repository.add_audit_event(
            session,
            document_id=document.id,
            event_type="correction",
            template_id=document.template_id,
            template_version=document.template_version,
            payload={
                "targets": sorted(value_targets),
                "correction_count": len(prospective),
                "reason": reason,
                "medical_verification_invalidated": invalidated_verification,
            },
            created_at=now,
        )
        session.commit()
        session.refresh(document)
        return document, new_extraction
    except Exception:
        session.rollback()
        raise


def review_reason_codes(document: Document) -> list[str]:
    """Derive stable reason codes explaining why a record needs review (#23)."""

    extraction = _load_json(document.current_extraction_json)
    review = extraction.get("review") if isinstance(extraction.get("review"), dict) else {}
    codes: list[str] = [
        str(reason) for reason in review.get("reasons") or [] if reason
    ]
    threshold = review.get("confidence_threshold")
    if threshold is None:
        from app.core.config import get_settings

        threshold = get_settings().extraction_confidence_threshold

    fields = extraction.get("fields") or {}
    missing_required = [
        name
        for name, field in fields.items()
        if isinstance(field, dict)
        and field.get("required")
        and not field.get("value")
    ]
    if missing_required:
        codes.append("missing_required_field")
    low_confidence = [
        name
        for name, field in fields.items()
        if isinstance(field, dict)
        and field.get("value")
        and field.get("confidence") is not None
        and float(field["confidence"]) < float(threshold)
    ]
    if low_confidence:
        codes.append("low_confidence_field")
    tables = extraction.get("tables") or {}
    if any(
        isinstance(table, dict) and table.get("status") not in (None, "ok")
        for table in tables.values()
    ):
        codes.append("table_status_not_ok")
    if any(
        isinstance(table, dict)
        for table in tables.values()
    ) and any(
        row.get("needs_review")
        for table in tables.values()
        if isinstance(table, dict)
        for row in table.get("rows") or []
    ):
        codes.append("table_row_needing_review")
    if document.validation_status in ("mismatch", "insufficient_data"):
        codes.append(f"validation_{document.validation_status}")
    if medical_service.document_requires_verification(document):
        codes.append("medical_verification_required")
        block = medical_service.document_medical_block(document) or {}
        if block.get("uncertain_entries"):
            codes.append("medical_uncertain_entries")
    seen: set[str] = set()
    ordered: list[str] = []
    for code in codes:
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return ordered


def review_queue_entry(document: Document) -> dict[str, Any]:
    """One review-queue row: the record plus its reason codes."""

    extraction = _load_json(document.current_extraction_json)
    codes = review_reason_codes(document)
    block = medical_service.document_medical_block(document)
    return {
        "id": document.id,
        "filename": document.filename,
        "category": document.effective_category,
        "template_id": document.template_id,
        "template_version": document.template_version,
        "validation_status": document.validation_status,
        "review_required": document.review_required,
        "confidence": extraction.get("confidence"),
        "reason_codes": codes,
        "uncertain_entry_count": len(block.get("uncertain_entries") or [])
        if block
        else 0,
        "medical": block is not None,
        "line_item_count": len(extraction.get("line_items") or []),
        "table_count": len(extraction.get("tables") or {}),
        "correction_count": len(document.corrections),
        "updated_at": document.updated_at,
    }


def list_review_queue(
    session: Session, *, reason: str | None = None, limit: int = 20, offset: int = 0
) -> tuple[list[dict[str, Any]], int]:
    """Return one page of the review queue with reason codes (#23)."""

    candidates = repository.list_review_candidates(session)
    entries = [
        review_queue_entry(document)
        for document in candidates
        if reason is None or reason in review_reason_codes(document)
    ]
    total = len(entries)
    return entries[offset : offset + limit], total


def delete_document(
    session: Session, document: Document, *, storage_dir: str
) -> None:
    """Delete a document row and its stored original file."""

    stored_name = document.stored_name
    session.delete(document)
    session.commit()
    try:
        stored_path(storage_dir, stored_name).unlink(missing_ok=True)
    except LibraryError:  # pragma: no cover - corrupt local row
        pass


def media_type_for(document: Document) -> str:
    suffix = Path(document.stored_name).suffix.lower()
    return _IMAGE_MEDIA_TYPES.get(suffix, "application/octet-stream")


__all__ = [
    "LibraryError",
    "apply_correction_request",
    "build_search_text",
    "create_document",
    "delete_document",
    "document_detail",
    "document_summary",
    "export_record",
    "list_review_queue",
    "media_type_for",
    "review_queue_entry",
    "review_reason_codes",
    "stored_path",
]
