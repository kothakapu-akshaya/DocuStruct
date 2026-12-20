"""Medical verification gate for MediScript templates (E12 / #21).

Two responsibilities:

1. **Flagging** — turn a template-extraction result produced for a medical
   template (``meta.domain == "medical"``) into an explicit ``medical``
   review block: which entries are uncertain (low confidence, missing
   required, ambiguous/invalid, validation-failed) and the standing rule that
   medical values are never guessed.
2. **Enforcement** — a human verification record must exist in the database
   before a medical extraction may be finalized (``/api/processing/medical/
   finalize``) or a medical document exported (``/documents/{id}/export``,
   ``/documents/export``). Verification is bound to a fingerprint of the
   extracted values, so any later change to the payload invalidates it.

Synthetic fixtures only: no PHI or real medical records are read, written or
published by this module.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Iterable

from app.services.extraction.template_engine import TemplateExtractionResult
from app.services.templates.schema import TemplateSchema

MEDISCRIPT_TEMPLATE_ID = "built_in.mediscript"
MEDICAL_DOMAIN = "medical"

#: Standing policy echoed to API consumers.
MEDICAL_POLICY = (
    "Medical values are never guessed: missing, unparsable, ambiguous or "
    "low-confidence entries stay flagged and require human verification "
    "before finalization or export."
)

#: Validation statuses that are not failures.
_PASSING_CHECK_STATUSES = frozenset(
    {"pass", "ok", "not_applicable", "skipped", "insufficient_data", "pending"}
)


class MedicalPayloadError(ValueError):
    """Raised when a payload is not a medical extraction result."""


class MedicalVerificationRequired(Exception):
    """Raised when a medical finalization/export lacks human verification."""

    def __init__(self, detail: dict[str, Any]) -> None:
        self.detail = detail
        super().__init__(str(detail.get("message", "medical verification required")))


# --------------------------------------------------------------------------
# Template classification
# --------------------------------------------------------------------------


def is_medical_schema(schema: TemplateSchema) -> bool:
    """True when a validated template schema belongs to the medical domain."""

    meta = schema.meta or {}
    return str(meta.get("domain", "")).strip().lower() == MEDICAL_DOMAIN


def is_medical_template_id(template_id: str | None) -> bool:
    """True for the built-in MediScript template id."""

    return template_id == MEDISCRIPT_TEMPLATE_ID


# --------------------------------------------------------------------------
# Flagging
# --------------------------------------------------------------------------


def _uncertain_entries(result: TemplateExtractionResult) -> list[dict[str, Any]]:
    """Collect every entry that a human must verify, with stable ids."""

    review = result.review if isinstance(result.review, dict) else {}
    threshold = review.get("confidence_threshold")
    entries: list[dict[str, Any]] = []

    for key, item in result.fields.items():
        reasons = list(item.confidence_reasons)
        if item.status != "ok":
            reasons.append(f"status_{item.status}")
        if (
            item.value is not None
            and item.confidence is not None
            and threshold is not None
            and item.confidence < float(threshold)
        ):
            reasons.append("low_confidence")
        if item.needs_review or reasons:
            entries.append(
                {
                    "id": f"field:{key}",
                    "kind": "field",
                    "key": key,
                    "status": item.status,
                    "value": item.value,
                    "reasons": sorted(set(reasons)),
                }
            )

    for key, table in result.tables.items():
        if table.status != "ok":
            entries.append(
                {
                    "id": f"table:{key}",
                    "kind": "table",
                    "key": key,
                    "status": table.status,
                    "reasons": list(table.flags) or ["table_status_" + table.status],
                }
            )
        for row in table.rows:
            bad_cells = [
                cell.column
                for cell in row.cells.values()
                if cell.status != "ok" or cell.value is None
            ]
            if row.needs_review or bad_cells:
                entries.append(
                    {
                        "id": f"table:{key}:row:{row.index}",
                        "kind": "table_row",
                        "key": key,
                        "index": row.index,
                        "status": "review",
                        "reasons": (
                            ["low_confidence"]
                            if not bad_cells
                            else [f"cell_{c}" for c in bad_cells]
                        ),
                    }
                )

    for check in result.validation.checks:
        if check.status.lower() not in _PASSING_CHECK_STATUSES:
            entries.append(
                {
                    "id": f"validation:{check.name}",
                    "kind": "validation",
                    "key": check.name,
                    "status": check.status,
                    "reasons": [check.message or check.status],
                }
            )

    return entries


def medical_block(
    result: TemplateExtractionResult,
    schema: TemplateSchema | None = None,
    *,
    template_id: str | None = None,
) -> dict[str, Any]:
    """Build the ``medical`` review block attached to extraction responses."""

    resolved_template_id = template_id or result.template_id
    return {
        "domain": MEDICAL_DOMAIN,
        "template_id": resolved_template_id,
        "layout": "mediscript" if is_medical_template_id(resolved_template_id) else None,
        "human_verification_required": True,
        "finalization": {
            "allowed": False,
            "reason": "human_verification_required",
        },
        "uncertain_entries": _uncertain_entries(result),
        "policy": MEDICAL_POLICY,
        "synthetic_fixture_only": True,
    }


def annotate_medical_result(
    result: TemplateExtractionResult,
    schema: TemplateSchema,
    *,
    template_id: str | None = None,
) -> TemplateExtractionResult:
    """Attach the medical block to a result and force the review flag."""

    if not is_medical_schema(schema):
        return result
    block = medical_block(result, schema, template_id=template_id)
    review = dict(result.review) if isinstance(result.review, dict) else {}
    review["medical"] = block
    review["required"] = True
    result.review = review
    result.review_required = True
    return result


# --------------------------------------------------------------------------
# Payload inspection (stateless extraction results)
# --------------------------------------------------------------------------


def payload_medical_block(payload: Any) -> dict[str, Any] | None:
    """Return the ``medical`` block of an extraction response, if any."""

    if not isinstance(payload, dict):
        return None
    block = payload.get("medical")
    if isinstance(block, dict) and block.get("human_verification_required"):
        return block
    return None


def payload_uncertain_ids(payload: dict[str, Any]) -> list[str]:
    block = payload_medical_block(payload)
    if block is None:
        raise MedicalPayloadError(
            "payload is not a medical extraction result "
            "(missing medical.human_verification_required block)"
        )
    return [str(entry.get("id")) for entry in block.get("uncertain_entries", [])]


def extraction_fingerprint(payload: dict[str, Any]) -> str:
    """Stable hash of the extracted values/statuses of one payload.

    A verification record is bound to this fingerprint, so editing any value
    (or re-extracting with different output) invalidates prior verification.
    """

    canonical: dict[str, Any] = {"fields": {}, "tables": {}}
    fields = payload.get("fields")
    if isinstance(fields, dict):
        for key, item in sorted(fields.items()):
            if isinstance(item, dict):
                canonical["fields"][key] = {
                    "value": item.get("value"),
                    "normalized": item.get("normalized"),
                    "status": item.get("status"),
                }
    tables = payload.get("tables")
    if isinstance(tables, dict):
        for key, table in sorted(tables.items()):
            if not isinstance(table, dict):
                continue
            rows = []
            for row in table.get("rows", []) or []:
                if not isinstance(row, dict):
                    continue
                rows.append(
                    {
                        "index": row.get("index"),
                        "cells": {
                            cell_key: {
                                "value": cell.get("value"),
                                "status": cell.get("status"),
                            }
                            for cell_key, cell in sorted(
                                (row.get("cells") or {}).items()
                            )
                            if isinstance(cell, dict)
                        },
                    }
                )
            canonical["tables"][key] = {"status": table.get("status"), "rows": rows}
    digest = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return digest


# --------------------------------------------------------------------------
# Stored documents
# --------------------------------------------------------------------------


def document_medical_block(document: Any) -> dict[str, Any] | None:
    """Return the medical block stored on a document, if any."""

    for raw in (
        getattr(document, "current_extraction_json", None),
        getattr(document, "original_extraction_json", None),
        getattr(document, "processing_json", None),
    ):
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            continue
        block = payload_medical_block(data)
        if block is not None:
            return block
        # Also accept a nested review.medical block.
        review = data.get("review") if isinstance(data, dict) else None
        if isinstance(review, dict):
            nested = review.get("medical")
            if isinstance(nested, dict) and nested.get("human_verification_required"):
                return nested
    return None


def document_requires_verification(document: Any) -> bool:
    return document_medical_block(document) is not None


# --------------------------------------------------------------------------
# Verification records
# --------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def find_verification(db, scope: str, subject_id: str):
    from app.db.models import MedicalVerification

    return (
        db.query(MedicalVerification)
        .filter(
            MedicalVerification.scope == scope,
            MedicalVerification.subject_id == subject_id,
        )
        .one_or_none()
    )


def record_verification(
    db,
    *,
    scope: str,
    subject_id: str,
    template_id: str | None,
    reviewed_by: str,
    acknowledged: Iterable[str],
    notes: str | None = None,
):
    """Create or refresh the human verification record for one subject."""

    from app.db.models import MedicalVerification

    now = _utc_now()
    record = find_verification(db, scope, subject_id)
    acknowledged_list = sorted({item for item in acknowledged})
    if record is None:
        record = MedicalVerification(
            scope=scope,
            subject_id=subject_id,
            template_id=template_id,
            reviewed_by=reviewed_by,
            acknowledged_json=json.dumps(acknowledged_list),
            notes=notes,
            created_at=now,
        )
        db.add(record)
    else:
        record.reviewed_by = reviewed_by
        record.template_id = template_id or record.template_id
        record.acknowledged_json = json.dumps(acknowledged_list)
        record.notes = notes
        record.created_at = now
    db.commit()
    db.refresh(record)
    return record


def verification_to_dict(record: Any) -> dict[str, Any]:
    return {
        "scope": record.scope,
        "subject_id": record.subject_id,
        "template_id": record.template_id,
        "reviewed_by": record.reviewed_by,
        "acknowledged": json.loads(record.acknowledged_json or "[]"),
        "notes": record.notes,
        "created_at": record.created_at,
    }


def missing_acknowledgements(payload_ids: Iterable[str], acknowledged: Iterable[str]) -> list[str]:
    ack = {str(item) for item in acknowledged}
    return sorted({str(item) for item in payload_ids} - ack)


__all__ = [
    "MEDICAL_DOMAIN",
    "MEDICAL_POLICY",
    "MEDISCRIPT_TEMPLATE_ID",
    "MedicalPayloadError",
    "MedicalVerificationRequired",
    "annotate_medical_result",
    "document_medical_block",
    "document_requires_verification",
    "extraction_fingerprint",
    "find_verification",
    "is_medical_schema",
    "is_medical_template_id",
    "medical_block",
    "missing_acknowledgements",
    "payload_medical_block",
    "payload_uncertain_ids",
    "record_verification",
    "verification_to_dict",
]
