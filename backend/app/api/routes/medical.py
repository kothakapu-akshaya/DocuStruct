"""Human verification gate for medical (MediScript) extractions (E12 / #21).

Additive endpoints only. They enforce the rule that no medical extraction can
be finalized, and no medical document exported, without an explicit human
verification record created through this API:

- ``POST /api/processing/medical/verify`` — record a human verification for a
  stateless extraction payload (fingerprint-bound) or for a stored document.
  Every uncertain entry must be acknowledged by id; nothing is auto-approved.
- ``GET  /api/processing/medical/verification`` — read back the record.
- ``POST /api/processing/medical/finalize`` — finalization gate: returns 409
  unless a matching, covering verification record exists.

Synthetic fixtures only: payloads are client-supplied extraction JSON; no
medical data is stored beyond what the local extraction already produced.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services import medical as medical_service

router = APIRouter(tags=["processing"])


class _VerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Literal["document", "extraction"] = "extraction"
    document_id: str | None = Field(default=None, max_length=36)
    extraction: dict[str, Any] | None = None
    reviewed_by: str = Field(min_length=1, max_length=255)
    acknowledged: list[str] = Field(default_factory=list, max_length=1000)
    notes: str | None = Field(default=None, max_length=1000)


class _FinalizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    extraction: dict[str, Any] | None = None
    document_id: str | None = Field(default=None, max_length=36)


def _clean_reviewer(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail={"error": "reviewer_required", "message": "reviewed_by must name a human reviewer"},
        )
    return cleaned


def _resolve_subject(
    db: Session, request: _VerifyRequest
) -> tuple[str, dict[str, Any], str | None]:
    """Return (subject_id, medical block, template_id) for the request."""

    if request.scope == "document":
        if not request.document_id:
            raise HTTPException(
                status_code=422,
                detail={"error": "document_id_required"},
            )
        from app.db.repository import get_document

        document = get_document(db, request.document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="document not found")
        block = medical_service.document_medical_block(document)
        if block is None:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "not_a_medical_document",
                    "message": "document carries no medical extraction block",
                },
            )
        return document.id, block, block.get("template_id")

    if request.extraction is None:
        raise HTTPException(
            status_code=422,
            detail={"error": "extraction_payload_required"},
        )
    block = medical_service.payload_medical_block(request.extraction)
    if block is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "not_a_medical_extraction",
                "message": medical_service.MEDICAL_POLICY,
            },
        )
    fingerprint = medical_service.extraction_fingerprint(request.extraction)
    return fingerprint, block, block.get("template_id")


@router.post(
    "/processing/medical/verify",
    summary="Record a human verification for a medical extraction or document",
)
def verify_medical(request: _VerifyRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    reviewed_by = _clean_reviewer(request.reviewed_by)
    subject_id, block, template_id = _resolve_subject(db, request)

    uncertain_ids = [str(entry.get("id")) for entry in block.get("uncertain_entries", [])]
    missing = medical_service.missing_acknowledgements(uncertain_ids, request.acknowledged)
    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "unacknowledged_uncertain_entries",
                "message": (
                    "every uncertain medical entry must be acknowledged by a "
                    "human reviewer before verification"
                ),
                "missing": missing,
                "uncertain_entries": uncertain_ids,
            },
        )

    record = medical_service.record_verification(
        db,
        scope=request.scope,
        subject_id=subject_id,
        template_id=template_id,
        reviewed_by=reviewed_by,
        acknowledged=uncertain_ids,
        notes=request.notes,
    )
    return {
        "verified": True,
        "scope": record.scope,
        "subject_id": record.subject_id,
        "fingerprint": subject_id if request.scope == "extraction" else None,
        "uncertain_entries": uncertain_ids,
        "record": medical_service.verification_to_dict(record),
        "policy": medical_service.MEDICAL_POLICY,
    }


@router.get(
    "/processing/medical/verification",
    summary="Read the human verification record for a subject",
)
def medical_verification_status(
    scope: Literal["document", "extraction"] = "extraction",
    subject_id: str = "",
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if not subject_id:
        raise HTTPException(status_code=422, detail={"error": "subject_id_required"})
    record = medical_service.find_verification(db, scope, subject_id)
    if record is None:
        return {
            "verified": False,
            "scope": scope,
            "subject_id": subject_id,
            "record": None,
            "policy": medical_service.MEDICAL_POLICY,
        }
    return {
        "verified": True,
        "scope": scope,
        "subject_id": subject_id,
        "record": medical_service.verification_to_dict(record),
        "policy": medical_service.MEDICAL_POLICY,
    }


def _finalize_document(db: Session, document_id: str) -> dict[str, Any]:
    """Finalization gate for a persisted medical document (#21/#22)."""

    from app.db.repository import get_document

    document = get_document(db, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    block = medical_service.document_medical_block(document)
    if block is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "not_a_medical_document",
                "message": "document carries no medical extraction block",
            },
        )
    uncertain_ids = [
        str(entry.get("id")) for entry in block.get("uncertain_entries", [])
    ]
    record = medical_service.find_verification(db, "document", document.id)
    if record is None:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "medical_verification_required",
                "message": medical_service.MEDICAL_POLICY,
                "document_id": document.id,
                "uncertain_entries": uncertain_ids,
            },
        )
    covered = medical_service.missing_acknowledgements(
        uncertain_ids, medical_service.verification_to_dict(record)["acknowledged"]
    )
    if covered:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "medical_verification_stale",
                "message": (
                    "the recorded verification does not cover the current "
                    "uncertain entries; re-verify the updated document"
                ),
                "document_id": document.id,
                "unacknowledged": covered,
            },
        )
    return {
        "finalized": True,
        "document_id": document.id,
        "template_id": block.get("template_id"),
        "uncertain_entries": uncertain_ids,
        "verification": medical_service.verification_to_dict(record),
        "export_allowed": True,
    }


@router.post(
    "/processing/medical/finalize",
    summary="Finalize a medical extraction (blocked without human verification)",
)
def finalize_medical(request: _FinalizeRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    if request.document_id and request.extraction is None:
        return _finalize_document(db, request.document_id)
    if request.extraction is None:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "extraction_payload_required",
                "message": "provide an extraction payload or a document_id",
            },
        )
    payload = request.extraction
    try:
        uncertain_ids = medical_service.payload_uncertain_ids(payload)
    except medical_service.MedicalPayloadError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "not_a_medical_extraction", "message": str(exc)},
        ) from None

    fingerprint = medical_service.extraction_fingerprint(payload)
    record = medical_service.find_verification(db, "extraction", fingerprint)
    if record is None:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "medical_verification_required",
                "message": medical_service.MEDICAL_POLICY,
                "fingerprint": fingerprint,
                "uncertain_entries": uncertain_ids,
            },
        )
    covered = medical_service.missing_acknowledgements(
        uncertain_ids, medical_service.verification_to_dict(record)["acknowledged"]
    )
    if covered:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "medical_verification_stale",
                "message": (
                    "the recorded verification does not cover the current "
                    "uncertain entries; re-verify the updated extraction"
                ),
                "fingerprint": fingerprint,
                "unacknowledged": covered,
            },
        )

    block = medical_service.payload_medical_block(payload) or {}
    return {
        "finalized": True,
        "fingerprint": fingerprint,
        "template_id": block.get("template_id"),
        "uncertain_entries": uncertain_ids,
        "verification": medical_service.verification_to_dict(record),
        "export_allowed": True,
    }


__all__ = ["router"]
