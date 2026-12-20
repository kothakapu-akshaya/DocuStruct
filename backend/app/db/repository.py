"""Queries and mutations for the local document library."""

from __future__ import annotations

from sqlalchemy import Select, Text, cast, func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import (
    ConfidenceObservation,
    Correction,
    Document,
    DocumentAuditEvent,
    utc_now_iso,
)

SORT_FIELDS = {
    "created_at": Document.created_at,
    "updated_at": Document.updated_at,
    "filename": Document.filename,
    "category": Document.category,
    "validation_status": Document.validation_status,
}

#: Validation statuses that mean a record needs a human look.
REVIEW_VALIDATION_STATUSES = ("mismatch", "insufficient_data")


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _field_value_expression(field_name: str):
    """JSON path expression for one dynamic/template field value."""

    escaped = field_name.replace('"', '\\"')
    path = '$."fields"."' + escaped + '".value'
    return cast(func.json_extract(Document.current_extraction_json, path), Text)


def _apply_filters(
    statement: Select,
    *,
    q: str | None = None,
    category: str | None = None,
    financial: bool | None = None,
    validation_status: str | None = None,
    review_required: bool | None = None,
    source_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    template_id: str | None = None,
    field_name: str | None = None,
    field_value: str | None = None,
) -> Select:
    if q:
        needle = f"%{_escape_like(q.strip().lower())}%"
        statement = statement.where(
            or_(
                Document.search_text.ilike(needle, escape="\\"),
                Document.filename.ilike(needle, escape="\\"),
                Document.full_text.ilike(needle, escape="\\"),
            )
        )
    if template_id:
        statement = statement.where(Document.template_id == template_id)
    if field_name:
        expression = _field_value_expression(field_name)
        if field_value is None or field_value == "":
            statement = statement.where(expression.isnot(None))
        else:
            statement = statement.where(expression == str(field_value))
    if category:
        statement = statement.where(
            func.coalesce(Document.category_override, Document.category) == category
        )
    if financial is not None:
        statement = statement.where(Document.financial == financial)
    if validation_status:
        statement = statement.where(
            Document.validation_status == validation_status
        )
    if review_required is not None:
        statement = statement.where(Document.review_required == review_required)
    if source_type:
        statement = statement.where(Document.source_type == source_type)
    if date_from:
        statement = statement.where(Document.created_at >= f"{date_from}T00:00:00")
    if date_to:
        statement = statement.where(Document.created_at <= f"{date_to}T23:59:59")
    return statement


def list_documents(
    session: Session,
    *,
    q: str | None = None,
    category: str | None = None,
    financial: bool | None = None,
    validation_status: str | None = None,
    review_required: bool | None = None,
    source_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    template_id: str | None = None,
    field_name: str | None = None,
    field_value: str | None = None,
    sort: str = "created_at",
    order: str = "desc",
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[Document], int]:
    """Return one page of documents plus the total matching count."""

    filters = dict(
        q=q,
        category=category,
        financial=financial,
        validation_status=validation_status,
        review_required=review_required,
        source_type=source_type,
        date_from=date_from,
        date_to=date_to,
        template_id=template_id,
        field_name=field_name,
        field_value=field_value,
    )
    count_statement = _apply_filters(
        select(func.count(Document.id)), **filters
    )
    total = int(session.scalar(count_statement) or 0)

    column = SORT_FIELDS.get(sort, Document.created_at)
    ordering = column.asc() if order == "asc" else column.desc()
    statement = (
        _apply_filters(select(Document), **filters)
        .options(selectinload(Document.corrections))
        .order_by(ordering, Document.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(session.scalars(statement).all()), total


def get_document(session: Session, document_id: str) -> Document | None:
    return session.get(Document, document_id)


def delete_document(session: Session, document: Document) -> None:
    session.delete(document)


def add_correction(
    session: Session,
    document: Document,
    *,
    target_type: str,
    target_name: str,
    item_index: int | None,
    old_value: str | None,
    new_value: str | None,
    reason: str | None,
    created_at: str,
) -> Correction:
    correction = Correction(
        document_id=document.id,
        target_type=target_type,
        target_name=target_name,
        item_index=item_index,
        old_value=old_value,
        new_value=new_value,
        reason=reason,
        created_at=created_at,
    )
    session.add(correction)
    return correction


def list_corrections(session: Session, document_id: str) -> list[Correction]:
    statement = (
        select(Correction)
        .where(Correction.document_id == document_id)
        .order_by(Correction.id.asc())
    )
    return list(session.scalars(statement).all())


def list_review_candidates(session: Session) -> list[Document]:
    """Return every document that may need human review (#23).

    A record qualifies when the extraction flagged ``review_required`` or its
    validation status is a failure state. Reason codes are derived per record
    by the library service; this query only narrows the candidate set.
    """

    statement = (
        select(Document)
        .where(
            or_(
                Document.review_required.is_(True),
                Document.validation_status.in_(REVIEW_VALIDATION_STATUSES),
            )
        )
        .options(selectinload(Document.corrections))
        .order_by(Document.updated_at.desc(), Document.id.desc())
    )
    return list(session.scalars(statement).all())


def add_audit_event(
    session: Session,
    *,
    document_id: str,
    event_type: str,
    template_id: str | None = None,
    template_version: str | None = None,
    schema_version: str | None = None,
    model_version: str | None = None,
    actor: str | None = None,
    payload: dict | None = None,
    created_at: str | None = None,
) -> DocumentAuditEvent:
    """Append one audit event (never updated or deleted in place)."""

    import json

    event = DocumentAuditEvent(
        document_id=document_id,
        event_type=event_type,
        template_id=template_id,
        template_version=template_version,
        schema_version=schema_version,
        model_version=model_version,
        actor=actor,
        payload_json=json.dumps(payload or {}, ensure_ascii=False, default=str),
        created_at=created_at or utc_now_iso(),
    )
    session.add(event)
    return event


def list_audit_events(session: Session, document_id: str) -> list[DocumentAuditEvent]:
    statement = (
        select(DocumentAuditEvent)
        .where(DocumentAuditEvent.document_id == document_id)
        .order_by(DocumentAuditEvent.id.asc())
    )
    return list(session.scalars(statement).all())


def add_confidence_observation(
    session: Session,
    *,
    document_id: str | None = None,
    scope: str = "document",
    predicted_label: str | None = None,
    actual_label: str | None = None,
    confidence: float | None = None,
    needs_review: bool = False,
    source: str | None = None,
    created_at: str | None = None,
) -> ConfidenceObservation:
    """Store one calibration input (prediction and, later, ground truth)."""

    observation = ConfidenceObservation(
        document_id=document_id,
        scope=scope,
        predicted_label=predicted_label,
        actual_label=actual_label,
        confidence=confidence,
        needs_review=bool(needs_review),
        source=source,
        created_at=created_at or utc_now_iso(),
    )
    session.add(observation)
    return observation


def list_confidence_observations(
    session: Session, *, document_id: str | None = None
) -> list[ConfidenceObservation]:
    statement = select(ConfidenceObservation).order_by(
        ConfidenceObservation.id.asc()
    )
    if document_id:
        statement = statement.where(
            ConfidenceObservation.document_id == document_id
        )
    return list(session.scalars(statement).all())


def delete_medical_verification(session: Session, scope: str, subject_id: str) -> bool:
    """Drop a human verification record so it can no longer authorize use.

    Used when a relevant correction changes extracted values: the previous
    human sign-off no longer describes the stored payload and must not be
    silently reused.
    """

    from app.db.models import MedicalVerification

    record = (
        session.query(MedicalVerification)
        .filter(
            MedicalVerification.scope == scope,
            MedicalVerification.subject_id == subject_id,
        )
        .one_or_none()
    )
    if record is None:
        return False
    session.delete(record)
    return True


__all__ = [
    "REVIEW_VALIDATION_STATUSES",
    "SORT_FIELDS",
    "add_audit_event",
    "add_confidence_observation",
    "add_correction",
    "delete_document",
    "delete_medical_verification",
    "get_document",
    "list_audit_events",
    "list_confidence_observations",
    "list_corrections",
    "list_documents",
    "list_review_candidates",
]
