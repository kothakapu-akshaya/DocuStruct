"""Queries and mutations for the local document library."""

from __future__ import annotations

from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Correction, Document

SORT_FIELDS = {
    "created_at": Document.created_at,
    "updated_at": Document.updated_at,
    "filename": Document.filename,
    "category": Document.category,
    "validation_status": Document.validation_status,
}


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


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
) -> Select:
    if q:
        needle = f"%{_escape_like(q.strip().lower())}%"
        statement = statement.where(
            or_(
                Document.search_text.ilike(needle, escape="\\"),
                Document.filename.ilike(needle, escape="\\"),
            )
        )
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


__all__ = [
    "SORT_FIELDS",
    "add_correction",
    "delete_document",
    "get_document",
    "list_corrections",
    "list_documents",
]
