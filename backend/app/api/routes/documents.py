"""Persistent document library: CRUD, search, corrections and export."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core import config as config_module
from app.db import repository
from app.db.session import get_db
from app.services import classification as classifier
from app.services import library
from app.services import medical as medical_service
from app.services.classification.labels import LABELS
from app.services.export import EXPORT_FORMATS, export_filename, export_records
from app.services.ingestion import read_upload_bounded
from app.services.ocr import DocumentError, OcrEngineError
from app.services.processing import TemplateSelection

from app.services.extraction.template_engine import (
    load_template_schema,
)
from app.services.templates import TemplateNotFoundError, TemplateValidationError
from app.services.templates import service as templates_service

router = APIRouter(tags=["documents"])

VALIDATION_STATUSES = ("ok", "mismatch", "insufficient_data", "not_applicable")
_SORT_FIELDS = ("created_at", "updated_at", "filename", "category", "validation_status")
#: Pseudo template ids selecting the classification-independent generic profile.
GENERIC_TEMPLATE_IDS = ("generic", "profile")


class FieldCorrectionInput(BaseModel):
    field: str = Field(min_length=1, max_length=64)
    value: str | None = Field(default=None, max_length=1000)


class LineItemCorrectionInput(BaseModel):
    index: int = Field(ge=0, le=10_000)
    description: str | None = Field(default=None, max_length=2000)
    quantity: str | None = Field(default=None, max_length=64)
    unit_price: str | None = Field(default=None, max_length=64)
    amount: str | None = Field(default=None, max_length=64)


class TableCellCorrectionInput(BaseModel):
    """One dynamic table cell correction (#22)."""

    table: str = Field(min_length=1, max_length=64)
    row: int = Field(ge=0, le=10_000)
    column: str = Field(min_length=1, max_length=64)
    value: str | None = Field(default=None, max_length=2000)


class CorrectionRequest(BaseModel):
    category: Literal["invoice", "bill", "receipt", "general_document"] | None = None
    fields: list[FieldCorrectionInput] = Field(default_factory=list, max_length=100)
    line_items: list[LineItemCorrectionInput] = Field(
        default_factory=list, max_length=500
    )
    table_cells: list[TableCellCorrectionInput] = Field(
        default_factory=list, max_length=500
    )
    reason: str | None = Field(default=None, max_length=500)


class DocumentPatch(BaseModel):
    category_override: Literal[
        "invoice", "bill", "receipt", "general_document"
    ] | None = None
    reason: str | None = Field(default=None, max_length=500)


def _require_medical_export_allowed(db: Session, documents) -> None:
    """Block export of medical documents lacking full human verification (#21).

    A document whose stored extraction carries a ``medical`` block may only be
    exported once a human verification record exists and covers every
    uncertain entry of that block. Nothing is auto-approved.
    """

    blocked: list[dict[str, object]] = []
    for document in documents:
        block = medical_service.document_medical_block(document)
        if block is None:
            continue
        ids = [str(entry.get("id")) for entry in block.get("uncertain_entries", [])]
        record = medical_service.find_verification(db, "document", document.id)
        if record is None:
            blocked.append(
                {
                    "document_id": document.id,
                    "reason": "verification_missing",
                    "uncertain_entries": ids,
                }
            )
            continue
        covered = medical_service.missing_acknowledgements(
            ids, medical_service.verification_to_dict(record)["acknowledged"]
        )
        if covered:
            blocked.append(
                {
                    "document_id": document.id,
                    "reason": "verification_incomplete",
                    "unacknowledged": covered,
                }
            )
    if blocked:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "medical_verification_required",
                "message": medical_service.MEDICAL_POLICY,
                "documents": blocked,
            },
        )


def _query_filters(
    *,
    q: str | None,
    category: str | None,
    financial: bool | None,
    validation_status: str | None,
    review_required: bool | None,
    source_type: str | None,
    date_from: date | None,
    date_to: date | None,
    template_id: str | None = None,
    field_name: str | None = None,
    field_value: str | None = None,
) -> dict[str, object]:
    if category is not None and category not in LABELS:
        raise HTTPException(status_code=422, detail=f"unsupported category {category!r}")
    if validation_status is not None and validation_status not in VALIDATION_STATUSES:
        raise HTTPException(
            status_code=422,
            detail=f"unsupported validation status {validation_status!r}",
        )
    if source_type is not None and source_type not in {"image", "pdf"}:
        raise HTTPException(
            status_code=422, detail=f"unsupported source type {source_type!r}"
        )
    if field_value is not None and not field_name:
        raise HTTPException(
            status_code=422,
            detail="field_value requires field_name",
        )
    if date_from and date_to and date_from > date_to:
        raise HTTPException(
            status_code=422, detail="date_from must not be after date_to"
        )
    return {
        "q": q,
        "category": category,
        "financial": financial,
        "validation_status": validation_status,
        "review_required": review_required,
        "source_type": source_type,
        "date_from": date_from.isoformat() if date_from else None,
        "date_to": date_to.isoformat() if date_to else None,
        "template_id": template_id,
        "field_name": field_name,
        "field_value": field_value,
    }


def _get_or_404(db: Session, document_id: str):
    document = repository.get_document(db, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return document


def _require_template_extraction_enabled() -> None:
    if not config_module.get_settings().enable_template_extraction:
        raise HTTPException(
            status_code=404,
            detail=(
                "template extraction is disabled; set "
                "DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION=true to enable it"
            ),
        )


def _resolve_template_selection(
    db: Session, template_id: str | None, template_version: str | None
):
    """Resolve a template selection on the request thread (#22).

    Returns ``None`` for the legacy pipeline (unchanged behavior), a generic
    profile selection, or a schema-backed template selection.
    """

    if not template_id:
        return None
    _require_template_extraction_enabled()
    if template_id in GENERIC_TEMPLATE_IDS:
        return TemplateSelection(
            template_id=template_id,
            template_version=template_version,
            generic=True,
        )
    try:
        templates_service.ensure_builtin_templates(db)
        schema, record = load_template_schema(db, template_id, template_version)
    except TemplateNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except TemplateValidationError as exc:
        raise HTTPException(status_code=422, detail={"errors": exc.errors}) from None
    return TemplateSelection(
        template_id=template_id,
        template_version=str(record.get("version") or "") or None,
        schema=schema,
        record=record,
    )


@router.post(
    "/documents",
    status_code=201,
    summary="Process and permanently store one document",
)
async def upload_document(
    file: UploadFile = File(...),
    engine: str = Form("rapidocr"),
    preprocess: bool = Form(True),
    language: str = Form("en"),
    template_id: str | None = Form(default=None, max_length=128),
    template_version: str | None = Form(default=None, max_length=64),
    handwriting: bool = Form(False),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    from app.services import ocr as ocr_service

    if handwriting:
        # Handwriting option: route the page through the mixed
        # printed/handwritten engine (E10 / #19), which the existing OCR
        # registry already exposes and availability-gates.
        engine = "mixed"
    available = ocr_service.available_engines()
    if engine not in available:
        raise HTTPException(
            status_code=400,
            detail=f"engine {engine!r} is not available; choose from {available}",
        )

    selection = _resolve_template_selection(db, template_id, template_version)

    settings = config_module.get_settings()
    try:
        data = await read_upload_bounded(
            file, max_bytes=settings.max_upload_bytes
        )
        result = await run_in_threadpool(
            _process_document,
            data,
            file.filename or "upload",
            engine_name=engine,
            apply_preprocessing=preprocess,
            language=language,
            template=selection,
            handwriting=handwriting,
        )
    except DocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OcrEngineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except classifier.InvalidTextError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except classifier.ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        document = await run_in_threadpool(
            library.create_document,
            db,
            result,
            data,
            storage_dir=settings.storage_dir,
            settings=settings,
        )
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail="failed to store the uploaded document"
        ) from exc
    return await run_in_threadpool(library.document_detail, document)


def _process_document(
    data: bytes,
    filename: str,
    *,
    engine_name: str,
    apply_preprocessing: bool,
    language: str,
    template=None,
    handwriting: bool = False,
):
    from app.services import processing as processing_service

    return processing_service.process_document(
        data,
        filename,
        engine_name=engine_name,
        apply_preprocessing=apply_preprocessing,
        language=language,
        template=template,
        handwriting=handwriting,
    )


@router.get("/documents", summary="Search, filter and paginate stored documents")
def list_documents(
    q: str | None = Query(default=None, max_length=500),
    category: str | None = Query(default=None),
    financial: bool | None = Query(default=None),
    validation_status: str | None = Query(default=None),
    review_required: bool | None = Query(default=None),
    source_type: str | None = Query(default=None),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    template_id: str | None = Query(default=None, max_length=128),
    field_name: str | None = Query(default=None, max_length=64),
    field_value: str | None = Query(default=None, max_length=500),
    sort: str = Query(default="created_at"),
    order: str = Query(default="desc"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    if sort not in _SORT_FIELDS:
        raise HTTPException(status_code=422, detail=f"unsupported sort {sort!r}")
    if order not in {"asc", "desc"}:
        raise HTTPException(status_code=422, detail=f"unsupported order {order!r}")
    filters = _query_filters(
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
    documents, total = repository.list_documents(
        db, **filters, sort=sort, order=order, limit=limit, offset=offset
    )
    return {
        "items": [library.document_summary(item) for item in documents],
        "total": total,
        "limit": limit,
        "offset": offset,
        "page": offset // limit + 1,
        "pages": math.ceil(total / limit) if total else 0,
    }


@router.get("/documents/export", summary="Export the filtered document library")
def export_library(
    format: str = Query(default="csv"),
    q: str | None = Query(default=None, max_length=500),
    category: str | None = Query(default=None),
    financial: bool | None = Query(default=None),
    validation_status: str | None = Query(default=None),
    review_required: bool | None = Query(default=None),
    source_type: str | None = Query(default=None),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    template_id: str | None = Query(default=None, max_length=128),
    field_name: str | None = Query(default=None, max_length=64),
    field_value: str | None = Query(default=None, max_length=500),
    sort: str = Query(default="created_at"),
    order: str = Query(default="desc"),
    db: Session = Depends(get_db),
) -> Response:
    if format not in EXPORT_FORMATS:
        raise HTTPException(
            status_code=422,
            detail=f"unsupported export format {format!r}; choose from {list(EXPORT_FORMATS)}",
        )
    if sort not in _SORT_FIELDS:
        raise HTTPException(status_code=422, detail=f"unsupported sort {sort!r}")
    if order not in {"asc", "desc"}:
        raise HTTPException(status_code=422, detail=f"unsupported order {order!r}")
    filters = _query_filters(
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
    settings = config_module.get_settings()
    documents, total = repository.list_documents(
        db,
        **filters,
        sort=sort,
        order=order,
        limit=settings.max_export_documents + 1,
        offset=0,
    )
    if total > settings.max_export_documents:
        raise HTTPException(
            status_code=413,
            detail=(
                "export would exceed the configured document limit "
                f"({settings.max_export_documents}); narrow the filters"
            ),
        )
    records = [library.export_record(item) for item in documents]
    _require_medical_export_allowed(db, documents)
    payload, media_type, extension = export_records(records, format)
    filename = export_filename(extension)
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get(
    "/documents/review",
    summary="Review queue of records needing human review (#23)",
)
def review_queue(
    reason: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Return low-confidence, invalid and missing-required records.

    Each row carries stable reason codes so a reviewer can see *why* it is in
    the queue. Nothing is auto-accepted; human review stays mandatory.
    """

    items, total = library.list_review_queue(
        db, reason=reason, limit=limit, offset=offset
    )
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
        "page": offset // limit + 1,
        "pages": math.ceil(total / limit) if total else 0,
        "reason_filter": reason,
    }


@router.get(
    "/documents/{document_id}/audit",
    summary="List the append-only audit trail for one document (#23)",
)
def document_audit(
    document_id: str, db: Session = Depends(get_db)
) -> dict[str, object]:
    _get_or_404(db, document_id)
    events = repository.list_audit_events(db, document_id)
    return {
        "document_id": document_id,
        "items": [event.to_dict() for event in events],
        "total": len(events),
    }


@router.get("/documents/{document_id}", summary="Retrieve one stored document")
def get_document(document_id: str, db: Session = Depends(get_db)) -> dict[str, object]:
    return library.document_detail(_get_or_404(db, document_id))


@router.patch(
    "/documents/{document_id}", summary="Override the document category"
)
def patch_document(
    document_id: str,
    payload: DocumentPatch,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    document = _get_or_404(db, document_id)
    try:
        document, _ = library.apply_correction_request(
            db,
            document,
            category=payload.category_override,
            category_provided="category_override" in payload.model_fields_set,
            fields=[],
            line_items=[],
            reason=payload.reason,
        )
    except library.LibraryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return library.document_detail(document)


@router.post(
    "/documents/{document_id}/corrections",
    summary="Apply manual field, line-item and category corrections",
)
def correct_document(
    document_id: str,
    payload: CorrectionRequest,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    document = _get_or_404(db, document_id)
    line_items: list[dict[str, object]] = []
    for item in payload.line_items:
        provided = item.model_dump(exclude_unset=True)
        index = provided.pop("index")
        if not provided:
            raise HTTPException(
                status_code=422,
                detail=f"line item {index} has no correction values",
            )
        line_items.append({"index": index, **provided})
    table_cells: list[dict[str, object]] = []
    for cell in payload.table_cells:
        provided = cell.model_dump(exclude_unset=True)
        if "value" not in provided:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"table cell {cell.table}:{cell.row}:{cell.column} "
                    "has no correction value"
                ),
            )
        table_cells.append(provided)
    try:
        document, _ = library.apply_correction_request(
            db,
            document,
            category=payload.category,
            category_provided="category" in payload.model_fields_set,
            fields=[item.model_dump() for item in payload.fields],
            line_items=line_items,
            table_cells=table_cells,
            reason=payload.reason,
        )
    except library.LibraryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return library.document_detail(document)


@router.get(
    "/documents/{document_id}/corrections",
    summary="List the append-only correction history",
)
def list_corrections(
    document_id: str, db: Session = Depends(get_db)
) -> dict[str, object]:
    _get_or_404(db, document_id)
    corrections = repository.list_corrections(db, document_id)
    return {
        "document_id": document_id,
        "items": [item.to_dict() for item in corrections],
        "total": len(corrections),
    }


@router.get("/documents/{document_id}/file", summary="Retrieve the stored original")
def get_document_file(
    document_id: str, db: Session = Depends(get_db)
) -> FileResponse:
    document = _get_or_404(db, document_id)
    settings = config_module.get_settings()
    try:
        path = library.stored_path(settings.storage_dir, document.stored_name)
    except library.LibraryError as exc:
        raise HTTPException(status_code=404, detail="stored file not found") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="stored file not found")
    return FileResponse(
        path,
        media_type=library.media_type_for(document),
        filename=Path(document.filename).name,
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get(
    "/documents/{document_id}/export",
    summary="Export one stored document as CSV, JSON, XLSX or TXT",
)
def export_document(
    document_id: str,
    format: str = Query(default="json"),
    db: Session = Depends(get_db),
) -> Response:
    if format not in EXPORT_FORMATS:
        raise HTTPException(
            status_code=422,
            detail=f"unsupported export format {format!r}; choose from {list(EXPORT_FORMATS)}",
        )
    document = _get_or_404(db, document_id)
    _require_medical_export_allowed(db, [document])
    record = library.export_record(document, include_ocr=True)
    payload, media_type, extension = export_records([record], format)
    filename = export_filename(extension, document.id)
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.delete(
    "/documents/{document_id}",
    status_code=204,
    summary="Delete one stored document and its original file",
)
def delete_document(
    document_id: str, db: Session = Depends(get_db)
) -> Response:
    document = _get_or_404(db, document_id)
    settings = config_module.get_settings()
    library.delete_document(db, document, storage_dir=settings.storage_dir)
    return Response(status_code=204)


__all__ = ["router"]
