"""Template/schema registry API (E06 / #15).

Additive endpoints; no existing MVP endpoint changes. All handlers use the
same validation error shape: ``422`` with ``{"detail": {"errors": [{"path",
"message"}]}}``.

Lifecycle:

- ``POST /templates`` creates version 1 (``draft`` or ``active``).
- ``PUT /templates/{id}`` appends the next version (history preserved).
- ``PATCH /templates/{id}`` changes the lifecycle status of the latest
  version in place (enable/disable/deprecate) without touching content.
- ``DELETE /templates/{id}`` is a soft delete: it disables the template and
  never removes stored versions.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.templates import (
    TemplateConflictError,
    TemplateNotFoundError,
    TemplateValidationError,
    service,
)
from app.services.templates.schema import TEMPLATE_ID_PATTERN

router = APIRouter(tags=["templates"])

StatusLiteral = Literal["draft", "active", "deprecated", "disabled"]
CreateStatusLiteral = Literal["draft", "active"]


def _validation_http(exc: TemplateValidationError) -> HTTPException:
    return HTTPException(status_code=422, detail={"errors": exc.errors})


class TemplateCreateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    template_id: str | None = Field(
        default=None, pattern=TEMPLATE_ID_PATTERN, max_length=128,
        description="Optional stable id; auto-generated from the name when omitted.",
    )
    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=2000)
    task: str = Field(default="extraction", pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    status: CreateStatusLiteral = "draft"
    definition: dict[str, Any] = Field(alias="schema")


class TemplateUpdateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=2000)
    task: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    status: StatusLiteral | None = None
    definition: dict[str, Any] = Field(alias="schema")


class TemplateStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: StatusLiteral


@router.get("/templates", summary="List template/schema definitions")
def list_templates(
    status: StatusLiteral | None = Query(default=None),
    task: str | None = Query(default=None, max_length=64),
    q: str | None = Query(default=None, max_length=255),
    include_disabled: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    service.ensure_builtin_templates(db)
    items = service.list_templates(
        db, status=status, task=task, q=q, include_disabled=include_disabled
    )
    return {"items": items, "total": len(items)}


@router.post("/templates", status_code=201, summary="Create a new template (version 1)")
def create_template(
    payload: TemplateCreateRequest, db: Session = Depends(get_db)
) -> dict[str, Any]:
    service.ensure_builtin_templates(db)
    try:
        return service.create_template(
            db,
            template_id=payload.template_id,
            name=payload.name,
            definition=payload.definition,
            description=payload.description,
            task=payload.task,
            status=payload.status,
        )
    except TemplateValidationError as exc:
        raise _validation_http(exc) from None
    except TemplateConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@router.get("/templates/{template_id}", summary="Read one template version (latest by default)")
def get_template(
    template_id: str,
    version: str | None = Query(default=None, pattern=r"^\d+$"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    service.ensure_builtin_templates(db)
    try:
        return service.get_template(db, template_id, version)
    except TemplateNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@router.get("/templates/{template_id}/versions", summary="List all stored versions")
def list_versions(template_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    service.ensure_builtin_templates(db)
    try:
        items = service.list_versions(db, template_id)
    except TemplateNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return {"template_id": template_id, "items": items, "total": len(items)}


@router.put("/templates/{template_id}", summary="Append a new template version")
def update_template(
    template_id: str, payload: TemplateUpdateRequest, db: Session = Depends(get_db)
) -> dict[str, Any]:
    service.ensure_builtin_templates(db)
    try:
        return service.update_template(
            db,
            template_id,
            definition=payload.definition,
            name=payload.name,
            description=payload.description,
            task=payload.task,
            status=payload.status,
        )
    except TemplateValidationError as exc:
        raise _validation_http(exc) from None
    except TemplateNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@router.patch("/templates/{template_id}", summary="Change the lifecycle status of the latest version")
def patch_template_status(
    template_id: str, payload: TemplateStatusRequest, db: Session = Depends(get_db)
) -> dict[str, Any]:
    service.ensure_builtin_templates(db)
    try:
        return service.set_status(db, template_id, payload.status)
    except TemplateValidationError as exc:
        raise _validation_http(exc) from None
    except TemplateNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@router.delete(
    "/templates/{template_id}",
    status_code=204,
    summary="Disable a template (soft delete; versions are preserved)",
)
def delete_template(template_id: str, db: Session = Depends(get_db)) -> Response:
    service.ensure_builtin_templates(db)
    try:
        service.set_status(db, template_id, "disabled")
    except TemplateNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return Response(status_code=204)


__all__ = ["router"]
