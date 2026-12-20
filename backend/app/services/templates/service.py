"""Versioned template CRUD service (E06 / #15).

Persists template definitions in the ``template_versions`` table introduced by
the E02 foundations (#11). No new tables or migrations are required:

- create inserts version ``1``;
- update appends the next version and never rewrites historical rows;
- disable only flips ``status`` on the latest version row (metadata), so
  version content and history stay intact;
- built-in templates are registered idempotently through the same code path.
"""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import TemplateVersion, utc_now_iso
from app.services.templates.builtins import BUILTIN_TEMPLATES
from app.services.templates.schema import (
    BUILTIN_PREFIX,
    CREATE_STATUSES,
    TEMPLATE_STATUSES,
    TemplateSchema,
    TemplateValidationError,
    compute_checksum,
    dump_schema,
    validate_definition,
)


class TemplateNotFoundError(Exception):
    """Raised when a template (or version) does not exist."""


class TemplateConflictError(Exception):
    """Raised when a create request collides with an existing template id."""


def _version_number(row: TemplateVersion) -> int:
    return int(row.version) if row.version.isdigit() else -1


def _latest(rows: list[TemplateVersion]) -> TemplateVersion:
    return max(rows, key=_version_number)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)[:100].strip("-")
    return slug or "template"


def _record(row: TemplateVersion) -> dict[str, Any]:
    return {
        "template_id": row.template_id,
        "version": row.version,
        "name": row.name,
        "status": row.status,
        "task": row.task,
        "description": row.description,
        "checksum": row.checksum,
        "built_in": row.template_id.startswith(BUILTIN_PREFIX),
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "schema": json.loads(row.schema_json),
    }


def _summary(rows: list[TemplateVersion]) -> dict[str, Any]:
    latest = _latest(rows)
    record = _record(latest)
    record.pop("schema")
    record["latest_version"] = latest.version
    record["version_count"] = len(rows)
    return record


def _version_summary(row: TemplateVersion) -> dict[str, Any]:
    record = _record(row)
    record.pop("schema")
    return record


def _all_rows(db: Session) -> list[TemplateVersion]:
    return list(db.scalars(select(TemplateVersion)).all())


def _rows_for(db: Session, template_id: str) -> list[TemplateVersion]:
    return list(
        db.scalars(
            select(TemplateVersion).where(TemplateVersion.template_id == template_id)
        ).all()
    )


def _validate_status(status: str, *, allowed: tuple[str, ...], path: str = "status") -> None:
    if status not in allowed:
        raise TemplateValidationError(
            [
                {
                    "path": path,
                    "message": f"unsupported status {status!r}; expected one of {', '.join(allowed)}",
                }
            ]
        )


def list_templates(
    db: Session,
    *,
    status: str | None = None,
    task: str | None = None,
    q: str | None = None,
    include_disabled: bool = True,
) -> list[dict[str, Any]]:
    """Return one summary per template (its latest version), filtered."""

    grouped: dict[str, list[TemplateVersion]] = {}
    for row in _all_rows(db):
        grouped.setdefault(row.template_id, []).append(row)

    items: list[dict[str, Any]] = []
    for template_id in sorted(grouped):
        rows = grouped[template_id]
        latest = _latest(rows)
        if not include_disabled and latest.status == "disabled":
            continue
        if status is not None and latest.status != status:
            continue
        if task is not None and latest.task != task:
            continue
        if q is not None:
            needle = q.lower()
            if needle not in latest.name.lower() and needle not in template_id.lower():
                continue
        items.append(_summary(rows))
    return items


def get_template(db: Session, template_id: str, version: str | None = None) -> dict[str, Any]:
    """Return one version of a template, or the latest when ``version`` is None."""

    rows = _rows_for(db, template_id)
    if not rows:
        raise TemplateNotFoundError(f"template {template_id!r} not found")
    if version is None:
        return _record(_latest(rows))
    match = next((row for row in rows if row.version == version), None)
    if match is None:
        raise TemplateNotFoundError(
            f"template {template_id!r} has no version {version!r}"
        )
    return _record(match)


def list_versions(db: Session, template_id: str) -> list[dict[str, Any]]:
    """Return every stored version of one template, oldest first."""

    rows = _rows_for(db, template_id)
    if not rows:
        raise TemplateNotFoundError(f"template {template_id!r} not found")
    return [_version_summary(row) for row in sorted(rows, key=_version_number)]


def create_template(
    db: Session,
    *,
    template_id: str | None,
    name: str,
    definition: object,
    description: str | None = None,
    task: str = "extraction",
    status: str = "draft",
) -> dict[str, Any]:
    """Validate and insert the first version of a new template."""

    schema = validate_definition(definition)
    _validate_status(status, allowed=CREATE_STATUSES)

    if template_id is None:
        base = _slugify(name)
        template_id = base
        suffix = 2
        while _rows_for(db, template_id):
            template_id = f"{base}-{suffix}"
            suffix += 1
    if template_id.startswith(BUILTIN_PREFIX):
        raise TemplateConflictError(
            f"template_id prefix {BUILTIN_PREFIX!r} is reserved for built-in templates"
        )
    if _rows_for(db, template_id):
        raise TemplateConflictError(f"template {template_id!r} already exists")

    now = utc_now_iso()
    row = TemplateVersion(
        template_id=template_id,
        version="1",
        name=name,
        status=status,
        task=task,
        schema_json=dump_schema(schema),
        checksum=compute_checksum(schema),
        description=description,
        created_at=now,
        updated_at=now,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _record(row)


def update_template(
    db: Session,
    template_id: str,
    *,
    definition: object,
    name: str | None = None,
    description: str | None = None,
    task: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Validate the definition and append a new version of an existing template.

    Omitted metadata (name/description/task/status) is inherited from the
    latest version. Historical versions are never modified.
    """

    rows = _rows_for(db, template_id)
    if not rows:
        raise TemplateNotFoundError(f"template {template_id!r} not found")
    schema = validate_definition(definition)
    if status is not None:
        _validate_status(status, allowed=TEMPLATE_STATUSES)

    latest = _latest(rows)
    now = utc_now_iso()
    row = TemplateVersion(
        template_id=template_id,
        version=str(max(_version_number(r) for r in rows) + 1),
        name=name if name is not None else latest.name,
        status=status if status is not None else latest.status,
        task=task if task is not None else latest.task,
        schema_json=dump_schema(schema),
        checksum=compute_checksum(schema),
        description=description if description is not None else latest.description,
        created_at=now,
        updated_at=now,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _record(row)


def set_status(db: Session, template_id: str, status: str) -> dict[str, Any]:
    """Set the lifecycle status of the latest version in place.

    Only ``status`` and ``updated_at`` change; version content (schema and
    checksum) and all older versions are untouched. Use this to disable or
    re-enable a template without creating a new version.
    """

    _validate_status(status, allowed=TEMPLATE_STATUSES)
    rows = _rows_for(db, template_id)
    if not rows:
        raise TemplateNotFoundError(f"template {template_id!r} not found")
    latest = _latest(rows)
    latest.status = status
    latest.updated_at = utc_now_iso()
    db.commit()
    db.refresh(latest)
    return _record(latest)


def ensure_builtin_templates(db: Session) -> None:
    """Idempotently register built-in template definitions (version 1)."""

    for builtin in BUILTIN_TEMPLATES:
        template_id = builtin["template_id"]
        if _rows_for(db, template_id):
            continue
        schema: TemplateSchema = validate_definition(builtin["definition"])
        now = utc_now_iso()
        db.add(
            TemplateVersion(
                template_id=template_id,
                version="1",
                name=builtin["name"],
                status="active",
                task=builtin.get("task", "extraction"),
                schema_json=dump_schema(schema),
                checksum=compute_checksum(schema),
                description=builtin.get("description"),
                created_at=now,
                updated_at=now,
            )
        )
        db.commit()


__all__ = [
    "TemplateConflictError",
    "TemplateNotFoundError",
    "TemplateValidationError",
    "create_template",
    "ensure_builtin_templates",
    "get_template",
    "list_templates",
    "list_versions",
    "set_status",
    "update_template",
]
