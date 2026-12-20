"""SQLAlchemy models for the local document library.

The database stores the *original* OCR and extraction payloads exactly as the
processing pipeline produced them.  Manual edits are recorded separately as an
append-only correction log; the effective (corrected) extraction is derived
from the originals plus that log, so original evidence is never overwritten.

Expansion foundations (E02 / #11) add versioned template/artifact metadata and
an additive migration history table. These are metadata-only primitives and do
not change existing extraction behavior.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now_iso() -> str:
    """Return the current UTC time as a sortable ISO-8601 string."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Base(DeclarativeBase):
    """Declarative base shared by all persistence models."""


class Document(Base):
    """One permanently stored processed document."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_type: Mapped[str] = mapped_column(String(16), nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    # Classifier output and an optional human override.
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    category_override: Mapped[str | None] = mapped_column(String(32), nullable=True)
    route: Mapped[str] = mapped_column(String(32), nullable=False)
    financial: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    review_required: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, index=True
    )
    validation_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="not_applicable", index=True
    )

    # Immutable originals (JSON text) and the derived effective extraction.
    original_ocr_json: Mapped[str] = mapped_column(Text, nullable=False)
    classification_json: Mapped[str] = mapped_column(Text, nullable=False)
    original_extraction_json: Mapped[str] = mapped_column(Text, nullable=False)
    current_extraction_json: Mapped[str] = mapped_column(Text, nullable=False)
    processing_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    # Lower-cased text used for simple offline LIKE search.
    search_text: Mapped[str] = mapped_column(Text, nullable=False, default="")

    # v2 storage integration (#22): the template/schema selection used for
    # processing and the persistent full text of the document. ``full_text``
    # is additive and backfilled from the stored OCR payload by migration 003,
    # so documents created before this column remain fully searchable.
    template_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, index=True
    )
    template_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    full_text: Mapped[str] = mapped_column(Text, nullable=False, default="")

    created_at: Mapped[str] = mapped_column(String(32), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(32), nullable=False)

    corrections: Mapped[list["Correction"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="Correction.id",
    )

    @property
    def effective_category(self) -> str:
        return self.category_override or self.category


class Correction(Base):
    """One append-only manual correction or category override."""

    __tablename__ = "corrections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # ``field``, ``tax_id``, ``line_item`` or ``category``.
    target_type: Mapped[str] = mapped_column(String(16), nullable=False)
    target_name: Mapped[str] = mapped_column(String(64), nullable=False)
    item_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    old_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    new_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)

    document: Mapped[Document] = relationship(back_populates="corrections")

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "target_type": self.target_type,
            "target_name": self.target_name,
            "item_index": self.item_index,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "reason": self.reason,
            "created_at": self.created_at,
        }


class SchemaMigration(Base):
    """Applied additive schema migration record."""

    __tablename__ = "schema_migrations"

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    applied_at: Mapped[str] = mapped_column(String(32), nullable=False)


class TemplateVersion(Base):
    """Versioned template/schema metadata (foundation for #15+)."""

    __tablename__ = "template_versions"
    __table_args__ = (
        UniqueConstraint("template_id", "version", name="uq_template_versions_id_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    template_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="draft")
    task: Mapped[str] = mapped_column(String(64), nullable=False, default="extraction")
    schema_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(32), nullable=False)


class ModelArtifact(Base):
    """Versioned ML/model artifact metadata registry."""

    __tablename__ = "model_artifacts"
    __table_args__ = (
        UniqueConstraint("name", "version", "task", name="uq_model_artifacts_name_version_task"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    task: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    engine_family: Mapped[str | None] = mapped_column(String(64), nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    source: Mapped[str | None] = mapped_column(String(255), nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)


class MedicalVerification(Base):
    """Human verification record gating medical finalization/export (#21).

    Created only by a human reviewer through the medical verification API.
    Rows are keyed by scope: ``document`` (subject_id = document id) or
    ``extraction`` (subject_id = payload fingerprint), so re-extraction or
    value edits invalidate the record implicitly.
    """

    __tablename__ = "medical_verifications"
    __table_args__ = (
        UniqueConstraint(
            "scope", "subject_id", name="uq_medical_verifications_scope_subject"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(16), nullable=False)
    subject_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    template_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reviewed_by: Mapped[str] = mapped_column(String(255), nullable=False)
    acknowledged_json: Mapped[str] = mapped_column(
        Text, nullable=False, default="[]"
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "scope": self.scope,
            "subject_id": self.subject_id,
            "template_id": self.template_id,
            "reviewed_by": self.reviewed_by,
            "acknowledged": json.loads(self.acknowledged_json or "[]"),
            "notes": self.notes,
            "created_at": self.created_at,
        }


class DocumentAuditEvent(Base):
    """Append-only audit trail entry for one document (#23).

    Records what produced a stored record — template, schema, model and
    processing versions — and every later correction or review event, so the
    provenance of an effective extraction can be reconstructed without
    mutating the originals.
    """

    __tablename__ = "document_audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    template_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    template_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    schema_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    actor: Mapped[str | None] = mapped_column(String(255), nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[str] = mapped_column(String(32), nullable=False, index=True)

    def to_dict(self) -> dict[str, object]:
        try:
            payload = json.loads(self.payload_json or "{}")
        except (TypeError, ValueError):  # pragma: no cover - corrupt local row
            payload = {}
        return {
            "id": self.id,
            "document_id": self.document_id,
            "event_type": self.event_type,
            "template_id": self.template_id,
            "template_version": self.template_version,
            "schema_version": self.schema_version,
            "model_version": self.model_version,
            "actor": self.actor,
            "payload": payload,
            "created_at": self.created_at,
        }


class ConfidenceObservation(Base):
    """One confidence observation used as calibration/E14 input (#23).

    Observations are written when a document is stored (predicted label and
    confidence) and when an evaluation run reports the ground truth. Bins and
    expected-calibration-error inputs are derived from these rows; nothing is
    invented when no labels exist yet.
    """

    __tablename__ = "confidence_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    scope: Mapped[str] = mapped_column(String(32), nullable=False, default="document")
    predicted_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    actual_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "scope": self.scope,
            "predicted_label": self.predicted_label,
            "actual_label": self.actual_label,
            "confidence": self.confidence,
            "needs_review": self.needs_review,
            "source": self.source,
            "created_at": self.created_at,
        }


__all__ = [
    "Base",
    "ConfidenceObservation",
    "Correction",
    "Document",
    "DocumentAuditEvent",
    "MedicalVerification",
    "ModelArtifact",
    "SchemaMigration",
    "TemplateVersion",
    "utc_now_iso",
]
