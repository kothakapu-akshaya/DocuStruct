"""SQLAlchemy models for the local document library.

The database stores the *original* OCR and extraction payloads exactly as the
processing pipeline produced them.  Manual edits are recorded separately as an
append-only correction log; the effective (corrected) extraction is derived
from the originals plus that log, so original evidence is never overwritten.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, ForeignKey, Integer, String, Text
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


__all__ = ["Base", "Correction", "Document", "utc_now_iso"]
