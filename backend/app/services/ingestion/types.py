"""Value objects returned by the ingestion/normalization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image


class DocumentError(ValueError):
    """Raised when a document cannot be safely ingested or normalized."""


@dataclass(frozen=True)
class PageImage:
    """One orientation-corrected, bounded page ready for OCR.

    ``width``/``height`` describe the normalized image handed to OCR, while
    ``original_width``/``original_height`` preserve the decoded source size
    before bounded downscaling. ``rotation`` records the right-angle rotation
    applied to make the page upright (EXIF orientation for images, page
    rotation for PDFs). ``render_dpi``/``render_scale`` are only set for
    rasterized PDF pages.
    """

    index: int
    image: Image.Image
    source_type: str  # "image" or "pdf"
    width: int
    height: int
    dpi: int | None = None
    format: str | None = None
    original_width: int | None = None
    original_height: int | None = None
    rotation: int = 0
    orientation: int = 1
    scale: float = 1.0
    render_dpi: int | None = None
    render_scale: float | None = None

    def to_metadata(self) -> dict[str, object]:
        """Return JSON-serializable per-page provenance metadata."""

        original_width = self.original_width or self.width
        original_height = self.original_height or self.height
        render: dict[str, object] | None = None
        if self.source_type == "pdf":
            render = {
                "dpi": self.render_dpi,
                "scale": round(self.render_scale, 6)
                if self.render_scale is not None
                else None,
            }
        return {
            "index": self.index,
            "source_type": self.source_type,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "original_size": {
                "width": original_width,
                "height": original_height,
            },
            "dpi": self.dpi,
            "render": render,
            "rotation": self.rotation,
            "orientation": self.orientation,
            "scale": round(self.scale, 6),
        }


@dataclass
class LoadedDocument:
    """All normalized pages extracted from a single upload."""

    filename: str
    source_type: str
    pages: list[PageImage] = field(default_factory=list)
    format: str | None = None
    file_size: int = 0
    total_pixels: int = 0
    limits: dict[str, int] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable ingestion/provenance summary."""

        return {
            "filename": self.filename,
            "source_type": self.source_type,
            "format": self.format,
            "file_size": self.file_size,
            "page_count": self.page_count,
            "total_pixels": self.total_pixels,
            "limits": dict(self.limits),
            "pages": [page.to_metadata() for page in self.pages],
        }


__all__ = ["DocumentError", "LoadedDocument", "PageImage"]
