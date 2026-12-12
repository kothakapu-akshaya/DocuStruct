"""Generate genuinely OCR-derived records for the classification dataset.

Selected generated pages are rendered to images and passed through the same
OCR pipeline used by the application. The resulting text is stored as a
separate record with ``source="ocr_<engine>"``; it is not a synthetic text
substitute. This keeps a real OCR provenance trail while bounding run time.
"""

from __future__ import annotations

import io
import textwrap
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from app.services.classification.dataset import DocumentRecord, DocumentDataset, FAMILY_SPLITS

PAGE_SIZE = (1240, 1754)  # A4 at ~150 dpi
MARGIN = 80
FONT_SIZE = 23
LINE_HEIGHT = 30


def _font() -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", FONT_SIZE)
    except OSError:
        return ImageFont.load_default()


def render_text_page(text: str) -> bytes:
    """Render text to a clean page image, wrapping long lines."""

    image = Image.new("RGB", PAGE_SIZE, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = _font()
    width = PAGE_SIZE[0] - 2 * MARGIN
    y = MARGIN
    for raw_line in text.split("\n"):
        wrapped = textwrap.wrap(raw_line, width=95) or [""]
        for line in wrapped:
            if y > PAGE_SIZE[1] - MARGIN:
                break
            draw.text((MARGIN, y), line, fill=(0, 0, 0), font=font)
            y += LINE_HEIGHT
        if y > PAGE_SIZE[1] - MARGIN:
            break
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def ocr_derive_records(
    dataset: DocumentDataset,
    *,
    per_family: int = 1,
    engine_name: str = "rapidocr",
    cache_dir: Path | None = None,
) -> list[DocumentRecord]:
    """OCR the first ``per_family`` records of each family and return records."""

    from app.services.ocr import run_ocr

    if per_family < 1:
        return []
    derived: list[DocumentRecord] = []
    for family in {record.family for record in dataset.records}:
        candidates = sorted(
            (record for record in dataset.records if record.family == family),
            key=lambda record: record.doc_id,
        )[:per_family]
        for record in candidates:
            image = render_text_page(record.text)
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / f"{record.doc_id}.png").write_bytes(image)
            run = run_ocr(
                image,
                f"{record.doc_id}.png",
                engine_name=engine_name,
                apply_preprocessing=True,
            )
            text = "\n".join(page.ocr.normalized_text for page in run.pages).strip()
            if not text:
                raise RuntimeError(f"OCR produced no text for {record.doc_id}")
            derived.append(
                DocumentRecord(
                    doc_id=f"{record.doc_id}-ocr",
                    family=record.family,
                    label=record.label,
                    split=record.split,
                    text=text,
                    source=f"ocr_{run.engine}",
                    noise="ocr",
                )
            )
    return derived


def augment_with_ocr(
    dataset: DocumentDataset,
    *,
    per_family: int = 1,
    engine_name: str = "rapidocr",
    cache_dir: Path | None = None,
) -> DocumentDataset:
    """Return a dataset with OCR-derived records appended."""

    dataset.records.extend(
        ocr_derive_records(
            dataset,
            per_family=per_family,
            engine_name=engine_name,
            cache_dir=cache_dir,
        )
    )
    dataset.assert_integrity()
    return dataset


__all__ = ["augment_with_ocr", "ocr_derive_records", "render_text_page", "FAMILY_SPLITS"]
