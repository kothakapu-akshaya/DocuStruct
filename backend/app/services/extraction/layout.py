"""Geometry-based OCR line reconstruction.

OCR engines disagree about grouping: Tesseract emits word tokens grouped into
lines, while RapidOCR usually emits one box per visual line.  This module
normalises both into rows of words with stable boxes so label/value
association and table columns can use geometry rather than raw text order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken


@dataclass(frozen=True)
class Word:
    text: str
    confidence: float | None
    bbox: BBox


@dataclass
class LayoutLine:
    index: int
    page: int
    text: str
    words: tuple[Word, ...]
    bbox: BBox
    confidence: float | None
    source_lines: tuple[int, ...] = field(default_factory=tuple)

    @property
    def y_center(self) -> float:
        return (self.bbox.y0 + self.bbox.y1) / 2.0

    @property
    def height(self) -> float:
        return self.bbox.height


@dataclass
class PageLayout:
    index: int
    lines: list[LayoutLine]
    width: float
    height: float

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


def _word_boxes_for_line(line: OcrLine) -> list[Word]:
    """Return word-level boxes, splitting proportional boxes when necessary."""

    words: list[Word] = []
    for token in line.tokens:
        if " " in token.text.strip():
            words.extend(_split_token(token))
        else:
            words.append(
                Word(
                    text=token.text.strip(),
                    confidence=token.confidence,
                    bbox=token.bbox,
                )
            )
    if not words and line.text.strip():
        words.extend(
            _split_proportional(
                line.text.strip(), line.bbox, line.confidence, ()
            )
        )
    return [word for word in words if word.text]


def _split_token(token: OcrToken) -> list[Word]:
    return _split_proportional(token.text, token.bbox, token.confidence, ())


def _split_proportional(
    text: str,
    bbox: BBox,
    confidence: float | None,
    tokens: tuple[OcrToken, ...],
) -> list[Word]:
    parts = text.split()
    if not parts:
        return []
    total = len(text) if len(text) else 1
    words: list[Word] = []
    cursor = 0
    for part in parts:
        start = text.find(part, cursor)
        if start < 0:
            start = cursor
        end = start + len(part)
        x0 = bbox.x0 + bbox.width * (start / total)
        x1 = bbox.x0 + bbox.width * (end / total)
        words.append(
            Word(
                text=part,
                confidence=confidence,
                bbox=BBox(x0, bbox.y0, x1, bbox.y1),
            )
        )
        cursor = end
    return words


def _vertical_overlap(left: BBox, right: BBox) -> float:
    overlap = min(left.y1, right.y1) - max(left.y0, right.y0)
    if overlap <= 0:
        return 0.0
    smallest = min(left.height, right.height)
    return overlap / smallest if smallest > 0 else 0.0


def reconstruct_page(page: int, ocr: OcrResult) -> PageLayout:
    """Merge OCR lines that occupy the same visual row into layout lines."""

    rows: list[dict[str, object]] = []
    for source_index, line in enumerate(ocr.lines):
        words = _word_boxes_for_line(line)
        if not words:
            continue
        line_bbox = line.bbox
        target: dict[str, object] | None = None
        best = 0.0
        for row in rows:
            row_bbox = row["bbox"]
            assert isinstance(row_bbox, BBox)
            score = _vertical_overlap(line_bbox, row_bbox)
            if score > 0.55 and score > best:
                target = row
                best = score
        if target is None:
            rows.append(
                {
                    "words": list(words),
                    "bbox": line_bbox,
                    "confs": [w.confidence for w in words],
                    "sources": [source_index],
                }
            )
        else:
            target["words"].extend(words)  # type: ignore[union-attr]
            target["bbox"] = target["bbox"].union(line_bbox)  # type: ignore[union-attr]
            target["confs"].extend(w.confidence for w in words)  # type: ignore[union-attr]
            target["sources"].append(source_index)  # type: ignore[union-attr]

    rows.sort(key=lambda row: (row["bbox"].y0, row["bbox"].x0))  # type: ignore[union-attr]
    lines: list[LayoutLine] = []
    for index, row in enumerate(rows):
        words = sorted(row["words"], key=lambda word: word.bbox.x0)  # type: ignore[union-attr]
        if not words:
            continue
        bbox = words[0].bbox
        for word in words[1:]:
            bbox = bbox.union(word.bbox)
        confs = [word.confidence for word in words if word.confidence is not None]
        lines.append(
            LayoutLine(
                index=index,
                page=page,
                text=" ".join(word.text for word in words),
                words=tuple(words),
                bbox=bbox,
                confidence=round(mean(confs), 4) if confs else None,
                source_lines=tuple(sorted(set(row["sources"]))),  # type: ignore[arg-type]
            )
        )
    width = max((line.bbox.x1 for line in lines), default=0.0)
    height = max((line.bbox.y1 for line in lines), default=0.0)
    return PageLayout(index=page, lines=lines, width=width, height=height)


def reconstruct_layout(pages: list[tuple[int, OcrResult]]) -> list[PageLayout]:
    return [reconstruct_page(index, ocr) for index, ocr in pages]


def all_lines(layouts: list[PageLayout]) -> list[tuple[PageLayout, LayoutLine]]:
    return [
        (layout, line)
        for layout in sorted(layouts, key=lambda item: item.index)
        for line in layout.lines
    ]


def median_line_height(layout: PageLayout) -> float:
    heights = [line.height for line in layout.lines if line.height > 0]
    heights.sort()
    if not heights:
        return 20.0
    return heights[len(heights) // 2]


_HEADER_WORDS = {
    "description",
    "item",
    "items",
    "service",
    "product",
    "particulars",
    "charge",
    "goods",
    "qty",
    "quantity",
    "units",
    "hours",
    "seats",
    "consumption",
    "price",
    "rate",
    "amount",
    "total",
    "value",
    "net",
    "cost",
    "tariff",
}


def is_table_header(text: str) -> bool:
    """Return true when a line looks like a line-item column header."""

    words = [word.strip(".:").lower() for word in (text or "").split()]
    if len(words) < 3:
        return False
    hits = sum(1 for word in words if word in _HEADER_WORDS)
    numeric_hint = any(
        word in {"qty", "quantity", "units", "hours", "hrs", "seats", "consumption", "usage", "price", "rate", "amount", "total", "value", "net", "cost", "tariff"}
        for word in words
    )
    description_hint = any(
        word in {"description", "item", "items", "service", "product", "particulars", "charge", "goods"}
        for word in words
    )
    return hits >= 2 and numeric_hint and description_hint


__all__ = [
    "LayoutLine",
    "PageLayout",
    "Word",
    "all_lines",
    "is_table_header",
    "median_line_height",
    "reconstruct_layout",
    "reconstruct_page",
]
