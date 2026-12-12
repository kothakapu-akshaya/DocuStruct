"""OCR result types shared by all engines."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from app.services.text import normalize_text


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in image pixel coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def union(self, other: "BBox") -> "BBox":
        return BBox(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "x0": round(self.x0, 2),
            "y0": round(self.y0, 2),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
        }


@dataclass(frozen=True)
class OcrToken:
    """A single recognised text token with position and confidence."""

    text: str
    confidence: float | None
    bbox: BBox

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "bbox": self.bbox.to_dict(),
        }


@dataclass(frozen=True)
class OcrLine:
    """A recognised text line."""

    text: str
    confidence: float | None
    bbox: BBox
    tokens: tuple[OcrToken, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": (
                round(self.confidence, 4) if self.confidence is not None else None
            ),
            "bbox": self.bbox.to_dict(),
            "tokens": [token.to_dict() for token in self.tokens],
        }


@dataclass
class OcrResult:
    """Normalised OCR output for one page."""

    engine: str
    lines: list[OcrLine]
    duration_ms: float
    language: str = "en"

    @property
    def text(self) -> str:
        """Original line text joined with newlines, without rewriting."""

        return "\n".join(line.text for line in self.lines)

    @property
    def normalized_text(self) -> str:
        return normalize_text(self.text)

    @property
    def tokens(self) -> list[OcrToken]:
        return [token for line in self.lines for token in line.tokens]

    @property
    def mean_confidence(self) -> float | None:
        values = [t.confidence for t in self.tokens if t.confidence is not None]
        return round(mean(values), 4) if values else None

    def low_confidence_ratio(self, threshold: float = 0.6) -> float:
        values = [t.confidence for t in self.tokens if t.confidence is not None]
        if not values:
            return 0.0
        return round(sum(1 for v in values if v < threshold) / len(values), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "language": self.language,
            "duration_ms": round(self.duration_ms, 2),
            "text": self.text,
            "normalized_text": self.normalized_text,
            "mean_confidence": self.mean_confidence,
            "lines": [line.to_dict() for line in self.lines],
        }
