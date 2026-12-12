"""OCR engine abstraction.

Every engine accepts a PIL image and returns a normalised :class:`OcrResult`.
Engines are registered by name and instantiated lazily so importing the
application never loads model weights or native libraries.
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

from PIL import Image

from app.services.ocr.types import OcrResult


class OcrEngineError(RuntimeError):
    """Raised when an OCR engine is unavailable or fails."""


@runtime_checkable
class OcrEngine(Protocol):
    name: str

    def is_available(self) -> bool:
        """Return True if the engine's runtime dependencies are present."""

    def recognize(self, image: Image.Image, language: str = "en") -> OcrResult:
        """Recognise text in a prepared image."""


_ENGINES: dict[str, Callable[[], OcrEngine]] = {}


def register_engine(name: str, factory: Callable[[], OcrEngine]) -> None:
    _ENGINES[name] = factory


def available_engines() -> list[str]:
    result = []
    for name, factory in _ENGINES.items():
        try:
            if factory().is_available():
                result.append(name)
        except Exception:
            continue
    return sorted(result)


def get_engine(name: str) -> OcrEngine:
    try:
        factory = _ENGINES[name]
    except KeyError as exc:
        raise OcrEngineError(f"unknown OCR engine: {name!r}") from exc
    engine = factory()
    if not engine.is_available():
        raise OcrEngineError(f"OCR engine {name!r} is not available on this host")
    return engine
