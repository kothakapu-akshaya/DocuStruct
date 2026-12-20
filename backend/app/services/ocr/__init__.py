"""OCR engine registration and the end-to-end OCR pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.services.ingestion import (
    DEFAULT_MAX_TOTAL_PIXELS,
    DocumentError,
    load_document,
)
from app.services.ocr.base import (
    OcrEngine,
    OcrEngineError,
    available_engines,
    get_engine,
    register_engine,
)
from app.services.ocr.rapidocr_engine import RapidOcrEngine
from app.services.ocr.tesseract_engine import TesseractEngine
from app.services.ocr.layout_coords import (
    OcrCoordMap,
    compute_coord_map,
)
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken
from app.services.preprocess import PreprocessResult, preprocess
from app.services.quality import QualityReport, assess_quality

__all__ = [
    "BBox",
    "DocumentError",
    "OcrEngine",
    "OcrEngineError",
    "OcrLine",
    "OcrResult",
    "OcrToken",
    "OcrCoordMap",
    "PageOcrResult",
    "OcrRun",
    "available_engines",
    "get_engine",
    "register_engine",
    "compute_coord_map",
    "run_ocr",
]


def _make_rapidocr() -> OcrEngine:
    return RapidOcrEngine()


def _make_tesseract() -> OcrEngine:
    from app.core.config import get_settings

    return TesseractEngine(tesseract_cmd=get_settings().tesseract_cmd)


def _make_handwriting() -> OcrEngine:
    from app.services.handwriting.engine import TrOcrEngine

    return TrOcrEngine()


def _make_mixed() -> OcrEngine:
    from app.services.handwriting.mixed import MixedOcrEngine

    return MixedOcrEngine()


register_engine("rapidocr", _make_rapidocr)
register_engine("tesseract", _make_tesseract)
register_engine("handwriting", _make_handwriting)
register_engine("mixed", _make_mixed)


@dataclass
class PageOcrResult:
    index: int
    width: int
    height: int
    quality: QualityReport
    preprocessing: PreprocessResult
    ocr: OcrResult
    coord_map: OcrCoordMap | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        base = {
            "index": self.index,
            "width": self.width,
            "height": self.height,
            "metadata": dict(self.metadata),
            "quality": self.quality.to_dict(),
            "preprocessing": self.preprocessing.to_dict(),
            "ocr": self.ocr.to_dict(),
        }
        if self.coord_map is not None:
            base["coord_map"] = {
                "scale": self.coord_map.scale,
                "rotation": self.coord_map.rotation,
                "original_width": self.coord_map.original_width,
                "original_height": self.coord_map.original_height,
                "normalized_width": self.coord_map.normalized_width,
                "normalized_height": self.coord_map.normalized_height,
            }
        return base


@dataclass
class OcrRun:
    filename: str
    engine: str
    source_type: str
    pages: list[PageOcrResult] = field(default_factory=list)
    duration_ms: float = 0.0
    ingestion: dict[str, object] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def to_dict(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "engine": self.engine,
            "source_type": self.source_type,
            "page_count": self.page_count,
            "duration_ms": round(self.duration_ms, 2),
            "ingestion": dict(self.ingestion),
            "pages": [page.to_dict() for page in self.pages],
        }


def run_ocr(
    data: bytes,
    filename: str,
    *,
    engine_name: str = "rapidocr",
    settings=None,
    apply_preprocessing: bool = True,
    language: str = "en",
) -> OcrRun:
    """Decode, assess, preprocess and OCR every page of a document."""

    import time

    from app.core.config import get_settings

    cfg = settings or get_settings()

    engine = get_engine(engine_name)
    document = load_document(
        data,
        filename,
        max_bytes=cfg.max_upload_bytes,
        max_pixels=cfg.max_image_pixels,
        max_pdf_pages=cfg.max_pdf_pages,
        pdf_render_dpi=cfg.pdf_render_dpi,
        max_render_dpi=cfg.max_render_dpi,
        max_total_pixels=getattr(
            cfg, "ingestion_max_total_pixels", DEFAULT_MAX_TOTAL_PIXELS
        ),
        normalize_max_side=getattr(
            cfg, "ingestion_normalize_max_side", cfg.preprocess_max_side
        ),
    )

    start = time.perf_counter()
    page_results: list[PageOcrResult] = []
    for page in document.pages:
        quality = assess_quality(page.image, max_side=cfg.analysis_max_side)
        if apply_preprocessing:
            pre = preprocess(
                page.image,
                quality,
                target_min_side=cfg.preprocess_target_min_side,
                max_side=cfg.preprocess_max_side,
            )
        else:
            pre = PreprocessResult(image=page.image, steps=("none",))
        ocr = engine.recognize(pre.image, language=language)
        coord_map = compute_coord_map(page)
        page_results.append(
            PageOcrResult(
                index=page.index,
                width=page.width,
                height=page.height,
                quality=quality,
                preprocessing=pre,
                ocr=ocr,
                coord_map=coord_map,
                metadata=page.to_metadata(),
            )
        )

    return OcrRun(
        filename=filename,
        engine=engine.name,
        source_type=document.source_type,
        pages=page_results,
        duration_ms=(time.perf_counter() - start) * 1000.0,
        ingestion=document.to_dict(),
    )
