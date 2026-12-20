"""Tests for the optional handwriting adapter and mixed OCR pipeline."""

from __future__ import annotations

import pytest

from app.services.handwriting import (
    MixedOcrEngine,
    TrOcrEngine,
    decide_line_source,
    segment_text_lines,
)
from app.services.ocr import available_engines, get_engine
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken
from tests.helpers import (
    make_handwriting_line,
    make_mixed_document,
    make_receipt_image,
)

_AVAILABLE = available_engines()
_HAS_HANDWRITING = "handwriting" in _AVAILABLE and "mixed" in _AVAILABLE


def test_ocr_line_source_metadata_serialises_additively() -> None:
    box = BBox(0, 0, 100, 30)
    token = OcrToken("Note", 0.4, box)
    line = OcrLine(
        "Note",
        0.4,
        box,
        (token,),
        source_type="handwritten",
        needs_review=True,
        review_reasons=("low_confidence_handwriting",),
    )
    result = OcrResult(engine="mixed", lines=[line], duration_ms=1.0)
    assert result.source_types == {"handwritten": 1}
    assert result.needs_review is True
    assert result.review_reasons == ["low_confidence_handwriting"]
    payload = result.to_dict()
    assert payload["lines"][0]["source_type"] == "handwritten"
    assert payload["lines"][0]["needs_review"] is True
    assert payload["source_types"] == {"handwritten": 1}
    # Existing printed defaults remain intact.
    printed = OcrLine("Printed", 0.99, box, (OcrToken("Printed", 0.99, box),))
    assert printed.source_type == "printed"
    assert printed.needs_review is False


def test_segment_text_lines_finds_bands_and_skips_blank() -> None:
    boxes = segment_text_lines(make_receipt_image())
    assert len(boxes) >= 3
    assert all(box.width > 0 and box.height > 0 for box in boxes)
    ys = [box.y0 for box in boxes]
    assert ys == sorted(ys)
    from PIL import Image

    blank = Image.new("RGB", (400, 200), "white")
    assert segment_text_lines(blank) == []


def test_decide_line_source_routes_and_flags_low_confidence() -> None:
    printed = decide_line_source(
        printed_text="Invoice 1234",
        printed_confidence=0.99,
        handwritten_text="Invoice1234",
        handwritten_confidence=0.9,
    )
    assert printed is not None
    assert printed.source_type == "printed"
    assert printed.needs_review is False

    handwritten = decide_line_source(
        printed_text="",
        printed_confidence=None,
        handwritten_text="Hello world",
        handwritten_confidence=0.45,
    )
    assert handwritten is not None
    assert handwritten.source_type == "handwritten"
    assert handwritten.needs_review is True
    assert handwritten.review_reasons == ("low_confidence_handwriting",)

    confident = decide_line_source(
        printed_text="noise",
        printed_confidence=0.2,
        handwritten_text="Hello world",
        handwritten_confidence=0.9,
    )
    assert confident is not None
    assert confident.source_type == "handwritten"
    assert confident.needs_review is False


class _FakePrinted:
    name = "fake-printed"

    def is_available(self) -> bool:
        return True

    def recognize(self, image, language: str = "en") -> OcrResult:
        if image.width < 5:  # pragma: no cover - defensive
            return OcrResult(engine=self.name, lines=[], duration_ms=0.1)
        if image.convert("L").getextrema()[0] > 100:
            # Bright crop: pretend nothing printed was found.
            return OcrResult(engine=self.name, lines=[], duration_ms=0.1)
        box = BBox(0, 0, image.width, image.height)
        token = OcrToken("Printed", 0.98, box)
        return OcrResult(
            engine=self.name,
            lines=[OcrLine("Printed", 0.98, box, (token,))],
            duration_ms=0.1,
        )


class _FakeHandwriting:
    name = "fake-handwriting"

    def __init__(self, confidence: float = 0.9) -> None:
        self.confidence = confidence
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def recognize_line(self, image):
        self.calls += 1
        return "Hand", self.confidence


def test_mixed_engine_uses_both_sources_with_fakes() -> None:
    # Two synthetic dark bands on a white page -> two segmented lines.
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (500, 240), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 30, 420, 80), fill="black")
    draw.rectangle((40, 150, 420, 200), fill="black")

    fake_hw = _FakeHandwriting(confidence=0.3)
    # Route every line to handwriting with low confidence to assert flags,
    # then separately check printed preference via decide_line_source tests.
    mixed = MixedOcrEngine(
        printed_engine=_FakePrinted(),
        handwriting_engine=fake_hw,
        printed_confidence_threshold=0.999,  # force fallback to handwriting
        enabled=True,
    )
    result = mixed.recognize(image)
    assert result.engine == "mixed"
    assert len(result.lines) == 2
    assert result.source_types == {"handwritten": 2}
    assert result.needs_review is True
    assert result.review_reasons == ["low_confidence_handwriting"]
    assert all(line.source_type == "handwritten" for line in result.lines)
    assert fake_hw.calls == 2


def test_engine_unavailable_when_disabled_or_model_missing(tmp_path) -> None:
    disabled = TrOcrEngine(enabled=False)
    assert disabled.is_available() is False
    missing = TrOcrEngine(
        model_dir=str(tmp_path / "does-not-exist"), enabled=True
    )
    assert missing.is_available() is False


@pytest.mark.skipif(
    not _HAS_HANDWRITING,
    reason="handwriting model/dependencies not enabled in this environment",
)
def test_handwriting_engine_real_inference_cpu() -> None:
    engine = get_engine("handwriting")
    result = engine.recognize(make_handwriting_line("Hello world"))
    assert result.engine == "handwriting"
    assert result.duration_ms > 0
    assert result.lines, "expected at least one recognised line"
    line = result.lines[0]
    assert line.source_type == "handwritten"
    assert "hello" in line.text.lower()
    assert line.confidence is not None
    assert line.bbox.width > 0


@pytest.mark.skipif(
    not _HAS_HANDWRITING,
    reason="handwriting model/dependencies not enabled in this environment",
)
def test_mixed_engine_real_inference_marks_sources() -> None:
    engine = get_engine("mixed")
    result = engine.recognize(make_mixed_document())
    assert result.engine == "mixed"
    assert result.duration_ms > 0
    source_types = result.source_types
    assert source_types.get("printed", 0) >= 1
    assert source_types.get("handwritten", 0) >= 1
    texts = " ".join(line.text for line in result.lines).upper()
    assert "ACME" in texts
    assert any(line.source_type == "handwritten" for line in result.lines)


@pytest.mark.skipif(
    not _HAS_HANDWRITING,
    reason="handwriting model/dependencies not enabled in this environment",
)
def test_handwriting_pipeline_serialises_source_metadata() -> None:
    from app.services.ocr import run_ocr
    from tests.helpers import png_bytes

    result = run_ocr(
        png_bytes(make_handwriting_line("Hello world")),
        "handwriting.png",
        engine_name="handwriting",
        apply_preprocessing=False,
    )
    assert result.engine == "handwriting"
    payload = result.to_dict()
    page = payload["pages"][0]
    assert page["ocr"]["source_types"] == {"handwritten": 1}
    assert page["ocr"]["lines"][0]["source_type"] == "handwritten"
    assert "needs_review" in page["ocr"]
