"""Layout reconstruction tests."""

from __future__ import annotations

from app.services.extraction.layout import is_table_header, reconstruct_page
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken
from tests.helpers import ocr_from_lines


def test_single_token_line_is_split_proportionally() -> None:
    token = OcrToken("Total Due: 40.70", 0.9, BBox(100, 100, 340, 130))
    line = OcrLine("Total Due: 40.70", 0.9, BBox(100, 100, 340, 130), (token,))
    layout = reconstruct_page(0, OcrResult("synthetic", [line], 1.0))
    assert layout.lines[0].text == "Total Due: 40.70"
    assert [word.text for word in layout.lines[0].words] == ["Total", "Due:", "40.70"]
    assert layout.lines[0].words[0].bbox.x0 == 100
    assert layout.lines[0].words[-1].bbox.x1 == 340


def test_side_by_side_ocr_boxes_are_merged_into_one_row() -> None:
    left = OcrLine(
        "Subtotal:",
        0.9,
        BBox(100, 100, 220, 130),
        (OcrToken("Subtotal:", 0.9, BBox(100, 100, 220, 130)),),
    )
    right = OcrLine(
        "37.00",
        0.95,
        BBox(500, 102, 560, 132),
        (OcrToken("37.00", 0.95, BBox(500, 102, 560, 132)),),
    )
    layout = reconstruct_page(0, OcrResult("tesseract", [right, left], 1.0))
    assert len(layout.lines) == 1
    assert layout.lines[0].text == "Subtotal: 37.00"
    assert layout.lines[0].bbox.x0 == 100
    assert layout.lines[0].bbox.x1 == 560


def test_separate_rows_are_not_merged() -> None:
    ocr = ocr_from_lines(["First line", "Second line"])
    layout = reconstruct_page(0, ocr)
    assert [line.text for line in layout.lines] == ["First line", "Second line"]


def test_ocr_line_without_tokens_still_gets_words() -> None:
    line = OcrLine("Fallback text", 0.5, BBox(0, 0, 120, 20))
    layout = reconstruct_page(0, OcrResult("synthetic", [line], 1.0))
    assert [word.text for word in layout.lines[0].words] == ["Fallback", "text"]


def test_table_header_detection() -> None:
    assert is_table_header("Description Qty Unit Price Amount")
    assert is_table_header("Item Units Rate Total")
    assert not is_table_header("Invoice No: INV-1")
    assert not is_table_header("Total Due: 40.70")
