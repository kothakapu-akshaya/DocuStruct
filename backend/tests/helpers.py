"""Helpers to build synthetic documents with known ground truth.

Only safe, generated content is used — no real invoices or personal data.
"""

from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

# Module-level ground truth list (from origin/develop)
GROUND_TRUTH_LINES = [
    "ACME SUPPLIES",
    "Invoice No: INV-2026-0042",
    "Date: 2026-12-01",
    "Total: 65.88",
]


def _fonts() -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    try:
        regular = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30
        )
        bold = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44
        )
        return regular, bold
    except OSError:
        return ImageFont.load_default(), ImageFont.load_default()


# #14 non-financial regression ground truth constants
LETTER_GROUND_TRUTH = [
    "January 15, 2026",
    "Attn: Mr. John Doe",
    "Re: Employment Verification",
    "This letter confirms that John Doe was employed at Acme Corporation",
    "from March 1, 2023 to present.",
    "Position: Senior Software Engineer",
    "Department: Engineering",
    "Salary: Confidential",
    "Contact: (555) 123-4567",
    "HR Department",
    "Acme Corporation",
]

CERTIFICATE_GROUND_TRUTH = [
    "CERTIFICATE OF COMPLETION",
    "This certifies that",
    "Jane Smith",
    "has successfully completed the",
    "Certified Professional Development Program",
    "issued on June 15, 2025",
    "by the Continuing Education Board",
    "Certificate ID: CPD-2025-8844",
    "Valid through June 15, 2028",
    "Issuing Authority: Continuing Education Board",
]

NOTICE_GROUND_TRUTH = [
    "NOTICE OF PUBLIC MEETING",
    "Date: March 20, 2026",
    "Time: 7:00 PM - 9:00 PM",
    "Location: City Hall, Main Auditorium",
    "Agenda: Annual Budget Review",
    "Public comment period: 30 minutes",
    "For inquiries, contact: city.clerk@example.gov",
    "All residents are invited to attend.",
]

REPORT_GROUND_TRUTH = [
    "Q4 2025 PROJECT REPORT",
    "Project: Alpha Initiative",
    "Status: On Track",
    "Owner: Development Team",
    "Start Date: January 1, 2025",
    "Expected Completion: December 31, 2025",
    "Key Accomplishments:",
    "- Milestone 1 achieved ahead of schedule",
    "- Milestone 2 completed within budget",
    "- Milestone 3 delivered with superior quality",
    "Next Quarter Focus: Performance optimization",
    "Resources: 4 engineers, 2 workstations",
]


# #19 handwriting test helpers
def _handwriting_font(size: int = 84):
    candidates = [
        "/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf",
        "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wavy_lines(image: Image.Image, amplitude: int = 10) -> Image.Image:
    """Apply a deterministic wavy baseline distortion to an L/RGB image."""

    import numpy as np

    arr = np.array(image.convert("L"))
    out = np.full_like(arr, 255)
    width = arr.shape[1]
    for x in range(width):
        dy = int(round(amplitude * np.sin(x / 40.0)))
        out[:, x] = np.roll(arr[:, x], dy)
    return Image.fromarray(out).convert("RGB")


def make_handwriting_line(text: str = "Hello world") -> Image.Image:
    """Synthetic handwriting-like line fixture (no real handwriting used)."""

    image = Image.new("L", (900, 150), 255)
    draw = ImageDraw.Draw(image)
    draw.text((30, 25), text, font=_handwriting_font(84), fill=0)
    return _wavy_lines(image, amplitude=10)


def make_mixed_document() -> Image.Image:
    """Synthetic mixed page: printed header + handwritten line."""

    image = Image.new("RGB", (1100, 420), "white")
    draw = ImageDraw.Draw(image)
    regular, bold = _fonts()
    draw.text((80, 60), GROUND_TRUTH_LINES[0], fill=(0, 0, 0), font=bold)
    draw.text(
        (80, 160), GROUND_TRUTH_LINES[1], fill=(0, 0, 0), font=regular
    )
    handwritten = make_handwriting_line("Hello world")
    region = handwritten.crop((0, 0, 900, 150))
    image.paste(region, (80, 250))
    return image


# Original helpers retained from develop
def make_receipt_image(dark: bool = False, flat_contrast: bool = False) -> Image.Image:
    """Render a synthetic receipt page."""

    background = 40 if dark else 255
    foreground = 245 if dark else 0
    if flat_contrast:
        background, foreground = 150, 120

    image = Image.new("RGB", (1654, 2339), (background,) * 3)
    draw = ImageDraw.Draw(image)
    regular, bold = _fonts()

    draw.text((120, 120), GROUND_TRUTH_LINES[0], fill=(foreground,) * 3, font=bold)
    for i, line in enumerate(GROUND_TRUTH_LINES[1:], start=1):
        draw.text((120, 120 + i * 70), line, fill=(foreground,) * 3, font=regular)
    draw.text((120, 420), "Printer paper     2     12.50", fill=(foreground,) * 3, font=regular)
    draw.text((120, 490), "Blue pens        10      1.20", fill=(foreground,) * 3, font=regular)
    return image


def make_invoice_image() -> Image.Image:
    """Render a synthetic itemised invoice with consistent arithmetic."""

    image = Image.new("RGB", (1654, 2339), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    regular, bold = _fonts()
    lines = [
        ("ACME SUPPLIES", bold, 26),
        ("Invoice No: INV-2026-0042", regular, 26),
        ("Date: 2026-12-01", regular, 26),
        ("Bill To: Blue Oak Ltd", regular, 26),
        ("Description        Qty   Unit Price   Amount", regular, 24),
        ("Printer paper        2       12.50      25.00", regular, 24),
        ("Blue pens           10        1.20      12.00", regular, 24),
        ("Subtotal: 37.00", regular, 26),
        ("Tax (10.0%): 3.70", regular, 26),
        ("Total Due: 40.70", regular, 26),
    ]
    y = 120
    for text, font, _size in lines:
        draw.text((120, y), text, fill=(0, 0, 0), font=font)
        y += 80
    return image


def pdf_bytes(images: list[Image.Image]) -> bytes:
    """Build a multi-page PDF (one image per page) with reportlab."""

    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    first = images[0]
    pdf = canvas.Canvas(buffer, pagesize=first.size)
    for image in images:
        pdf.setPageSize(image.size)
        pdf.drawImage(ImageReader(image), 0, 0, width=image.width, height=image.height)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


# #14 non-financial regression generator functions
def make_letter_image() -> Image.Image:
    """Render a synthetic letter page."""
    image = Image.new("RGB", (1654, 2339), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    regular, bold = _fonts()
    y = 120
    for i, line in enumerate(LETTER_GROUND_TRUTH):
        font = bold if i < 3 else regular  # header lines in bold
        draw.text((120, y), line, fill=(0, 0, 0), font=font)
        y += 55 if i < 3 else 38
    return image


def make_certificate_image() -> Image.Image:
    """Render a synthetic certificate page."""
    image = Image.new("RGB", (1654, 2339), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    regular, bold = _fonts()
    # Title in large bold
    draw.text((120, 120), CERTIFICATE_GROUND_TRUTH[0], fill=(0, 0, 0), font=bold)
    # Body text
    y = 280
    for i, line in enumerate(CERTIFICATE_GROUND_TRUTH[1:]):
        font = bold if i in (2, 5, 7) else regular
        draw.text((120, y), line, fill=(0, 0, 0), font=font)
        y += 45
    return image


def make_notice_image() -> Image.Image:
    """Render a synthetic notice page."""
    image = Image.new("RGB", (1654, 2339), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    regular, bold = _fonts()
    y = 120
    for i, line in enumerate(NOTICE_GROUND_TRUTH):
        font = bold if i == 0 else regular
        draw.text((120, y), line, fill=(0, 0, 0), font=font)
        y += 38
    return image


def make_report_image() -> Image.Image:
    """Render a synthetic report page."""
    image = Image.new("RGB", (1654, 2339), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    regular, bold = _fonts()
    y = 120
    for i, line in enumerate(REPORT_GROUND_TRUTH):
        font = bold if i in (0, 3, 9) else regular
        draw.text((120, y), line, fill=(0, 0, 0), font=font)
        y += 42 if i == 3 else 30  # spacing after bullet points
    return image


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def pdf_bytes(images: list[Image.Image]) -> bytes:
    """Build a multi-page PDF (one image per page) with reportlab."""
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    first = images[0]
    pdf = canvas.Canvas(buffer, pagesize=first.size)
    for image in images:
        pdf.setPageSize(image.size)
        pdf.drawImage(ImageReader(image), 0, 0, width=image.width, height=image.height)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()

def ocr_from_lines(
    lines: list[str],
    *,
    confidence: float = 0.96,
    line_height: int = 40,
    char_width: int = 12,
    left: int = 50,
    top: int = 50,
):
    """Build a synthetic OcrResult with deterministic monospace geometry.

    This exercises the layout-aware extractor without running an OCR engine.
    """

    from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken

    result: list[OcrLine] = []
    for index, text in enumerate(lines):
        if not text:
            continue
        tokens: list[OcrToken] = []
        cursor = 0
        for word in text.split():
            start = text.find(word, cursor)
            if start < 0:
                start = cursor
            cursor = start + len(word)
            x0 = left + start * char_width
            tokens.append(
                OcrToken(
                    text=word,
                    confidence=confidence,
                    bbox=BBox(
                        x0,
                        top + index * line_height,
                        x0 + len(word) * char_width,
                        top + index * line_height + line_height - 8,
                    ),
                )
            )
        bbox = BBox(
            left,
            top + index * line_height,
            left + max(1, len(text)) * char_width,
            top + index * line_height + line_height - 8,
        )
        result.append(
            OcrLine(
                text=text,
                confidence=confidence,
                bbox=bbox,
                tokens=tuple(tokens),
            )
        )
    return OcrResult(engine="synthetic", lines=result, duration_ms=1.0)
