"""Helpers to build synthetic documents with known ground truth.

Only safe, generated content is used — no real invoices or personal data.
"""

from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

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
