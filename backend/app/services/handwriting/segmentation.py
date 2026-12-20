"""Deterministic text-line segmentation for mixed/handwritten OCR.

The segmenter is intentionally simple and CPU-cheap: binarize the page,
bridge characters horizontally and split on horizontal ink-projection bands.
It is used only by the optional handwriting/mixed engines; the default
printed OCR engines keep their existing detection paths unchanged.
"""

from __future__ import annotations

from PIL import Image

from app.services.ocr.types import BBox


def segment_text_lines(
    image: Image.Image,
    *,
    max_lines: int = 100,
    min_ink_pixels: int = 12,
) -> list[BBox]:
    """Return text-line bounding boxes ordered top-to-bottom.

    Returns an empty list for blank images. Coordinates are in the input
    image's pixel space and are clamped to the image bounds.
    """

    import cv2
    import numpy as np

    width, height = image.size
    if width <= 0 or height <= 0:
        return []

    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    if int(gray.max()) - int(gray.min()) < 8:
        # Nearly uniform image: treat darkest pixels as ink only if clearly dark.
        if int(gray.mean()) > 128:
            return []
        binary = np.where(gray < 128, 255, 0).astype(np.uint8)
    else:
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        # Dark-background scans: if "ink" covers most of the page, invert.
        if float(binary.mean()) > 127.5:
            binary = cv2.bitwise_not(binary)

    if int(cv2.countNonZero(binary)) < min_ink_pixels:
        return []

    kernel_width = max(3, width // 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    bridged = cv2.dilate(binary, kernel)
    row_ink = (bridged > 0).sum(axis=1)
    row_threshold = max(1, int(width * 0.004))

    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y in range(height):
        active = int(row_ink[y]) > row_threshold
        if active and start is None:
            start = y
        elif not active and start is not None:
            bands.append((start, y - 1))
            start = None
    if start is not None:
        bands.append((start, height - 1))

    # Merge bands separated by tiny gaps (e.g. dotted i's / accents).
    merged: list[tuple[int, int]] = []
    max_gap = max(2, height // 400)
    for y0, y1 in bands:
        if merged and y0 - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], y1)
        else:
            merged.append((y0, y1))

    boxes: list[BBox] = []
    for y0, y1 in merged:
        band_h = y1 - y0 + 1
        if band_h < 4:
            continue
        band = binary[y0 : y1 + 1]
        ys, xs = np.where(band > 0)
        if xs.size == 0 or int(xs.size) < min_ink_pixels:
            continue
        x0 = int(xs.min())
        x1 = int(xs.max()) + 1
        # A little vertical context helps line-level recognition models.
        pad_y = max(2, band_h // 8)
        top = max(0, y0 - pad_y)
        bottom = min(height, y1 + 1 + pad_y)
        left = max(0, x0 - 4)
        right = min(width, x1 + 4)
        boxes.append(BBox(float(left), float(top), float(right), float(bottom)))
        if len(boxes) >= max_lines:
            break
    return boxes


__all__ = ["segment_text_lines"]
