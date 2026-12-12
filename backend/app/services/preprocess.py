"""Adaptive, bounded preprocessing for OCR.

Preprocessing decisions are driven by the measured :class:`QualityReport`
rather than applied unconditionally, so clean scans are left largely
untouched. Every operation is bounded by side-length limits so pathological
inputs cannot produce huge intermediate images.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from app.services.quality import QualityReport


@dataclass(frozen=True)
class PreprocessResult:
    """Preprocessed image plus the operations that were applied."""

    image: Image.Image
    steps: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "steps": list(self.steps),
            "width": self.image.width,
            "height": self.image.height,
        }


def _resize_bounds(
    image: Image.Image, min_side: int, max_side: int
) -> tuple[Image.Image, str | None]:
    width, height = image.size
    longest = max(width, height)
    shortest = min(width, height)

    if shortest < min_side and longest < max_side:
        scale = min(min_side / shortest, max_side / longest)
        if scale > 1.01:
            new_size = (int(width * scale), int(height * scale))
            return image.resize(new_size, Image.Resampling.LANCZOS), "upscale"
    if longest > max_side:
        scale = max_side / longest
        new_size = (int(width * scale), int(height * scale))
        return image.resize(new_size, Image.Resampling.LANCZOS), "downscale"
    return image, None


def _deskew(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotate a small deskew angle estimated from text-like components."""

    # Binarise inverse (text dark) then find the dominant component angle.
    binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 100:
        return gray, 0.0

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if angle > 45:
        angle = angle - 90
    # Only correct plausible skew; rotate the other way to straighten.
    if abs(angle) < 0.3 or abs(angle) > 15:
        return gray, 0.0

    height, width = gray.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def preprocess(
    image: Image.Image,
    report: QualityReport,
    *,
    target_min_side: int = 1400,
    max_side: int = 3000,
) -> PreprocessResult:
    """Apply only the corrections implied by the quality report."""

    steps: list[str] = []

    working, resize_step = _resize_bounds(image, target_min_side, max_side)
    if resize_step:
        steps.append(resize_step)

    gray = np.asarray(working.convert("L"), dtype=np.uint8)

    # Normalise exposure/contrast when the page is poorly lit or flat.
    if report.is_dark or report.is_bright or report.is_low_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        steps.append("clahe")

    if report.is_blurry:
        # Mild unsharp mask; sharpening cannot recover lost detail but helps
        # thin strokes reach the recogniser.
        blurred = cv2.GaussianBlur(gray, (0, 0), 1.2)
        gray = cv2.addWeighted(gray, 1.6, blurred, -0.6, 0)
        steps.append("unsharp_mask")

    # Deskew is generally safe and improves line detection.
    gray, angle = _deskew(gray)
    if abs(angle) >= 0.3:
        steps.append(f"deskew:{angle:.2f}")

    if not steps:
        steps.append("none")

    return PreprocessResult(image=Image.fromarray(gray, mode="L"), steps=tuple(steps))
