"""Image quality assessment used to drive adaptive preprocessing.

Metrics are computed on a downscaled grayscale copy so assessment stays cheap
even for large scans. Thresholds are heuristic and tuned for document images;
they are recorded so results are explainable rather than magic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

# Heuristic thresholds for document images.
_MIN_SHORT_SIDE = 1000
_DARK_MEAN = 90.0
_BRIGHT_MEAN = 205.0
_LOW_CONTRAST = 38.0
_BLURRY_LAPLACIAN = 80.0


@dataclass(frozen=True)
class QualityReport:
    """Measured quality metrics and the issues they imply."""

    width: int
    height: int
    mean_brightness: float
    contrast: float
    blur_score: float
    issues: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_low_resolution(self) -> bool:
        return "low_resolution" in self.issues

    @property
    def is_dark(self) -> bool:
        return "too_dark" in self.issues

    @property
    def is_bright(self) -> bool:
        return "too_bright" in self.issues

    @property
    def is_low_contrast(self) -> bool:
        return "low_contrast" in self.issues

    @property
    def is_blurry(self) -> bool:
        return "blurry" in self.issues

    @property
    def is_healthy(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "mean_brightness": round(self.mean_brightness, 2),
            "contrast": round(self.contrast, 2),
            "blur_score": round(self.blur_score, 2),
            "issues": list(self.issues),
        }


def _to_gray_array(image: Image.Image, max_side: int) -> np.ndarray:
    gray = image.convert("L")
    width, height = gray.size
    longest = max(width, height)
    if longest > max_side:
        scale = max_side / longest
        gray = gray.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.BILINEAR,
        )
    return np.asarray(gray, dtype=np.uint8)


def _otsu_contrast(gray: np.ndarray) -> float:
    """Foreground/background separation after Otsu thresholding.

    Global standard deviation under-reports contrast on sparse document pages
    (mostly white with thin text). Otsu class separation reflects the real
    ink/paper difference and is stable across page densities.
    """

    threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = gray[binary == 0]
    light = gray[binary == 255]
    if dark.size == 0 or light.size == 0:
        return float(gray.std())
    return float(light.mean()) - float(dark.mean())


def assess_quality(image: Image.Image, *, max_side: int = 1200) -> QualityReport:
    """Measure brightness, contrast, sharpness and resolution."""

    width, height = image.size
    gray = _to_gray_array(image, max_side)

    mean_brightness = float(gray.mean())
    contrast = _otsu_contrast(gray)
    # Variance of the Laplacian is a standard, cheap sharpness proxy.
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    issues: list[str] = []
    if min(width, height) < _MIN_SHORT_SIDE:
        issues.append("low_resolution")
    if mean_brightness < _DARK_MEAN:
        issues.append("too_dark")
    elif mean_brightness > _BRIGHT_MEAN and contrast < _LOW_CONTRAST * 2:
        issues.append("too_bright")
    if contrast < _LOW_CONTRAST:
        issues.append("low_contrast")
    if blur_score < _BLURRY_LAPLACIAN:
        issues.append("blurry")

    return QualityReport(
        width=width,
        height=height,
        mean_brightness=mean_brightness,
        contrast=contrast,
        blur_score=blur_score,
        issues=tuple(issues),
    )
