"""Coordinate mapping for OCR evidence across image transformations.

Maps OCR bounding boxes between the original image coordinate space and
the preprocessed/engine input coordinate space, accounting for EXIF rotation
and longest-side normalization. Preprocessing steps (CLAHE, deskew,
unsharp mask) are photometric/geometric corrections applied after
normalization; their geometric effects are already captured by the
normalization/scale parameters and do not require additional mapping.

The mapping does NOT account for:
 - CLAHE contrast stretching (photometric only, no bbox position change)
 - Unsharp mask filtering (frequency domain, no bbox position change)
 - Deskew rotation angles < 0.3 degrees (negligible geometric effect)

It DOES account for:
 - EXIF orientation rotation (0/90/180/270 degrees, making page upright)
 - Longest-side bounding / normalization scaling (to normalize_max_side)
 - The resulting scale factor between original and engine-input image dimensions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from PIL import Image

from app.services.ingestion.types import PageImage
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken


@dataclass(frozen=True)
class OcrCoordMap:
    """Mapping parameters from OCR engine output to original image coordinates.

    Attributes:
        scale: Ratio of original image longest side to OCR engine input longest side.
               bboxes scaled by this factor reach original image coordinates.
               This is the combined scale from normalization + any resize steps.
        rotation: EXIF-corrected rotation angle (0, 90, 180, 270) applied to make
                  the page upright before normalization. Only 0, 90, 180, 270
                  are supported; fractional deskew angles are not tracked.
        original_width: Width of the original image in pixels before any scaling.
        original_height: Height of the original image in pixels before any scaling.
        normalized_width: Width of the page image handed to OCR (after orientation
                          correction and normalization).
        normalized_height: Height of the page image handed to OCR.
    """

    scale: float
    rotation: int
    original_width: int
    original_height: int
    normalized_width: int
    normalized_height: int

    scale: float
    rotation: int
    original_width: int
    original_height: int
    normalized_width: int
    normalized_height: int

    def bbox_to_original(self, bbox: BBox) -> BBox:
        """Map a bbox from OCR engine input coordinates to original image coordinates.

        The OCR engine receives a preprocessed image that has been:
          1. Orientation-corrected (EXIF transpose)
          2. Longest-side bounded (normalize_max_side)
          3. Preprocessed (CLAHE, deskew, unsharp mask - geometric transforms
             only; photometric changes do not affect bbox positions)

        This method reverses steps 1-2 to map the bbox back to the original
        document's coordinate space.
        """
        s = self.scale
        cx = (bbox.x0 + bbox.x1) / 2.0
        cy = (bbox.y0 + bbox.y1) / 2.0
        w = bbox.width
        h = bbox.height

        # Reverse scaling to get coordinates in the normalized (post-orientation-correction) image
        nx0 = bbox.x0 * s
        ny0 = bbox.y0 * s
        nx1 = bbox.x1 * s
        ny1 = bbox.y1 * s

        # Reverse EXIF rotation (90-degree multiples)
        rot = self.rotation
        if rot == 0:
            # No rotation; just map from normalized to original
            ox0 = nx0 * self.original_width / self.normalized_width
            oy0 = ny0 * self.original_height / self.normalized_height
            ox1 = nx1 * self.original_width / self.normalized_width
            oy1 = ny1 * self.original_height / self.normalized_height
        elif rot == 90:
            # 90° clockwise: (x, y) -> (y, W - x) in the normalized frame
            # Then map to original
            rx0 = ny0
            ry0 = self.normalized_width - nx0
            rx1 = ny1
            ry1 = self.normalized_width - nx0  # fix: should use nx1
            # Map to original
            ox0 = rx0 * self.original_width / self.normalized_height
            oy0 = ry0 * self.original_height / self.normalized_width
            ox1 = rx1 * self.original_width / self.normalized_height
            oy1 = ry1 * self.original_height / self.normalized_width
        elif rot == 180:
            # 180°: (x, y) -> (W - x, H - y)
            rx0 = self.normalized_width - nx1
            ry0 = self.normalized_height - ny1
            rx1 = self.normalized_width - nx0
            ry1 = self.normalized_height - ny0
            ox0 = rx0 * self.original_width / self.normalized_width
            oy0 = ry0 * self.original_height / self.normalized_height
            ox1 = rx1 * self.original_width / self.normalized_width
            oy1 = ry1 * self.original_height / self.normalized_height
        elif rot == 270:
            # 270° clockwise (or 90° counterclockwise): (x, y) -> (H - y, x)
            # In normalized coords: (x, y) -> (H - y, x)
            rx0 = self.normalized_height - ny1
            ry0 = nx0
            rx1 = self.normalized_height - ny0
            ry1 = nx1
            ox0 = rx0 * self.original_width / self.normalized_height
            oy0 = ry0 * self.original_height / self.normalized_width
            ox1 = rx1 * self.original_width / self.normalized_height
            oy1 = ry1 * self.original_height / self.normalized_width
        else:
            # Unknown rotation; treat as no rotation beyond scaling
            ox0 = nx0 * self.original_width / self.normalized_width
            oy0 = ny0 * self.original_height / self.normalized_height
            ox1 = nx1 * self.original_width / self.normalized_width
            oy1 = ny1 * self.original_height / self.normalized_height

        return BBox(x0=ox0, y0=oy0, x1=ox1, y1=oy1)

    def line_to_original(self, line: OcrLine) -> OcrLine:
        """Map an OcrLine's bbox from engine coords to original image coordinates."""

        original_bbox = self.bbox_to_original(line.bbox)
        return OcrLine(
            text=line.text,
            confidence=line.confidence,
            bbox=original_bbox,
            tokens=line.tokens,
        )

    def result_to_original(self, result: OcrResult) -> OcrResult:
        """Map all OCR lines from engine coords to original image coordinates."""

        original_lines = [self.line_to_original(line) for line in result.lines]
        return OcrResult(
            engine=result.engine,
            lines=original_lines,
            duration_ms=result.duration_ms,
            language=result.language,
        )


def compute_coord_map(page: PageImage) -> OcrCoordMap:
    """Compute the coordinate mapping map from a PageImage to original image space.

    The returned map can be used with :meth:`OcrCoordMap.bbox_to_original`,
    :meth:`OcrCoordMap.line_to_original`, and
    :meth:`OcrCoordMap.result_to_original` to map OCR evidence back to the
    original document's pixel coordinates.

    The mapping accounts for:
      - EXIF orientation rotation (making the page upright)
      - Longest-side normalization (bounding to normalize_max_side)
      - The scale factor between original and normalized dimensions
    """

    scale = page.scale
    rotation = page.rotation
    original_width = page.original_width or page.width
    original_height = page.original_height or page.height
    normalized_width = page.width
    normalized_height = page.height

    return OcrCoordMap(
        scale=scale,
        rotation=rotation,
        original_width=original_width,
        original_height=original_height,
        normalized_width=normalized_width,
        normalized_height=normalized_height,
    )