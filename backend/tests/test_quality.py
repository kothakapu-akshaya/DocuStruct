"""Tests for quality assessment and adaptive preprocessing."""

from __future__ import annotations

from app.services.preprocess import preprocess
from app.services.quality import assess_quality
from tests.helpers import make_receipt_image


def test_clean_page_is_healthy() -> None:
    report = assess_quality(make_receipt_image())
    assert report.width == 1654
    assert report.is_healthy
    assert report.mean_brightness > 200


def test_dark_page_flagged() -> None:
    report = assess_quality(make_receipt_image(dark=True))
    assert report.is_dark
    assert "too_dark" in report.issues


def test_low_contrast_flagged() -> None:
    report = assess_quality(make_receipt_image(flat_contrast=True))
    assert report.is_low_contrast


def test_report_serialises() -> None:
    payload = assess_quality(make_receipt_image()).to_dict()
    assert set(payload) >= {"width", "height", "issues", "blur_score"}


def test_preprocess_corrects_dark_page() -> None:
    image = make_receipt_image(dark=True)
    report = assess_quality(image)
    result = preprocess(image, report)
    assert "clahe" in result.steps
    assert result.image.mode == "L"


def test_preprocess_respects_max_side() -> None:
    image = make_receipt_image()
    report = assess_quality(image)
    result = preprocess(image, report, max_side=800, target_min_side=100)
    assert max(result.image.size) <= 800
    assert "downscale" in result.steps


def test_preprocess_upscales_small_page() -> None:
    image = make_receipt_image().resize((500, 700))
    report = assess_quality(image)
    result = preprocess(image, report, target_min_side=1000, max_side=3000)
    assert min(result.image.size) >= 1000
    assert "upscale" in result.steps


def test_preprocess_is_bounded() -> None:
    image = make_receipt_image()
    report = assess_quality(image)
    result = preprocess(image, report, target_min_side=4000, max_side=1000)
    assert max(result.image.size) <= 1000
