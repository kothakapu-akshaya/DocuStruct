"""Confidence calibration surfaces for evaluation runs (E14 / #23).

Stored confidence observations are bucketed into reliability bins so an
evaluation run can inspect calibration offline (no cloud service, no model
retraining). Expected calibration error (ECE) is reported only when labelled
observations exist; unlabelled inputs are reported as counts, never as
fabricated accuracy.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.db import repository
from app.db.models import utc_now_iso

MIN_BINS = 1
MAX_BINS = 100


def record_observation(
    db: Session,
    *,
    document_id: str | None = None,
    scope: str = "evaluation",
    predicted_label: str | None = None,
    actual_label: str | None = None,
    confidence: float | None = None,
    needs_review: bool = False,
    source: str | None = "evaluation",
    commit: bool = True,
):
    """Store one calibration input (prediction plus optional ground truth)."""

    observation = repository.add_confidence_observation(
        db,
        document_id=document_id,
        scope=scope,
        predicted_label=predicted_label,
        actual_label=actual_label,
        confidence=confidence,
        needs_review=needs_review,
        source=source,
        created_at=utc_now_iso(),
    )
    if commit:
        db.commit()
        db.refresh(observation)
    return observation


def _bucket(confidence: float, bins: int) -> int:
    index = int(confidence * bins)
    return max(0, min(bins - 1, index))


def calibration_summary(
    db: Session, *, bins: int = 10, document_id: str | None = None
) -> dict[str, Any]:
    """Return reliability bins plus ECE inputs for the stored observations."""

    bins = max(MIN_BINS, min(MAX_BINS, int(bins)))
    observations = repository.list_confidence_observations(
        db, document_id=document_id
    )
    usable = [
        item
        for item in observations
        if item.confidence is not None and 0.0 <= float(item.confidence) <= 1.0
    ]
    labelled = [item for item in usable if item.actual_label is not None]

    buckets: list[dict[str, Any]] = [
        {
            "bin": index,
            "lower": round(index / bins, 4),
            "upper": round((index + 1) / bins, 4),
            "count": 0,
            "labelled_count": 0,
            "avg_confidence": None,
            "accuracy": None,
        }
        for index in range(bins)
    ]
    for item in usable:
        bucket = buckets[_bucket(float(item.confidence), bins)]
        bucket["count"] += 1
        if item.actual_label is not None:
            bucket["labelled_count"] += 1
            if item.predicted_label == item.actual_label:
                bucket["_correct"] = bucket.get("_correct", 0) + 1

    ece: float | None = None
    total_labelled = len(labelled)
    if total_labelled:
        ece = 0.0
    for bucket in buckets:
        count = bucket["count"]
        if count:
            bucket["avg_confidence"] = round(
                sum(
                    float(item.confidence)
                    for item in usable
                    if _bucket(float(item.confidence), bins) == bucket["bin"]
                )
                / count,
                4,
            )
        labelled_count = bucket["labelled_count"]
        if labelled_count:
            bucket["accuracy"] = round(bucket.pop("_correct") / labelled_count, 4)
        else:
            bucket.pop("_correct", None)
        if ece is not None and labelled_count:
            ece += (labelled_count / total_labelled) * abs(
                float(bucket["accuracy"]) - float(bucket["avg_confidence"] or 0.0)
            )

    return {
        "bins": bins,
        "observations": len(observations),
        "usable_observations": len(usable),
        "labelled_observations": total_labelled,
        "needs_review_observations": sum(1 for item in observations if item.needs_review),
        "reliability_bins": buckets,
        "ece": round(ece, 4) if ece is not None else None,
        "ece_available": ece is not None,
        "note": (
            "ECE requires labelled observations; unlabelled inputs are "
            "reported as counts only."
        ),
        "document_id": document_id,
    }


__all__ = ["MAX_BINS", "MIN_BINS", "calibration_summary", "record_observation"]
