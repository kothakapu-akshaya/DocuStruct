"""Custom-trained document classification (Phase 4)."""

from app.services.classification.labels import (
    GENERAL_LABEL,
    LABEL_DEFINITIONS,
    LABELS,
    LabelError,
    canonical_label,
)
from app.services.classification.service import (
    ClassificationError,
    ClassificationPrediction,
    DocumentClassifier,
    InvalidTextError,
    ModelUnavailableError,
    classifier_available,
    clear_classifier_cache,
    get_classifier,
    model_summary,
)

__all__ = [
    "ClassificationError",
    "ClassificationPrediction",
    "DocumentClassifier",
    "GENERAL_LABEL",
    "InvalidTextError",
    "LABEL_DEFINITIONS",
    "LABELS",
    "LabelError",
    "ModelUnavailableError",
    "canonical_label",
    "classifier_available",
    "clear_classifier_cache",
    "get_classifier",
    "model_summary",
]
