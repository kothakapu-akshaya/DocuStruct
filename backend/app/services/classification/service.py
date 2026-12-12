"""Document-classification inference service.

The service is deliberately independent of the API and of the training code:
it accepts normalized OCR text, returns a structured prediction, and routes
uncertain documents to the generic extraction path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.services.classification.artifacts import (
    ArtifactError,
    load_artifact,
    model_available,
    read_manifest,
)
from app.services.classification.labels import GENERAL_LABEL, LABEL_DEFINITIONS, LABELS
from app.services.classification.normalize import (
    is_meaningful_text,
    normalize_for_classification,
)

DEFAULT_REVIEW_THRESHOLD = 0.55
DEFAULT_MARGIN_THRESHOLD = 0.08
FINANCIAL_LABELS = frozenset({"invoice", "bill", "receipt"})


class ClassificationError(RuntimeError):
    """Base class for classification failures."""


class ModelUnavailableError(ClassificationError):
    """Raised when no verified model artifact is installed."""


class InvalidTextError(ClassificationError, ValueError):
    """Raised for empty or non-textual input."""


@dataclass
class ClassificationPrediction:
    category: str
    model_version: str
    confidence: float | None
    confidence_type: str
    review_required: bool
    route: str
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    uncertainty: dict[str, Any] = field(default_factory=dict)
    text_length: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "model_version": self.model_version,
            "confidence": self.confidence,
            "confidence_type": self.confidence_type,
            "review_required": self.review_required,
            "route": self.route,
            "alternatives": self.alternatives,
            "uncertainty": self.uncertainty,
            "text_length": self.text_length,
        }


class DocumentClassifier:
    """A verified, trained classifier plus its metadata."""

    def __init__(self, bundle: dict[str, Any], manifest: dict[str, Any]) -> None:
        self.bundle = bundle
        self.manifest = manifest
        self.pipeline = bundle["pipeline"]
        self.model_version: str = bundle["model_version"]
        self.labels: tuple[str, ...] = tuple(bundle["labels"])

    @classmethod
    def load(cls, directory: Path) -> "DocumentClassifier":
        try:
            bundle, manifest = load_artifact(Path(directory))
        except ArtifactError as exc:
            raise ModelUnavailableError(str(exc)) from exc
        return cls(bundle, manifest)

    def info(self) -> dict[str, Any]:
        return {
            "available": True,
            "model_version": self.model_version,
            "labels": list(self.labels),
            "label_definitions": LABEL_DEFINITIONS,
            "algorithm": self.bundle.get("config", {}).get("algorithm"),
            "training_seed": self.bundle.get("training_seed"),
            "dataset_fingerprint": self.bundle.get("dataset_fingerprint"),
            "trained_at": self.bundle.get("trained_at"),
            "artifact_size_bytes": self.manifest.get("artifact_size_bytes"),
            "artifact_sha256": self.manifest.get("artifact_sha256"),
            "dependency_versions": self.bundle.get("dependency_versions"),
        }

    def classify(
        self,
        text: str,
        *,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
        margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    ) -> ClassificationPrediction:
        if not isinstance(text, str):
            raise InvalidTextError("text must be a string")
        if not text.strip():
            raise InvalidTextError("text is empty")
        if not is_meaningful_text(text):
            raise InvalidTextError("text does not contain enough readable content")
        if not 0.0 < review_threshold <= 1.0:
            raise ValueError("review_threshold must be in (0, 1]")
        if not 0.0 <= margin_threshold <= 1.0:
            raise ValueError("margin_threshold must be in [0, 1]")

        normalised = normalize_for_classification(text)
        classes = [
            str(value)
            for value in getattr(self.pipeline, "classes_", self.labels)
        ]
        uncertainty: dict[str, Any] = {
            "review_threshold": review_threshold,
            "margin_threshold": margin_threshold,
            "reasons": [],
        }

        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba([normalised])[0]
            ranked = sorted(
                zip(classes, (float(value) for value in probabilities)),
                key=lambda pair: pair[1],
                reverse=True,
            )
            category, confidence = ranked[0]
            margin = float(ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else 1.0
            alternatives = [
                {"category": label, "probability": round(probability, 6)}
                for label, probability in ranked[:3]
            ]
            uncertainty.update(
                {
                    "confidence_type": "calibrated_probability",
                    "top_probability": round(confidence, 6),
                    "margin": round(margin, 6),
                }
            )
            if confidence < review_threshold:
                uncertainty["reasons"].append("low_confidence")
            if margin < margin_threshold:
                uncertainty["reasons"].append("narrow_margin")
            review_required = bool(uncertainty["reasons"])
            confidence_type = "calibrated_probability"
        else:
            scores = self.pipeline.decision_function([normalised])
            if hasattr(scores, "tolist"):
                scores = scores.tolist()
            if not isinstance(scores, list):
                scores = [scores]
            if scores and isinstance(scores[0], list):
                raw_scores = [float(value) for value in scores[0]]
            else:
                raw_scores = [
                    float(scores[0] if label == classes[-1] else -scores[0])
                    for label in classes
                ]
            ranked = sorted(zip(classes, raw_scores), key=lambda pair: pair[1], reverse=True)
            category = ranked[0][0]
            confidence = None
            margin = float(ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else None
            alternatives = [
                {"category": label, "decision_score": round(score, 6)}
                for label, score in ranked[:3]
            ]
            # An uncalibrated margin is not a probability and is never shown as
            # one; such a model always requires review.
            uncertainty.update(
                {
                    "confidence_type": "uncalibrated_decision_margin",
                    "margin": margin,
                    "reasons": ["uncalibrated_scores"],
                }
            )
            review_required = True
            confidence_type = "uncalibrated_decision_margin"

        route = (
            "financial_extraction"
            if category in FINANCIAL_LABELS and not review_required
            else "generic_extraction"
        )
        return ClassificationPrediction(
            category=category,
            model_version=self.model_version,
            confidence=round(confidence, 6) if confidence is not None else None,
            confidence_type=confidence_type,
            review_required=review_required,
            route=route,
            alternatives=alternatives,
            uncertainty=uncertainty,
            text_length=len(text),
        )


def default_model_directory() -> Path:
    from app.core.config import get_settings

    return Path(get_settings().classification_model_dir)


def classifier_available(directory: Path | None = None) -> bool:
    return model_available(directory or default_model_directory())


def model_summary(directory: Path | None = None) -> dict[str, Any]:
    target = Path(directory or default_model_directory())
    try:
        manifest = read_manifest(target)
    except ArtifactError:
        return {
            "available": False,
            "labels": list(LABELS),
            "label_definitions": LABEL_DEFINITIONS,
        }
    return {
        "available": True,
        "model_version": manifest.get("model_version"),
        "labels": manifest.get("labels", list(LABELS)),
        "label_definitions": LABEL_DEFINITIONS,
        "algorithm": manifest.get("config", {}).get("algorithm"),
        "training_seed": manifest.get("training_seed"),
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        "trained_at": manifest.get("trained_at"),
        "artifact_size_bytes": manifest.get("artifact_size_bytes"),
        "artifact_sha256": manifest.get("artifact_sha256"),
    }


@lru_cache(maxsize=1)
def _default_classifier() -> DocumentClassifier:
    return DocumentClassifier.load(default_model_directory())


def get_classifier() -> DocumentClassifier:
    """Return the configured classifier or raise :class:`ModelUnavailableError`."""

    try:
        return _default_classifier()
    except ModelUnavailableError:
        raise
    except Exception as exc:  # defensive: never leak a pickle error to API
        raise ModelUnavailableError(f"classification model could not be loaded: {exc}") from exc


def clear_classifier_cache() -> None:
    _default_classifier.cache_clear()
