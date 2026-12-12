"""Training, serialization, inference and uncertainty tests."""

from __future__ import annotations

import json
import shutil
import socket
from pathlib import Path

import pytest
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.services.classification.artifacts import ArtifactError, load_artifact
from app.services.classification.features import TextNormalizer, build_features
from app.services.classification.labels import LABELS
from app.services.classification.service import (
    DocumentClassifier,
    InvalidTextError,
    ModelUnavailableError,
)


def test_training_produced_real_measured_results(trained_classification_model) -> None:
    _, result, dataset = trained_classification_model
    assert result.selected_algorithm in {
        "naive_bayes",
        "logistic_regression",
        "linear_svm",
    }
    assert result.validation_comparison
    assert result.test_metrics["support_total"] == len(dataset.by_split("test"))
    assert result.test_metrics["accuracy"] >= 0.75
    assert result.test_metrics["macro_f1"] >= 0.75
    assert result.report["selected"]["validation"]["macro_f1"] >= 0.75
    assert result.training_seconds > 0
    assert result.artifact_size_bytes > 0
    assert result.dataset_fingerprint == dataset.fingerprint
    assert len(result.test_metrics["confusion_matrix"]) == len(LABELS)
    assert set(result.test_metrics["per_class"]) == set(LABELS)
    for label, values in result.test_metrics["per_class"].items():
        assert values["support"] > 0, label


def test_selection_is_documented_as_validation_based(trained_classification_model) -> None:
    _, result, _ = trained_classification_model
    assert "validation macro-F1" in result.selection_rule
    assert result.report["selection_rule"] == result.selection_rule


def test_model_serialization_and_loading(trained_classification_model) -> None:
    directory, result, _ = trained_classification_model
    classifier = DocumentClassifier.load(directory)
    assert classifier.model_version == result.model_version
    info = classifier.info()
    assert info["available"] is True
    assert info["labels"] == list(LABELS)
    assert info["dataset_fingerprint"] == result.dataset_fingerprint
    assert info["artifact_sha256"]


def test_real_inference_on_held_out_document(trained_classification_model) -> None:
    directory, _, dataset = trained_classification_model
    classifier = DocumentClassifier.load(directory)
    record = next(
        record
        for record in dataset.by_split("test")
        if record.label == "invoice" and not record.source.startswith("ocr")
    )
    prediction = classifier.classify(record.text)
    assert prediction.category in LABELS
    assert prediction.category == "invoice"
    assert prediction.confidence is not None
    assert 0.0 <= prediction.confidence <= 1.0
    assert prediction.confidence_type == "calibrated_probability"
    assert prediction.review_required is False
    assert prediction.route == "financial_extraction"
    assert prediction.alternatives
    assert all(0.0 <= alt["probability"] <= 1.0 for alt in prediction.alternatives)


def test_low_confidence_and_narrow_margin_require_review(trained_classification_model) -> None:
    directory, _, dataset = trained_classification_model
    classifier = DocumentClassifier.load(directory)
    text = dataset.by_split("test")[0].text
    low = classifier.classify(text, review_threshold=0.999999)
    assert low.review_required is True
    assert "low_confidence" in low.uncertainty["reasons"]
    assert low.route == "generic_extraction"
    assert low.confidence is not None

    narrow = classifier.classify(text, margin_threshold=1.0)
    assert narrow.review_required is True
    assert "narrow_margin" in narrow.uncertainty["reasons"]


def test_empty_and_invalid_text_is_rejected(trained_classification_model) -> None:
    directory, _, _ = trained_classification_model
    classifier = DocumentClassifier.load(directory)
    for text in ("", "   \n\t ", "... --- !!!", "a"):
        with pytest.raises(InvalidTextError):
            classifier.classify(text)
    with pytest.raises(InvalidTextError):
        classifier.classify(123)  # type: ignore[arg-type]


def test_invalid_thresholds_are_rejected(trained_classification_model) -> None:
    directory, _, dataset = trained_classification_model
    classifier = DocumentClassifier.load(directory)
    text = dataset.by_split("test")[0].text
    for threshold in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            classifier.classify(text, review_threshold=threshold)
    with pytest.raises(ValueError):
        classifier.classify(text, margin_threshold=-0.1)


def test_uncalibrated_model_never_reports_probabilities() -> None:
    texts = [
        "invoice number inv-100 total due 50.00 payment terms net 30",
        "receipt cashier change tendered total paid 12.50",
        "billing period account number amount due 80.00 due date",
        "meeting minutes attendees action items next meeting date",
    ] * 3
    labels = ["invoice", "receipt", "bill", "general_document"] * 3
    pipeline = Pipeline(
        [
            ("normalise", TextNormalizer()),
            ("features", build_features()),
            ("classifier", LinearSVC(random_state=1, dual="auto")),
        ]
    ).fit(texts, labels)
    bundle = {
        "schema_version": 1,
        "model_version": "uncalibrated-test",
        "labels": list(LABELS),
        "pipeline": pipeline,
        "config": {"algorithm": "raw_linear_svm"},
    }
    classifier = DocumentClassifier(bundle, {})
    prediction = classifier.classify("invoice number inv-200 total due 60.00")
    assert prediction.confidence is None
    assert prediction.confidence_type == "uncalibrated_decision_margin"
    assert prediction.review_required is True
    assert prediction.route == "generic_extraction"
    assert prediction.alternatives
    assert all("probability" not in alternative for alternative in prediction.alternatives)


def test_missing_model_is_reported_safely(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError):
        DocumentClassifier.load(tmp_path)


def test_tampered_artifact_is_rejected(
    trained_classification_model, tmp_path: Path
) -> None:
    directory, _, _ = trained_classification_model
    copy = tmp_path / "tampered"
    shutil.copytree(directory, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    artifact = copy / manifest["artifact"]
    with artifact.open("r+b") as handle:
        handle.seek(0)
        handle.write(b"not-a-real-model")
    with pytest.raises(ArtifactError, match="integrity"):
        load_artifact(copy)


def test_unsafe_artifact_path_is_rejected(
    trained_classification_model, tmp_path: Path
) -> None:
    directory, _, _ = trained_classification_model
    copy = tmp_path / "unsafe"
    shutil.copytree(directory, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["artifact"] = "../outside.joblib"
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="unsafe"):
        load_artifact(copy)


def test_offline_inference_after_loading(
    trained_classification_model, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, _, dataset = trained_classification_model

    def _blocked(*args, **kwargs):
        raise OSError("network disabled for offline classification test")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    classifier = DocumentClassifier.load(directory)
    prediction = classifier.classify(dataset.by_split("test")[0].text)
    assert prediction.category in LABELS
