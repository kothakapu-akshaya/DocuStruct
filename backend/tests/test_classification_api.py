"""Classification API contract and error-handling tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.classification import service as classifier_service

REQUIRED_FIELDS = {
    "category",
    "model_version",
    "confidence",
    "confidence_type",
    "review_required",
    "route",
    "alternatives",
    "uncertainty",
    "text_length",
}


@pytest.fixture()
def installed_model(monkeypatch: pytest.MonkeyPatch, trained_classification_model):
    directory, result, dataset = trained_classification_model
    monkeypatch.setattr(classifier_service, "default_model_directory", lambda: directory)
    classifier_service.clear_classifier_cache()
    yield directory, result, dataset
    classifier_service.clear_classifier_cache()


def test_model_metadata_endpoint(client, installed_model) -> None:
    _, result, dataset = installed_model
    response = client.get("/api/classification/model")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["model_version"] == result.model_version
    assert body["labels"] == ["invoice", "bill", "receipt", "general_document"]
    assert body["label_definitions"]
    assert body["dataset_fingerprint"] == dataset.fingerprint
    assert body["artifact_sha256"]


def test_classification_endpoint_contract(client, installed_model) -> None:
    _, _, dataset = installed_model
    record = next(
        record
        for record in dataset.by_split("test")
        if record.label == "receipt" and not record.source.startswith("ocr")
    )
    response = client.post("/api/classification/classify", json={"text": record.text})
    assert response.status_code == 200
    body = response.json()
    assert REQUIRED_FIELDS <= set(body)
    assert body["category"] in {"invoice", "bill", "receipt", "general_document"}
    assert body["category"] == "receipt"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["confidence_type"] == "calibrated_probability"
    if body["review_required"]:
        assert body["route"] == "generic_extraction"
        assert body["uncertainty"]["reasons"]
    else:
        assert body["route"] == "financial_extraction"
    assert body["text_length"] == len(record.text)
    assert isinstance(body["alternatives"], list)
    assert body["uncertainty"]["review_threshold"] > 0


def test_review_threshold_override(client, installed_model) -> None:
    _, _, dataset = installed_model
    text = dataset.by_split("test")[0].text
    response = client.post(
        "/api/classification/classify",
        json={"text": text, "review_threshold": 0.999999},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["review_required"] is True
    assert body["route"] == "generic_extraction"
    assert "low_confidence" in body["uncertainty"]["reasons"]


def test_empty_text_is_rejected(client, installed_model) -> None:
    for text in ("", "   ", "\n\t"):
        response = client.post("/api/classification/classify", json={"text": text})
        assert response.status_code == 422


def test_unreadable_text_is_rejected(client, installed_model) -> None:
    response = client.post("/api/classification/classify", json={"text": "... --- ???"})
    assert response.status_code == 422
    assert "readable" in response.json()["detail"]


def test_missing_text_field_is_rejected(client, installed_model) -> None:
    response = client.post("/api/classification/classify", json={})
    # The schema default is empty text, which the service rejects safely.
    assert response.status_code == 422


def test_invalid_request_schema_is_rejected(client, installed_model) -> None:
    response = client.post("/api/classification/classify", json={"text": 123})
    assert response.status_code == 422
    response = client.post(
        "/api/classification/classify",
        json={"text": "valid invoice text total 10.00", "review_threshold": 2},
    )
    assert response.status_code == 422


def test_unavailable_model_is_reported(client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        classifier_service, "default_model_directory", lambda: tmp_path / "missing"
    )
    classifier_service.clear_classifier_cache()

    metadata = client.get("/api/classification/model")
    assert metadata.status_code == 200
    assert metadata.json()["available"] is False

    response = client.post(
        "/api/classification/classify",
        json={"text": "Invoice number inv-1 total due 20.00 payment terms net 30"},
    )
    assert response.status_code == 503
    assert "manifest" in response.json()["detail"] or "model" in response.json()["detail"]
    classifier_service.clear_classifier_cache()
