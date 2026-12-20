"""Tests for offline training manifest, artifacts and error metrics (no torch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services.training.artifacts import (
    ARTIFACT_MANIFEST_NAME,
    HandwritingArtifactError,
    load_handwriting_artifact,
    save_handwriting_artifact,
)
from app.services.training.handwriting import (
    character_error_rate,
    edit_distance,
    word_error_rate,
)
from app.services.training.manifest import (
    DatasetManifestError,
    load_dataset_manifest,
)


def _write_manifest(tmp_path: Path, records, **overrides) -> Path:
    payload = {
        "schema_version": 1,
        "name": "test-handwriting",
        "version": "1.0.0",
        "task": "handwriting_recognition",
        "license": "Test synthetic fixture",
        "consent": "not_applicable_test_fixture",
        "provenance": {"source": "unit_test"},
        "records": records,
    }
    payload.update(overrides)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _fixture_records(tmp_path: Path) -> list[dict[str, str]]:
    records = []
    for split, text in (
        ("train", "Hello world"),
        ("validation", "Invoice 1234"),
        ("test", "Paid in full"),
    ):
        image = tmp_path / "images" / f"{split}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"png-" + split.encode())
        records.append(
            {
                "id": split,
                "image": f"images/{split}.png",
                "text": text,
                "split": split,
            }
        )
    return records


def test_valid_manifest_loads_splits_and_fingerprint(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, _fixture_records(tmp_path))
    manifest = load_dataset_manifest(path)
    assert manifest.name == "test-handwriting"
    assert manifest.split_counts() == {"train": 1, "validation": 1, "test": 1}
    assert len(manifest.fingerprint) == 64
    assert [r.split for r in manifest.records] == ["train", "validation", "test"]
    assert manifest.provenance_dict()["license"] == "Test synthetic fixture"


@pytest.mark.parametrize("field", ["license", "consent", "task", "provenance"])
def test_manifest_rejects_missing_required_metadata(tmp_path: Path, field: str) -> None:
    records = _fixture_records(tmp_path)
    overrides = {field: "" if field != "provenance" else None}
    path = _write_manifest(tmp_path, records, **overrides)
    with pytest.raises(DatasetManifestError):
        load_dataset_manifest(path)


def test_manifest_rejects_path_traversal_and_remote_urls(tmp_path: Path) -> None:
    records = _fixture_records(tmp_path)
    records[0]["image"] = "../outside.png"
    path = _write_manifest(tmp_path, records)
    with pytest.raises(DatasetManifestError, match="escapes"):
        load_dataset_manifest(path)

    records[0]["image"] = "https://example.com/a.png"
    path = _write_manifest(tmp_path, records)
    with pytest.raises(DatasetManifestError, match="remote"):
        load_dataset_manifest(path)

    records[0]["image"] = str(tmp_path / "images" / "train.png")
    path = _write_manifest(tmp_path, records)
    with pytest.raises(DatasetManifestError, match="relative"):
        load_dataset_manifest(path)


def test_manifest_rejects_missing_split_and_duplicate_id(tmp_path: Path) -> None:
    records = _fixture_records(tmp_path)
    path = _write_manifest(tmp_path, records[:2])
    with pytest.raises(DatasetManifestError, match="missing: test"):
        load_dataset_manifest(path)

    records = _fixture_records(tmp_path)
    records[1]["id"] = "train"
    path = _write_manifest(tmp_path, records)
    with pytest.raises(DatasetManifestError, match="duplicate record id"):
        load_dataset_manifest(path)


def test_manifest_rejects_image_and_text_leakage_across_splits(tmp_path: Path) -> None:
    records = _fixture_records(tmp_path)
    # Identical text across train/validation
    records[1]["text"] = "  hello   WORLD "
    path = _write_manifest(tmp_path, records)
    with pytest.raises(DatasetManifestError, match="text"):
        load_dataset_manifest(path)

    # Identical image bytes across train/test, with distinct text
    records = _fixture_records(tmp_path)
    (tmp_path / "images" / "test.png").write_bytes(b"png-train")
    path = _write_manifest(tmp_path, records)
    with pytest.raises(DatasetManifestError, match="image"):
        load_dataset_manifest(path)


def _fake_checkpoint(tmp_path: Path) -> Path:
    directory = tmp_path / "checkpoint"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (directory / "sentencepiece.bpe.model").write_bytes(b"tokenizer")
    (directory / "model.safetensors").write_bytes(b"weights-v1")
    return directory


def _save_fake(directory: Path) -> dict:
    return save_handwriting_artifact(
        directory,
        model_version="hw-test-1.0.0",
        base_model="trocr-small-handwritten",
        config={"epochs": 1, "learning_rate": 1e-4},
        seed=1234,
        dataset_fingerprint="a" * 64,
        metrics={"before": {"test": {"mean_cer": 1.0}}, "after": {"test": {"mean_cer": 0.5}}},
    )


def test_artifact_roundtrip_includes_version_config_seed_hash(tmp_path: Path) -> None:
    directory = _fake_checkpoint(tmp_path)
    manifest = _save_fake(directory)
    assert manifest["model_version"] == "hw-test-1.0.0"
    assert manifest["seed"] == 1234
    assert manifest["config"]["epochs"] == 1
    assert len(manifest["artifact_sha256"]) == 64
    assert (directory / ARTIFACT_MANIFEST_NAME).is_file()

    loaded_dir, loaded = load_handwriting_artifact(directory)
    assert loaded_dir == directory.resolve()
    assert loaded["metrics"]["after"]["test"]["mean_cer"] == 0.5


def test_artifact_rejects_missing_tampered_and_unsafe(tmp_path: Path) -> None:
    with pytest.raises(HandwritingArtifactError, match="not found"):
        load_handwriting_artifact(tmp_path / "missing")

    directory = _fake_checkpoint(tmp_path)
    with pytest.raises(HandwritingArtifactError, match="manifest not found"):
        load_handwriting_artifact(directory)

    _save_fake(directory)
    (directory / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(HandwritingArtifactError, match="SHA-256"):
        load_handwriting_artifact(directory)

    # Restore valid weight and try an unsafe manifest filename.
    (directory / "model.safetensors").write_bytes(b"weights-v1")
    manifest_path = directory / ARTIFACT_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifact"] = "../model.safetensors"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(HandwritingArtifactError, match="unsafe"):
        load_handwriting_artifact(directory)


def test_artifact_rejects_missing_required_file_and_schema(tmp_path: Path) -> None:
    directory = _fake_checkpoint(tmp_path)
    (directory / "config.json").unlink()
    with pytest.raises(HandwritingArtifactError, match="required file"):
        _save_fake(directory)

    directory = _fake_checkpoint(tmp_path / "other")
    _save_fake(directory)
    manifest_path = directory / ARTIFACT_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(HandwritingArtifactError, match="schema"):
        load_handwriting_artifact(directory)


def test_error_rate_helpers() -> None:
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "axc") == 1
    assert character_error_rate("Hello world", "Hello world") == 0.0
    assert character_error_rate("Hello world", "Hello") > 0.0
    assert word_error_rate("Hello world", "Hello world") == 0.0
    assert word_error_rate("Hello world", "Hello") == 0.5
