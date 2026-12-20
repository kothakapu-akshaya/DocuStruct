"""Offline custom model training and safe artifact utilities (E11 / #20)."""

from __future__ import annotations

from app.services.training.artifacts import (
    ARTIFACT_MANIFEST_NAME,
    HandwritingArtifactError,
    load_handwriting_artifact,
    save_handwriting_artifact,
    sha256_file,
)
from app.services.training.manifest import (
    DatasetManifest,
    DatasetManifestError,
    ManifestRecord,
    load_dataset_manifest,
)

__all__ = [
    "ARTIFACT_MANIFEST_NAME",
    "DatasetManifest",
    "DatasetManifestError",
    "HandwritingArtifactError",
    "ManifestRecord",
    "load_dataset_manifest",
    "load_handwriting_artifact",
    "save_handwriting_artifact",
    "sha256_file",
]
