"""Safe persistence and loading of trained classification artifacts.

The model is stored with joblib, which uses pickle. Unpickling is only safe
for artifacts produced by this project. Therefore loading enforces all of the
following:

* the directory is the application's configured model directory, never a
  value supplied by an API caller;
* the manifest is JSON and names a plain file inside that directory;
* the artifact SHA-256 matches the manifest;
* the bundle schema, model version and label set are valid.

Tampered, partial, foreign or user-supplied artifacts are rejected before
``joblib.load`` is called. This is integrity verification of a trusted local
artifact, not a sandbox for arbitrary untrusted pickle files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import joblib

from app.services.classification.labels import LABELS

MANIFEST_NAME = "manifest.json"
ARTIFACT_NAME = "model.joblib"
SAFE_ARTIFACT_NAME = re.compile(r"^[A-Za-z0-9._-]+\.joblib$")
SCHEMA_VERSION = 1


class ArtifactError(RuntimeError):
    """Raised when an artifact is missing, invalid or fails verification."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact(bundle: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Write ``bundle`` and its manifest into ``directory`` atomically enough."""

    directory.mkdir(parents=True, exist_ok=True)
    artifact_path = directory / ARTIFACT_NAME
    temporary_path = directory / f".{ARTIFACT_NAME}.tmp"
    joblib.dump(bundle, temporary_path, compress=3)
    os.replace(temporary_path, artifact_path)

    manifest = {
        key: value
        for key, value in bundle.items()
        if key != "pipeline"
    }
    manifest.update(
        {
            "artifact": ARTIFACT_NAME,
            "artifact_sha256": sha256_file(artifact_path),
            "artifact_size_bytes": artifact_path.stat().st_size,
            "serialization": "joblib",
        }
    )
    manifest_path = directory / MANIFEST_NAME
    temporary_manifest = directory / f".{MANIFEST_NAME}.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_manifest, manifest_path)
    return manifest


def read_manifest(directory: Path) -> dict[str, Any]:
    path = Path(directory) / MANIFEST_NAME
    if not path.is_file():
        raise ArtifactError(f"classification model manifest not found at {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"invalid classification manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ArtifactError("classification manifest must be a JSON object")
    return manifest


def model_available(directory: Path) -> bool:
    try:
        read_manifest(Path(directory))
    except ArtifactError:
        return False
    return True


def _resolve_artifact(directory: Path, manifest: dict[str, Any]) -> Path:
    filename = manifest.get("artifact")
    if not isinstance(filename, str) or not SAFE_ARTIFACT_NAME.match(filename):
        raise ArtifactError("manifest names an unsafe artifact filename")
    root = Path(directory).resolve()
    path = (root / filename).resolve()
    if path.parent != root or not path.is_file():
        raise ArtifactError("artifact path escapes the model directory or is missing")
    return path


def load_artifact(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify and load a trusted local artifact; return ``(bundle, manifest)``."""

    directory = Path(directory)
    manifest = read_manifest(directory)
    path = _resolve_artifact(directory, manifest)
    expected = manifest.get("artifact_sha256")
    if not isinstance(expected, str) or sha256_file(path) != expected:
        raise ArtifactError("artifact integrity check failed (SHA-256 mismatch)")
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - convert any deserialization error
        raise ArtifactError(f"artifact could not be loaded: {exc}") from exc
    if not isinstance(bundle, dict):
        raise ArtifactError("artifact payload must be a dictionary")
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ArtifactError("unsupported classification artifact schema")
    if bundle.get("labels") != list(LABELS):
        raise ArtifactError("artifact labels do not match the supported label set")
    pipeline = bundle.get("pipeline")
    if pipeline is None or not hasattr(pipeline, "predict"):
        raise ArtifactError("artifact does not contain a usable model pipeline")
    if not isinstance(bundle.get("model_version"), str):
        raise ArtifactError("artifact is missing a model version")
    return bundle, manifest
