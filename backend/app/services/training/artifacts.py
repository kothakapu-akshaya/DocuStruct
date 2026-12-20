"""Versioned, integrity-checked handwriting checkpoint artifacts.

Checkpoints are written in Hugging Face ``save_pretrained`` layout alongside
``artifact_manifest.json`` containing version, config, seed, metrics and the
SHA-256 of the model weight file. Loading verifies the path, metadata and hash
before returning the checkpoint directory to the local TrOCR adapter.

This is integrity checking for trusted local artifacts; it is not a sandbox for
arbitrary model files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARTIFACT_MANIFEST_NAME = "artifact_manifest.json"
ARTIFACT_SCHEMA_VERSION = 1
ARTIFACT_TYPE = "handwriting_checkpoint"
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
SAFE_WEIGHT_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
REQUIRED_FILES = ("config.json", "preprocessor_config.json")


class HandwritingArtifactError(RuntimeError):
    """Raised when a handwriting artifact is missing, invalid or tampered."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_weight_file(directory: Path) -> Path:
    for name in WEIGHT_FILES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    raise HandwritingArtifactError("handwriting checkpoint has no model weight file")


def _check_required_files(directory: Path) -> None:
    for name in REQUIRED_FILES:
        if not (directory / name).is_file():
            raise HandwritingArtifactError(
                f"handwriting checkpoint is missing required file: {name}"
            )
    has_tokenizer = (directory / "sentencepiece.bpe.model").is_file() or (
        directory / "vocab.json"
    ).is_file()
    if not has_tokenizer:
        raise HandwritingArtifactError(
            "handwriting checkpoint is missing tokenizer files"
        )


def save_handwriting_artifact(
    directory: str | Path,
    *,
    model_version: str,
    base_model: str,
    config: dict[str, Any],
    seed: int,
    dataset_fingerprint: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Write metadata manifest for an already-saved checkpoint directory."""

    root = Path(directory)
    if not root.is_dir():
        raise HandwritingArtifactError(f"checkpoint directory not found: {root}")
    _check_required_files(root)
    weight_path = _find_weight_file(root)
    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "model_version": model_version,
        "base_model": base_model,
        "artifact": weight_path.name,
        "artifact_sha256": sha256_file(weight_path),
        "artifact_size_bytes": weight_path.stat().st_size,
        "config": config,
        "seed": seed,
        "dataset_fingerprint": dataset_fingerprint,
        "metrics": metrics,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    target = root / ARTIFACT_MANIFEST_NAME
    temporary = root / f".{ARTIFACT_MANIFEST_NAME}.tmp"
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)
    return manifest


def load_handwriting_artifact(directory: str | Path) -> tuple[Path, dict[str, Any]]:
    """Validate and return ``(checkpoint_dir, manifest)``; raise on any problem."""

    root = Path(directory)
    if not root.is_dir():
        raise HandwritingArtifactError(f"handwriting artifact directory not found: {root}")
    manifest_path = root / ARTIFACT_MANIFEST_NAME
    if not manifest_path.is_file():
        raise HandwritingArtifactError(
            f"handwriting artifact manifest not found: {manifest_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HandwritingArtifactError(f"invalid handwriting artifact manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise HandwritingArtifactError("handwriting artifact manifest must be a JSON object")
    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise HandwritingArtifactError("unsupported handwriting artifact schema")
    if manifest.get("artifact_type") != ARTIFACT_TYPE:
        raise HandwritingArtifactError("unexpected handwriting artifact type")
    for key in ("model_version", "base_model", "dataset_fingerprint"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise HandwritingArtifactError(f"handwriting artifact missing {key}")
    if not isinstance(manifest.get("seed"), int):
        raise HandwritingArtifactError("handwriting artifact missing integer seed")
    if not isinstance(manifest.get("config"), dict):
        raise HandwritingArtifactError("handwriting artifact missing config")
    if not isinstance(manifest.get("metrics"), dict):
        raise HandwritingArtifactError("handwriting artifact missing metrics")

    filename = manifest.get("artifact")
    if not isinstance(filename, str) or not SAFE_WEIGHT_NAME.match(filename):
        raise HandwritingArtifactError("manifest names an unsafe artifact filename")
    if filename not in WEIGHT_FILES:
        raise HandwritingArtifactError("manifest names an unsupported weight filename")
    resolved_root = root.resolve()
    weight_path = (resolved_root / filename).resolve()
    if weight_path.parent != resolved_root or not weight_path.is_file():
        raise HandwritingArtifactError("artifact path escapes the directory or is missing")
    expected = manifest.get("artifact_sha256")
    if not isinstance(expected, str) or sha256_file(weight_path) != expected:
        raise HandwritingArtifactError("artifact integrity check failed (SHA-256 mismatch)")
    _check_required_files(resolved_root)
    return resolved_root, manifest


__all__ = [
    "ARTIFACT_MANIFEST_NAME",
    "ARTIFACT_SCHEMA_VERSION",
    "ARTIFACT_TYPE",
    "HandwritingArtifactError",
    "load_handwriting_artifact",
    "save_handwriting_artifact",
    "sha256_file",
]
