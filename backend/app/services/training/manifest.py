"""Local dataset manifest format and validation.

A manifest is a small JSON file stored next to local dataset images. It records
provenance, license/consent metadata and explicit ``train``/``validation``/
``test`` splits. Validation enforces safe local paths and blocks obvious
train/evaluation leakage (duplicate ids, identical image content, or identical
normalised text across different splits).

The manifest points at local files only. Nothing is downloaded and no file is
published by this module.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 1
REQUIRED_SPLITS = ("train", "validation", "test")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class DatasetManifestError(ValueError):
    """Raised when a dataset manifest is malformed, unsafe or leaking."""


@dataclass(frozen=True)
class ManifestRecord:
    record_id: str
    image: str
    text: str
    split: str
    image_path: Path
    image_sha256: str

    def to_public_dict(self) -> dict[str, str]:
        return {
            "id": self.record_id,
            "image": self.image,
            "text": self.text,
            "split": self.split,
            "image_sha256": self.image_sha256,
        }


@dataclass(frozen=True)
class DatasetManifest:
    schema_version: int
    name: str
    version: str
    task: str
    license: str
    consent: str
    provenance: dict[str, Any]
    records: tuple[ManifestRecord, ...]
    fingerprint: str
    root: Path
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def by_split(self, split: str) -> list[ManifestRecord]:
        return [record for record in self.records if record.split == split]

    def split_counts(self) -> dict[str, int]:
        return {split: len(self.by_split(split)) for split in REQUIRED_SPLITS}

    def provenance_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "task": self.task,
            "license": self.license,
            "consent": self.consent,
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "split_counts": self.split_counts(),
            "provenance": self.provenance,
        }


def _required_text(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetManifestError(f"manifest requires a non-empty {key!r} string")
    return value.strip()


def _normalise_text(text: str) -> str:
    return " ".join(text.lower().split())


def _resolve_local_image(root: Path, relative_name: Any) -> tuple[Path, str]:
    if not isinstance(relative_name, str) or not relative_name.strip():
        raise DatasetManifestError("record image path must be a non-empty string")
    if "://" in relative_name:
        raise DatasetManifestError("remote image URLs are not allowed in a local manifest")
    candidate_path = Path(relative_name)
    if candidate_path.is_absolute():
        raise DatasetManifestError("image paths must be relative to the manifest directory")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate_path).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise DatasetManifestError(
            f"image path escapes the manifest directory: {relative_name}"
        ) from exc
    if resolved.suffix.lower() not in IMAGE_EXTENSIONS:
        raise DatasetManifestError(f"unsupported image extension: {relative_name}")
    if not resolved.is_file():
        raise DatasetManifestError(f"image file is missing: {relative_name}")
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return resolved, digest


def load_dataset_manifest(path: str | Path) -> DatasetManifest:
    """Load and validate a local dataset manifest."""

    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise DatasetManifestError(f"dataset manifest not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetManifestError(f"invalid dataset manifest JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise DatasetManifestError("dataset manifest must be a JSON object")
    schema_version = raw.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise DatasetManifestError(
            f"unsupported manifest schema_version: {schema_version!r}"
        )
    name = _required_text(raw, "name")
    version = _required_text(raw, "version")
    task = _required_text(raw, "task")
    license_text = _required_text(raw, "license")
    consent = _required_text(raw, "consent")
    provenance = raw.get("provenance")
    if not isinstance(provenance, dict):
        raise DatasetManifestError("manifest 'provenance' must be a JSON object")
    records_raw = raw.get("records")
    if not isinstance(records_raw, list) or not records_raw:
        raise DatasetManifestError("manifest 'records' must be a non-empty list")

    root = manifest_path.resolve().parent
    records: list[ManifestRecord] = []
    seen_ids: set[str] = set()
    split_by_hash: dict[str, str] = {}
    split_by_text: dict[str, str] = {}
    split_by_id: dict[str, str] = {}
    for index, entry in enumerate(records_raw):
        if not isinstance(entry, dict):
            raise DatasetManifestError(f"record {index} must be a JSON object")
        record_id = str(entry.get("id", "")).strip()
        if not SAFE_ID.match(record_id):
            raise DatasetManifestError(
                f"record {index} has an invalid id (expected {SAFE_ID.pattern})"
            )
        if record_id in seen_ids:
            raise DatasetManifestError(f"duplicate record id: {record_id}")
        seen_ids.add(record_id)
        split = entry.get("split")
        if split not in REQUIRED_SPLITS:
            raise DatasetManifestError(
                f"record {record_id!r} has unsupported split {split!r}"
            )
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DatasetManifestError(f"record {record_id!r} requires non-empty text")
        image_path, digest = _resolve_local_image(root, entry.get("image"))

        existing_hash_split = split_by_hash.get(digest)
        if existing_hash_split is not None and existing_hash_split != split:
            raise DatasetManifestError(
                f"leakage: identical image content in {existing_hash_split!r} and {split!r}"
            )
        split_by_hash[digest] = split
        normalised = _normalise_text(text)
        existing_text_split = split_by_text.get(normalised)
        if existing_text_split is not None and existing_text_split != split:
            raise DatasetManifestError(
                f"leakage: identical normalised text in {existing_text_split!r} and {split!r}"
            )
        split_by_text[normalised] = split
        split_by_id[record_id] = split
        records.append(
            ManifestRecord(
                record_id=record_id,
                image=str(entry["image"]),
                text=text.strip(),
                split=split,
                image_path=image_path,
                image_sha256=digest,
            )
        )

    counts = {split: 0 for split in REQUIRED_SPLITS}
    for record in records:
        counts[record.split] += 1
    missing = [split for split, count in counts.items() if count == 0]
    if missing:
        raise DatasetManifestError(
            "manifest must contain non-empty train, validation and test splits; missing: "
            + ", ".join(missing)
        )

    canonical_records = [
        {
            "id": record.record_id,
            "image": record.image,
            "text": record.text,
            "split": record.split,
            "image_sha256": record.image_sha256,
        }
        for record in records
    ]
    fingerprint_payload = json.dumps(
        {
            "name": name,
            "version": version,
            "task": task,
            "license": license_text,
            "consent": consent,
            "records": canonical_records,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    fingerprint = hashlib.sha256(fingerprint_payload).hexdigest()
    return DatasetManifest(
        schema_version=SCHEMA_VERSION,
        name=name,
        version=version,
        task=task,
        license=license_text,
        consent=consent,
        provenance=provenance,
        records=tuple(records),
        fingerprint=fingerprint,
        root=root,
        raw=raw,
    )


__all__ = [
    "DatasetManifest",
    "DatasetManifestError",
    "ManifestRecord",
    "REQUIRED_SPLITS",
    "SCHEMA_VERSION",
    "load_dataset_manifest",
]
