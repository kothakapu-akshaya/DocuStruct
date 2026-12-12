"""Dataset determinism, label and leakage tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.classification.dataset import (
    FAMILIES,
    FAMILY_SPLITS,
    DocumentDataset,
    DocumentRecord,
    build_dataset,
    find_leakage,
    generate_document,
    read_dataset,
    validate_dataset,
    write_dataset,
)
from app.services.classification.labels import (
    LABEL_DEFINITIONS,
    LABELS,
    LabelError,
    canonical_label,
    is_valid_label,
)


def test_dataset_is_reproducible() -> None:
    first = build_dataset(per_family=4)
    second = build_dataset(per_family=4)
    assert first.fingerprint == second.fingerprint
    assert [r.text for r in first.records] == [r.text for r in second.records]


def test_different_seed_changes_documents() -> None:
    first = build_dataset(per_family=3, seed=1)
    second = build_dataset(per_family=3, seed=2)
    assert first.fingerprint != second.fingerprint


def test_document_generation_is_deterministic() -> None:
    family = FAMILIES[0]
    assert generate_document(family, 7) == generate_document(family, 7)
    assert generate_document(family, 7) != generate_document(family, 8)


def test_all_labels_are_defined_and_valid() -> None:
    assert set(LABEL_DEFINITIONS) == set(LABELS)
    for label in LABELS:
        assert is_valid_label(label)
        assert canonical_label(label) == label
    assert canonical_label(" Tax-Invoice ") == "invoice"
    assert canonical_label("general") == "general_document"
    assert canonical_label("unknown") == "general_document"
    with pytest.raises(LabelError):
        canonical_label("purchase_order")
    with pytest.raises(LabelError):
        canonical_label(42)  # type: ignore[arg-type]


def test_split_isolation_by_template_family() -> None:
    dataset = build_dataset(per_family=5)
    dataset.assert_integrity()
    family_splits: dict[str, set[str]] = {}
    for record in dataset.records:
        family_splits.setdefault(record.family, set()).add(record.split)
    assert all(len(splits) == 1 for splits in family_splits.values())
    for split in ("train", "validation", "test"):
        families = dataset.split_counts()[split]["families"]
        assert families
        # Family names are never shared across splits.
        assert len(families) == len(set(families))
    assert {record.split for record in dataset.records} == set(FAMILY_SPLITS)


def test_each_class_present_in_every_split() -> None:
    dataset = build_dataset(per_family=4)
    for split in ("train", "validation", "test"):
        counts = dataset.split_counts()[split]["labels"]
        assert set(counts) == set(LABELS)
        assert all(count > 0 for count in counts.values())


def test_validation_and_test_have_no_noise_augmentation() -> None:
    dataset = build_dataset(per_family=5)
    assert any(record.noise != "none" for record in dataset.by_split("train"))
    assert all(record.noise == "none" for record in dataset.by_split("validation"))
    assert all(record.noise == "none" for record in dataset.by_split("test"))


def test_exact_duplicate_leakage_is_detected() -> None:
    text = (
        "Invoice number INV-1001 for consulting services. Subtotal 100.00 tax "
        "20.00 total due 120.00 payment terms net 30 days."
    )
    records = [
        DocumentRecord("a", "fam-a", "invoice", "train", text),
        DocumentRecord("b", "fam-b", "invoice", "test", text),
    ]
    leaks = find_leakage(records)
    assert leaks
    assert leaks[0][2] == pytest.approx(1.0)


def test_near_duplicate_leakage_is_detected() -> None:
    base = (
        "Invoice number INV-2002 for consulting services. Subtotal 400.00 tax "
        "80.00 total due 480.00 payment terms net 30 days. "
    ) * 4
    altered = base.replace("INV-2002", "INV-2003", 1)
    leaks = find_leakage(
        [
            DocumentRecord("a", "fam-a", "invoice", "train", base),
            DocumentRecord("b", "fam-b", "invoice", "test", altered),
        ]
    )
    assert leaks
    assert 0.82 <= leaks[0][2] < 1.0


def test_family_crossing_splits_is_rejected() -> None:
    records = [
        DocumentRecord("a", "same-family", "invoice", "train", "invoice text " * 20),
        DocumentRecord("b", "same-family", "invoice", "test", "invoice text " * 20),
    ]
    with pytest.raises(ValueError, match="appears in both"):
        validate_dataset(records)


def test_invalid_label_and_empty_text_are_rejected() -> None:
    with pytest.raises(LabelError):
        validate_dataset([DocumentRecord("a", "fam", "not-a-label", "train", "x")])
    with pytest.raises(ValueError, match="empty text"):
        validate_dataset([DocumentRecord("a", "fam", "invoice", "train", "   ")])


def test_dataset_roundtrip(tmp_path: Path) -> None:
    dataset = build_dataset(per_family=3)
    write_dataset(dataset, tmp_path)
    restored = read_dataset(tmp_path)
    assert restored.fingerprint == dataset.fingerprint
    assert restored.provenance()["class_counts"] == dataset.provenance()["class_counts"]


def test_provenance_records_counts_and_fingerprint() -> None:
    dataset = build_dataset(per_family=3)
    provenance = dataset.provenance()
    assert provenance["document_count"] == len(dataset.records)
    assert provenance["seed"] == 20261212
    assert provenance["fingerprint"] == dataset.fingerprint
    assert set(provenance["class_counts"]) == set(LABELS)
    assert provenance["license"]
    assert isinstance(dataset, DocumentDataset)
