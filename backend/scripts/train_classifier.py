#!/usr/bin/env python3
"""Train, select and persist the document-classification model.

Selection is based on validation macro-F1 only. The held-out test split is
evaluated once after the selection is frozen. Run from ``backend/``:

    ../.venv/bin/python scripts/train_classifier.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.classification.dataset import (
    build_dataset,
    find_leakage,
    read_dataset,
)
from app.services.classification.training import save_training_result, train_and_select


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("../datasets/classification"))
    parser.add_argument("--output", type=Path, default=Path("../model-cache/classification"))
    parser.add_argument("--experiments", type=Path, default=Path("../experiments/classification"))
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--per-family", type=int, default=40)
    parser.add_argument(
        "--generate-if-missing",
        action="store_true",
        help="Generate a text-only dataset when --dataset-dir does not exist.",
    )
    args = parser.parse_args()

    if (args.dataset_dir / "records.jsonl").is_file():
        dataset = read_dataset(args.dataset_dir)
        print(f"Loaded {len(dataset.records)} records from {args.dataset_dir}")
    elif args.generate_if_missing:
        dataset = build_dataset(seed=args.seed, per_family=args.per_family)
        print(f"Generated {len(dataset.records)} text-only records")
    else:
        raise SystemExit(
            f"dataset not found at {args.dataset_dir}; run scripts/generate_dataset.py first"
        )

    leaks = find_leakage(dataset.records)
    if leaks:
        raise SystemExit(f"refusing to train on leaking dataset: {leaks[:5]}")

    started = time.perf_counter()
    result = train_and_select(seed=args.seed, dataset=dataset)
    elapsed = time.perf_counter() - started
    manifest = save_training_result(result, args.output)
    args.experiments.mkdir(parents=True, exist_ok=True)
    (args.experiments / "training-report.json").write_text(
        json.dumps(result.report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    selected = result.report["selected"]
    test = selected["test"]
    print(f"Selected: {result.selected_algorithm} (alpha/C={result.selected_hyperparameter})")
    print(f"Validation macro-F1: {selected['validation']['macro_f1']}")
    print(f"Test accuracy: {test['accuracy']}  macro-F1: {test['macro_f1']}")
    print(f"Training+selection time: {elapsed:.2f}s")
    print(f"Artifact: {args.output / manifest['artifact']} ({manifest['artifact_size_bytes']} bytes)")
    print(f"Model version: {result.model_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
