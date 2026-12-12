#!/usr/bin/env python3
"""Generate the reproducible synthetic classification dataset.

Example (run from ``backend/``):

    ../.venv/bin/python scripts/generate_dataset.py \
        --out ../datasets/classification \
        --per-family 40 --ocr-per-family 1

Generated data is private local data and is ignored by Git.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.classification.dataset import build_dataset, find_leakage, write_dataset
from app.services.classification.ocr_sample import augment_with_ocr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("../datasets/classification"))
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--per-family", type=int, default=40)
    parser.add_argument("--noise-fraction", type=float, default=0.30)
    parser.add_argument("--noise-severity", choices=["low", "medium", "high"], default="low")
    parser.add_argument(
        "--ocr-per-family",
        type=int,
        default=0,
        help="Number of rendered pages per family to OCR with RapidOCR (0 disables).",
    )
    parser.add_argument("--ocr-engine", default="rapidocr")
    parser.add_argument("--skip-ocr-cache", action="store_true")
    args = parser.parse_args()

    dataset = build_dataset(
        seed=args.seed,
        per_family=args.per_family,
        noise_fraction=args.noise_fraction,
        noise_severity=args.noise_severity,
    )
    print(f"Generated {len(dataset.records)} text records")
    if args.ocr_per_family > 0:
        cache = None if args.skip_ocr_cache else args.out / "ocr-pages"
        dataset = augment_with_ocr(
            dataset,
            per_family=args.ocr_per_family,
            engine_name=args.ocr_engine,
            cache_dir=cache,
        )
        print(f"Added OCR-derived records; total {len(dataset.records)}")
    leaks = find_leakage(dataset.records)
    if leaks:
        raise SystemExit(f"dataset leakage detected: {leaks[:5]}")
    write_dataset(dataset, args.out)
    print(json.dumps(dataset.provenance(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
