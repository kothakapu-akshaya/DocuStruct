#!/usr/bin/env python3
"""Fine-tune the local TrOCR handwriting model from a validated manifest.

Run from ``backend/`` (offline after dependencies/model prefetch):

    ../.venv/bin/python scripts/train_handwriting.py \
      --manifest ../datasets/handwriting/manifest.json \
      --output-dir ../model-cache/handwriting/finetuned-synthetic \
      --report-out ../experiments/handwriting/training-report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.training.handwriting import fine_tune_handwriting
from app.services.training.manifest import DatasetManifestError, load_dataset_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--base-model-dir",
        type=Path,
        default=Path("../model-cache/handwriting/trocr-small-handwritten"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../model-cache/handwriting/finetuned-synthetic"),
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("../experiments/handwriting/training-report.json"),
    )
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--sample-limit", type=int, default=5)
    parser.add_argument(
        "--unfreeze-encoder",
        action="store_true",
        help="Train the vision encoder too (slower on CPU; frozen by default).",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size and learning-rate must be positive")
    if not args.base_model_dir.is_dir():
        raise SystemExit(f"base model directory not found: {args.base_model_dir}")
    try:
        manifest = load_dataset_manifest(args.manifest)
    except DatasetManifestError as exc:
        raise SystemExit(f"invalid dataset manifest: {exc}") from exc
    if manifest.task != "handwriting_recognition":
        raise SystemExit(
            f"manifest task must be 'handwriting_recognition', got {manifest.task!r}"
        )

    report = fine_tune_handwriting(
        manifest=manifest,
        base_model_dir=args.base_model_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        freeze_encoder=not args.unfreeze_encoder,
        max_new_tokens=args.max_new_tokens,
        sample_limit=args.sample_limit,
    )
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Model version: {report['model_version']}")
    print(f"Dataset fingerprint: {report['dataset']['fingerprint']}")
    print(
        "Before test CER/WER: "
        f"{report['metrics']['before']['test']['mean_cer']} / "
        f"{report['metrics']['before']['test']['mean_wer']}"
    )
    print(
        "After test CER/WER:  "
        f"{report['metrics']['after']['test']['mean_cer']} / "
        f"{report['metrics']['after']['test']['mean_wer']}"
    )
    print(f"Loss: {report['metrics']['loss']['initial_step_loss']} -> "
          f"{report['metrics']['loss']['final_step_loss']}")
    print(f"Checkpoint: {report['artifact']['directory']}")
    print(f"Checkpoint hash: {report['artifact']['artifact_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
