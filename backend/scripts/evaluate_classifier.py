#!/usr/bin/env python3
"""Evaluate an installed classification model on a held-out dataset.

Reports clean test metrics, noise-robustness variants and OCR-derived
holdout metrics separately. Writes raw JSON results to an ignored directory.
Run from ``backend/``:

    ../.venv/bin/python scripts/evaluate_classifier.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.classification.dataset import read_dataset
from app.services.classification.service import DocumentClassifier
from app.services.classification.training import _metric_bundle, _noise_variants


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("../datasets/classification"))
    parser.add_argument("--model-dir", type=Path, default=Path("../model-cache/classification"))
    parser.add_argument("--output", type=Path, default=Path("../experiments/classification/evaluation.json"))
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    dataset = read_dataset(args.dataset_dir)
    classifier = DocumentClassifier.load(args.model_dir)
    test = dataset.by_split("test")
    truth = [record.label for record in test]
    predictions = classifier.pipeline.predict([record.text for record in test])
    report: dict[str, object] = {
        "model_version": classifier.model_version,
        "dataset_fingerprint": dataset.fingerprint,
        "test": _metric_bundle(truth, predictions),
        "noise_robustness": {
            severity: _metric_bundle(
                [record.label for record in variants],
                classifier.pipeline.predict([record.text for record in variants]),
            )
            for severity, variants in (
                (severity, _noise_variants(test, severity, args.seed))
                for severity in ("low", "medium", "high")
            )
        },
    }
    ocr_test = [record for record in test if record.source.startswith("ocr")]
    if ocr_test:
        report["ocr_holdout"] = _metric_bundle(
            [record.label for record in ocr_test],
            classifier.pipeline.predict([record.text for record in ocr_test]),
        )
    else:
        report["ocr_holdout"] = {"available": False, "support_total": 0}

    ood_probes = {
        "scientific_abstract": (
            "We present a transformer architecture for protein folding prediction. "
            "The model is trained on crystallographic structures and evaluated with "
            "root mean square deviation. Ablations show attention depth matters."
        ),
        "legal_clause": (
            "The parties agree that either party may terminate this agreement upon "
            "thirty days written notice. Confidential information shall survive "
            "termination for a period of five years."
        ),
        "poem": (
            "The river runs beneath the bridge, and silver light is on the water. "
            "A bird calls twice and then is still. The evening gathers in the trees."
        ),
        "ambiguous_invoice_bill": (
            "Statement of account. Account number 88213. Amount due 143.20. Billing "
            "period 01/01/2026 to 31/01/2026. Invoice reference INV-2001. Payment "
            "received 20.00. Balance forward 30.00."
        ),
        "random_tokens": (
            "zorbly fentrax quimble vandor splenetic wuggle prandial kestrel brumous "
            "flanbert."
        ),
    }
    ood_results = {}
    for name, text in ood_probes.items():
        prediction = classifier.classify(text)
        ood_results[name] = {
            "category": prediction.category,
            "confidence": prediction.confidence,
            "review_required": prediction.review_required,
            "route": prediction.route,
        }
    report["ood_uncertainty"] = {
        "probes": ood_results,
        "probe_count": len(ood_results),
        "review_flagged": sum(
            1 for value in ood_results.values() if value["review_required"]
        ),
        "review_rate": round(
            sum(1 for value in ood_results.values() if value["review_required"])
            / len(ood_results),
            4,
        ),
    }
    report["limitations"] = [
        "All metrics are synthetic; they are not real-world accuracy.",
        "No licensed real English invoice/bill corpus was acquired for this phase.",
        "Noise robustness uses the documented synthetic noise model, not real scans.",
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"test": report["test"], "ocr_holdout": report["ocr_holdout"]}, indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
