#!/usr/bin/env python3
"""Phase 9 reproducible research experiments (authorized datasets only).

Runs:
- OCR engine comparison (RapidOCR vs Tesseract)
- preprocessing ablation (raw vs adaptive preprocessing)
- classification robustness + calibration (ECE / reliability / risk-coverage)
- text-only baseline vs layout-aware extraction comparison
- resource/latency measurements

All measurements are computed from actual runs on project-generated synthetic
data (and the existing local synthetic classification dataset). No real-world
documents are downloaded or used. Results are written under the ignored
``experiments/phase9/`` directory.

Run from ``backend/``:

    ../.venv/bin/python scripts/run_phase9_experiments.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import resource
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.classification.dataset import read_dataset
from app.services.classification.ocr_sample import render_text_page
from app.services.classification.service import DocumentClassifier
from app.services.classification.training import _metric_bundle, _noise_variants
from app.services.extraction import extract_document
from app.services.extraction.numbers import parse_date
from app.services.ocr import run_ocr
from app.services.ocr.types import BBox, OcrLine, OcrResult, OcrToken
from app.services.preprocess import preprocess
from app.services.quality import assess_quality

# Reuse the synthetic extraction corpus generator from the existing evaluator.
import importlib.util as _importlib_util
_ex_eval_path = Path(__file__).resolve().parent / "evaluate_extraction.py"
_spec = _importlib_util.spec_from_file_location("evaluate_extraction", _ex_eval_path)
ex_eval = _importlib_util.module_from_spec(_spec)
assert _spec and _spec.loader
sys.modules[_spec.name] = ex_eval
_spec.loader.exec_module(ex_eval)

SEED = 20261212
RANDOM = random.Random(SEED)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def rss_mb() -> float:
    # ru_maxrss is kB on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def normalize_text(text: str) -> str:
    return " ".join(text.lower().replace("\r", "\n").split())


def levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    # classic DP; inputs are short (chars or words) for our synthetic pages.
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # ensure b is shorter for memory
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def cer_wer(reference: str, hypothesis: str) -> dict[str, float | int]:
    ref_n = normalize_text(reference)
    hyp_n = normalize_text(hypothesis)
    ref_chars = list(ref_n)
    hyp_chars = list(hyp_n)
    ref_words = ref_n.split()
    hyp_words = hyp_n.split()
    char_dist = levenshtein(ref_chars, hyp_chars)
    word_dist = levenshtein(ref_words, hyp_words)
    return {
        "cer": (char_dist / max(len(ref_chars), 1)),
        "wer": (word_dist / max(len(ref_words), 1)),
        "char_distance": char_dist,
        "word_distance": word_dist,
        "reference_chars": len(ref_chars),
        "reference_words": len(ref_words),
        "hypothesis_chars": len(hyp_chars),
        "hypothesis_words": len(hyp_words),
    }


def mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 6) if values else None


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 6) if values else None


def stdev(values: list[float]) -> float | None:
    return round(statistics.pstdev(values), 6) if len(values) > 1 else (0.0 if values else None)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 6)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 6)


def render_lines_image(lines: list[str], *, size: tuple[int, int] = (1240, 1754)) -> Image.Image:
    image = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    y = 80
    for line in lines:
        draw.text((80, y), line, fill=(0, 0, 0), font=font)
        y += 34
        if y > size[1] - 80:
            break
    return image


def degrade(image: Image.Image, kind: str) -> Image.Image:
    # Deterministic synthetic degradations to exercise preprocessing.
    img = image.convert("RGB")
    if kind == "clean":
        return img
    if kind == "low_contrast":
        # compress dynamic range toward gray
        arr = np.array(img, dtype=np.float32)
        arr = 180 + (arr - 180) * 0.35
        return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), mode="RGB")
    if kind == "dark":
        arr = np.array(img, dtype=np.float32) * 0.45
        return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), mode="RGB")
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.6))
    if kind == "noisy":
        rng = np.random.default_rng(SEED)
        arr = np.array(img, dtype=np.float32)
        noise = rng.normal(0, 18, size=arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype("uint8"), mode="RGB")
    raise ValueError(kind)


# numpy/PIL filter imported lazily-safe
import numpy as np  # noqa: E402
from PIL import ImageFilter  # noqa: E402


def ocr_one(image: Image.Image, engine_name: str, *, apply_preprocessing: bool) -> dict[str, Any]:
    from app.services.ocr.rapidocr_engine import RapidOcrEngine
    from app.services.ocr.tesseract_engine import TesseractEngine

    engines = {
        "rapidocr": RapidOcrEngine(),
        "tesseract": TesseractEngine(),
    }
    engine = engines[engine_name]
    if not engine.is_available():
        return {"available": False, "engine": engine_name}

    quality = assess_quality(image)
    prep_steps: list[str] = []
    work = image
    t0 = time.perf_counter()
    if apply_preprocessing:
        pre = preprocess(image, quality)
        work = pre.image
        prep_steps = list(pre.steps)
    prep_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    result = engine.recognize(work, language="en")
    ocr_ms = (time.perf_counter() - t1) * 1000
    return {
        "available": True,
        "engine": engine_name,
        "preprocessing": apply_preprocessing,
        "prep_steps": prep_steps,
        "prep_ms": round(prep_ms, 3),
        "ocr_ms": round(ocr_ms, 3),
        "total_ms": round(prep_ms + ocr_ms, 3),
        "text": result.text,
        "normalized_text": result.normalized_text,
        "confidence": result.mean_confidence,
        "line_count": len(result.lines),
        "word_count": len(result.tokens),
        "quality": quality.to_dict(),
    }


def run_ocr_experiments(out_dir: Path) -> dict[str, Any]:
    corpus = ex_eval.build_corpus(seed=SEED, documents=6)
    # Use 6 docs (mix of invoice/receipt/bill) with 3 degradation variants = 18 cases per condition (72 OCR runs total)
    degradations = ["clean", "low_contrast", "dark"]
    conditions = [
        ("rapidocr", False),
        ("rapidocr", True),
        ("tesseract", False),
        ("tesseract", True),
    ]

    cases: list[dict[str, Any]] = []
    per_condition: dict[str, list[dict[str, Any]]] = {}

    for doc in corpus.documents:
        reference = "\n".join(line for line in doc.lines if line.strip())
        base_image = render_lines_image(doc.lines)
        for deg in degradations:
            image = degrade(base_image, deg)
            for engine_name, apply_pre in conditions:
                cond_key = f"{engine_name}_{'preprocessed' if apply_pre else 'raw'}"
                row = ocr_one(image, engine_name, apply_preprocessing=apply_pre)
                row.update({
                    "doc_id": doc.doc_id,
                    "kind": doc.kind,
                    "variant": doc.variant,
                    "degradation": deg,
                    "condition": cond_key,
                })
                if row.get("available"):
                    metrics = cer_wer(reference, row.get("text", ""))
                    row["cer"] = round(metrics["cer"], 6)
                    row["wer"] = round(metrics["wer"], 6)
                    row["char_distance"] = metrics["char_distance"]
                    row["word_distance"] = metrics["word_distance"]
                    row["reference_chars"] = metrics["reference_chars"]
                    row["reference_words"] = metrics["reference_words"]
                else:
                    row["cer"] = None
                    row["wer"] = None
                # keep payload light in JSON
                row.pop("text", None)
                row.pop("normalized_text", None)
                cases.append(row)
                per_condition.setdefault(cond_key, []).append(row)
                print(f"  OCR {cond_key} {doc.doc_id} {deg} cer={row.get('cer')} ms={row.get('total_ms')}")
        base_image.close()

    summary: dict[str, Any] = {}
    for cond_key, rows in per_condition.items():
        ok = [r for r in rows if r.get("available") and r.get("cer") is not None]
        summary[cond_key] = {
            "n": len(ok),
            "cer_mean": mean([float(r["cer"]) for r in ok]),
            "cer_median": median([float(r["cer"]) for r in ok]),
            "wer_mean": mean([float(r["wer"]) for r in ok]),
            "wer_median": median([float(r["wer"]) for r in ok]),
            "latency_ms_mean": mean([float(r["total_ms"]) for r in ok]),
            "latency_ms_median": median([float(r["total_ms"]) for r in ok]),
            "latency_ms_p95": percentile([float(r["total_ms"]) for r in ok], 0.95),
            "confidence_mean": mean([float(r["confidence"]) for r in ok if r.get("confidence") is not None]),
        }
        # by degradation
        by_deg: dict[str, Any] = {}
        for deg in degradations:
            sub = [r for r in ok if r["degradation"] == deg]
            by_deg[deg] = {
                "n": len(sub),
                "cer_mean": mean([float(r["cer"]) for r in sub]),
                "wer_mean": mean([float(r["wer"]) for r in sub]),
                "latency_ms_mean": mean([float(r["total_ms"]) for r in sub]),
            }
        summary[cond_key]["by_degradation"] = by_deg

    # ablation deltas (preprocessed - raw) per engine
    ablations: dict[str, Any] = {}
    for engine_name in ["rapidocr", "tesseract"]:
        raw = summary.get(f"{engine_name}_raw", {})
        pre = summary.get(f"{engine_name}_preprocessed", {})
        ablations[engine_name] = {
            "cer_mean_delta_pre_minus_raw": (
                round(pre["cer_mean"] - raw["cer_mean"], 6)
                if pre.get("cer_mean") is not None and raw.get("cer_mean") is not None else None
            ),
            "wer_mean_delta_pre_minus_raw": (
                round(pre["wer_mean"] - raw["wer_mean"], 6)
                if pre.get("wer_mean") is not None and raw.get("wer_mean") is not None else None
            ),
            "latency_ms_mean_delta_pre_minus_raw": (
                round(pre["latency_ms_mean"] - raw["latency_ms_mean"], 6)
                if pre.get("latency_ms_mean") is not None and raw.get("latency_ms_mean") is not None else None
            ),
            "note": "Negative CER/WER delta means preprocessing improved OCR on this synthetic set; positive means it hurt.",
        }

    report = {
        "experiment": "ocr_engine_comparison_and_preprocessing_ablation",
        "dataset": {
            "name": "project-generated synthetic financial documents (rendered PNG)",
            "authorized": True,
            "real_documents_used": False,
            "document_count": len(corpus.documents),
            "degradations": degradations,
            "total_cases_per_condition": len(corpus.documents) * len(degradations),
            "seed": SEED,
        },
        "conditions": [c for c in summary.keys()],
        "summary": summary,
        "ablations": ablations,
        "cases": cases,
        "limitations": [
            "Synthetic rendered text is cleaner than real scans; absolute CER/WER is optimistic.",
            "Small sample (6 docs x 3 degradations = 18 cases/condition, 72 OCR runs) gives indicative, not statistically powered, comparisons.",
            "Degradations are synthetic (contrast/darkness/blur approximations), not real scanner artifacts.",
            "Only English printed text was evaluated.",
            "Tesseract/RapidOCR versions and system libraries affect reproducibility; versions recorded in environment.",
        ],
    }
    (out_dir / "ocr_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def reliability_bins(probs: list[float], correct: list[int], n_bins: int = 10) -> dict[str, Any]:
    bins = []
    ece = 0.0
    total = len(probs)
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i == n_bins - 1:
            idx = [k for k, p in enumerate(probs) if lo <= p <= hi]
        else:
            idx = [k for k, p in enumerate(probs) if lo <= p < hi]
        if not idx:
            bins.append({"bin": i, "lo": lo, "hi": hi, "count": 0, "avg_confidence": None, "accuracy": None})
            continue
        avg_conf = sum(probs[k] for k in idx) / len(idx)
        acc = sum(correct[k] for k in idx) / len(idx)
        ece += (len(idx) / total) * abs(acc - avg_conf)
        bins.append({
            "bin": i, "lo": round(lo, 2), "hi": round(hi, 2),
            "count": len(idx),
            "avg_confidence": round(avg_conf, 6),
            "accuracy": round(acc, 6),
            "gap": round(acc - avg_conf, 6),
        })
    return {"n_bins": n_bins, "ece": round(ece, 6), "bins": bins}


def risk_coverage(probs: list[float], correct: list[int]) -> list[dict[str, Any]]:
    # sort by confidence desc; compute coverage/accuracy as we accept more
    pairs = sorted(zip(probs, correct), key=lambda x: x[0], reverse=True)
    points = []
    total = len(pairs)
    if total == 0:
        return points
    for threshold in [0.99, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.55, 0.5, 0.0]:
        accepted = [(p, c) for p, c in pairs if p >= threshold]
        if not accepted:
            points.append({"threshold": threshold, "coverage": 0.0, "accuracy": None, "accepted": 0, "total": total})
            continue
        coverage = len(accepted) / total
        acc = sum(c for _, c in accepted) / len(accepted)
        points.append({
            "threshold": threshold,
            "coverage": round(coverage, 6),
            "accuracy": round(acc, 6),
            "accepted": len(accepted),
            "total": total,
        })
    return points


def run_classification_experiments(out_dir: Path) -> dict[str, Any]:
    dataset_dir = Path("../datasets/classification")
    model_dir = Path("../model-cache/classification")
    if not (dataset_dir / "records.jsonl").is_file():
        return {"skipped": True, "reason": f"dataset not found at {dataset_dir.resolve()}"}
    if not model_dir.exists():
        return {"skipped": True, "reason": f"model not found at {model_dir.resolve()}"}

    dataset = read_dataset(dataset_dir)
    classifier = DocumentClassifier.load(model_dir)
    test = dataset.by_split("test")
    texts = [r.text for r in test]
    truth = [r.label for r in test]

    # predictions + probabilities
    pred_labels = list(classifier.pipeline.predict(texts))
    # use classifier.classify to get calibrated confidence as app uses it
    app_preds = [classifier.classify(t) for t in texts]
    top_probs = [float(p.confidence) for p in app_preds]
    correct = [1 if p == y else 0 for p, y in zip(pred_labels, truth)]

    # multiclass Brier score
    classes = list(classifier.pipeline.classes_)
    proba = classifier.pipeline.predict_proba(texts)
    brier = 0.0
    for i, y in enumerate(truth):
        y_idx = classes.index(y)
        for j in range(len(classes)):
            indicator = 1.0 if j == y_idx else 0.0
            brier += (proba[i][j] - indicator) ** 2
    brier = brier / len(truth)  # mean over samples (sum over classes)

    calibration = reliability_bins(top_probs, correct, n_bins=10)
    calibration["brier_multiclass_mean"] = round(brier, 6)
    rc = risk_coverage(top_probs, correct)

    # robustness
    noise = {}
    for severity in ("low", "medium", "high"):
        variants = _noise_variants(test, severity, SEED)
        v_truth = [r.label for r in variants]
        v_pred = list(classifier.pipeline.predict([r.text for r in variants]))
        noise[severity] = _metric_bundle(v_truth, v_pred)
        # also calibration under noise
        v_app = [classifier.classify(r.text) for r in variants]
        v_probs = [float(p.confidence) for p in v_app]
        v_correct = [1 if p == y else 0 for p, y in zip(v_pred, v_truth)]
        noise[severity]["calibration"] = reliability_bins(v_probs, v_correct, n_bins=10)

    # OOD / uncertainty probes (same as existing eval but recorded)
    ood_probes = {
        "scientific_abstract": "We present a transformer architecture for protein folding prediction. The model is trained on crystallographic structures and evaluated with root mean square deviation.",
        "legal_clause": "The parties agree that either party may terminate this agreement upon thirty days written notice. Confidential information shall survive termination.",
        "poem": "The river runs beneath the bridge, and silver light is on the water. A bird calls twice and then is still.",
        "ambiguous_invoice_bill": "Statement of account. Account number 88213. Amount due 143.20. Billing period 01/01/2026 to 31/01/2026. Invoice reference INV-2001. Payment received 20.00.",
        "random_tokens": "zorbly fentrax quimble vandor splenetic wuggle prandial kestrel brumous flanbert.",
    }
    ood_results = {}
    for name, text in ood_probes.items():
        pred = classifier.classify(text)
        ood_results[name] = {
            "category": pred.category,
            "confidence": round(float(pred.confidence), 6) if pred.confidence is not None else None,
            "review_required": pred.review_required,
            "route": pred.route,
            "uncertainty": pred.uncertainty,
        }

    report = {
        "experiment": "classification_robustness_and_calibration",
        "dataset": {
            "name": "project-generated synthetic classification dataset (local authorized copy)",
            "authorized": True,
            "real_documents_used": False,
            "dataset_fingerprint": dataset.fingerprint,
            "test_support": len(test),
            "label_distribution_test": {label: sum(1 for r in test if r.label == label) for label in sorted({r.label for r in test})},
        },
        "model": {
            "model_version": classifier.model_version,
            "algorithm": classifier.manifest.get("algorithm"),
        },
        "clean_test": _metric_bundle(truth, pred_labels),
        "calibration": calibration,
        "risk_coverage": rc,
        "noise_robustness": noise,
        "ood_uncertainty_probes": {
            "probes": ood_results,
            "probe_count": len(ood_results),
            "review_flagged": sum(1 for v in ood_results.values() if v["review_required"]),
            "review_rate": round(sum(1 for v in ood_results.values() if v["review_required"]) / len(ood_results), 4),
        },
        "limitations": [
            "Metrics are on synthetic/semi-synthetic data; they do not represent real-world accuracy.",
            "The held-out test set is small (n=164) and class-balanced/synthetic-separable; perfect scores indicate separability, not deployment readiness.",
            "ECE/Brier are computed on this synthetic test distribution; calibration on real documents is unknown.",
            "No real scanned/OCR-noisy labeled corpus was used (only project-generated OCR-derived samples in dataset).",
            "OOD probes are illustrative only (5 hand-picked examples), not a robustness benchmark.",
        ],
    }
    (out_dir / "classification_robustness_calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _text_only_field(name: str, value: str | None, raw: str | None = None, confidence: float | None = None):
    from app.services.extraction.types import ExtractedField
    if value is None:
        return ExtractedField(name=name, value=None, status="missing", confidence=0.0, needs_review=True, flags=["missing"])
    return ExtractedField(
        name=name,
        value=value,
        raw_value=raw or value,
        status="ok",
        confidence=confidence,
        needs_review=False,
        confidence_reasons=["text_only_regex"],
    )


def text_only_baseline_extract(document: ex_eval.GeneratedDocument) -> Any:
    """Intentional flat-text baseline (no layout/coordinates).

    This is not the production extractor. It exists only for Phase 9 comparison.
    """
    import re
    from decimal import Decimal
    from app.services.extraction.types import ExtractionResult, LineItem, ValidationReport, ValidationCheck

    text = "\n".join(document.lines)
    # normalize spaces but keep lines
    flat = "\n".join(" ".join(line.split()) for line in document.lines)

    def find_money(label_patterns: list[str]) -> str | None:
        for pat in label_patterns:
            m = re.search(pat + r"\s*[:#]?\s*([€$]?\s*-?\d[\d,]*[.,]\d{2})", flat, re.IGNORECASE)
            if m:
                return m.group(1).strip()
        return None

    def find_text(label_patterns: list[str]) -> str | None:
        for pat in label_patterns:
            m = re.search(pat + r"\s*[:#]?\s*([A-Za-z0-9][A-Za-z0-9\-/ ]{1,60})", flat, re.IGNORECASE)
            if m:
                return m.group(1).strip()
        return None

    def find_date() -> str | None:
        m = re.search(r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})", flat)
        return m.group(1) if m else None

    merchant = None
    for line in document.lines:
        s = line.strip()
        if not s:
            continue
        if re.search(r"invoice|receipt|bill|tax|statement|account|charge|total|subtotal|date|qty|price|amount|description|item|particulars|payment", s, re.IGNORECASE):
            continue
        # first plausible name line
        if re.search(r"[A-Za-z]{3}", s) and not re.search(r"\d{2,}", s):
            merchant = s
            break

    doc_id = find_text([r"invoice\s*(?:no|number|#)", r"receipt\s*(?:no|number|#)", r"account\s*(?:no|number|#)", r"document\s*reference"])
    date = find_date()
    customer = find_text([r"bill\s*to", r"prepared\s*for", r"customer"])
    subtotal = find_money([r"sub\s*total", r"subtotal", r"net\s*total", r"current\s*charges"])
    discount = find_money([r"(?:less\s*)?discount"])
    tax = find_money([r"tax", r"vat", r"gst"])
    total = find_money([r"grand\s*total", r"total\s*due", r"amount\s*due", r"total\s*payable", r"total\s*paid", r"\btotal\b"])
    # adjustments: look for explicit label
    adjustments = find_money([r"adjustments?"])

    currency = None
    if "€" in text:
        currency = "EUR"
    elif "$" in text:
        currency = "USD"

    # naive line items: look for lines with description + qty + price + amount
    items: list[LineItem] = []
    # try to detect from text lines; baseline has no column awareness
    for i, line in enumerate(document.lines):
        m = re.match(r"^(.+?)\s+(\d+)\s+([€$]?\s*[\d,]+[.,]\d{2})\s+([€$]?\s*[\d,]+[.,]\d{2})\s*$", line.strip())
        if not m:
            continue
        desc = m.group(1).strip()
        if re.search(r"^(description|item|particulars|charge)\b", desc, re.IGNORECASE):
            continue
        def parse_money(s: str):
            from app.services.extraction.numbers import parse_decimal
            return parse_decimal(s)
        qty = parse_money(m.group(2))
        unit = parse_money(m.group(3))
        amt = parse_money(m.group(4))
        items.append(LineItem(index=len(items)+1, description=desc, quantity=qty, unit_price=unit, amount=amt, confidence=0.5, column_assignment="regex_text"))

    fields = {
        "merchant": _text_only_field("merchant", merchant),
        "customer": _text_only_field("customer", customer),
        "document_id": _text_only_field("document_id", doc_id),
        "document_date": _text_only_field("document_date", date),
        "subtotal": _text_only_field("subtotal", subtotal),
        "discount": _text_only_field("discount", discount),
        "tax": _text_only_field("tax", tax),
        "adjustments": _text_only_field("adjustments", adjustments),
        "total": _text_only_field("total", total),
        "currency": _text_only_field("currency", currency),
    }
    # confidence heuristic
    present = sum(1 for f in fields.values() if f.value is not None)
    conf = present / len(fields)

    # minimal validation
    status = "insufficient_data"
    summary = "Text-only baseline: no arithmetic validation performed."
    checks = []
    if subtotal and tax and total:
        try:
            from app.services.extraction.numbers import parse_decimal
            s = parse_decimal(subtotal); t = parse_decimal(tax); tot = parse_decimal(total)
            disc = parse_decimal(discount) if discount else Decimal("0")
            adj = parse_decimal(adjustments) if adjustments else Decimal("0")
            if s is not None and t is not None and tot is not None:
                expected = s - (disc or Decimal("0")) + t + (adj or Decimal("0"))
                ok = abs(expected - tot) <= Decimal("0.02")
                status = "ok" if ok else "mismatch"
                summary = "Text-only baseline total check."
                checks.append(ValidationCheck(name="total_check", status=status, formula="subtotal-discount+tax+adjustments=total", expected=str(expected), actual=str(tot), difference=str(abs(expected-tot)), tolerance="0.02", message=summary))
        except Exception:
            status = "insufficient_data"

    return ExtractionResult(
        category=document.kind,
        route="text_only_baseline",
        financial=True,
        fields=fields,
        line_items=items,
        validation=ValidationReport(status=status, checks=checks, tolerance="0.02", summary=summary),
        currency={"code": currency} if currency else {},
        confidence=conf,
        review_required=True,
        review={"reasons": ["text_only_baseline"]},
        original_text=text,
        page_count=1,
    )


def run_extraction_experiments(out_dir: Path) -> dict[str, Any]:
    corpus = ex_eval.build_corpus(seed=SEED, documents=120)
    layout_rows = []
    baseline_rows = []
    layout_times = []
    baseline_times = []

    for doc in corpus.documents:
        ocr = ex_eval._ocr_from_lines(doc.lines)

        t0 = time.perf_counter()
        layout_result = extract_document(
            [(1, ocr)],
            category=doc.kind,
            route="financial_extraction" if doc.kind in {"invoice", "receipt", "bill"} else "generic_extraction",
            original_text="\n".join(doc.lines),
            classification_review_required=False,
        )
        layout_times.append((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        baseline_result = text_only_baseline_extract(doc)
        baseline_times.append((time.perf_counter() - t1) * 1000)

        layout_rows.append(ex_eval.evaluate_document(doc, layout_result))
        baseline_rows.append(ex_eval.evaluate_document(doc, baseline_result))

    layout_summary = ex_eval.summarise(layout_rows)
    baseline_summary = ex_eval.summarise(baseline_rows)

    # delta (layout - baseline) for key metrics
    def g(d, *keys):
        cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur

    def delta(a, b):
        return round(a - b, 6) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None

    key_deltas = {
        "field_micro_precision": delta(g(layout_summary, "field_micro", "precision"), g(baseline_summary, "field_micro", "precision")),
        "field_micro_recall": delta(g(layout_summary, "field_micro", "recall"), g(baseline_summary, "field_micro", "recall")),
        "field_micro_f1": delta(g(layout_summary, "field_micro", "f1"), g(baseline_summary, "field_micro", "f1")),
        "line_item_precision": delta(g(layout_summary, "line_items", "precision"), g(baseline_summary, "line_items", "precision")),
        "line_item_recall": delta(g(layout_summary, "line_items", "recall"), g(baseline_summary, "line_items", "recall")),
        "line_item_f1": delta(g(layout_summary, "line_items", "f1"), g(baseline_summary, "line_items", "f1")),
        "validation_accuracy": delta(g(layout_summary, "validation", "accuracy"), g(baseline_summary, "validation", "accuracy")),
        "inconsistent_detection_rate": delta(g(layout_summary, "validation", "inconsistent_detection_rate"), g(baseline_summary, "validation", "inconsistent_detection_rate")),
        "mean_field_confidence": delta(g(layout_summary, "confidence", "mean_field_confidence"), g(baseline_summary, "confidence", "mean_field_confidence")),
    }

    report = {
        "experiment": "text_only_vs_layout_aware_extraction",
        "dataset": {
            "name": "project-generated synthetic financial corpus (layout-known)",
            "authorized": True,
            "real_documents_used": False,
            "document_count": len(corpus.documents),
            "by_kind": corpus.by_kind(),
            "seed": SEED,
        },
        "layout_aware": {
            "name": "layout_aware_extractor (production)",
            "summary": layout_summary,
            "latency_ms": {
                "mean": mean(layout_times),
                "median": median(layout_times),
                "p95": percentile(layout_times, 0.95),
                "max": round(max(layout_times), 6) if layout_times else None,
            },
        },
        "text_only_baseline": {
            "name": "text_only_regex_baseline (script-only baseline)",
            "summary": baseline_summary,
            "latency_ms": {
                "mean": mean(baseline_times),
                "median": median(baseline_times),
                "p95": percentile(baseline_times, 0.95),
                "max": round(max(baseline_times), 6) if baseline_times else None,
            },
        },
        "deltas_layout_minus_baseline": key_deltas,
        "limitations": [
            "Both methods are evaluated on synthetic, layout-consistent documents; real scanned layouts are harder.",
            "The text-only baseline is intentionally simple (regex over flat text) and is not a state-of-the-art NLP baseline.",
            "Ground truth is generated from the same template family design used for this evaluation; this tests implementation correctness more than real-world generalization.",
            "Layout-aware extractor was developed against this synthetic schema; high scores indicate fit to synthetic cases, not guaranteed real-world accuracy.",
            "No real labeled invoice/receipt dataset was used.",
        ],
    }
    (out_dir / "extraction_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _draw_bar_chart(title: str, labels: list[str], values: list[float | None], *, out: Path, y_label: str = "", y_max: float | None = None) -> None:
    width, height = 1000, 560
    margin_l, margin_r, margin_t, margin_b = 90, 40, 70, 120
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    except OSError:
        font = small = title_font = ImageFont.load_default()

    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    vals = [0.0 if v is None else float(v) for v in values]
    ymax = y_max if y_max is not None else max(max(vals) if vals else 1.0, 0.001)
    ymax = ymax * 1.15 if ymax > 0 else 1.0

    # axes
    x0, y0 = margin_l, margin_t + plot_h
    draw.line([(x0, margin_t), (x0, y0), (x0 + plot_w, y0)], fill=(0, 0, 0), width=2)
    draw.text((margin_l, 15), title, fill=(0, 0, 0), font=title_font)
    if y_label:
        draw.text((10, margin_t - 5), y_label, fill=(0, 0, 0), font=small)

    # y ticks
    for i in range(6):
        frac = i / 5
        y = y0 - frac * plot_h
        val = ymax * frac
        draw.line([(x0 - 5, y), (x0, y)], fill=(0, 0, 0), width=1)
        draw.line([(x0, y), (x0 + plot_w, y)], fill=(220, 220, 220), width=1)
        draw.text((5, y - 8), f"{val:.2f}", fill=(0, 0, 0), font=small)

    n = max(len(labels), 1)
    band = plot_w / n
    bar_w = band * 0.55
    for i, (label, value) in enumerate(zip(labels, values)):
        v = 0.0 if value is None else float(value)
        bh = (v / ymax) * plot_h
        bx0 = x0 + i * band + (band - bar_w) / 2
        by0 = y0 - bh
        bx1 = bx0 + bar_w
        draw.rectangle([bx0, by0, bx1, y0], fill=(70, 130, 180), outline=(40, 80, 120))
        draw.text((bx0, by0 - 20), "n/a" if value is None else f"{v:.3f}", fill=(0, 0, 0), font=small)
        # label (wrap crudely by splitting)
        lbl = str(label)
        draw.text((x0 + i * band + 5, y0 + 10), lbl[:18], fill=(0, 0, 0), font=small)
        if len(lbl) > 18:
            draw.text((x0 + i * band + 5, y0 + 28), lbl[18:36], fill=(0, 0, 0), font=small)

    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


def _draw_grouped_bars(title: str, groups: list[str], series: dict[str, list[float | None]], *, out: Path, y_label: str = "", y_max: float | None = None) -> None:
    width, height = 1100, 600
    margin_l, margin_r, margin_t, margin_b = 90, 40, 70, 140
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    except OSError:
        font = small = title_font = ImageFont.load_default()

    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    all_vals = [0.0 if v is None else float(v) for vals in series.values() for v in vals]
    ymax = y_max if y_max is not None else max(max(all_vals) if all_vals else 1.0, 0.001)
    ymax = ymax * 1.2 if ymax > 0 else 1.0
    x0, y0 = margin_l, margin_t + plot_h
    draw.line([(x0, margin_t), (x0, y0), (x0 + plot_w, y0)], fill=(0, 0, 0), width=2)
    draw.text((margin_l, 15), title, fill=(0, 0, 0), font=title_font)
    if y_label:
        draw.text((10, margin_t - 5), y_label, fill=(0, 0, 0), font=small)
    for i in range(6):
        frac = i / 5
        y = y0 - frac * plot_h
        val = ymax * frac
        draw.line([(x0 - 5, y), (x0, y)], fill=(0, 0, 0), width=1)
        draw.line([(x0, y), (x0 + plot_w, y)], fill=(225, 225, 225), width=1)
        draw.text((5, y - 8), f"{val:.2f}", fill=(0, 0, 0), font=small)

    colors = [(70, 130, 180), (200, 120, 80), (100, 170, 100), (160, 120, 180), (180, 180, 80)]
    names = list(series.keys())
    n_groups = max(len(groups), 1)
    n_series = max(len(names), 1)
    band = plot_w / n_groups
    bar_w = (band * 0.75) / n_series
    for gi, group in enumerate(groups):
        for si, name in enumerate(names):
            v = series[name][gi] if gi < len(series[name]) else None
            val = 0.0 if v is None else float(v)
            bh = (val / ymax) * plot_h
            bx0 = x0 + gi * band + band * 0.125 + si * bar_w
            by0 = y0 - bh
            draw.rectangle([bx0, by0, bx0 + bar_w, y0], fill=colors[si % len(colors)], outline=(40, 40, 40))
        draw.text((x0 + gi * band + 5, y0 + 10), str(group)[:16], fill=(0, 0, 0), font=small)

    # legend
    lx, ly = margin_l, height - 35
    for si, name in enumerate(names):
        c = colors[si % len(colors)]
        draw.rectangle([lx, ly, lx + 14, ly + 14], fill=c, outline=(40, 40, 40))
        draw.text((lx + 18, ly - 1), name[:28], fill=(0, 0, 0), font=small)
        lx += 220

    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


def generate_graphs(ocr: dict, clf: dict, ext: dict, out_dir: Path) -> list[str]:
    paths: list[str] = []
    # OCR CER
    if "summary" in ocr:
        labels = list(ocr["summary"].keys())
        values = [ocr["summary"][k].get("cer_mean") for k in labels]
        p = out_dir / "graphs" / "ocr_cer_by_condition.png"
        _draw_bar_chart("OCR CER by engine/preprocessing (synthetic)", labels, values, out=p, y_label="CER")
        paths.append(str(p))

        # by degradation for rapidocr
        degs = ocr.get("dataset", {}).get("degradations", [])
        if degs:
            series = {}
            for cond in labels:
                series[cond] = [ocr["summary"][cond]["by_degradation"].get(d, {}).get("cer_mean") for d in degs]
            p = out_dir / "graphs" / "ocr_cer_by_degradation.png"
            _draw_grouped_bars("OCR CER by degradation (synthetic)", degs, series, out=p, y_label="CER")
            paths.append(str(p))

    # classification robustness
    if "noise_robustness" in clf:
        severities = ["clean", "low", "medium", "high"]
        clean_f1 = clf.get("clean_test", {}).get("macro_f1")
        vals = [clean_f1] + [clf["noise_robustness"].get(s, {}).get("macro_f1") for s in ["low", "medium", "high"]]
        p = out_dir / "graphs" / "classification_noise_robustness.png"
        _draw_bar_chart("Classification macro-F1 under noise (synthetic)", severities, vals, out=p, y_label="macro-F1", y_max=1.0)
        paths.append(str(p))

    # risk-coverage
    if "risk_coverage" in clf:
        pts = clf["risk_coverage"]
        labels = [str(p["threshold"]) for p in pts]
        cov = [p.get("coverage") for p in pts]
        acc = [p.get("accuracy") for p in pts]
        pth = out_dir / "graphs" / "classification_risk_coverage.png"
        _draw_grouped_bars("Classification risk-coverage (synthetic test)", labels, {"coverage": cov, "accuracy": acc}, out=pth, y_label="rate", y_max=1.0)
        paths.append(str(pth))

    # extraction comparison
    if "layout_aware" in ext:
        metrics = [
            ("field_precision", ("field_micro","precision")),
            ("field_recall", ("field_micro","recall")),
            ("field_f1", ("field_micro","f1")),
            ("line_item_f1", ("line_items","f1")),
            ("validation_accuracy", ("validation","accuracy")),
            ("inconsistent_detection", ("validation","inconsistent_detection_rate")),
        ]
        layout_vals = []
        base_vals = []
        labels = []
        for label, pathkeys in metrics:
            labels.append(label)
            cur = ext["layout_aware"]["summary"]
            for k in pathkeys: cur = cur.get(k) if isinstance(cur, dict) else None
            layout_vals.append(cur)
            cur = ext["text_only_baseline"]["summary"]
            for k in pathkeys: cur = cur.get(k) if isinstance(cur, dict) else None
            base_vals.append(cur)
        p = out_dir / "graphs" / "extraction_layout_vs_text.png"
        _draw_grouped_bars("Extraction: layout-aware vs text-only (synthetic)", [m.replace("_","\n") for m in labels], {"layout-aware": layout_vals, "text-only": base_vals}, out=p, y_label="score", y_max=1.0)
        paths.append(str(p))

    return paths


def collect_environment() -> dict[str, Any]:
    import importlib.metadata as md
    env: dict[str, Any] = {
        "timestamp_utc": now_iso(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "rss_mb_before": round(rss_mb(), 3),
    }
    pkgs = {}
    for name in ["numpy", "pillow", "opencv-python-headless", "rapidocr", "onnxruntime", "pytesseract", "scikit-learn", "scipy", "joblib"]:
        try:
            pkgs[name] = md.version(name)
        except Exception:
            pkgs[name] = None
    env["packages"] = pkgs
    # tesseract version
    try:
        import pytesseract
        env["tesseract_version"] = str(pytesseract.get_tesseract_version())
    except Exception as e:
        env["tesseract_version"] = f"unavailable: {e}"
    return env


def write_summary_md(report: dict[str, Any], out: Path) -> None:
    ocr = report["experiments"]["ocr_comparison"]
    clf = report["experiments"]["classification_robustness_calibration"]
    ext = report["experiments"]["extraction_comparison"]
    lines = []
    lines.append("# Phase 9 Research Experiments Summary")
    lines.append("")
    lines.append(f"- Generated: {report['environment']['timestamp_utc']}")
    lines.append(f"- Git commit: {report['environment'].get('git_commit', 'unknown')}")
    lines.append("- Datasets: project-generated synthetic only (authorized). No real documents used.")
    lines.append("")
    lines.append("## OCR comparison / preprocessing ablation")
    lines.append("")
    lines.append("| Condition | n | CER mean | WER mean | Latency mean ms | Confidence mean |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cond, s in ocr.get("summary", {}).items():
        lines.append(f"| {cond} | {s.get('n')} | {s.get('cer_mean')} | {s.get('wer_mean')} | {s.get('latency_ms_mean')} | {s.get('confidence_mean')} |")
    lines.append("")
    lines.append("## Classification robustness / calibration (synthetic)")
    lines.append("")
    ct = clf.get("clean_test", {})
    cal = clf.get("calibration", {})
    lines.append(f"- Clean test: accuracy={ct.get('accuracy')} macro_f1={ct.get('macro_f1')} (n={ct.get('support_total')})")
    lines.append(f"- Calibration: ECE={cal.get('ece')} Brier(multiclass mean)={cal.get('brier_multiclass_mean')}")
    for sev, s in clf.get("noise_robustness", {}).items():
        lines.append(f"- Noise {sev}: macro_f1={s.get('macro_f1')} accuracy={s.get('accuracy')}")
    ood = clf.get("ood_uncertainty_probes", {})
    lines.append(f"- OOD probes: review_flagged={ood.get('review_flagged')}/{ood.get('probe_count')} (illustrative only)")
    lines.append("")
    lines.append("## Extraction: layout-aware vs text-only baseline (synthetic)")
    lines.append("")
    ls = ext.get("layout_aware", {}).get("summary", {})
    bs = ext.get("text_only_baseline", {}).get("summary", {})
    lines.append("| Metric | Layout-aware | Text-only baseline | Delta |")
    lines.append("|---|---:|---:|---:|")
    rows = [
        ("field_micro_precision", ls.get("field_micro",{}).get("precision"), bs.get("field_micro",{}).get("precision")),
        ("field_micro_recall", ls.get("field_micro",{}).get("recall"), bs.get("field_micro",{}).get("recall")),
        ("field_micro_f1", ls.get("field_micro",{}).get("f1"), bs.get("field_micro",{}).get("f1")),
        ("line_item_precision", ls.get("line_items",{}).get("precision"), bs.get("line_items",{}).get("precision")),
        ("line_item_recall", ls.get("line_items",{}).get("recall"), bs.get("line_items",{}).get("recall")),
        ("line_item_f1", ls.get("line_items",{}).get("f1"), bs.get("line_items",{}).get("f1")),
        ("validation_accuracy", ls.get("validation",{}).get("accuracy"), bs.get("validation",{}).get("accuracy")),
        ("inconsistent_detection_rate", ls.get("validation",{}).get("inconsistent_detection_rate"), bs.get("validation",{}).get("inconsistent_detection_rate")),
        ("document_review_rate", ls.get("document_review_rate"), bs.get("document_review_rate")),
    ]
    for k, lv, bv in rows:
        d = (round(lv-bv, 6) if isinstance(lv,(int,float)) and isinstance(bv,(int,float)) else None)
        lines.append(f"| {k} | {lv} | {bv} | {d} |")
    lines.append("")
    lines.append("## Resource measurements")
    lines.append("")
    rm = report.get("resource_measurements", {})
    for k,v in rm.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for sec in [ocr, clf, ext]:
        for lim in sec.get("limitations", []):
            lines.append(f"- {lim}")
    lines.append("- No real-world labeled documents were used; results must not be interpreted as production accuracy.")
    lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("../experiments/phase9"))
    parser.add_argument("--skip-ocr", action="store_true", help="Skip OCR runs (for quick smoke)")
    args = parser.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graphs").mkdir(parents=True, exist_ok=True)

    env = collect_environment()
    # try to capture git commit
    try:
        import subprocess
        env["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        env["git_commit"] = None

    started = time.perf_counter()
    print("=== Phase 9 experiments ===")
    print(f"Output: {out_dir.resolve()}")

    experiments: dict[str, Any] = {}

    if args.skip_ocr:
        experiments["ocr_comparison"] = {"skipped": True, "reason": "--skip-ocr"}
    else:
        print("\n[1/3] OCR comparison + preprocessing ablation")
        experiments["ocr_comparison"] = run_ocr_experiments(out_dir)

    print("\n[2/3] Classification robustness + calibration")
    experiments["classification_robustness_calibration"] = run_classification_experiments(out_dir)

    print("\n[3/3] Extraction text-only vs layout-aware")
    experiments["extraction_comparison"] = run_extraction_experiments(out_dir)

    total_s = time.perf_counter() - started
    env["rss_mb_after"] = round(rss_mb(), 3)
    env["rss_mb_delta"] = round(env["rss_mb_after"] - env["rss_mb_before"], 3)

    graphs = generate_graphs(
        experiments.get("ocr_comparison", {}),
        experiments.get("classification_robustness_calibration", {}),
        experiments.get("extraction_comparison", {}),
        out_dir,
    )

    report = {
        "phase": "phase-9-research-experiments",
        "environment": env,
        "resource_measurements": {
            "total_wall_time_s": round(total_s, 3),
            "rss_mb_before": env["rss_mb_before"],
            "rss_mb_after": env["rss_mb_after"],
            "rss_mb_delta": env["rss_mb_delta"],
        },
        "experiments": experiments,
        "graphs": graphs,
        "reproducibility": {
            "command": "../.venv/bin/python scripts/run_phase9_experiments.py",
            "seed": SEED,
            "authorized_datasets_only": True,
            "real_documents_used": False,
        },
    }

    (out_dir / "phase9_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_summary_md(report, out_dir / "summary.md")
    print(f"\nDone in {total_s:.1f}s")
    print(f"Results: {out_dir / 'phase9_results.json'}")
    print(f"Summary: {out_dir / 'summary.md'}")
    print(f"Graphs: {len(graphs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
