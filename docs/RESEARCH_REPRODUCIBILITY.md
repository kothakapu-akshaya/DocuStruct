# Research Reproducibility

This document explains how to reproduce the project's evaluation scripts and how to interpret the measured results.

## Scope and data policy

- Use only authorized datasets.
- The included Phase 9 runner uses **project-generated/local synthetic data only** (and existing local synthetic classification dataset/model). No real documents are downloaded.
- Raw experiment outputs (`experiments/`) are local/ignored and are not committed.
- Do not fabricate results.

## Environment (reference)

Record your actual environment when running experiments. Phase 9 recorded:
- Python 3.13.5 (venv)
- Debian Linux, CPU-only (AMD Ryzen 5 3500U)
- Tesseract 5.5.0
- RapidOCR 3.10.1 / onnxruntime 1.32.0
- scikit-learn 1.10.0

## 1) Generate classification dataset (synthetic)

```bash
cd backend
../.venv/bin/python scripts/generate_dataset.py --out ../datasets/classification --per-family 40
```

Optional: add genuinely OCR-derived samples (local OCR required):

```bash
../.venv/bin/python scripts/generate_dataset.py --out ../datasets/classification --per-family 40 --ocr-per-family 1
```

## 2) Train classifier

```bash
cd backend
../.venv/bin/python scripts/train_classifier.py
```

Artifacts are written to `model-cache/classification/` (ignored).

## 3) Evaluate classifier

```bash
cd backend
../.venv/bin/python scripts/evaluate_classifier.py
```

Outputs evaluation JSON under ignored `experiments/`.

## 4) Evaluate extraction

```bash
cd backend
../.venv/bin/python scripts/evaluate_extraction.py --documents 60 --ocr 6
```

Notes:
- Synthetic extraction evaluation is generated-data based and can overestimate real-world performance.
- `--ocr 6` runs a small rendered OCR subset (local engines required).

## 5) Run Phase 9 combined research experiments

```bash
cd backend
../.venv/bin/python scripts/run_phase9_experiments.py --out ../experiments/phase9
```

This runs:
- OCR engine comparison (RapidOCR vs Tesseract)
- preprocessing ablation (raw vs adaptive)
- classification robustness + calibration (ECE/Brier/risk-coverage/noise/OOD probes)
- text-only vs layout-aware extraction comparison
- resource measurements

Outputs:
- `experiments/phase9/phase9_results.json`
- `experiments/phase9/summary.md`
- per-experiment JSON files
- PNG graphs

## Phase 9 measured summary (synthetic/authorized data only)

These are actual measured results from a local run (seed 20261212), **not real-world accuracy**.

### OCR comparison / preprocessing ablation (18 cases/condition)
| Condition | CER mean | WER mean | Latency mean ms | Confidence mean |
|---|---:|---:|---:|---:|
| RapidOCR raw | 0.00305 | 0.034449 | 2194.18 | 0.994456 |
| RapidOCR preprocessed | 0.002608 | 0.02348 | 2529.01 | 0.993978 |
| Tesseract raw | 0.000873 | 0.005208 | 521.69 | 0.935367 |
| Tesseract preprocessed | 0.000873 | 0.005208 | 677.89 | 0.934511 |

### Classification robustness/calibration (synthetic held-out n=164)
- Clean accuracy 1.0, macro-F1 1.0
- ECE 0.246576, Brier (multiclass mean) 0.089049
- Noise low/medium/high macro-F1: 1.0 / 1.0 / 1.0
- OOD probes review-flagged 5/5 (illustrative only)

### Extraction comparison (synthetic n=120)
| Metric | Layout-aware | Text-only baseline | Delta |
|---|---:|---:|---:|
| Field micro-F1 | 1.0 | 0.7371 | +0.2629 |
| Validation accuracy | 1.0 | 0.7833 | +0.2167 |
| Inconsistent detection rate | 1.0 | 0.75 | +0.25 |
| Line-item F1 | 1.0 | 1.0 | 0.0 |

### Resource measurements
- Total wall time: 142.1 s
- RSS before/after: 143.3 MB / 733.3 MB

## Interpretation limitations

- Synthetic results do not generalize to real-world scans.
- OCR sample is small and not statistically powered.
- Degradations are synthetic approximations.
- Classification perfect scores indicate dataset separability, not production readiness.
- Calibration on real documents is unknown.
- Text-only baseline is intentionally simple.
- Real labeled invoice/receipt datasets require explicit approval/licensing review before use.

## 6) Handwriting fine-tuning prototype (synthetic/local manifest data)

```bash
cd backend
../.venv/bin/python scripts/generate_handwriting_dataset.py --output-dir ../datasets/handwriting --seed 20261220
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
flock /tmp/docustruct-heavy.lock ../.venv/bin/python scripts/train_handwriting.py \
  --manifest ../datasets/handwriting/manifest.json \
  --base-model-dir ../model-cache/handwriting/trocr-small-handwritten \
  --output-dir ../model-cache/handwriting/finetuned-synthetic \
  --report-out ../experiments/handwriting/training-report.json \
  --seed 20261220 --epochs 2 --learning-rate 5e-5 --batch-size 2
```

See `docs/TRAINING.md` for the manifest schema, artifact verification and
limitations. Raw reports/checkpoints remain local and ignored. Controlled by
`DOCUSTRUCT_ENABLE_TRAINING_WORKFLOWS` feature flag; default `False` preserves
the processing-only path.

## 7) MediScript medical template evaluation (synthetic/local fixtures)

```bash
cd backend
../.venv/bin/python scripts/evaluate_mediscript.py --manifest ../datasets/mediscript/manifest.json \
  --output-dir ../experiments/mediscript
```

Evaluates MediScript-compatible medical template extraction on synthetic or
user-approved local fixtures. Reports CER, WER, field accuracy, and confidence
calibration. Controlled by `DOCUSTRUCT_ENABLE_TRAINING_WORKFLOWS` feature flag;
mandatory human verification gate applies before export/finalization. No medical
samples, PHI, or private datasets are committed to the repo or posted to public
issues. See `docs/MEDISCRIPT_TEMPLATE.md` for the template definition format.
