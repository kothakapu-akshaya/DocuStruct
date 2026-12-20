# Handwriting and Mixed-Document OCR (Prototype, E10 / #19)

DocuStruct includes an **optional, offline CPU prototype** for handwriting and
mixed printed-handwritten documents. The default OCR path (`rapidocr`, with
`tesseract` fallback) is unchanged; handwriting is opt-in and disabled by
default (`DOCUSTRUCT_ENABLE_HANDWRITING_OCR=false`).

This is a functional prototype, not a universal handwriting solution. Only
English line-level handwriting is targeted, and accuracy/latency are measured
only on small synthetic fixtures.

## Component labelling

| Component | Type | Notes |
|---|---|---|
| `rapidocr` / `tesseract` | Pretrained printed OCR engines | Existing default path, unchanged |
| `handwriting` | Pretrained line-recognition model (`microsoft/trocr-small-handwritten`) | Integrated via PyTorch CPU + Transformers; no training/fine-tuning performed |
| `mixed` | Rule-based line routing over pretrained printed + handwriting engines | Segments lines, runs both engines, labels each line `printed` or `handwritten` |
| Segmentation + thresholds | Deterministic CV/heuristic rules | Simple projection segmentation and confidence thresholds |

## Model and license verification

- Model: `microsoft/trocr-small-handwritten` (TrOCR small, fine-tuned on IAM
  handwritten English lines by Microsoft). Model card:
  <https://huggingface.co/microsoft/trocr-small-handwritten>.
- Upstream code/repository: `microsoft/unilm` is released under the **MIT
  License**. The Hugging Face model card itself does **not** declare an
  explicit license field.
- The IAM handwriting dataset used for fine-tuning has its own academic /
  research-use terms. Model weights are **not** committed to this repository;
  they stay in the local, ignored `model-cache/handwriting/` directory.
- Before redistributing weights or using them commercially, verify the model
  and IAM dataset terms. Treat this integration as a research/academic
  prototype with licensing caveats.
- Runtime dependencies are optional (`backend/requirements-handwriting.txt`):
  PyTorch CPU 2.11.0, Transformers 4.57.6, SentencePiece 0.2.2, safetensors
  0.8.0. No cloud inference or API keys are used.

## Setup (offline after prefetch)

From the repository root:

```bash
# Optional dependencies (CPU PyTorch index)
.venv/bin/pip install -r backend/requirements-handwriting.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu

# Prefetch weights into the ignored local model cache (one-time network use)
cd backend
../.venv/bin/python scripts/prefetch_handwriting_model.py
```

Then enable the engine in your local private `.env` (never commit it):

```dotenv
DOCUSTRUCT_ENABLE_HANDWRITING_OCR=true
DOCUSTRUCT_HANDWRITING_MODEL_DIR=/absolute/path/to/model-cache/handwriting/trocr-small-handwritten
DOCUSTRUCT_HANDWRITING_CONFIDENCE_THRESHOLD=0.65
DOCUSTRUCT_HANDWRITING_PRINTED_CONFIDENCE_THRESHOLD=0.80
```

After setup, inference runs locally on CPU; the model is loaded with
`local_files_only=True` and does not require network access.

## Engines and response metadata

When enabled and the model is present, `GET /api/ocr/engines` also lists:

- `handwriting`: segments a page into text lines and recognizes each line with
  TrOCR. Every returned line has `source_type: "handwritten"`.
- `mixed`: segments the page into lines, runs printed OCR (`rapidocr`) and the
  handwriting adapter on each line crop, and prefers printed output when its
  weakest fragment confidence meets the printed threshold; otherwise it uses
  the handwriting adapter. Each line is labelled `source_type: "printed"` or
  `source_type: "handwritten"`.

Additive OCR metadata (existing fields are preserved):

- Line level: `source_type`, `needs_review`, `review_reasons`.
- Page/result level: `source_types` counts, `needs_review`, and
  `review_reasons` (for example `low_confidence_handwriting` or
  `missing_handwriting_confidence`).

Low-confidence handwriting lines (below
`DOCUSTRUCT_HANDWRITING_CONFIDENCE_THRESHOLD`) are retained in the output and
flagged for review rather than silently discarded. Use either engine with the
existing endpoints, e.g.:

```bash
curl -F "file=@mixed.png" -F "engine=mixed" http://127.0.0.1:8000/api/ocr
curl -F "file=@mixed.png" -F "engine=mixed" http://127.0.0.1:8000/api/processing/process
```

Note: full-text/layout v2 (`#13`) is a separate dependency and is not required
for this additive line-level metadata prototype.

## Evaluation script (synthetic fixtures only)

```bash
cd backend
../.venv/bin/python scripts/evaluate_handwriting.py --json-out ../experiments/handwriting/prototype.json
```

The script generates synthetic calligraphic/wavy line fixtures and a synthetic
mixed page locally (no real or private handwriting samples), then reports CER,
WER, confidence and latency. Results from this small synthetic set are not a
claim of real-world handwriting accuracy. Fixtures and raw results stay local
and ignored by Git.

## Known limitations / deferred work

- Only English line-level handwriting; no word-level boxes beyond line-level
  token/box evidence.
- Page segmentation is a simple projection heuristic; complex layouts,
  tables, overlapping handwriting, or non-horizontal text are not handled.
- Mixed routing relies on confidence thresholds and can mislabel easy
  handwriting that printed OCR reads confidently, or route noisy printed text
  to handwriting. No learned printed-vs-handwriting classifier yet.
- TrOCR runs once per line crop; mixed processing is slower than printed OCR.
  Batching/tiling and skipping TrOCR on confident printed lines are deferred.
- A local decoder fine-tuning workflow and dataset manifest validation are
  available in `docs/TRAINING.md` (`#20` / E11); fine-tuned checkpoints are
  local/ignored artifacts and must be validated before use.
- No real-world handwriting evaluation (`#26` / E17) has been done.
- Low-confidence handling is a line-level review flag; review-queue integration
  (`#23`) and medical template verification (`#21`) are separate follow-ups.
