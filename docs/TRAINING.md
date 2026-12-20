# Offline Custom Model Training (E11 / #20)

DocuStruct includes reproducible, offline, CPU-compatible training scripts for
the existing document classifier and a lightweight handwriting fine-tuning
workflow for the optional TrOCR adapter. Training is local-only: datasets,
checkpoints and raw experiment results stay under ignored directories and are
never committed or published.

## Dataset manifest format

Handwriting datasets are described by a local JSON manifest stored next to the
dataset images:

```json
{
  "schema_version": 1,
  "name": "my-local-lines",
  "version": "1.0.0",
  "task": "handwriting_recognition",
  "license": "License or ownership statement",
  "consent": "Consent/approval statement, or not_applicable_synthetic_generated",
  "provenance": {"source": "how the data was created or approved"},
  "records": [
    {"id": "train-001", "image": "images/train/train-001.png", "text": "Hello world", "split": "train"},
    {"id": "validation-001", "image": "images/validation/validation-001.png", "text": "Invoice 1234", "split": "validation"},
    {"id": "test-001", "image": "images/test/test-001.png", "text": "Paid in full", "split": "test"}
  ]
}
```

Validation rejects:

- missing/empty `license`, `consent`, `provenance`, `name`, `version` or `task`;
- missing `train`, `validation` or `test` splits, or empty splits;
- duplicate record IDs or invalid IDs;
- absolute paths, remote URLs, unsupported image extensions, missing files, or
  paths escaping the manifest directory;
- split leakage: identical image content (SHA-256) or identical normalised
  text appearing in more than one split.

Only use datasets you own or are authorized to use locally. Never place private
or patient data in the repository, issues, PRs or external services.

## Synthetic handwriting dataset (no external downloads)

For a reproducible smoke experiment without real handwriting samples, the
project can generate a tiny local synthetic dataset of calligraphic line images
with deterministic wavy distortion and disjoint split phrases:

```bash
cd backend
../.venv/bin/python scripts/generate_handwriting_dataset.py \
  --output-dir ../datasets/handwriting --seed 20261220
```

These synthetic fixtures exercise the training pipeline only and must not be
presented as real handwriting quality evidence.

## Fine-tune the handwriting adapter (CPU, offline)

Install optional dependencies and prefetch the base model once (see
`docs/HANDWRITING.md`), then run:

```bash
cd backend
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
flock /tmp/docustruct-heavy.lock ../.venv/bin/python scripts/train_handwriting.py \
  --manifest ../datasets/handwriting/manifest.json \
  --base-model-dir ../model-cache/handwriting/trocr-small-handwritten \
  --output-dir ../model-cache/handwriting/finetuned-synthetic \
  --report-out ../experiments/handwriting/training-report.json \
  --seed 20261220 --epochs 2 --learning-rate 5e-5 --batch-size 2
```

The default configuration freezes the vision encoder and fine-tunes the
decoder with AdamW and token cross-entropy loss, keeping CPU time bounded. Use
`--unfreeze-encoder` only if you have time and resources to train the encoder.

The run:

1. validates the manifest and leakage rules;
2. evaluates CER/WER/latency/sample predictions on `validation` and `test`
   **before** training;
3. trains only on `train` and records per-step/epoch losses;
4. evaluates the same held-out splits **after** training;
5. saves a local checkpoint (`config.json`, processor/tokenizer files and
   `model.safetensors`) plus `artifact_manifest.json` with model version,
   config, seed, dataset fingerprint, metrics and weight SHA-256.

The checkpoint directory can be passed to the existing adapter as a local
model directory, e.g. `DOCUSTRUCT_HANDWRITING_MODEL_DIR=/path/to/checkpoint`.

## Artifact validation

`app.services.training.artifacts.load_handwriting_artifact` rejects missing
directories/manifests, unsupported schema or artifact types, missing metadata,
unsafe weight filenames, missing required model/tokenizer files, and SHA-256
mismatches with clear errors. This is integrity checking for trusted local
artifacts, not a sandbox for arbitrary downloaded models.

## Existing classification training and evaluation

The document classifier retains its existing reproducible workflow:

```bash
cd backend
../.venv/bin/python scripts/generate_dataset.py --out ../datasets/classification --per-family 40
../.venv/bin/python scripts/train_classifier.py
../.venv/bin/python scripts/evaluate_classifier.py
```

See `docs/RESEARCH_REPRODUCIBILITY.md` for evaluation commands.

## Limitations

- The built-in synthetic dataset is small and synthetic; CER/WER improvements
  on it do not establish real-world handwriting accuracy.
- Fine-tuning updates only the decoder by default; style adaptation is limited.
- Model weights, datasets, raw reports and checkpoints stay local/ignored and
  require explicit approval before any redistribution.
- Automatic retraining is out of scope.
