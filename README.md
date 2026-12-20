# DocuStruct

Offline intelligent document digitization and structured information extraction for printed English documents.

DocuStruct is a local, CPU-only, single-user web application that turns uploaded images/scanned PDFs into editable, searchable, validated, and exportable records. It combines OCR, a custom-trained document classifier, layout-aware financial extraction, confidence/review flags, and a local SQLite document library.

## Scope (current MVP + expansion)

- **Supported input:** single document upload (JPEG/PNG/common image formats, scanned PDF), bounded limits.
- **Primary documents:** invoices, bills, receipts.
- **Secondary:** general printed documents via generic extraction fallback.
- **Expansion:** templates, schema-driven extraction, handwriting/mixed OCR, MediScript medical templates, custom training workflows.
- **Offline/local:** runs on localhost after setup; no paid APIs/cloud inference.
- **No auth / single user / no batch uploads** (by design).

## Actual capabilities

- Upload and process a document (image or scanned PDF).
- Image quality assessment + adaptive preprocessing (resize/CLAHE/unsharp/deskew as needed).
- OCR with engine abstraction: **RapidOCR** (default/primary on this host) and **Tesseract** (baseline/fallback).
- Optional offline CPU **handwriting/mixed OCR prototype** (pretrained TrOCR small, opt-in, disabled by default): [docs/HANDWRITING.md](docs/HANDWRITING.md). Controlled by `DOCUSTRUCT_ENABLE_HANDWRITING_OCR` feature flag.
- Offline **custom model training/evaluation workflow** (validated dataset manifests, CPU handwriting fine-tuning, verified artifacts): [docs/TRAINING.md](docs/TRAINING.md). Controlled by `DOCUSTRUCT_ENABLE_TRAINING_WORKFLOWS` feature flag.
- Template-driven extraction with versioned schemas (`built_in.financial`, `built_in.mediscript`, custom templates): [docs/TEMPLATES.md](docs/TEMPLATES.md). Controlled by `DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION` feature flag.
- Custom-trained scikit-learn classifier (`invoice`, `bill`, `receipt`, `general_document`) with uncertainty/review routing.
- Layout-aware financial extraction (fields + line items) with evidence bboxes, confidence, and Decimal validation.
- Generic extraction fallback for non-financial/general documents.
- Side-by-side verification UI (document preview + OCR text + editable fields/line items + evidence highlight).
- Manual corrections with append-only history; original OCR/extraction preserved.
- Local SQLite persistence, search/filter/pagination, review queue, delete.
- Export: CSV, JSON, XLSX, TXT (per-document and filtered library export).
- Light/dark theme.
- Reproducible evaluation scripts (synthetic/authorized data; see limitations).
- MediScript-compatible medical template pack with mandatory human verification gate before export/finalization.

## Architecture (high level)

```mermaid
flowchart LR
  U[Browser UI\nReact + Vite + TypeScript] -->|/api HTTP| A[FastAPI backend]
  A --> P[Processing pipeline]
  P --> Q[Quality + preprocessing\nOpenCV/Pillow]
  P --> O[OCR engines\nRapidOCR / Tesseract]
  P --> C[Classifier\nTF-IDF + sklearn model]
  P --> E[Extraction + validation\nlayout-aware / generic]
  A --> D[(SQLite\nlocal storage/docustruct.db)]
  A --> F[(Local file storage\nstorage/uploads)]
  A --> M[(Local model cache\nmodel-cache/)]
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Expansion contract: [docs/EXPANSION_ARCHITECTURE.md](docs/EXPANSION_ARCHITECTURE.md).

## Repository layout

```text
backend/    FastAPI app, services, DB, scripts, tests
frontend/   React + TypeScript + Vite SPA
docs/       Public documentation
.github/    CI workflows
```

## Prerequisites

- Python 3.13 (project tested on 3.13.5)
- Node.js 22.12+ (24 LTS recommended; 26.x also works)
- Tesseract OCR binary + English data (`tesseract-ocr`, `tesseract-ocr-eng`) for the Tesseract engine
- Linux/local machine (CPU-only)

Notes:
- RapidOCR ONNX models are bundled in the Python package wheel used by this project.
- The classifier model is loaded from local `model-cache/classification/` (not committed). If missing, classification/processing endpoints return a model-unavailable error.
- No external network is required for document processing after dependencies/models are available locally.

## Local setup

### 1) Backend

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r backend/requirements-dev.txt
mkdir -p storage
cd backend
DOCUSTRUCT_STORAGE_DIR=../storage \
DOCUSTRUCT_DATABASE_URL=sqlite:///$(pwd)/../storage/docustruct.db \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API: `http://127.0.0.1:8000`  
Docs (Swagger): `http://127.0.0.1:8000/api/docs`  
Health: `http://127.0.0.1:8000/api/health`

### 2) Frontend

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

UI: `http://127.0.0.1:5173` (Vite proxies `/api` to `http://127.0.0.1:8000`).

## Offline model preparation

1. Install Python dependencies into `.venv` (includes RapidOCR/onnxruntime).
2. Train or place a verified classifier artifact in `model-cache/classification/`:

```bash
cd backend
../.venv/bin/python scripts/generate_dataset.py --out ../datasets/classification --per-family 40
../.venv/bin/python scripts/train_classifier.py
../.venv/bin/python scripts/evaluate_classifier.py
```

Generated datasets, experiments, DB files, uploads, and model artifacts are local/ignored by Git.

## Usage (quick)

- Open the UI, upload an image/PDF, and wait for processing.
- Review extracted fields/line items side-by-side with OCR text and evidence boxes.
- Edit fields/items, add a correction reason, and save (corrections are append-only; originals preserved).
- Use Library/Review Queue filters and export CSV/JSON/XLSX/TXT.

Detailed user guide: [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## API (summary)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/ocr/engines` | Available OCR engines |
| POST | `/api/ocr` | OCR only (image/PDF) |
| GET | `/api/classification/model` | Installed classifier metadata |
| POST | `/api/classification/classify` | Classify text |
| GET | `/api/processing/schema` | Extraction/validation schema |
| POST | `/api/processing/process` | OCR + classify + extract (no persistence) |
| POST | `/api/documents` | Process and store document |
| GET | `/api/documents` | List/search/filter documents |
| GET | `/api/documents/export` | Export filtered library |
| GET | `/api/documents/{id}` | Document detail |
| PATCH | `/api/documents/{id}` | Category override |
| POST | `/api/documents/{id}/corrections` | Save corrections |
| GET | `/api/documents/{id}/corrections` | Correction history |
| GET | `/api/documents/{id}/file` | Original file |
| GET | `/api/documents/{id}/export` | Export one document |
| DELETE | `/api/documents/{id}` | Delete document |

Full API docs: [docs/API.md](docs/API.md) and live Swagger at `/api/docs`.

## Database

Local SQLite with `documents` and `corrections` tables. Originals are immutable; corrections are append-only. See [docs/DATABASE.md](docs/DATABASE.md).

## ML methodology and research

- Classifier: TF-IDF (word 1-2 + char_wb 3-5) features; candidates compared (MultinomialNB, LogisticRegression, calibrated LinearSVC); validation macro-F1 selection.
- Extraction: deterministic layout-aware rules/geometry + Decimal validation (not an ML extractor).
- Evaluation scripts are reproducible and use authorized synthetic/local data.

See [docs/ML_METHODOLOGY.md](docs/ML_METHODOLOGY.md) and [docs/RESEARCH_REPRODUCIBILITY.md](docs/RESEARCH_REPRODUCIBILITY.md).

## Measured evaluation (synthetic/authorized data only)

Phase 9 ran real experiments with fixed seed (`20261212`) on project-generated/local authorized synthetic data only (no real documents). These numbers are **not real-world accuracy**.

- OCR (18 cases/condition): Tesseract raw CER/WER 0.000873/0.005208 (521.7ms mean) vs RapidOCR raw 0.00305/0.034449 (2194.2ms); preprocessing improved RapidOCR slightly on this set, no CER/WER change for Tesseract.
- Classification (synthetic held-out n=164): accuracy 1.0, macro-F1 1.0; ECE 0.246576; Brier 0.089049; noise low/med/high macro-F1 1.0; OOD probes review-flagged 5/5.
- Extraction (synthetic n=120): layout-aware vs text-only baseline field micro-F1 1.0 vs 0.7371; validation accuracy 1.0 vs 0.7833; inconsistent detection 1.0 vs 0.75; line-item F1 1.0 vs 1.0.

See [docs/RESEARCH_REPRODUCIBILITY.md](docs/RESEARCH_REPRODUCIBILITY.md) for commands and limitations.

## Tests

```bash
# backend
. .venv/bin/activate
cd backend
pytest -q

# frontend
cd frontend
npm test
npm run build
```

## Known limitations

- No real-world labeled document evaluation; reported metrics are synthetic/small-sample.
- OCR/extraction quality on real scans may differ substantially.
- Classification confidence is not calibrated on real documents.
- PaddleOCR is not usable on the reference dev host (Paddle/PIR issue); RapidOCR+Tesseract are used.
- PDF evidence overlay is metadata-only in UI (image bbox overlay supported).
- Search is SQLite LIKE (no FTS/ranking).
- No authentication, no multi-user support, no batch upload.
- Handwriting support is an optional English line-level prototype with synthetic-only measurements and a licensing caveat; no real-world handwriting accuracy claim and no non-English support.
- Correction API covers exposed field/line-item/category edits; not every possible schema field has a dedicated endpoint.
- Local storage is unencrypted (single-user local MVP).

## Security & privacy notes

- Binds to `127.0.0.1` by default.
- No secrets committed; config via `DOCUSTRUCT_` env vars / local `.env`.
- Uploaded files and DB are stored locally under ignored `storage/`.
- Model artifacts are treated as trusted local files (manifest/hash checked by app loader).

## License

MIT — see [LICENSE](LICENSE).
