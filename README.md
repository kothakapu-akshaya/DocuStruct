# DocuStruct

An offline intelligent document processing system that turns printed
documents into structured, editable and searchable digital records using
machine learning and computer vision.

DocuStruct processes a single uploaded document at a time — images or scanned
PDFs — and produces OCR text, a document category, structured financial
fields, validation warnings, and exportable records. Everything runs locally
on CPU after initial setup.

## Status

Phase 6 adds local SQLite persistence and the document library API:
processing results are stored permanently, original OCR evidence and original
extracted values are preserved, manual field/line-item/category corrections
are recorded in an append-only history, financial values are revalidated after
correction, and stored documents can be searched, filtered, paginated,
retrieved, deleted and exported as CSV, JSON, XLSX or TXT.

Phase 5 adds layout-aware structured extraction and financial validation:
geometry-based line reconstruction, label/value association, line-item table
reconstruction, `Decimal` arithmetic checks, per-field evidence and confidence,
manual-review flags, a generic fallback, and an end-to-end
`POST /api/processing/process` that chains the existing OCR and trained
classifier. See [docs/EXTRACTION.md](docs/EXTRACTION.md).

Phase 4 adds custom-trained document classification: a reproducible synthetic
dataset with OCR-derived text and template-family isolation, TF-IDF
(word + character n-gram) features, genuinely trained Naive Bayes, Logistic
Regression and calibrated Linear SVM candidates, held-out evaluation, and a
verified model artifact loaded by `POST /api/classification/classify`.

Phase 3 provides bounded image/PDF loading, image-quality assessment, adaptive
preprocessing, and an OCR abstraction with real CPU engines (RapidOCR and
Tesseract), returning normalised text, bounding boxes and confidences through
`POST /api/ocr`.

The foundation from Phase 2 — repository structure, dependency management, a
FastAPI backend with a health endpoint, a React + TypeScript frontend shell,
baseline tests and CI — is unchanged.

## Repository layout

```
backend/     FastAPI application, configuration, API routes, tests
frontend/    React + TypeScript + Vite single-page application
docs/        Public architecture and setup notes
.github/     CI workflows
```

## Requirements

- Python 3.13
- Node.js 22.12+ (24 LTS or 26.x tested)
- A local SQLite library (bundled with Python)
- Tesseract 5 with the `eng` language data (optional fallback engine; the
  default RapidOCR engine ships its ONNX models inside the wheel)

OCR model files are downloaded or bundled locally and stored outside Git
(`model-cache/`, ignored). No document data leaves the machine.

## Backend setup

```bash
cd backend
python3 -m venv ../.venv
source ../.venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API is available at `http://127.0.0.1:8000`, interactive docs at
`http://127.0.0.1:8000/api/docs`.

Health check:

```bash
curl http://127.0.0.1:8000/api/health
```

OCR:

```bash
curl -F "file=@page.png" -F "engine=rapidocr" http://127.0.0.1:8000/api/ocr
```

Available engines are listed at `GET /api/ocr/engines`. Each page returns the
normalised text, lines/tokens with bounding boxes, per-token confidence and the
quality metrics that drove preprocessing.

## Document classification

The classifier categorises OCR text as `invoice`, `bill`, `receipt` or
`general_document`. It is trained on project-generated synthetic documents;
the reported metrics are synthetic-only and are not real-world accuracy.

Train and install the model locally (generated data and artifacts stay in
ignored directories):

```bash
cd backend
# optional: --ocr-per-family 1 adds genuinely OCR-derived records
../.venv/bin/python scripts/generate_dataset.py --out ../datasets/classification --per-family 40
../.venv/bin/python scripts/train_classifier.py
../.venv/bin/python scripts/evaluate_classifier.py
```

`scripts/train_classifier.py` selects a model using validation macro-F1 only,
evaluates the held-out test split once, verifies the artifact hash, and writes
`model-cache/classification/manifest.json`.

Classify text:

```bash
curl -X POST http://127.0.0.1:8000/api/classification/classify \
  -H 'Content-Type: application/json' \
  -d '{"text": "INVOICE No: INV-1001 ... Total Due: 120.00 ..."}'
```

The response contains the predicted category, model version, calibrated
confidence, top alternatives, uncertainty reasons, `review_required` and a
downstream `route` (`financial_extraction` or `generic_extraction`). If no
verified model is installed the endpoint returns `503`; empty or unreadable
text returns `422`. Model metadata is available at
`GET /api/classification/model`.

Serialized models use joblib/pickle and are only loaded from the application's
configured model directory after a manifest SHA-256 check. Never point the
service at an untrusted artifact.

## Structured extraction and validation

`POST /api/processing/process` runs the complete local pipeline:

```
image / scanned PDF → OCR → classification → layout-aware extraction
                    → line items → Decimal validation → review flags
```

```bash
curl -F "file=@invoice.png" http://127.0.0.1:8000/api/processing/process
```

The response preserves the original OCR lines and boxes, and adds structured
fields (`merchant`, `customer`, `document_id`, `document_date`, tax IDs,
subtotal, discount, tax, adjustments, total, currency), reconstructed line
items, validation checks with tolerances, per-field evidence/confidence and a
manual-review summary. Missing values stay `null`; arithmetic mismatches are
flagged and never silently corrected. `GET /api/processing/schema` describes
the contract, and non-financial documents use the generic extraction fallback.

## Document library and export

`POST /api/documents` runs the same pipeline and stores the upload, original
OCR, original extraction and effective (corrected) extraction in local SQLite.
Original evidence is preserved; corrections are append-only.

```bash
# store a processed document
curl -F "file=@invoice.png" http://127.0.0.1:8000/api/documents

# list/search/filter
curl "http://127.0.0.1:8000/api/documents?q=INV-2026&category=invoice&limit=20&offset=0"

# correct a field (financial values are revalidated)
curl -X POST http://127.0.0.1:8000/api/documents/<id>/corrections \
  -H 'Content-Type: application/json' \
  -d '{"fields":[{"field":"total","value":"40.70"}],"reason":"manual review"}'

# export
curl -L "http://127.0.0.1:8000/api/documents/<id>/export?format=csv" -o document.csv
curl -L "http://127.0.0.1:8000/api/documents/export?format=xlsx" -o documents.xlsx
```

Run the ground-truth extraction evaluation:

```bash
cd backend
../.venv/bin/python scripts/evaluate_extraction.py --documents 60 --ocr 6
```

Synthetic results are generated data and are not real-world accuracy claims.
See [docs/EXTRACTION.md](docs/EXTRACTION.md).

## Frontend setup

```bash
cd frontend
npm ci
npm run dev
```

Vite serves the app at `http://127.0.0.1:5173` and proxies `/api` requests to
the backend on port 8000.

## Tests

```bash
# backend
cd backend && source ../.venv/bin/activate && pytest

# frontend
cd frontend && npm test
```

Production build:

```bash
cd frontend && npm run build
```

## Configuration

Backend settings use the `DOCUSTRUCT_` environment prefix and may be supplied
through a local `.env` file. See `backend/.env.example`. Never commit real
secrets.

The application binds to `127.0.0.1` by default. It has no authentication
because it is a single-user local application.

## License

MIT — see [LICENSE](LICENSE).
