# DocuStruct

An offline intelligent document processing system that turns printed
documents into structured, editable and searchable digital records using
machine learning and computer vision.

DocuStruct processes a single uploaded document at a time — images or scanned
PDFs — and produces OCR text, a document category, structured financial
fields, validation warnings, and exportable records. Everything runs locally
on CPU after initial setup.

## Status

Phase 3 adds bounded image/PDF loading, image-quality assessment, adaptive
preprocessing, and an OCR abstraction with real CPU engines (RapidOCR and
Tesseract), returning normalised text, bounding boxes and confidences through
`POST /api/ocr`. Classification, financial extraction, persistence and export
remain in later phases.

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
