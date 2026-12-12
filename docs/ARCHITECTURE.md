# Architecture

DocuStruct is a single-user, offline, CPU-only application. This document
describes the Phase 2 foundation; later phases add OCR, classification,
extraction and persistence services behind the interfaces sketched here.

## High-level shape

```
┌──────────────────────────────┐
│  React SPA (frontend/)       │
│  dashboard, verification UI  │
└──────────────┬───────────────┘
               │ HTTP /api (JSON, multipart)
┌──────────────▼───────────────┐
│  FastAPI app (backend/)      │
│  api → services → storage    │
└──────────────┬───────────────┘
               │
   SQLite, local files, OCR engines, model artifacts
```

The frontend and backend are separate processes in development and can be
served from one origin in production. The API binds to `127.0.0.1` by default
because the application is local and single-user.

## Backend layers

| Layer | Location | Responsibility |
| --- | --- | --- |
| Entry point | `backend/app/main.py` | Application factory, middleware, router mounting |
| Configuration | `backend/app/core/config.py` | Environment-driven settings (`DOCUSTRUCT_` prefix) |
| API | `backend/app/api/` | HTTP routes, request/response schemas |
| Services | `backend/app/services/` | Document loading, quality assessment, preprocessing, OCR, classification, extraction, corrections, persistence, export |
| Persistence | `backend/app/db/` | SQLite engine/session, document/correction models, repository queries |
| Tests | `backend/tests/` | API and service tests |

Rules:

- Routes validate input and delegate; business logic does not live in route
  handlers.
- Services depend on interfaces, not concrete engines, so OCR engines stay
  interchangeable and comparable.
- Settings come from `Settings`; no hard-coded paths or credentials.
- No module imports another module's internals directly; cross-cutting
  behaviour goes through the API or a service interface.

## Frontend layers

| Layer | Location | Responsibility |
| --- | --- | --- |
| Entry | `frontend/src/main.tsx` | React root |
| Screens | `frontend/src/App.tsx` | Dashboard shell and state |
| API client | `frontend/src/lib/api.ts` | Typed calls to the backend |
| Tests | `frontend/src/*.test.tsx` | Component and integration tests |

Vite proxies `/api` to `http://127.0.0.1:8000` during development, so the
frontend uses relative URLs and avoids CORS in normal use.

## Current API surface

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness probe: status, service name, version |
| GET | `/api/ocr/engines` | List OCR engines available on this host |
| POST | `/api/ocr` | Decode, assess, preprocess and OCR an image or PDF |
| GET | `/api/classification/model` | Describe the installed classifier |
| POST | `/api/classification/classify` | Classify normalised OCR text |
| GET | `/api/processing/schema` | Describe extraction, validation and review contract |
| POST | `/api/processing/process` | OCR, classify and structurally extract one document |
| POST | `/api/documents` | Process and permanently store one document |
| GET | `/api/documents` | Search, filter and paginate stored documents |
| GET | `/api/documents/export` | Export the filtered document library |
| GET | `/api/documents/{id}` | Retrieve one stored document |
| PATCH | `/api/documents/{id}` | Override the document category |
| POST | `/api/documents/{id}/corrections` | Apply manual corrections and revalidate |
| GET | `/api/documents/{id}/corrections` | List append-only correction history |
| GET | `/api/documents/{id}/file` | Retrieve the stored original file |
| GET | `/api/documents/{id}/export` | Export one stored document |
| DELETE | `/api/documents/{id}` | Delete one stored document and its file |
| GET | `/api/docs` | Interactive OpenAPI documentation |
| GET | `/api/openapi.json` | OpenAPI schema |

`POST /api/ocr` accepts a multipart upload (`file`) plus optional `engine`,
`preprocess` and `language` form fields. It returns per-page quality metrics,
applied preprocessing steps, and lines/tokens with bounding boxes and
confidences.

## OCR pipeline

```
upload bytes
  → load_document        (bounded decode: size, pixels, PDF page/DPI limits)
  → assess_quality       (brightness, Otsu contrast, Laplacian sharpness)
  → preprocess           (conditional resize, CLAHE, unsharp mask, deskew)
  → OcrEngine.recognize  (RapidOCR default, Tesseract fallback)
  → OcrResult            (lines, tokens, bboxes, confidence, normalised text)
```

Engines implement a small protocol (`is_available`, `recognize`) and are
registered by name, so adding an engine does not change the API or routes.

## Classification pipeline

```
OCR normalised text
  → normalise_for_classification   (NFKC, case fold, whitespace collapse)
  → TF-IDF word (1–2) + char_wb (3–5) feature union
  → selected classifier            (MultinomialNB / LogisticRegression /
                                    calibrated LinearSVC)
  → probability, margin, review_required, route
```

The classifier is a project-trained scikit-learn pipeline persisted with
joblib. Loading requires a matching SHA-256 manifest and a valid schema;
artifacts are only read from the configured model directory. Training data,
splits and metrics are produced by public scripts under `backend/scripts/`;
generated datasets, experiment results and model binaries remain in ignored
local storage.

Uncertain predictions (`confidence < review_threshold` or a narrow top-1 vs
top-2 margin) are marked `review_required` and routed to generic extraction.
Uncalibrated decision scores are never exposed as probabilities.

## Extraction pipeline

```
OcrResult pages + classifier route
  → reconstruct_layout       (row merge, proportional word boxes)
  → label/value association  (explicit synonyms, same-line then below)
  → line-item reconstruction (header columns, continuation rows, math check)
  → Decimal validation       (line math, subtotal sum, totals reconciliation)
  → confidence + review flags
  → ExtractionResult         (fields, items, evidence, validation, review)
```

Financial extraction is applied only for `invoice`, `bill` and `receipt` when
the classifier route is `financial_extraction`; everything else uses the
generic fallback. `ProcessingResult` keeps the full original OCR output next to
the structured record. Extraction is deterministic and rule/geometry-based;
the trained classifier remains the only ML component in this path.

Future phases add document CRUD, persistence, correction collection and export
routes under the same `/api` prefix.

## Dependency management

- Backend: exact pins in `backend/requirements.txt`; development tools in
  `backend/requirements-dev.txt`; installed into a project-local virtual
  environment (never the system interpreter).
- Frontend: exact pins in `frontend/package.json`, resolved by
  `frontend/package-lock.json` and installed with `npm ci`.
- Runtime versions: Python 3.13; Node `>=22.12` (24 LTS recommended, 26.x
  supported by the toolchain).

## Testing and CI

- `pytest` covers API behaviour against an in-process `TestClient`.
- `vitest` + Testing Library cover the UI and the API client contract.
- GitHub Actions runs backend tests, frontend build and tests, and a privacy
  check that private instruction files are never tracked.

## Non-goals in Phase 2

Upload handling, OCR, preprocessing, classification, extraction, database
models, exports, authentication and deployment automation are out of scope
and arrive in later phases.

## Phase 3 scope boundaries

Implemented: bounded image/PDF loading, quality assessment, adaptive
preprocessing, OCR abstraction and two real engines.

Deliberately not implemented in Phase 3: classification, financial-field
extraction, database persistence, export and dataset acquisition.

## Phase 4 scope boundaries

Implemented: reproducible synthetic dataset generation, template-family
splits, OCR-derived training samples, TF-IDF features, three trained model
families plus baselines, validation-based selection, held-out evaluation,
verified artifact serialization and a classification API.

Deliberately not implemented in Phase 4: financial-field extraction, line
items, persistence, exports and frontend redesign. Phase 5 onward.

## Phase 6 scope boundaries

Implemented: SQLite document/correction persistence, stored original uploads,
document CRUD/search/filter/pagination, manual corrections with append-only
history, category overrides, financial revalidation after correction, and
CSV/JSON/XLSX/TXT export with spreadsheet-safe values.

Deliberately not implemented in Phase 6: frontend dashboard changes, batch
uploads, authentication, cloud sync and model retraining. Phase 7 onward.
