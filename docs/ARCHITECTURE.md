# Architecture

DocuStruct is a single-user, offline, CPU-only document processing application. It runs locally (default `127.0.0.1`) and processes one document at a time.

## System context

```mermaid
flowchart TB
  User[Local user / browser] --> FE[Frontend SPA\nReact + TypeScript + Vite]
  FE -->|HTTP /api| BE[FastAPI backend]
  BE --> OCR[OCR engines\nRapidOCR default, Tesseract fallback]
  BE --> ML[Classifier artifact\nTF-IDF + scikit-learn]
  BE --> DB[(SQLite\ndocustruct.db)]
  BE --> FS[(Local file storage\nuploads/)]
  BE --> MC[(Model cache\nmodel-cache/)]
```

## Component architecture

```mermaid
flowchart LR
  subgraph Frontend
    UI[App.tsx dashboard]
    APIClient[lib/api.ts]
    Types[types.ts]
    UI --> APIClient
  end

  subgraph Backend
    R[API routes] --> S[Services]
    S --> O[OCR + preprocessing]
    S --> C[Classification]
    S --> X[Extraction + validation]
    S --> L[Library/corrections/export]
    L --> Repo[DB repository]
    Repo --> DB[(SQLite)]
    L --> Store[(Stored files)]
  end

  APIClient -->|JSON/multipart| R
```

## Backend layers

| Layer | Location | Responsibility |
|---|---|---|
| Entry point | `backend/app/main.py` | FastAPI app, CORS, router mounting, lifespan DB init |
| Configuration | `backend/app/core/config.py` | `DOCUSTRUCT_` env settings (paths, limits, thresholds) |
| API | `backend/app/api/` | HTTP validation/orchestration only |
| Ingestion & normalization | `backend/app/services/ingestion/` (facade `documents.py`) | Content-based format detection, bounded chunked upload read, size/page/pixel/total-pixel limits, PDF rendering, EXIF orientation and scale normalization, per-page provenance metadata |
| OCR/preprocess | `backend/app/services/ocr*`, `preprocess.py`, `quality.py` | Consume normalized pages, quality assessment, adaptive preprocessing, OCR engines |
| Classification | `backend/app/services/classification/` | Text normalization, feature pipeline, model load/predict, review routing |
| Extraction | `backend/app/services/extraction/` | Layout reconstruction, field/line-item extraction, Decimal validation |
| Processing | `backend/app/services/processing.py` | End-to-end OCR→classify→extract orchestration |
| Persistence/library | `backend/app/services/documents.py`, `library.py`, `corrections.py`, `export.py`, `db/` | SQLite storage, search, corrections, exports |
| Tests | `backend/tests/` | Pytest API/service tests |

Design rules:
- Routes validate input and delegate; no business logic in handlers.
- OCR engines implement a small interface and are selected by name.
- Original OCR/extraction payloads are preserved; corrections are append-only.
- Model loading is restricted to configured local directory + manifest/hash checks.

## Frontend structure

| Layer | Location | Responsibility |
|---|---|---|
| Entry | `frontend/src/main.tsx` | React bootstrap |
| UI | `frontend/src/App.tsx` | Upload, library/review queue, detail view, editing, exports, theme |
| API client | `frontend/src/lib/api.ts` | Typed REST calls |
| Types | `frontend/src/types.ts` | API/UI types |
| Styles | `frontend/src/index.css` | Responsive light/dark styling |
| Tests | `frontend/src/*.test.tsx` | Vitest + Testing Library |

Vite dev server proxies `/api` to `http://127.0.0.1:8000`.

## Processing flow

```mermaid
sequenceDiagram
  participant UI as Frontend
  participant API as FastAPI
  participant OCR as OCR/Preprocess
  participant CLF as Classifier
  participant EXT as Extraction
  participant DB as SQLite/Storage

  UI->>API: POST /api/documents (multipart file)
  API->>OCR: load + quality + preprocess + recognize
  OCR-->>API: OcrResult (text, lines, bboxes, confidence)
  API->>CLF: classify(normalized text)
  CLF-->>API: category, confidence, review_required, route
  API->>EXT: extract(fields/items/validation)
  EXT-->>API: ExtractionResult
  API->>DB: store file + original OCR/classification/extraction + current extraction
  API-->>UI: stored document detail
```

## OCR pipeline

```text
upload bytes
  -> read_upload_bounded (chunked, max upload bytes)
  -> load_document / ingestion (content-based type detection; size/page/pixel/
     total-pixel limits; PDF render via pypdfium2; upright RGB pages normalized
     to a bounded longest side; per-page size/dpi/render/rotation metadata)
  -> assess_quality (brightness, Otsu contrast, Laplacian sharpness)
  -> preprocess (conditional resize, CLAHE, unsharp mask, deskew)
  -> OcrEngine.recognize (RapidOCR default, Tesseract fallback)
  -> OcrResult (lines/tokens/bboxes/confidence/normalized text + page metadata)
```

## Classification pipeline

```text
OCR normalized text
  -> normalize_for_classification
  -> TF-IDF (word 1-2 + char_wb 3-5)
  -> sklearn model (selected by validation macro-F1)
  -> calibrated confidence/margin (when supported)
  -> review_required + route (financial_extraction | generic_extraction)
```

## Extraction pipeline

```text
OcrResult pages + category/route
  -> reconstruct_layout (rows/words/boxes)
  -> label-value association (synonyms, same-line/below-line)
  -> line-item table reconstruction (header/columns/continuations)
  -> Decimal validation (line math, subtotal sum, totals reconciliation)
  -> confidence + review flags
  -> ExtractionResult (fields, items, evidence, validation, review)
```

Financial extraction is used for invoice/bill/receipt routes; generic extraction is used otherwise.

## Persistence model

```mermaid
erDiagram
  DOCUMENTS ||--o{ CORRECTIONS : has
  DOCUMENTS {
    string id PK
    string filename
    string stored_name
    string source_type
    int page_count
    int file_size
    string sha256
    string category
    string category_override
    string route
    bool financial
    bool review_required
    string validation_status
    text original_ocr_json
    text classification_json
    text original_extraction_json
    text current_extraction_json
    text processing_json
    text search_text
    string created_at
    string updated_at
  }
  CORRECTIONS {
    int id PK
    string document_id FK
    string target_type
    string target_name
    int item_index
    text old_value
    text new_value
    string reason
    string created_at
  }
```

## Security/privacy boundaries

- Binds to localhost by default; no authentication (single-user local MVP).
- CORS restricted to configured local origins.
- Upload limits enforced (bounded chunked upload read, size/pages/per-page pixels/total pixels/PDF DPI caps, normalized longest side); corrupt or unsupported input fails safely.
- Ingestion records per-page provenance (index, size, DPI/render info, rotation, normalization scale) and OCR preserves it in responses without changing existing fields.
- No cloud APIs; document processing is local.
- Model artifacts loaded only from configured local directory; manifest/hash validated.
- Local DB/uploads are stored under ignored `storage/`.

## Expansion contract

The planned expansion program (E01-E17, issues #10-#26) is governed by [docs/EXPANSION_ARCHITECTURE.md](EXPANSION_ARCHITECTURE.md). That contract defines module boundaries, compatibility/versioning rules, additive SQLite migration strategy, privacy/security constraints, and non-regression requirements (existing financial extraction, stored documents, and offline CPU operation must be preserved).

## Known architectural limitations

- SQLite LIKE search (no FTS5 ranking).
- Synchronous processing endpoint (single request does CPU work).
- No job queue/batch processing.
- PDF evidence overlay in UI is metadata-only (no rendered PDF canvas overlay).
- No encryption-at-rest for local DB/files.
- Real-world OCR/classification/extraction quality not validated on real labeled datasets.
- Optional expansion pipelines (template-driven extraction, handwriting/mixed OCR, MediScript medical templates, custom training) are opt-in behind feature flags and may add latency/resource usage when enabled.
