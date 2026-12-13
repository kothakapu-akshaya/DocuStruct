# Expansion Architecture & Compatibility Contract (E01 / #10)

Status: Accepted for planning/implementation guidance (2026-12-13)  
Scope: Expansion program E01-E17 (#10-#26). This document is an architecture/compatibility contract only; it does not implement features.

## Context

DocuStruct MVP (Phases 0-10) is a local, offline, CPU-only, single-user document system with:
- FastAPI backend (`/api`) and React frontend.
- OCR + preprocessing (RapidOCR primary, Tesseract fallback).
- Document classification (invoice/bill/receipt/general_document) with review routing.
- Financial and generic extraction with evidence/confidence/validation.
- SQLite persistence (`documents`, `corrections`), local file storage, and CSV/JSON/XLSX/TXT exports.

The expansion adds broader digitization, schema/template-driven extraction, handwriting/mixed support, custom training workflows, MediScript-compatible medical templates, search/review/export enhancements, and a later UI redesign. Existing behavior must remain stable.

## Non-regression requirements (mandatory)

These constraints apply to every follow-up issue (#11-#26):

- **Preserve existing financial extraction**: existing invoice/bill/receipt fields, line items, validation flags, evidence/confidence behavior, and correction flow remain supported.
- **Preserve stored documents**: existing SQLite rows, stored upload files, original OCR/extraction payloads, and correction history remain readable after migrations.
- **Offline CPU-only operation**: no cloud inference, no paid APIs, no required external network service for core processing. Any optional heavier model is separately evaluated and opt-in; default path remains CPU/offline.
- **Localhost-only default**: API binds to `127.0.0.1` by default; no auth/multi-user expansion is implied.
- **No private/sensitive data publication**: no medical samples, PHI, personal documents, secrets, tokens, or private research artifacts in git/issues/PRs/logs.
- **No fabricated results**: metrics/accuracy claims only from real executed evaluations with documented commands and datasets.

## Target module boundaries

The existing backend layout (`api/`, `core/`, `db/`, `services/`) is retained. Expansion adds focused modules behind stable service interfaces.

| Area | Current responsibility (MVP) | Expansion target boundary | Primary follow-ups |
|---|---|---|---|
| API layer | Route validation/orchestration (`/health`, `/ocr`, `/classification`, `/processing`, `/documents`) | Keep existing routes stable; add versioned/additive v2 routes for templates, schema-driven extraction, review, training/job status as needed | #11 #15 #16 #17 #19 #20 #21 #22 #23 |
| Ingestion & normalization | `load_document`, PDF render, image decode, size/page/pixel limits | `services/ingestion/` (or equivalent) owns format detection, page normalization, rendering metadata, and per-page provenance; OCR consumes normalized pages | #12 #13 |
| OCR & preprocessing | `services/ocr*`, `preprocess.py`, `quality.py` | Engine adapters expose capabilities (printed/handwritten/mixed, confidence, bbox/structure support); preprocessing/quality recorded per page; full-text/layout output is first-class | #13 #19 |
| Classification & routing | `services/classification/` (4 labels + review route) | Classification becomes metadata/routing enrichment; expanded profile labels map to templates but never gate full-text extraction; unknown/review fallback preserved | #11 #16 #17 #19 |
| Schema/template registry | None (hard-coded financial/generic extraction) | `services/templates/` stores versioned template/schema definitions (fields, tables, validation rules, labels, locale hints, provenance) with CRUD/validation | #11 #15 #21 |
| Extraction engine | `services/extraction/` financial + generic | `services/extraction/` splits into deterministic layout/field/table utilities plus schema-driven extractor; financial extractor remains a built-in template/adapter; NER/context signals are optional evidence-backed enrichments | #15 #16 #17 #18 #21 |
| Training & evaluation | Standalone scripts for classification/OCR evaluation | `services/training/` or scripts + registries for dataset manifests, training runs, metrics, and model artifacts; no runtime training required for normal API startup | #11 #20 #25 #26 |
| Storage & migrations | SQLAlchemy models + `init_db()` create-all | Additive migrations/versioned records for templates, document versions/runs, dynamic field values, audit metadata; repository layer hides schema details | #11 #22 #23 |
| Export | CSV/JSON/XLSX/TXT for current document model | Export adapters consume a normalized document+extraction record; template-aware exports preserve existing columns and add schema-aware columns/sheets safely | #18 #22 |
| Frontend | Single-page dashboard (`App.tsx`) | Keep existing flows working during backend expansion; redesign after stable APIs to support template selection, dynamic forms/tables, evidence, review queue, training/eval views | #24 |
| Security/privacy controls | Local paths, upload limits, hash-checked model artifact loading | Extend validation to templates/datasets/model manifests/imports; explicit sensitive-data handling rules and redaction-safe logs/errors | #11 #12 #20 #21 #25 |

## Target data flow

```mermaid
flowchart TB
  U[Local user] --> FE[Frontend]
  FE -->|multipart/JSON| API[FastAPI routes]

  subgraph Processing
    ING[Ingestion & normalization] --> OCR[OCR/layout engine adapter]
    OCR --> FT[Full-text + layout + confidence]
    FT --> CLS[Optional classification/profile enrichment]
    FT --> EX[Schema/template-driven extraction]
    CLS --> EX
    TPL[Template/schema registry] --> EX
    EX --> VAL[Validation + review flags]
  end

  API --> ING
  VAL --> STORE[Storage/repository]
  FT --> STORE
  STORE --> DB[(SQLite)]
  STORE --> FS[(Local uploads/artifacts)]
  API --> EXP[Export adapters]
  EXP --> U
```

### Flow rules

1. **Ingestion is deterministic and bounded**: validate type/size/pages/pixels before expensive work.
2. **OCR produces canonical page output**: full text, blocks/lines/words (where available), bboxes, confidences, engine/preprocess metadata.
3. **Classification is advisory**: it may suggest a template/profile or review priority; full-text extraction still runs.
4. **Extraction is schema-driven**: a selected template/profile maps evidence-backed fields/tables; missing values remain null/flagged.
5. **Validation is explicit**: rule failures produce statuses/review reasons; they never silently rewrite source evidence.
6. **Persistence is append/audit friendly**: originals and correction history are preserved; derived/current views are versioned.

## API and compatibility contract

### Existing endpoints (must remain compatible)

| Endpoint | Current contract | Compatibility rule |
|---|---|---|
| `GET /api/health` | Liveness/version JSON | Keep path and fields (`status`, `service`, `version`). |
| `GET /api/ocr/engines` | Lists available engines | Keep response shape; engines may be added. |
| `POST /api/ocr` | OCR image/PDF (`file`, `engine`, `preprocess`, `language`) | Keep request fields and top-level OCR payload; additive metadata allowed. |
| `GET /api/classification/model` | Model metadata/availability | Keep path; additive metadata (version/labels/capabilities) allowed. |
| `POST /api/classification/classify` | Classify text (`text`, optional `review_threshold`) | Keep request/response semantics; expanded labels must not break existing clients. |
| `GET /api/processing/schema` | Extraction schema metadata | Keep path; may expose built-in financial schema or a compatibility view. |
| `POST /api/processing/process` | End-to-end OCR→classify→extract (no persistence) | Keep path and core fields (`ocr`, `classification`, `extraction`, `timings`); additive fields allowed. |
| `POST /api/documents` | Process + persist document | Keep multipart contract and stored-document response shape. |
| `GET /api/documents` | List/search/filter/paginate | Keep existing query params and response envelope (`items`, `total`, `limit`, `offset`, `page`, `pages`). |
| `GET /api/documents/export` | Export filtered library | Keep existing formats/filters; new formats/fields must be additive or explicitly versioned. |
| `GET /api/documents/{document_id}` | Document detail | Keep core fields; additive fields allowed. |
| `PATCH /api/documents/{document_id}` | Category override | Keep request/response behavior. |
| `POST /api/documents/{document_id}/corrections` | Field/line-item/category corrections | Keep existing payload support; new dynamic correction targets may be additive. |
| `GET /api/documents/{document_id}/corrections` | Correction history | Keep append-only list semantics. |
| `GET /api/documents/{document_id}/file` | Original upload download | Keep path and binary response. |
| `GET /api/documents/{document_id}/export` | Single-document export | Keep existing formats. |
| `DELETE /api/documents/{document_id}` | Delete record/file | Keep `204` behavior. |

### Planned v2/additive endpoints (implementation issues)

| Endpoint (planned) | Purpose | Compatibility note | Issue |
|---|---|---|---|
| `GET/POST /api/templates` | List/create template/schema definitions | Additive; does not replace existing processing endpoints | #15 |
| `GET/PUT/DELETE /api/templates/{id}` | Read/update/version template definitions | Versioned records; no destructive in-place mutation of historical versions | #15 |
| `POST /api/processing/extract` or equivalent | Schema/template-driven extraction over OCR/document input | Additive; `/api/processing/process` remains supported | #16 #17 |
| `GET /api/documents/{id}/review` / review queue endpoints | Review tasks for low-confidence/invalid/missing required fields | Additive; existing `review_required` remains | #23 |
| `POST /api/training/runs` / `GET /api/training/runs/{id}` (optional) | Offline training/evaluation job metadata | Optional; must not be required for normal processing | #20 |
| `GET /api/models` / artifact metadata endpoints (optional) | Model/template registry visibility | Additive and local-only | #11 #20 |

### Versioning strategy

- **API**: keep current `/api` paths stable for MVP behavior. Additive fields are preferred. Breaking request/response changes require a new explicit path or versioned route (`/api/v2/...`) and compatibility notes.
- **Schema/templates**: every template has immutable `template_id`, `version`, `status` (`draft`/`active`/`deprecated`), and checksum/created metadata. Documents store the template id/version used.
- **Model artifacts**: every model/artifact has `model_id`, `version`, `task`, `engine_family`, `created_at`, training/eval dataset manifest references, metrics summary, and file hash. Runtime loading uses an explicit allowlist/manifest.
- **DB schema**: additive migrations with schema version tracking (`schema_version` table or equivalent). No destructive rewrite of MVP tables.

## Migration strategy (existing SQLite data)

### Existing tables to preserve

- `documents`: keep all existing columns and semantics. Existing rows remain valid.
- `corrections`: keep append-only history and foreign key to `documents.id`.

### Migration rules

1. **Additive-first**: add new tables/columns/indexes; do not drop/rename existing MVP columns unless a compatibility view/copy is provided.
2. **Backfill safely**: populate new nullable/defaulted columns for existing rows (`schema_version`/`template_id`=`built_in.financial.v1` or `generic.v1` as appropriate, `extraction_version` etc.) in a reversible/scripted way.
3. **Preserve originals**: `original_ocr_json`, `original_extraction_json`, `classification_json`, and stored file bytes are immutable source evidence.
4. **Idempotent migrations**: migration runner checks current schema version and applies each step once.
5. **Backup before migration**: documented operator step to copy `storage/docustruct.db` and `storage/` before upgrade.
6. **Rollback strategy**: restore DB/file backup; keep migrations forward-only in code but non-destructive so old records remain readable.

### Planned additive data model (illustrative)

- `templates` / `template_versions` (or equivalent): versioned schema definitions.
- `document_extractions` / `document_runs`: multiple extraction runs per document (engine/template/model versions).
- `document_fields` / `document_table_rows` (optional): normalized queryable projection for dynamic search/export.
- `review_items`: review queue/status/assignee-free local workflow metadata.
- `model_artifacts` / `training_runs`: local model registry and evaluation provenance.

The final normalized design is owned by #11/#22; this contract requires backward-compatible preservation of the MVP tables.

## Privacy and security constraints

- **Local-only sensitive data**: medical documents, handwritten samples, PHI, and personal identifiers remain local and are never uploaded to external services.
- **No publication of sensitive samples**: public repo/issues/PRs/tests use synthetic or explicitly approved redacted fixtures only.
- **Secrets**: never commit `.env`, tokens, keys, credentials, local DBs, uploads, or logs containing secrets.
- **Model/dataset artifacts**: only user-approved/local artifacts; verify checksums/hashes and load from configured local directories.
- **Untrusted input handling**: validate file type/size/pages/pixels; validate template/schema/model manifests; bound extraction/training resource usage.
- **Safe exports/logs**: prevent CSV/formula injection; avoid logging raw sensitive document text by default.
- **Human verification for medical uncertainty**: MediScript/medical outputs with low confidence, missing required fields, ambiguity, or validation failure must be flagged for mandatory human verification before export/finalization (#21/#23).

## Follow-up issue mapping

| Issue | Contract area | Key dependency on this contract |
|---|---|---|
| #11 E02 | Schema/model/config foundations | Versioned templates/models, additive migration framework, compatibility-safe config. |
| #12 E03 | Ingestion/page normalization | Bounded ingestion, provenance metadata, no regression to existing uploads. |
| #13 E04 | Full-text OCR/layout v2 | Canonical page OCR output, per-page quality/confidence, offline CPU. |
| #14 E05 | Non-financial regression pack | Proves digitization without breaking financial path. |
| #15 E06 | Template/schema CRUD | Template versioning/validation rules. |
| #16 E07 | Dynamic field/table extraction | Schema-driven extraction + evidence/confidence + NER/context signals. |
| #17 E08 | Full-text structured extraction & profiles | Classification-independent full-text extraction; expanded profiles. |
| #18 E09 | Financial template adapter | Existing financial behavior preserved as built-in template. |
| #19 E10 | Handwriting/mixed OCR | Engine capability boundaries; local-only datasets/models. |
| #20 E11 | Custom training workflow | Dataset manifests, artifact registry, reproducible metrics, no fabricated claims. |
| #21 E12 | MediScript template pack | Local-only medical config/fixtures; mandatory human verification. |
| #22 E13 | Storage/search/export enhancements | Additive DB migrations, auditability, safe exports. |
| #23 E14 | Review/QA/audit workflow | Review queue/statuses, correction audit, confidence calibration surfaces. |
| #24 E15 | UI/UX redesign | Stable backend contracts first; compact accessible UI. |
| #25 E16 | Test expansion | Regression/security/performance coverage for contract guarantees. |
| #26 E17 | Research/docs refresh | Public docs updated; measured results only; private artifacts remain local. |

## Consequences

- MVP endpoints and financial extraction remain the stable baseline while v2 capabilities are added.
- Implementation work can proceed incrementally by milestone without breaking stored data.
- Template/model/version metadata adds complexity but is required for auditability and safe expansion.
- UI redesign is intentionally deferred until backend contracts stabilize.

## Out of scope

- No feature implementation, model training, UI redesign, deployment, or issue closure in E01.
- No changes to existing runtime behavior beyond documentation/contract artifacts.
