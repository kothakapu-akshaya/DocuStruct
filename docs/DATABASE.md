# Database Design

DocuStruct uses a local SQLite database (default: `storage/docustruct.db`) via SQLAlchemy. The DB is created/initialized automatically on app startup (`init_db()`).

## Goals

- Persist processed documents locally.
- Preserve original OCR/classification/extraction evidence.
- Store manual corrections as append-only history.
- Support search/filter/export workflows.

## Entity relationship

```mermaid
erDiagram
  DOCUMENTS ||--o{ CORRECTIONS : has
  DOCUMENTS {
    string id PK "UUID"
    string filename
    string stored_name
    string source_type "image|pdf"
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
    string target_type "field|tax_id|line_item|category"
    string target_name
    int item_index
    text old_value
    text new_value
    string reason
    string created_at
  }
```

## Tables

### `documents`

Stores one processed document record.

Key columns:
- Identity/file: `id`, `filename`, `stored_name`, `source_type`, `page_count`, `file_size`, `sha256`
- Classification/routing: `category`, `category_override`, `route`, `financial`, `review_required`, `validation_status`
- Immutable originals: `original_ocr_json`, `original_extraction_json`, `classification_json`
- Derived current state: `current_extraction_json` (after corrections/revalidation)
- Processing metadata: `processing_json`
- Search: `search_text` (lowercased searchable text)
- Timestamps: `created_at`, `updated_at`

Notes:
- `category_override` takes precedence (`effective_category` property).
- Original payloads are never overwritten by corrections.

### `corrections`

Append-only manual correction history.

Columns:
- `id` (autoincrement)
- `document_id` (FK -> documents.id, cascade delete)
- `target_type` (`field`, `tax_id`, `line_item`, `category`)
- `target_name` (field name / "category" / line item field)
- `item_index` (for line-item corrections)
- `old_value`, `new_value`
- `reason`
- `created_at`

## Correction/revalidation behavior

- Corrections are appended to `corrections`.
- Current extraction is recomputed/updated from originals + corrections.
- Financial corrections trigger validation re-check (Decimal-based) and update validation/review status.
- Original OCR/extraction remain available for audit/verification.

## Search/filter design

- Search uses SQL `LIKE` over `search_text` (and indexed/filter columns where applicable).
- Filters: category, financial, validation status, review required, source type, date range.
- Pagination: `limit`/`offset` with total/pages in API response.

## Schema migrations (additive)

DocuStruct uses a small additive migration runner for local SQLite (`backend/app/db/migrations.py`).

- On startup, `init_db()` creates missing declared tables and applies pending migrations.
- Applied migrations are recorded in `schema_migrations` (`version`, `name`, `applied_at`).
- Legacy databases that already contain `documents`/`corrections` but no migration history are bootstrapped as baseline without modifying existing rows.
- Migrations are idempotent and forward-only. Failed migrations are not recorded as applied.

Current expansion-foundation metadata tables (E02 / #11):
- `template_versions`: versioned template/schema metadata (`template_id`, `version`, `status`, `schema_json`, checksum/timestamps). Managed by the template CRUD API (E06 / #15); see `docs/TEMPLATES.md` for the stored definition format.
- `model_artifacts`: model/artifact registry metadata (`name`, `version`, `task`, path/hash/config/metrics/source).

Storage/review v2 tables and columns (E13/E14 / #22 #23, migration `003_storage_review_v2`):
- `documents.template_id`, `documents.template_version`: the template/schema selection used when the record was processed (NULL for legacy MVP records).
- `documents.full_text`: persistent full text used for search; backfilled from the stored OCR payload for pre-existing rows.
- `document_audit_events`: append-only provenance (`processed`, `correction`) with template/schema/model versions and a payload summary.
- `confidence_observations`: confidence/calibration inputs written at processing time and by evaluation runs (see `GET /api/processing/calibration`).
- Existing `documents`/`corrections` rows remain readable and unchanged; column creation is guarded so the migration is idempotent on databases already created by SQLAlchemy `create_all`.

### Migration disabling (controlled recovery)

- `DOCUSTRUCT_SCHEMA_MIGRATIONS_ENABLED=false` skips migration tracking/application in `init_db()`.
- When disabled, `init_db()` still creates missing declared SQLAlchemy tables (additive `create_all`) but does not record migration versions.
- The returned status includes `skipped: true` and pending versions; existing data is not modified.
- Re-enable migrations to apply/record pending migrations normally (idempotent).

### Feature flags

- `DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION=true` enables template-driven extraction via the `/api/documents` endpoint and schema-driven extraction routes. Default `False` preserves MVP behavior.
- `DOCUSTRUCT_ENABLE_HANDWRITING_OCR=true` enables the handwriting/mixed OCR engine prototype. Default `False` preserves the printed-OCR-only path.
- `DOCUSTRUCT_ENABLE_TRAINING_WORKFLOWS=true` enables custom training/evaluation job endpoints and artifact registries. Default `False` preserves the offline-only processing path.

### Migration/rollback notes

- Before upgrading an existing local installation, back up `storage/docustruct.db` and the `storage/` directory (uploads/original files).
- Rollback is performed by restoring the backup DB/files. No destructive downgrade is executed automatically.
- Migrations are additive by design; existing `documents` and `corrections` rows are preserved.
- Do not delete or edit migration rows manually unless performing a controlled recovery from a verified backup.

## Storage layout (local)

- DB: `storage/docustruct.db` (default)
- Uploaded originals: `storage/` (managed by storage service; ignored by Git)

## Limitations

- No FTS5/full-text ranking.
- Migration framework is intentionally minimal (SQLite/local additive migrations only; no automatic downgrade).
- No encryption-at-rest.
- No multi-user ownership/ACL model.
- SQLite is suitable for local single-user MVP, not concurrent multi-user workloads.
