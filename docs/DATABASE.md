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

## Storage layout (local)

- DB: `storage/docustruct.db` (default)
- Uploaded originals: `storage/` (managed by storage service; ignored by Git)

## Limitations

- No FTS5/full-text ranking.
- No schema migrations framework yet (simple create-all initialization).
- No encryption-at-rest.
- No multi-user ownership/ACL model.
- SQLite is suitable for local single-user MVP, not concurrent multi-user workloads.
