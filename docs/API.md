# API Documentation

Base URL (local): `http://127.0.0.1:8000`  
API prefix: `/api`  
Interactive docs: `/api/docs`  
OpenAPI JSON: `/api/openapi.json`

All processing is local. The API has no authentication (single-user local MVP) and binds to localhost by default.

## Common behavior

- Upload endpoints accept `multipart/form-data` with file field `file`.
- Supported uploads: common raster images (PNG, JPEG, TIFF, BMP, WebP, GIF, including multi-frame TIFF/GIF) and scanned PDFs. Format is detected from the bytes, not the filename/MIME type.
- Limits (defaults): max upload 15 MB (reads are bounded so oversized bodies are not buffered whole), max pages 20 per document, max image pixels 40,000,000 per page, max total pixels 100,000,000 per document, PDF render DPI 200 (max 300), normalized longest side 3000 px.
- Errors are returned as JSON `{"detail": ...}` with appropriate HTTP status codes; corrupt/unsupported/over-limit inputs fail safely without exposing native decoder details.

## Endpoints

### System

#### `GET /api/health`
Liveness probe.

Response example:
```json
{ "status": "ok", "service": "DocuStruct API", "version": "0.1.0" }
```

### OCR

#### `GET /api/ocr/engines`
Lists available OCR engines on the host.

Response:
```json
{ "engines": ["rapidocr", "tesseract"] }
```
When the handwriting prototype is enabled via `DOCUSTRUCT_ENABLE_HANDWRITING_OCR`,
the response also lists `handwriting` and `mixed` engines. See [HANDWRITING.md](HANDWRITING.md).

#### `POST /api/ocr`
Runs OCR (with optional preprocessing) on an image/PDF.

Form fields:
- `file` (required): image/PDF
- `engine` (optional, default `rapidocr`): engine name
- `preprocess` (optional, default `true`)
- `language` (optional, default `en`)

Returns OCR result with pages/lines/tokens, bboxes, confidences, quality/preprocess metadata, and per-page ingestion metadata. When the optional handwriting prototype is enabled, `handwriting` and `mixed` are also listed and each line adds `source_type` (`printed`/`handwritten`), `needs_review`, and `review_reasons`; results add `source_types`, `needs_review`, and `review_reasons`. See [HANDWRITING.md](HANDWRITING.md).

Top-level `ingestion` records document provenance (`source_type`, `format`, `file_size`, `page_count`, `total_pixels`, enforced `limits`, and per-page metadata). Each `pages[]` entry includes `metadata` with `index`, `source_type`, `format`, `width`/`height`, original size, `dpi`, PDF `render` info (`dpi`/`scale`), rotation applied, and normalization scale.

Errors: `400` unknown engine, `422` invalid document, `503` engine unavailable.

### Classification

#### `GET /api/classification/model`
Returns installed model metadata (or unavailable status) without loading the full pipeline.

#### `POST /api/classification/classify`
Classifies OCR text.

JSON body:
```json
{
  "text": "INVOICE ... Total Due: 120.00",
  "review_threshold": 0.55
}
```

Notes:
- `text` is required in practice (empty text rejected).
- `review_threshold` is optional (default from config).

Response fields (typical): `category`, `model_version`, `confidence`, `confidence_type`, `review_required`, `route`, `alternatives`, `uncertainty`, `text_length`.

Errors: `422` invalid/empty/too-large text, `503` model unavailable.

### Processing (no persistence)

#### `GET /api/processing/schema`
Returns extraction/validation/review schema metadata.

#### `POST /api/processing/process`
Runs full pipeline: OCR -> classification -> extraction/validation.

Form fields: `file`, `engine` (default `rapidocr`), `preprocess` (default `true`), `language` (default `en`).

Response includes:
- original OCR (`ocr.pages[].lines/tokens/bboxes/confidence`, per-page ingestion `metadata`, and top-level `ocr.ingestion` provenance)
- classification result
- extraction result (`fields`, `line_items`, `validation`, `review`, `confidence`, `generic` for generic route)
- processing timings

Errors: `400` unknown engine, `422` invalid doc/text, `503` OCR/model unavailable.

#### `POST /api/processing/calibration/observations`
Stores one confidence calibration observation (#23).

JSON body: `document_id` (optional; derives the predicted label and confidence
from the stored record), `predicted_label`, `actual_label`, `confidence` (0-1),
`source`. Response `201` with the stored observation. Observations stay local.

#### `GET /api/processing/calibration`
Reliability bins and ECE inputs derived from the stored observations (#23).

Query params: `bins` (1-100, default 10), `document_id` (optional filter).
Response includes `reliability_bins`, `observations`, `labelled_observations`
and `ece`; `ece` is `null` until labelled observations exist (never fabricated).

### Document library (persistent)

#### `POST /api/documents`
Processes and stores a document.

Form fields: same as `/api/processing/process`, plus:
- `template_id` (optional) — v2 template selection: a stored/built-in template id
  (`built_in.financial`, `built_in.mediscript`, custom ids) or the pseudo id
  `generic` for the classification-independent generic profile. Omitting it
  keeps the original MVP extraction path unchanged. Requires
  `DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION=true`.
- `template_version` (optional) — pin a specific template version.
- `handwriting` (optional, default `false`) — route pages through the mixed
  printed/handwritten OCR engine from #19 (fails closed when that engine is
  not available).

Response: stored document detail (summary + original/current extraction + OCR +
corrections + persistent `full_text` + `template_id`/`template_version`).
Template extraction and handwriting routing are opt-in behind feature flags;
if the required flag is disabled, the endpoint returns a 422 or falls back to
the standard MVP pipeline.

#### `GET /api/documents`
Lists/searches documents (paginated).

Query params:
- `q` (search text: file name, OCR/full text, field and table values)
- `category` (`invoice|bill|receipt|general_document`)
- `financial` (`true|false`)
- `validation_status` (`ok|mismatch|insufficient_data|not_applicable`)
- `review_required` (`true|false`)
- `source_type` (`image|pdf`)
- `date_from`, `date_to` (YYYY-MM-DD)
- `template_id` (structured filter on the template used for processing)
- `field_name`, `field_value` (structured dynamic/template field filter;
  `field_name` alone matches documents where that field exists;
  `field_value` without `field_name` is rejected with `422`)
- `sort` (`created_at|updated_at|filename|category|validation_status`, default `created_at`)
- `order` (`asc|desc`, default `desc`)
- `limit` (1-100, default 20)
- `offset` (default 0)

Response: `items`, `total`, `limit`, `offset`, `page`, `pages`.

#### `GET /api/documents/review`
Review queue: records needing human review, each with stable `reason_codes`
(low confidence, missing required fields, validation failures, table flags,
medical verification required). Nothing is auto-accepted.

Query params: `reason` (filter by one code), `limit`, `offset`.
Response: same pagination envelope as the list endpoint.

#### `GET /api/documents/{document_id}/audit`
Append-only audit trail: `processed` and `correction` events with the
template id/version, output schema version and model version used, plus the
correction batch summary.

#### `GET /api/documents/export`
Exports filtered library as a file.

Query params:
- `format` = `csv|json|xlsx|txt` (default `csv`)
- same filters/sort/order as list endpoint

Returns file download (`Content-Disposition: attachment`).
Errors: `422` invalid format/filter, `413` export exceeds configured max.

#### `GET /api/documents/{document_id}`
Returns one stored document detail.

#### `PATCH /api/documents/{document_id}`
Overrides category.

JSON body:
```json
{ "category_override": "invoice", "reason": "manual review" }
```

#### `POST /api/documents/{document_id}/corrections`
Applies manual corrections (append-only history) and revalidates financial extraction.

JSON body:
```json
{
  "category": "invoice",
  "fields": [
    {"field": "total", "value": "40.70"}
  ],
  "line_items": [
    {"index": 0, "amount": "20.00", "description": "Item A"}
  ],
  "table_cells": [
    {"table": "medicines", "row": 0, "column": "days", "value": "7"}
  ],
  "reason": "manual review"
}
```

Notes:
- `category` is optional.
- `fields` targets extraction fields (e.g. merchant, document_id, document_date, total...)
  and also dynamic/template fields.
- `line_items` requires `index` and at least one changed value.
- `table_cells` targets one dynamic table cell (`table`, `row`, `column`) and is
  recorded append-only like every other correction.
- Original extraction/OCR remain unchanged; corrected values appear in `current_extraction`.
- Relevant value corrections on a medical document invalidate the recorded
  human verification (export/finalization require re-verification).

#### `GET /api/documents/{document_id}/corrections`
Returns append-only correction history.

#### `GET /api/documents/{document_id}/file`
Downloads/serves the original stored upload.

#### `GET /api/documents/{document_id}/export`
Exports one stored document.

Query param: `format=csv|json|xlsx|txt` (default `csv`).

#### `DELETE /api/documents/{document_id}`
Deletes stored document record and stored file.

Response: `204 No Content`.

## Status codes (typical)

- `200` OK
- `201` created/stored (POST /api/documents)
- `204` deleted
- `400` bad request (e.g. unknown engine)
- `404` document not found
- `413` export too large / upload too large
- `422` invalid input/document/text/filter
- `503` engine/model unavailable

## Examples

```bash
# health
curl http://127.0.0.1:8000/api/health

# OCR
curl -F "file=@invoice.png" -F "engine=rapidocr" http://127.0.0.1:8000/api/ocr

# process (no persistence)
curl -F "file=@invoice.png" http://127.0.0.1:8000/api/processing/process

# store
curl -F "file=@invoice.png" http://127.0.0.1:8000/api/documents

# list/search
curl "http://127.0.0.1:8000/api/documents?q=INV&category=invoice&limit=20&offset=0"

# export library
curl -L "http://127.0.0.1:8000/api/documents/export?format=csv" -o documents.csv
```
