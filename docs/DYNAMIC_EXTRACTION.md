# Dynamic Extraction, Document Profiles and the Financial Adapter

This document describes the expansion extraction stack delivered by
issues #16 (E07), #17 (E08) and #18 (E09):

- a **template-driven dynamic extraction engine** over OCR/layout output,
- **classification-independent full text** and **generic document profiles**,
- a **financial compatibility adapter** that preserves the MVP financial
  extraction behavior as the built-in `built_in.financial` template.

Everything on this page runs **offline on CPU** with no new dependencies, no
network access and no learned model: extraction is deterministic, rule-based
and layout-aware. Rule-based components are labeled as such; no trained NER
model is used (see "Entity signals" below).

## Output contract (versioned)

Every new extraction output carries `schema_version` (currently **`2.0`**) and
`source`:

| `source` | Producer | Output shape |
|---|---|---|
| `template_engine` | dynamic template engine (`POST /api/processing/extract` with `template_id`) | `kind="template"` envelope |
| `financial_adapter` | financial compatibility adapter (`template_id=built_in.financial`) | `kind="template"` envelope |
| profile output | generic document profile (`POST /api/processing/extract` without `template_id`) | `kind="profile"` envelope |

Additive fields may be introduced within `2.x`; a breaking reshape requires a
new major value. The legacy `/api/processing/process` response is **unchanged**
and does not carry this envelope.

### `kind="template"` envelope (abridged)

```jsonc
{
  "kind": "template",
  "template_id": "custom.notice",
  "template_version": "1",
  "schema_version": "2.0",
  "source": "template_engine",        // or "financial_adapter"
  "full_text": "...",                 // original OCR text, never rewritten
  "page_count": 1,
  "profile": { "profile": "notice", "source": "rule_based", ... },
  "fields": {
    "title": {
      "key": "title", "label": "Title", "type": "text", "group": null,
      "value": "Service Update", "raw_value": "Service Update",
      "normalized": null,             // canonical form (ISO date, decimal)
      "status": "ok",                 // ok | missing | uncertain | invalid
      "required": true,
      "confidence": 0.96,
      "confidence_reasons": ["ocr_confidence=0.9600", "association=label_same_line", "label_priority=100"],
      "flags": [],                    // e.g. entity_signal_assist, ambiguous_date
      "evidence": [ { "page": 1, "line": 3, "text": "...", "bbox": {...}, "method": "label_same_line", "label": "Title", "ocr_confidence": 0.96 } ],
      "needs_review": false
    }
  },
  "tables": {
    "items": {
      "key": "items", "columns": [ {"key": "name", "type": "text", ...} ],
      "status": "ok",                 // ok | empty | not_detected
      "rows": [ { "index": 0, "cells": { "name": { "value": "...", "evidence": [...], "confidence": 0.96, "status": "ok" } }, "needs_review": false } ],
      "flags": [], "row_count": 2
    }
  },
  "entities": [ { "type": "email", "text": "...", "confidence": 0.9, "source": "rule_based", "evidence": [...] } ],
  "validation": { "status": "ok|mismatch|insufficient_data|not_applicable", "checks": [...] },
  "confidence": 0.94,
  "review_required": false,
  "review": { "required": false, "reasons": [], ... }
}
```

### `kind="profile"` envelope (abridged)

```jsonc
{
  "kind": "profile",
  "schema_version": "2.0",
  "profile": { "profile": "letter", "confidence": 0.95, "method": "keyword_scoring",
               "source": "rule_based", "review_required": false, "candidates": {...} },
  "full_text": "...",                 // always present, classification-independent
  "classification": null,             // advisory metadata when requested
  "sections": [ { "heading": "...", "page": 1, "lines": 3, "evidence": {...} } ],
  "key_values": [ { "label": "...", "value": "...", "confidence": 0.96, "evidence": {...} } ],
  "dates": [...], "amounts": [...], "emails": [...], "phones": [...], "urls": [...],
  "entities": [ ... ],                // rule-based entity signals
  "tables": [ { "key": "detected_table", "rows": [...], ... } ],
  "text_blocks": [...], "line_count": 42,
  "confidence": 0.9, "review_required": false, "review": { ... }
}
```

## Dynamic template engine (#16)

`app/services/extraction/template_engine.py`

Input: a validated `TemplateSchema` from the #15 template registry plus
normalised OCR pages. Output: the `kind="template"` envelope above.

### Field resolution (contextual, deterministic)

For every scalar field (`text`, `number`, `date`, `currency`, `boolean`,
`select`) the engine builds label patterns from the field's `label` and
`key` (underscored key treated as words) and resolves candidates in order:

1. **Same-line label match** — `Label: value`, `Label value`, `Label | value`.
   Method `label_same_line`.
2. **Below-line context** — when the label line carries no parsable value,
   the next few lines on the same page are considered (label-like and header
   lines are skipped, distance-bounded). Method `label_below`.
3. **Section context** — the nearest heading above the line contributes a
   small priority boost and is recorded in `confidence_reasons`
   (`section_context=...`). Method recorded on the evidence stays explicit.
4. **Entity-signal assist (last resort only)** — see below.

Value parsing is type-aware and never guesses: unparsable values become
`status="invalid"` with `raw_value` preserved; `select` values outside
`options` become `invalid` (`option_not_in_options`); ambiguous number/date
formats are `uncertain` with flags. Missing fields are `status="missing"`
with no value, no evidence and no confidence.

Confidence combines OCR confidence, association method and label priority
(the same factors as the MVP financial extractor), each recorded in
`confidence_reasons`.

### Entity signals (rule-based, assistive)

`app/services/extraction/entities.py` detects `date`, `money`, `email`,
`phone`, `url`, `identifier`, `person` (labelled), `organization`
(labelled / suffix heuristic) entities with regular expressions and label
patterns. These are **rule-based signals, not a trained NER model**, and
every signal carries `source="rule_based"` plus evidence.

Contract: an entity signal may fill a field **only when label/context
extraction produced no candidate**. The result is flagged
`entity_signal_assist`, marked `needs_review`, and reported in
`review.entity_assisted_fields` — a labelled value is never silently
overridden.

### Tables

Table fields are reconstructed from a header line that names the schema
columns (label and key phrases both tried), then cells are assigned by
x-position proximity with per-cell evidence, confidence and status.
`min_rows`/`max_rows` are enforced and reported. No header →
`status="not_detected"` (explicit, not guessed). Limitation: cells are
matched positionally, so columns must be reasonably aligned in the source
layout; unmatched cells are reported `missing` rather than guessed.

### Validation

Two layers:

- **Field rules** — `required`, type parseability, and `pattern`,
  `min_length`, `max_length`, `min`, `max` from the template schema.
- **Document rules** — `equals` (two fields) and `sum_equals` (table column
  sum vs. scalar, with tolerance) from the template schema.

Each rule produces a `ValidationCheck` (`ok`/`mismatch`/`insufficient_data`/
`not_applicable`); `mismatch` sets `review_required` and never rewrites a
value. Invalid schema definitions are rejected up front with
`TemplateValidationError` (`422 {"detail": {"errors": [...]}}` on the API).

## Generic document profiles and full text (#17)

`app/services/extraction/profiles.py`

### Classification-independent full text

`generic_profile_result()` (and the `template_id`-less extract path) never
requires classification. `full_text` is always the original OCR text.
Classification, when requested (`classify=true`), is attached as
`classification` metadata and may enrich the profile decision — it never
gates or suppresses full-text/structured output. Missing, unknown or
low-confidence classification still produces complete output.

### Expanded profiles beyond the MVP four

Built-in profile keys: `invoice`, `bill`, `receipt`, `letter`, `memo`,
`notice`, `report`, `form`, `table_document`, `general_document`, plus the
`generic` unknown fallback. `GET /api/processing/profiles` lists them.

Selection precedence (deterministic):

1. template metadata (`meta.profile` in a template definition) — `source=template`;
2. advisory classification metadata when it names a known profile — `source=classifier`;
3. weighted keyword scoring over the text — `source=rule_based`;
4. no/ambiguous match → `generic` with `review_required=true`.

Profile detection is **rule-based**, not a retrained classifier: the MVP ML
classifier keeps its four labels, and expanded profiles are heuristic signals
with explicit confidence and review fallback. Claims are limited to the
tested fixtures.

### Generic structured candidates

Sections (heading lines with evidence), key/value pairs, dates, amounts,
contacts, URLs (from the MVP generic extractor), rule-based entity signals,
and positionally detected tables where a plausible header exists — all with
evidence and confidence. Unsupported/uncertain structures are flagged for
review, not guessed.

## Financial compatibility adapter (#18)

`app/services/extraction/financial_adapter.py`

The MVP financial extractor (`services/extraction/service.py` and
`fields/line_items/validation`) is **unchanged** and remains the single
source of truth for financial documents. The adapter:

- runs the legacy extractor (`extract_document`) with the same route
  semantics, then maps its result onto the `built_in.financial` template
  schema (#15);
- preserves every field value, raw value, normalized value, status,
  confidence, flag, evidence record, line item, validation check and review
  reason (parity proven by `tests/test_financial_adapter.py`);
- maps legacy `tax_ids` onto the scalar `tax_id` field (flagged
  `multiple_tax_ids` when several exist);
- reuses row-level evidence for line-item cells instead of inventing cell
  geometry;
- exposes the unchanged legacy result via
  `extract_financial_template_legacy()` and the untouched
  `POST /api/processing/process`.

Math mismatches are flagged by the legacy validator and carried through
unchanged; no missing value is ever fabricated.

## API

### `POST /api/processing/extract`

Additive endpoint; gated by `DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION`
(default `false`, preserving the E02 compatibility baseline; returns `404`
with an explanatory detail when disabled).

Multipart form fields:

| Field | Default | Meaning |
|---|---|---|
| `file` | required | image or scanned PDF (same bounds as `/processing/process`) |
| `template_id` | none | template to run; omit for the generic profile path |
| `template_version` | latest | specific stored version |
| `engine` | `rapidocr` | OCR engine name |
| `preprocess` | `true` | adaptive preprocessing |
| `language` | `en` | OCR language |
| `classify` | `false` | attach classification metadata (advisory only) |

Errors: `400` unknown engine, `404` disabled flag or unknown template,
`422` invalid upload or invalid stored schema, `503` OCR engine failure.

### `GET /api/processing/profiles`

Lists built-in profile keys, MVP classification labels, expanded profiles,
the unknown fallback and the output schema version.

## Configuration

No new settings were added. Existing settings used:

- `enable_template_extraction` (default `false`) — gates the new endpoint.
- `extraction_confidence_threshold` (default `0.60`) — review threshold.
- `extraction_money_tolerance` (default `0.02`) — `sum_equals` tolerance
  unless the template rule overrides it.

## Tests

- `backend/tests/test_extraction_template_engine.py` — field mapping,
  contextual extraction, entity assist/override rules, tables with per-cell
  evidence, missing/invalid values, validation rules, output versioning,
  invalid-schema rejection.
- `backend/tests/test_extraction_profiles.py` — expanded profile labels,
  unknown/ambiguous fallback, template/classifier precedence,
  classification-independent full text, sections, entities, generic tables.
- `backend/tests/test_financial_adapter.py` — MVP field coverage, field/
  line-item/validation/review parity with the legacy extractor, math-mismatch
  flagging without replacement, missing-value honesty, legacy contract
  unchanged.
- `backend/tests/test_extraction_api.py` — flag gating, profile path,
  custom-template extraction, financial adapter endpoint, 404/422 paths,
  legacy schema endpoint untouched.

## Known limitations

- Entity/NER signals and profile detection are rule-based heuristics, not
  trained models; accuracy claims are limited to the synthetic test fixtures.
- Table cell matching assumes reasonably aligned columns; unmatched cells are
  reported missing, never guessed.
- The financial adapter records row-level evidence for cells (the legacy
  extractor does not track per-cell boxes).
- Expanded profiles are heuristic: documents without keyword evidence fall
  back to `generic` with `review_required=true`.
- Real-world document accuracy remains unmeasured (no real documents are
  used in tests).
