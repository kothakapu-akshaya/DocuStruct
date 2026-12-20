# Templates & Schemas (E06 / #15)

DocuStruct stores document schemas as **versioned templates**. A template
describes which fields (and which tables/line items) a document should have,
how they are typed, and which validation rules apply. Extraction issues
(#16–#18, #21) consume these definitions; this issue only adds the model,
validation, storage and CRUD API.

No extraction behavior, UI, or existing MVP endpoint changes are included.

## Storage format

Templates are persisted in the existing `template_versions` table introduced
by the E02 foundations (#11, migration `002_expansion_foundations`). **No new
tables or migrations were added for #15.**

| Column | Meaning |
|---|---|
| `id` | Auto-increment row id. |
| `template_id` | Stable immutable identifier (slug, or `built_in.*` for shipped templates). |
| `version` | Server-managed monotonic version of this definition (`"1"`, `"2"`, …), unique per `template_id`. |
| `name` | Human-readable template name. |
| `status` | `draft`, `active`, `deprecated` or `disabled` (lifecycle of this version row). |
| `task` | Purpose tag, currently `extraction`. |
| `schema_json` | The normalized template definition (JSON object, sorted keys, 2-space indent). |
| `checksum` | `sha256` hex digest (64 chars) of the canonical (compact, key-sorted) normalized definition. |
| `description` | Optional free-text description. |
| `created_at` / `updated_at` | ISO-8601 UTC timestamps. |

Constraints: `UNIQUE (template_id, version)`; index on `template_id`.

### Definition document (`schema_json`)

```json
{
  "fields": [
    {
      "key": "title",
      "label": "Title",
      "type": "text",
      "required": true,
      "group": "header",
      "help": "Optional hint shown to users",
      "default": null,
      "options": null,
      "rules": {"pattern": "^[A-Z].*", "min_length": 1, "max_length": 200}
    },
    {
      "key": "line_items",
      "label": "Line items",
      "type": "table",
      "required": false,
      "min_rows": 0,
      "max_rows": 500,
      "columns": [
        {"key": "description", "type": "text", "required": true, "label": "Description"},
        {"key": "quantity", "type": "number", "rules": {"min": 0}},
        {"key": "amount", "type": "currency", "rules": {"min": 0}}
      ]
    }
  ],
  "rules": [
    {
      "type": "sum_equals",
      "table": "line_items",
      "column": "amount",
      "target_field": "subtotal",
      "tolerance": 0.02,
      "message": "Sum of line-item amounts should match the subtotal."
    }
  ],
  "meta": {"locale": "en"}
}
```

- **Field types**: `text`, `number`, `date`, `currency`, `boolean`, `select`,
  `table`. Nothing is hardcoded to financial documents: keys, labels, groups,
  options, tables and rules are all caller-supplied data.
- **Field rules** (`rules` on a field/column), allowed per type:
  - `text`: `pattern` (regex), `min_length`, `max_length`
  - `number`, `currency`: `min`, `max`
  - `date`, `boolean`, `select`: no scalar rules
  - `table`: no scalar rules; use `min_rows`/`max_rows` and document rules
- **Document rules** (top-level `rules`), currently:
  - `equals`: `field_a` and `field_b` (existing non-table fields) must match.
  - `sum_equals`: sum of a numeric `column` in a `table` equals a numeric
    `target_field` within `tolerance`.
- **`meta`**: optional free-form JSON object for forward-compatible hints
  (locale, profile hints, etc.). Unknown top-level keys are rejected.
- Definitions are stored **normalized**: defaults are materialized
  (`required: false`, `label: null`, …) and keys are sorted, so the checksum
  is deterministic regardless of input key order.

### Validation

Two layers, both reported with the same error shape:

```json
{"detail": {"errors": [{"path": "fields[1].rules.pattern", "message": "..."}]}}
```

1. Structural (Pydantic): unknown keys, wrong value types, malformed shapes.
2. Semantic: duplicate field/column keys, rules that do not fit the field
   type, invalid regex, `min > max`, `min_rows > max_rows`, select without
   options, defaults that do not match their type, and document rules that
   reference unknown fields/columns or non-numeric targets.

Invalid definitions are rejected with HTTP `422` and never persisted; a failed
update does not create a version.

## Versioning and lifecycle

- `POST /api/templates` creates version `1` (`draft` by default, or
  `active`). `template_id` is optional and auto-generated from the name.
- `PUT /api/templates/{id}` validates the definition and **appends** the next
  version. Omitted metadata (name/description/task/status) is inherited from
  the latest version. Historical versions are never rewritten.
- `PATCH /api/templates/{id}` sets the lifecycle `status`
  (`draft|active|deprecated|disabled`) of the **latest version row only**
  (status + `updated_at` columns; content and checksum untouched).
- `DELETE /api/templates/{id}` is a **soft delete**: it sets the latest
  version to `disabled` and returns `204`. All versions remain readable via
  `?version=` and `/versions`.
- `GET /api/templates/{id}?version=N` pins a historical version.

Recommended flow: `draft` → `active` (when ready) → `deprecated` (superseded)
or `disabled` (withdrawn). Transitions are intentionally permissive for this
local single-user application.

## API summary

| Endpoint | Purpose |
|---|---|
| `GET /api/templates` | List latest version per template. Filters: `status`, `task`, `q` (name/id substring), `include_disabled`. |
| `POST /api/templates` | Create template (version 1). Body: `template_id?`, `name`, `description?`, `task?`, `status?`, `schema` (definition). |
| `GET /api/templates/{id}` | Read latest (or `?version=N`) template record incl. `schema`. |
| `GET /api/templates/{id}/versions` | List stored versions (no schema bodies). |
| `PUT /api/templates/{id}` | Append a new version. Body: `schema` (required), optional `name`/`description`/`task`/`status`. |
| `PATCH /api/templates/{id}` | Change lifecycle status of the latest version. Body: `status`. |
| `DELETE /api/templates/{id}` | Soft delete (disable). Returns `204`. |

Error codes: `422` validation (shape above), `404` unknown template/version,
`409` duplicate or reserved `template_id`.

All endpoints are additive under `/api`; no existing MVP endpoint changed.
They work regardless of `DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION` (that flag
gates extraction, i.e. #16, not the registry).

## Built-in templates

Built-in definitions live in `backend/app/services/templates/builtins.py` as
plain data and are registered through the same validation/versioning code
path (`service.ensure_builtin_templates`, idempotent, called by the API):

- `built_in.financial` — mirrors the MVP financial field set
  (`merchant`, `customer`, `document_id`, `document_date`, `tax_id`,
  `subtotal`, `discount`, `tax`, `adjustments`, `total`, `currency` and a
  `line_items` table with `description/quantity/unit_price/amount`).
- `built_in.mediscript` — MediScript-style medical note (encounter date/time,
  patient reference, BP/pulse/RBS/weight/height, last food/time, doctor name,
  diagnosis, tests and a repeating medicine table). Medical templates carry
  `meta.domain = "medical"` and are subject to the mandatory human
  verification gate before finalization/export; see
  `docs/MEDISCRIPT_TEMPLATE.md`.

The `built_in.` prefix is reserved: user-created ids with that prefix are
rejected (`409`). Built-ins can be read and versioned like any template;
extraction issues (#18) decide whether they may be disabled or overridden.

## Migration / compatibility notes

- Additive only: reuses the `template_versions` table and the #11 migration
  runner; no schema change, no data rewrite, no impact on `documents` /
  `corrections`.
- Existing databases gain rows only when the templates API is first used
  (plus the built-in registration).
- Rollback: restoring a DB backup per `docs/DATABASE.md`; no destructive
  migration to reverse.

## Out of scope (#15)

- Extraction using templates (E07 / #16, E09 / #18).
- UI for template editing (E15 / #24).
- Template import/export endpoints (may follow in #22).
