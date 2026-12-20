# MediScript medical template (#21 / E12)

Configurable, local-only medical template pack built on the existing
schema/template extraction engine (#15/#16) and the handwriting OCR adapter
path (#19). **Synthetic fixtures only** — no PHI, patient data or real medical
samples are shipped, stored or published anywhere in this repository.

## Built-in template: `built_in.mediscript`

Registered as plain data in `backend/app/services/templates/builtins.py` and
validated/versioned through the standard template model
(`service.ensure_builtin_templates`, idempotent).

| Group | Fields |
| --- | --- |
| header | `date` (date, required), `time`, `patient_ref` (required) |
| vitals | `bp`, `pulse`, `rbs`, `weight`, `height` |
| history | `last_food`, `last_food_time` |
| provider | `doctor_name` |
| assessment | `diagnosis` (required), `tests` |
| tables | `medicines` — `serial`, `medicine`, `days`, `morning`, `afternoon`, `night`, `quantity` |

Notes:

- `bp` uses a `^\d{2,3}\s?/\s?\d{2,3}$` pattern; `pulse`, `rbs`, `weight`,
  `height` and `days` are bounded `number` fields (`min`/`max` rules).
- `morning`/`afternoon`/`night` are `select` columns (`0`–`3` dose counts).
- The template `meta` carries `"domain": "medical"`, which is what switches
  on the medical verification gate.

Run it:

```bash
curl -X POST http://localhost:8000/api/processing/extract \
  -F file=@synthetic-note.png \
  -F template_id=built_in.mediscript
```

Printed and handwritten documents both work: `engine=rapidocr` (printed) and
`engine=handwriting` / `engine=mixed` (the #19 TrOCR adapter and the mixed
printed/handwritten pipeline) all produce the same `OcrResult` contract, so
the same template extraction, evidence, confidence and validation code runs
for both. Low-confidence handwriting simply yields more flagged entries.

## Configuring your own medical template

Create a template through `POST /api/templates` with `meta.domain = "medical"`
— no code change required:

```json
{
  "template_id": "clinic.followup",
  "name": "Follow-up note",
  "status": "active",
  "schema": {
    "fields": [
      {"key": "date", "type": "date", "required": true},
      {"key": "diagnosis", "type": "text", "required": true}
    ],
    "rules": [],
    "meta": {"domain": "medical", "locale": "en"}
  }
}
```

Any template whose `meta.domain` is `medical` gets the same verification
block and the same export/finalization gate.

## Medical response block

Extraction responses for medical templates include a top-level `medical` block:

```json
{
  "kind": "template",
  "template_id": "built_in.mediscript",
  "medical": {
    "domain": "medical",
    "human_verification_required": true,
    "finalization": {"allowed": false, "reason": "human_verification_required"},
    "uncertain_entries": [
      {"id": "field:diagnosis", "kind": "field", "key": "diagnosis",
       "status": "missing", "reasons": ["status_missing"]}
    ],
    "policy": "Medical values are never guessed: ...",
    "synthetic_fixture_only": true
  }
}
```

Uncertain entries are anything low-confidence, missing-required,
ambiguous/invalid or validation-failed, including individual table rows
(`table:medicines:row:0`). Missing values are never fabricated: they stay
`status="missing"` with no value and no evidence, exactly as produced by the
engine.

## Human verification gate (enforced in the backend)

| Endpoint | Purpose |
| --- | --- |
| `POST /api/processing/medical/verify` | Record a human verification. Body: `scope` (`extraction` or `document`), the `extraction` payload (or `document_id`), `reviewed_by` (required, must name a reviewer) and the list of `acknowledged` uncertain-entry ids. `422` if any uncertain entry is unacknowledged. |
| `GET /api/processing/medical/verification?scope=&subject_id=` | Read back the record. |
| `POST /api/processing/medical/finalize` | Finalization gate: send an `extraction` payload (stateless) or a `document_id` (persisted document). `409 medical_verification_required` until a matching verification exists, `409 medical_verification_stale` if the payload/document changed. |
| `GET /api/documents/{id}/export`, `GET /api/documents/export` | Export gate: `409 medical_verification_required` for documents whose stored extraction carries a `medical` block without complete verification. |

Verification records live in the additive `medical_verifications` table
(created by SQLAlchemy metadata on `init_db`, like the baseline tables) and
are bound to a SHA-256 fingerprint of the extracted values, so any edit or
re-extraction invalidates prior verification. For persisted documents, an
append-only correction that changes extracted values (field or table cell)
also deletes the `document`-scope verification record, so export and
finalization require an explicit re-verification. Verification can only be
created through the API above; there is no automatic approval path.

## Tests

`backend/tests/test_mediscript_template.py` — synthetic OCR fixtures only:
printed extraction with evidence/confidence/table rows, missing-required and
out-of-range values flagged (never guessed), low-confidence handwriting-style
output flagged, extraction/finalization/export gates end to end, and
non-medical exports left untouched.

## Out of scope (#21)

- No clinical decision support or medical advice.
- No real medical data, PHI or private datasets in the repo or issue tracker.
- No UI changes and no advanced medical models; training integration (#20)
  can be layered on later.
