# User Guide

This guide describes the local DocuStruct workflow and the redesigned frontend.

## 1. Start the application

### Backend
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r backend/requirements-dev.txt
mkdir -p storage
cd backend
DOCUSTRUCT_STORAGE_DIR=../storage \
DOCUSTRUCT_DATABASE_URL=sqlite:///$(pwd)/../storage/docustruct.db \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Frontend
```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`.

## 2. Navigate the workspace

- **Overview** reports document, review-queue, financial-document and template counts queried from the local API.
- **Documents** provides search, category/validation/file-type/template/date/structured-field filters, sorting, pagination, and filtered exports.
- **Review queue** uses the backend review endpoint and shows the reason codes that require attention.
- **Templates** lists versioned schemas, creates drafts, appends versions, and changes custom-template status. Built-in templates can be versioned but are not disabled by the UI.
- **Workspace** opens the selected record for evidence-backed review.
- Collapse the sidebar on desktop; the navigation adapts to narrow screens. The theme toggle supports light and dark palettes.

## 3. Check system status

- The top bar shows API health (`API online` when backend is reachable).
- Use the theme toggle for light/dark mode.

## 4. Upload a document

- In the upload area, choose or drop a supported image or scanned PDF.
- Leave **Template** on *Automatic / default* to use the normal classification route, or choose an active template such as Financial or MediScript.
- Choose a recognition engine exposed by the backend. Printed engines are listed individually; Handwritten and Mixed appear only when the backend reports them as available (controlled by `DOCUSTRUCT_ENABLE_HANDWRITING_OCR` feature flag).
- Click **Process and store**.
- The app uploads the file to the backend, runs OCR + classification + extraction, stores it locally, and opens the document detail view.

Notes:
- Single-document upload only.
- Large/invalid files are rejected with an error message.

Template extraction is opt-in on the backend (`DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION=true`). The UI surfaces the backend error when it is disabled; it does not switch pipelines silently.

## 5. Review extraction (side-by-side)

The document view shows:
- **Original document** preview (image preview; PDF file preview/link)
- Tabs for full text, dynamic fields, tables, and review/history.
- **Structured extraction** editor with confidence and status indicators.
- **Validation** checks, review reasons, append-only corrections, and audit events.

Use **Show evidence** on fields/line items to highlight the source bbox (image overlay when available). PDF overlay is metadata-only.

## 6. Edit and save corrections

- Edit template-defined fields, existing dynamic table cells, and existing financial line items.
- Optionally set category override and a correction reason.
- Click **Save corrections**.

Behavior:
- Corrections are saved as append-only history.
- Original OCR/extraction are preserved.
- Financial totals/validation are rechecked after correction.
- Table/line-item row insertion and deletion are unavailable because the current correction API only accepts changes to existing cells/rows.

## 7. Medical verification

Medical documents show the backend's uncertain entries and require a named reviewer to acknowledge each one before verification/finalization. Export controls remain disabled until verification succeeds. The backend enforces the same gate for direct API export requests; editing a verified medical record invalidates its verification.

This gate is controlled by `DOCUSTRUCT_MEDISCRIPT_MEDICAL=true` feature flag (config default off). When enabled, the `/api/documents/{id}/export` endpoint validates that all uncertain medical entries have been verified.

## 8. Search and manage documents

In the Library view you can:
- Search by text
- Filter by category, validation status, and review-only
- Open a document
- Delete a document

Use **Review queue** to focus on documents flagged for review (low confidence, missing required fields, validation failures, table flags, medical verification required).

## 9. Export

- Per-document and filtered-library exports: choose CSV/JSON/XLSX/TXT from the compact format selector.
- Medical exports require valid human verification; failed export responses are shown in the UI.

Exports are downloaded locally. Template-aware exports include schema fields when `DOCUSTRUCT_ENABLE_TEMPLATE_EXTRACTION=true`.

## 9. Export

- Per-document and filtered-library exports: choose CSV/JSON/XLSX/TXT from the compact format selector.
- Medical exports require valid human verification; failed export responses are shown in the UI.

Exports are downloaded locally.

## 10. Troubleshooting

- **API unreachable**: ensure backend is running on `127.0.0.1:8000`.
- **Model unavailable (503)**: train/install classifier model into `model-cache/classification/`.
- **Tesseract unavailable**: install `tesseract-ocr` and English language data, or use RapidOCR.
- **Upload rejected (413/422)**: check file type/size/page limits.
- **No bbox overlay on PDF**: expected in current MVP (metadata shown).

## 11. Privacy/safety notes

- Local-only app; no cloud upload.
- Files and DB are stored under local `storage/`.
- Do not use untrusted model artifacts.

## Current UI/API limitations

- The backend does not currently expose a training/evaluation dashboard or a settings API; no placeholder controls are shown for those features.
- Dynamic table cells are editable, but row insertion/deletion is not exposed by the correction API.
- PDF evidence locations are displayed as metadata; image documents support bbox overlays.
