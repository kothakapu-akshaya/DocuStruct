# User Guide

This guide describes the current local MVP workflow.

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

## 2. Check system status

- The top bar shows API health (`API online` when backend is reachable).
- Use the theme toggle for light/dark mode.

## 3. Upload a document

- In the **Upload document** panel, choose a JPG/PNG image or scanned PDF.
- Click **Process and store**.
- The app uploads the file to the backend, runs OCR + classification + extraction, stores it locally, and opens the document detail view.

Notes:
- Single-document upload only.
- Large/invalid files are rejected with an error message.

## 4. Review extraction (side-by-side)

The document view shows:
- **Original document** preview (image preview; PDF file preview/link)
- **OCR text** panel
- **Structured extraction** editor (fields + line items)
- **Validation** checks and review reasons
- **Correction history**

Use **Show evidence** on fields/line items to highlight the source bbox (image overlay when available). PDF overlay is metadata-only.

## 5. Edit and save corrections

- Edit field values and/or line items.
- Optionally set category override and a correction reason.
- Click **Save corrections**.

Behavior:
- Corrections are saved as append-only history.
- Original OCR/extraction are preserved.
- Financial totals/validation are rechecked after correction.

## 6. Search and manage documents

In the Library view you can:
- Search by text
- Filter by category, validation status, and review-only
- Open a document
- Delete a document

Use **Review queue** to focus on documents flagged for review.

## 7. Export

- Per-document export: JSON/CSV/XLSX/TXT buttons in document view.
- Library export: export current filtered list as CSV/JSON/XLSX/TXT.

Exports are downloaded locally.

## 8. Troubleshooting

- **API unreachable**: ensure backend is running on `127.0.0.1:8000`.
- **Model unavailable (503)**: train/install classifier model into `model-cache/classification/`.
- **Tesseract unavailable**: install `tesseract-ocr` and English language data, or use RapidOCR.
- **Upload rejected (413/422)**: check file type/size/page limits.
- **No bbox overlay on PDF**: expected in current MVP (metadata shown).

## 9. Privacy/safety notes

- Local-only app; no cloud upload.
- Files and DB are stored under local `storage/`.
- Do not use untrusted model artifacts.
