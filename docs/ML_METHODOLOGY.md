# ML Methodology

This document describes the actual ML/rule-based methods implemented in the current MVP.

## 1. Component types (important)

| Component | Type |
|---|---|
| OCR (RapidOCR / Tesseract) | Pretrained printed OCR engines / runtime models |
| Handwriting OCR (TrOCR small, optional) | Pretrained line-recognition model (not custom-trained) |
| Mixed printed/handwritten routing | Deterministic line segmentation + confidence thresholds + pretrained engines |
| Image preprocessing | Deterministic CV rules (OpenCV/Pillow/NumPy) |
| Document classification | **Custom-trained ML** (scikit-learn) |
| Field/line-item extraction | Deterministic layout/rule-based + heuristics |
| Financial validation | Deterministic Decimal arithmetic rules |
| Review/confidence routing | Heuristic thresholds + evidence/confidence aggregation |

## 2. Classification

### Labels
- `invoice`
- `bill`
- `receipt`
- `general_document`

### Data
- Project-generated synthetic English document text (template-family based).
- Optional OCR-derived samples generated through the local OCR pipeline.
- Family-disjoint split strategy used to reduce template leakage.
- A fixed seed is used for reproducibility.

### Features
- TF-IDF word n-grams (1-2)
- TF-IDF character n-grams (3-5, char_wb)
- Combined feature union

### Models evaluated (trained)
- Multinomial Naive Bayes
- Logistic Regression
- Calibrated Linear SVM (CalibratedClassifierCV)

### Selection
- Select by validation macro-F1 (with robustness/latency considerations recorded in training artifacts).
- Held-out test evaluated after selection.

### Uncertainty / routing
- Calibrated confidence (when supported).
- Low confidence / narrow margin -> `review_required`.
- Route:
  - financial docs -> `financial_extraction` (when confident enough)
  - uncertain/general -> `generic_extraction`

### Artifact safety
- Model saved as joblib artifact + manifest.
- Loader validates manifest/schema/hash and loads only from configured local model directory.
- Treated as trusted local artifact only (not a sandbox for untrusted pickle files).

## 3. Extraction

### Financial extraction (deterministic)
- Layout reconstruction from OCR lines/tokens/bboxes.
- Label synonym matching and value association (same-line / nearby line).
- Line-item table reconstruction (columns, continuation rows, numeric parsing).
- Locale-aware number/date parsing with ambiguity flags.
- Decimal validation:
  - line item amount checks (`qty * unit_price ~= amount`)
  - subtotal/items consistency
  - total reconciliation (`subtotal + tax - discount + adjustments ~= total`)
- Mismatches are flagged; values are not silently overwritten.

### Generic extraction
- Fallback for general/uncertain documents.
- Extracts generic key-values/dates/amounts/contacts/URLs/text blocks with evidence.

## 4. Confidence and review

- Field-level confidence and evidence are attached.
- Document-level review reasons include classification uncertainty, missing critical fields, validation mismatch, low confidence, ambiguity.
- UI shows review queue and evidence highlights for manual verification.

## 5. Known ML limitations

- No real-world labeled dataset used for final claims.
- Synthetic metrics may overestimate performance.
- Calibration not validated on real scans.
- OCR noise/layout diversity in real documents can degrade extraction.
- Generic extraction is heuristic and limited.
- Handwriting fine-tuning (TrOCR small, `#20` / E11) is an opt-in CPU prototype; synthetic-only CER/WER measurements; no real-world handwriting accuracy claim.
- MediScript medical template pack (`#21` / E12) uses configurable local schema; uncertain/low-confidence medical entries require mandatory human verification before export/finalization. No medical samples or PHI are committed to the repo.
