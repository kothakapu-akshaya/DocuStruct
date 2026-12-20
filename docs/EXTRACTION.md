# Structured extraction and financial validation

Phase 5 turns OCR text and boxes into an evidence-backed structured record.
It is a deterministic rule + geometry pipeline, not a learned extractor. The
ML contribution in this project remains the document classifier.

## End-to-end processing API

`POST /api/processing/process` accepts one image or scanned PDF (multipart
field `file`, optional `engine`, `preprocess`, `language`) and returns:

1. the complete original OCR output (lines, tokens, boxes, confidence) plus
   per-page ingestion metadata (index, size, DPI/render info, rotation);
2. the trained classifier prediction, uncertainty and route;
3. the structured extraction result;
4. stage timings.

`GET /api/processing/schema` lists supported fields, line-item columns,
validation checks and review reasons.

A verified classifier artifact must be installed; otherwise the endpoint
returns `503`. OCR and classifier failures are reported as `422`/`503` rather
than a partial silent result.

## Layout-aware extraction

1. OCR lines are merged into visual rows by vertical overlap.
2. Single-token lines are split into proportional word boxes so label/value
   association has geometry even when an engine emits line-level boxes.
3. Financial labels are matched against an explicit synonym dictionary.
4. A value is associated on the same line first, then on a nearby line below.
5. Table headers supply column positions; rows are split into description and
   numeric columns, continuation lines attach to the previous item, and
   `quantity × unit_price ≈ amount` can reassign columns. A reassignment is
   flagged, never hidden.
6. Number parsing is locale-aware (`1,234.56` and `1.234,56`), percentage
   annotations are ignored as money, and ambiguous dates/currencies are
   flagged.

## Extracted fields

`merchant`, `customer`, `document_id`, `document_date`, `subtotal`,
`discount`, `tax`, `adjustments`, `total`, `currency`, plus any `tax_ids`.

Missing fields are returned with `value: null` and `status: "missing"`. No
value is invented. Every non-missing field includes:

- `raw_value` and a normalised `value`;
- `status` (`ok`, `uncertain`, `invalid`, `missing`);
- `confidence` with human-readable reasons;
- `flags` such as `ambiguous_date`, `ambiguous_number_format`,
  `aggregated_tax_lines`, `negative_in_source`;
- `evidence` entries with page, line, source text, bounding box,
  association method and OCR confidence.

## Line items

Each line item is a structured record with `description`, `quantity`,
`unit_price`, `amount`, evidence, confidence, flags and `needs_review`.
Continuation lines are merged into the description; arithmetic mismatches are
flagged without changing the recognised values.

## Decimal validation

All arithmetic uses `Decimal` with a documented tolerance (default `0.02`,
plus one cent per line for sums). Checks are:

- `quantity × unit_price = amount` for each item;
- `sum(line item amounts) = subtotal`;
- `subtotal + tax − discount + adjustments = total`.

Each check returns `ok`, `mismatch` or `insufficient_data`, the formula,
expected/actual values, difference, tolerance, basis and any explicit
assumptions (for example "missing tax treated as 0.00"). A mismatch never
rewrites an extracted value and always requests review.

## Confidence and manual review

The document result includes an overall confidence, `review_required` and a
review object with reasons such as `classification_review_required`,
`validation_mismatch`, `missing_critical_field`, `low_confidence_field` and
`ambiguous_currency`. Fields and line items carry their own `needs_review`
flags so a verification UI can highlight exactly what to check.

## Generic fallback

When the classifier routes a document to `generic_extraction`, no financial
schema is enforced. The result contains key/value pairs, dates, amounts,
emails, phone numbers, URLs and text blocks, each with evidence.

## Evaluation

`backend/scripts/evaluate_extraction.py` generates independent synthetic
financial documents with exact ground truth, scores fields, line items,
validation and confidence behaviour, and optionally runs the real RapidOCR +
classifier path on a rendered subset. Results are written to the ignored
`experiments/` directory.

```bash
cd backend
../.venv/bin/python scripts/evaluate_extraction.py --documents 60 --ocr 6
```

Synthetic layouts use labels the extractor supports, so synthetic scores are
optimistic by construction and are **not** real-world accuracy. The OCR subset
is small and also synthetic; real scanned invoice evaluation remains an open
item requiring approved real documents.
