export interface HealthStatus {
  status: string;
  service: string;
  version: string;
}

export interface BBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Evidence {
  page: number;
  line: number;
  text: string;
  bbox: BBox;
  method: string;
  label?: string | null;
  ocr_confidence?: number | null;
}

export interface ExtractedField {
  name: string;
  type?: string;
  value: string | null;
  raw_value?: string | null;
  status: "ok" | "missing" | "uncertain" | "invalid" | string;
  confidence?: number | null;
  confidence_reasons: string[];
  flags: string[];
  evidence: Evidence[];
  needs_review: boolean;
  normalized?: string | null;
}

export interface LineItem {
  index: number;
  description: string | null;
  quantity: string | null;
  unit_price: string | null;
  amount: string | null;
  confidence?: number | null;
  flags: string[];
  evidence: Evidence[];
  needs_review: boolean;
  column_assignment?: string;
}

export interface ValidationCheck {
  name: string;
  status: string;
  formula: string;
  expected?: string | null;
  actual?: string | null;
  difference?: string | null;
  tolerance?: string | null;
  basis?: string | null;
  assumptions: string[];
  message: string;
  evidence: Evidence[];
}

export interface ValidationReport {
  status: "ok" | "mismatch" | "insufficient_data" | "not_applicable" | string;
  checks: ValidationCheck[];
  tolerance?: string;
  summary: string;
}

export interface Extraction {
  category: string;
  route: string;
  financial: boolean;
  fields: Record<string, ExtractedField>;
  tables?: Record<string, DynamicTable>;
  medical?: MedicalBlock;
  tax_ids: ExtractedField[];
  line_items: LineItem[];
  validation: ValidationReport;
  generic: Record<string, unknown>;
  currency: { code?: string | null; symbol?: string | null; ambiguous?: boolean; variants?: string[] };
  confidence?: number | null;
  review_required: boolean;
  review: {
    required: boolean;
    reasons: string[];
    missing_critical_fields?: string[];
    low_confidence_fields?: string[];
    fields_needing_review?: string[];
    line_items_needing_review?: number[];
    confidence_threshold?: number;
    validation_status?: string;
  };
  original_text?: string;
  page_count?: number;
}

export interface DynamicTableCell {
  column: string;
  value: string | null;
  raw_value?: string | null;
  status: string;
  confidence?: number | null;
  evidence: Evidence[];
  flags: string[];
}

export interface DynamicTableRow {
  index: number;
  cells: Record<string, DynamicTableCell>;
  confidence?: number | null;
  needs_review: boolean;
}

export interface DynamicTable {
  key: string;
  label: string | null;
  columns: Array<{ key: string; label?: string | null; type: string; options?: string[] | null }>;
  rows: DynamicTableRow[];
  status: string;
  flags: string[];
  row_count: number;
}

export interface MedicalBlock {
  domain: string;
  template_id: string;
  human_verification_required: boolean;
  finalization: { allowed: boolean; reason?: string };
  uncertain_entries: Array<{ id: string; kind: string; key: string; index?: number; status: string; reasons: string[] }>;
  policy: string;
}

export interface OcrToken {
  text: string;
  confidence: number | null;
  bbox: BBox;
}

export interface OcrLine {
  text: string;
  confidence: number | null;
  bbox: BBox;
  tokens: OcrToken[];
}

export interface OcrPage {
  index: number;
  width: number;
  height: number;
  quality?: Record<string, unknown>;
  preprocessing?: Record<string, unknown>;
  ocr: {
    engine: string;
    language: string;
    duration_ms: number;
    text: string;
    normalized_text: string;
    mean_confidence: number | null;
    lines: OcrLine[];
  };
}

export interface OcrPayload {
  filename: string;
  engine: string;
  source_type: string;
  page_count: number;
  duration_ms: number;
  pages: OcrPage[];
  text?: string;
}

export interface Classification {
  category: string;
  model_version: string;
  confidence: number | null;
  confidence_type: string;
  review_required: boolean;
  route: string;
  alternatives: Array<{ category: string; probability: number }>;
  uncertainty: Record<string, unknown>;
}

export interface Correction {
  id: number;
  document_id: string;
  target_type: string;
  target_name: string;
  item_index: number | null;
  old_value: string | null;
  new_value: string | null;
  reason: string | null;
  created_at: string;
}

export interface DocumentSummary {
  id: string;
  filename: string;
  source_type: string;
  page_count: number;
  file_size: number;
  category: string;
  classifier_category: string;
  category_override: string | null;
  route: string;
  financial: boolean;
  validation_status: string;
  review_required: boolean;
  extraction_summary: {
    merchant: string | null;
    customer: string | null;
    document_id: string | null;
    document_date: string | null;
    total: string | null;
    currency: string | null;
  };
  line_item_count: number;
  correction_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentDetail extends DocumentSummary {
  sha256: string;
  classification: Classification;
  ocr: OcrPayload;
  original_extraction: Extraction;
  extraction: Extraction;
  processing: { duration_ms?: number; stages_ms?: Record<string, number> };
  corrections: Correction[];
  full_text?: string;
  template_id?: string | null;
  template_version?: string | null;
}

export interface DocumentListResponse {
  items: DocumentSummary[];
  total: number;
  limit: number;
  offset: number;
  page: number;
  pages: number;
}

export interface CorrectionRequest {
  category?: string | null;
  fields?: Array<{ field: string; value: string | null }>;
  line_items?: Array<{
    index: number;
    description?: string | null;
    quantity?: string | null;
    unit_price?: string | null;
    amount?: string | null;
  }>;
  table_cells?: Array<{ table: string; row: number; column: string; value: string | null }>;
  reason?: string | null;
}

export interface TemplateRecord {
  template_id: string;
  version: string;
  name: string;
  description?: string | null;
  task: string;
  status: "draft" | "active" | "deprecated" | "disabled";
  schema: {
    fields: Array<{
      key: string;
      label?: string | null;
      type: string;
      required?: boolean;
      group?: string | null;
      options?: string[] | null;
      columns?: Array<{ key: string; label?: string | null; type: string; options?: string[] | null }>;
    }>;
    rules?: unknown[];
    meta?: Record<string, unknown> | null;
  };
}

export interface ReviewQueueItem {
  id: string;
  filename: string;
  category: string;
  template_id?: string | null;
  template_version?: string | null;
  validation_status: string;
  review_required: boolean;
  confidence?: number | null;
  reason_codes: string[];
  uncertain_entry_count: number;
  medical: boolean;
  line_item_count: number;
  table_count: number;
  correction_count: number;
  updated_at: string;
}

export interface ReviewQueueResponse {
  items: ReviewQueueItem[];
  total: number;
  limit: number;
  offset: number;
  page: number;
  pages: number;
}
