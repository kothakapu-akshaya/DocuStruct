import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";

const summary = {
  id: "doc-1",
  filename: "invoice.png",
  source_type: "image",
  page_count: 1,
  file_size: 1234,
  category: "invoice",
  classifier_category: "invoice",
  category_override: null,
  route: "financial_extraction",
  financial: true,
  validation_status: "ok",
  review_required: true,
  extraction_summary: {
    merchant: "ACME SUPPLIES",
    customer: "Blue Oak Ltd",
    document_id: "INV-2026-0042",
    document_date: "2026-12-01",
    total: "40.70",
    currency: "USD",
  },
  line_item_count: 1,
  correction_count: 0,
  created_at: "2026-12-12T10:00:00+00:00",
  updated_at: "2026-12-12T10:00:00+00:00",
};

const detail = {
  ...summary,
  sha256: "abc",
  classification: {
    category: "invoice",
    model_version: "test-model",
    confidence: 0.99,
    confidence_type: "calibrated_probability",
    review_required: false,
    route: "financial_extraction",
    alternatives: [],
    uncertainty: {},
  },
  ocr: {
    filename: "invoice.png",
    engine: "rapidocr",
    source_type: "image",
    page_count: 1,
    duration_ms: 12,
    text: "ACME SUPPLIES\nTotal: 40.70",
    pages: [
      {
        index: 0,
        width: 1000,
        height: 1000,
        ocr: {
          engine: "rapidocr",
          language: "en",
          duration_ms: 12,
          text: "ACME SUPPLIES\nTotal: 40.70",
          normalized_text: "acme supplies total 40.70",
          mean_confidence: 0.98,
          lines: [
            { text: "ACME SUPPLIES", confidence: 0.99, bbox: { x0: 10, y0: 10, x1: 200, y1: 40 }, tokens: [] },
            { text: "Total: 40.70", confidence: 0.98, bbox: { x0: 10, y0: 100, x1: 180, y1: 130 }, tokens: [] },
          ],
        },
      },
    ],
  },
  original_extraction: {
    category: "invoice",
    route: "financial_extraction",
    financial: true,
    fields: {
      merchant: { name: "merchant", value: "ACME SUPPLIES", status: "ok", confidence: 0.99, confidence_reasons: [], flags: [], evidence: [{ page: 0, line: 0, text: "ACME SUPPLIES", bbox: { x0: 10, y0: 10, x1: 200, y1: 40 }, method: "label" }], needs_review: false },
      customer: { name: "customer", value: "Blue Oak Ltd", status: "ok", confidence: 0.95, confidence_reasons: [], flags: [], evidence: [], needs_review: false },
      document_id: { name: "document_id", value: "INV-2026-0042", status: "ok", confidence: 0.99, confidence_reasons: [], flags: [], evidence: [], needs_review: false },
      document_date: { name: "document_date", value: "2026-12-01", status: "ok", confidence: 0.99, confidence_reasons: [], flags: [], evidence: [], needs_review: false },
      subtotal: { name: "subtotal", value: "37.00", status: "ok", confidence: 0.99, confidence_reasons: [], flags: [], evidence: [], needs_review: false },
      discount: { name: "discount", value: null, status: "missing", confidence: null, confidence_reasons: [], flags: [], evidence: [], needs_review: false },
      tax: { name: "tax", value: "3.70", status: "ok", confidence: 0.99, confidence_reasons: [], flags: [], evidence: [], needs_review: false },
      adjustments: { name: "adjustments", value: null, status: "missing", confidence: null, confidence_reasons: [], flags: [], evidence: [], needs_review: false },
      total: { name: "total", value: "40.70", status: "ok", confidence: 0.99, confidence_reasons: [], flags: [], evidence: [{ page: 0, line: 1, text: "Total: 40.70", bbox: { x0: 10, y0: 100, x1: 180, y1: 130 }, method: "label" }], needs_review: false },
      currency: { name: "currency", value: "USD", status: "ok", confidence: 0.9, confidence_reasons: [], flags: [], evidence: [], needs_review: false },
    },
    tax_ids: [],
    line_items: [
      { index: 0, description: "Printer paper", quantity: "2", unit_price: "12.50", amount: "25.00", confidence: 0.98, flags: [], evidence: [{ page: 0, line: 0, text: "Printer paper 2 12.50 25.00", bbox: { x0: 10, y0: 60, x1: 400, y1: 90 }, method: "row" }], needs_review: false },
    ],
    validation: { status: "ok", checks: [{ name: "totals_reconciliation", status: "ok", formula: "subtotal + tax = total", expected: "40.70", actual: "40.70", difference: "0.00", tolerance: "0.02", assumptions: [], message: "Totals reconcile", evidence: [] }], summary: "1 check passed" },
    generic: {},
    currency: { code: "USD", symbol: "$", ambiguous: false, variants: ["$"] },
    confidence: 0.97,
    review_required: false,
    review: { required: false, reasons: [], missing_critical_fields: [], low_confidence_fields: [], fields_needing_review: [], line_items_needing_review: [], confidence_threshold: 0.6, validation_status: "ok" },
    original_text: "ACME SUPPLIES\nTotal: 40.70",
    page_count: 1,
  },
  extraction: null as unknown,
  processing: { duration_ms: 20, stages_ms: { ocr: 10, classification: 1, extraction: 2 } },
  corrections: [],
};
detail.extraction = JSON.parse(JSON.stringify(detail.original_extraction));

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("App", () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.dataset.theme = "";
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the document library, live health status, and export controls", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/health")) return jsonResponse({ status: "ok", service: "DocuStruct API", version: "0.1.0" });
      if (url.includes("/api/ocr/engines")) return jsonResponse({ engines: ["rapidocr", "tesseract"] });
      if (url.includes("/api/templates")) return jsonResponse({ items: [] });
      if (url.includes("/api/documents?") || url.endsWith("/api/documents")) {
        return jsonResponse({ items: [summary], total: 1, limit: 10, offset: 0, page: 1, pages: 1 });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByText(/API online/i)).toBeInTheDocument();
    expect(await screen.findByText("invoice.png")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /document library/i })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: /library export format/i })).toHaveValue("csv");
  });

  it("shows backend error when health check fails", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/health")) throw new Error("Failed to fetch");
      if (url.includes("/api/ocr/engines")) return jsonResponse({ engines: ["rapidocr"] });
      if (url.includes("/api/templates")) return jsonResponse({ items: [] });
      if (url.includes("/api/documents")) return jsonResponse({ items: [], total: 0, limit: 10, offset: 0, page: 1, pages: 0 });
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    expect(await screen.findAllByText(/API offline/i)).not.toHaveLength(0);
  });

  it("opens a document and saves a correction through the real API shape", async () => {
    const updated = JSON.parse(JSON.stringify(detail));
    updated.extraction.fields.total.value = "99.99";
    updated.extraction.validation.status = "mismatch";
    updated.validation_status = "mismatch";
    updated.review_required = true;
    updated.corrections = [{ id: 1, document_id: "doc-1", target_type: "field", target_name: "total", item_index: null, old_value: "40.70", new_value: "99.99", reason: "manual review", created_at: "2026-12-12T10:05:00+00:00" }];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/health")) return jsonResponse({ status: "ok", service: "DocuStruct API", version: "0.1.0" });
      if (url.includes("/api/ocr/engines")) return jsonResponse({ engines: ["rapidocr"] });
      if (url.includes("/api/templates")) return jsonResponse({ items: [] });
      if (url.includes("/api/documents?") && !url.includes("/corrections")) {
        return jsonResponse({ items: [summary], total: 1, limit: 10, offset: 0, page: 1, pages: 1 });
      }
      if (url.endsWith("/api/documents/doc-1/audit")) return jsonResponse({ items: [], total: 0 });
      if (url.endsWith("/api/documents/doc-1") && (!init || init.method === undefined)) return jsonResponse(detail);
      if (url.endsWith("/api/documents/doc-1/corrections") && init?.method === "POST") {
        const body = JSON.parse(String(init.body));
        expect(body.fields).toEqual([{ field: "total", value: "99.99" }]);
        expect(body.reason).toBe("manual review");
        expect(body.line_items).toEqual([]);
        return jsonResponse(updated);
      }
      throw new Error(`Unexpected fetch: ${url} ${init?.method ?? "GET"}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    const openButtons = await screen.findAllByRole("button", { name: "Open" });
    fireEvent.click(openButtons[0]);

    expect(await screen.findByRole("heading", { name: /verification workspace/i })).toBeInTheDocument();
    const totalInput = await screen.findByLabelText(/^total$/i);
    fireEvent.change(totalInput, { target: { value: "99.99" } });
    fireEvent.change(screen.getByLabelText(/correction reason/i), { target: { value: "manual review" } });
    fireEvent.click(screen.getByRole("button", { name: /save corrections/i }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(expect.stringContaining("/api/documents/doc-1/corrections"), expect.objectContaining({ method: "POST" })));
    expect(await screen.findByText(/Corrections saved/i)).toBeInTheDocument();
    expect(await screen.findByLabelText(/^total$/i)).toHaveValue("99.99");
  });

  it("toggles theme", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/health")) return jsonResponse({ status: "ok", service: "DocuStruct API", version: "0.1.0" });
      if (url.includes("/api/ocr/engines")) return jsonResponse({ engines: ["rapidocr"] });
      if (url.includes("/api/templates")) return jsonResponse({ items: [] });
      if (url.includes("/api/documents")) return jsonResponse({ items: [], total: 0, limit: 10, offset: 0, page: 1, pages: 0 });
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    const toggle = await screen.findByRole("button", { name: /toggle color theme/i });
    fireEvent.click(toggle);
    expect(document.documentElement.dataset.theme).toBeTruthy();
  });

  it("shows dashboard counts returned by the document and review APIs", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/health")) return jsonResponse({ status: "ok", service: "DocuStruct API", version: "0.1.0" });
      if (url.includes("/api/ocr/engines")) return jsonResponse({ engines: ["rapidocr"] });
      if (url.includes("/api/templates")) return jsonResponse({ items: [] });
      if (url.includes("/api/documents/review")) return jsonResponse({ items: [], total: 2, limit: 1, offset: 0, page: 1, pages: 2 });
      if (url.includes("financial=true")) return jsonResponse({ items: [], total: 1, limit: 1, offset: 0, page: 1, pages: 1 });
      if (url.includes("/api/documents")) return jsonResponse({ items: [], total: 4, limit: 1, offset: 0, page: 1, pages: 4 });
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /overview/i }));
    expect(await screen.findByText("4")).toBeInTheDocument();
    expect(screen.getByText("2")).toBeInTheDocument();
    expect(screen.getByText("1")).toBeInTheDocument();
  });

  it("submits table-cell corrections to the dynamic correction endpoint", async () => {
    const tableDetail = JSON.parse(JSON.stringify(detail));
    tableDetail.extraction.tables = {
      medicines: {
        key: "medicines",
        label: "Medicines",
        status: "ok",
        row_count: 1,
        flags: [],
        columns: [{ key: "medicine", label: "Medicine", type: "text" }],
        rows: [{ index: 0, confidence: 0.8, needs_review: false, cells: { medicine: { column: "medicine", value: "Sample A", status: "ok", evidence: [], flags: [] } } }],
      },
    };
    tableDetail.original_extraction = JSON.parse(JSON.stringify(tableDetail.extraction));
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/health")) return jsonResponse({ status: "ok", service: "DocuStruct API", version: "0.1.0" });
      if (url.includes("/api/ocr/engines")) return jsonResponse({ engines: ["rapidocr"] });
      if (url.includes("/api/templates")) return jsonResponse({ items: [] });
      if (url.includes("/api/documents?")) return jsonResponse({ items: [summary], total: 1, limit: 10, offset: 0, page: 1, pages: 1 });
      if (url.endsWith("/api/documents/doc-1/audit")) return jsonResponse({ items: [], total: 0 });
      if (url.endsWith("/api/documents/doc-1") && (!init || !init.method)) return jsonResponse(tableDetail);
      if (url.endsWith("/api/documents/doc-1/corrections")) {
        expect(JSON.parse(String(init?.body)).table_cells).toEqual([{ table: "medicines", row: 0, column: "medicine", value: "Sample B" }]);
        const updated = JSON.parse(JSON.stringify(tableDetail));
        updated.extraction.tables.medicines.rows[0].cells.medicine.value = "Sample B";
        return jsonResponse(updated);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    fireEvent.click((await screen.findAllByRole("button", { name: "Open" }))[0]);
    fireEvent.click(await screen.findByRole("tab", { name: "Tables" }));
    fireEvent.change(await screen.findByLabelText("medicines row 1 Medicine"), { target: { value: "Sample B" } });
    fireEvent.click(screen.getByRole("button", { name: /save corrections/i }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("/api/documents/doc-1/corrections"),
      expect.objectContaining({ method: "POST" }),
    ));
  });

  it("keeps medical export disabled until explicit verification and finalization", async () => {
    const medicalDetail = JSON.parse(JSON.stringify(detail));
    medicalDetail.extraction.medical = {
      domain: "medical",
      template_id: "built_in.mediscript",
      human_verification_required: true,
      finalization: { allowed: false, reason: "human_verification_required" },
      policy: "Human review required.",
      uncertain_entries: [{ id: "field:diagnosis", kind: "field", key: "diagnosis", status: "missing", reasons: ["status_missing"] }],
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/health")) return jsonResponse({ status: "ok", service: "DocuStruct API", version: "0.1.0" });
      if (url.includes("/api/ocr/engines")) return jsonResponse({ engines: ["rapidocr"] });
      if (url.includes("/api/templates")) return jsonResponse({ items: [] });
      if (url.includes("/api/documents?")) return jsonResponse({ items: [summary], total: 1, limit: 10, offset: 0, page: 1, pages: 1 });
      if (url.endsWith("/api/documents/doc-1/audit")) return jsonResponse({ items: [], total: 0 });
      if (url.includes("/api/processing/medical/verification")) return jsonResponse({ verified: false, record: null });
      if (url.endsWith("/api/documents/doc-1") && (!init || !init.method)) return jsonResponse(medicalDetail);
      if (url.endsWith("/api/processing/medical/verify")) {
        expect(JSON.parse(String(init?.body))).toMatchObject({ scope: "document", document_id: "doc-1", reviewed_by: "Reviewer", acknowledged: ["field:diagnosis"] });
        return jsonResponse({ verified: true, record: {} });
      }
      if (url.endsWith("/api/processing/medical/finalize")) return jsonResponse({ finalized: true, export_allowed: true });
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    fireEvent.click((await screen.findAllByRole("button", { name: "Open" }))[0]);
    const exportButton = await screen.findByRole("button", { name: "Export" });
    expect(exportButton).toBeDisabled();
    fireEvent.click(await screen.findByRole("tab", { name: /review & history/i }));
    fireEvent.change(screen.getByLabelText(/human reviewer/i), { target: { value: "Reviewer" } });
    fireEvent.click(screen.getByRole("checkbox", { name: /field:diagnosis/i }));
    fireEvent.click(screen.getByRole("button", { name: /verify and finalize/i }));
    expect(await screen.findByText(/medical verification recorded/i)).toBeInTheDocument();
    await waitFor(() => expect(exportButton).toBeEnabled());
  });

  it("loads template schemas from the versioned template detail endpoint", async () => {
    const template = {
      template_id: "sample.schema",
      version: "2",
      name: "Sample schema",
      description: "Synthetic schema",
      task: "extraction",
      status: "active" as const,
      schema: { fields: [{ key: "title", label: "Title", type: "text" }], rules: [], meta: {} },
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/health")) return jsonResponse({ status: "ok", service: "DocuStruct API", version: "0.1.0" });
      if (url.includes("/api/ocr/engines")) return jsonResponse({ engines: ["rapidocr"] });
      if (url === "/api/templates") return jsonResponse({ items: [{ ...template, schema: undefined }] });
      if (url === "/api/templates/sample.schema") return jsonResponse(template);
      if (url.includes("/api/documents")) return jsonResponse({ items: [], total: 0, limit: 10, offset: 0, page: 1, pages: 0 });
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    expect(await screen.findByRole("option", { name: /Sample schema · v2/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /templates/i }));
    expect(await screen.findByText(/1 fields · 0 tables/i)).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Sample schema" })).toBeInTheDocument();
  });
});
