import { useCallback, useEffect, useMemo, useState } from "react";

import {
  deleteDocument,
  documentExportUrl,
  documentFileUrl,
  fetchHealth,
  getDocument,
  libraryExportUrl,
  listDocuments,
  patchCategory,
  saveCorrections,
  uploadDocument,
} from "./lib/api";
import type {
  DocumentDetail,
  DocumentSummary,
  Evidence,
  Extraction,
  HealthStatus,
  LineItem,
} from "./types";

type View = "library" | "review" | "document";
type Notice = { kind: "ok" | "error"; text: string } | null;
type Theme = "light" | "dark";

const CATEGORIES = ["invoice", "bill", "receipt", "general_document"] as const;
const EXPORT_FORMATS = ["csv", "json", "xlsx", "txt"] as const;
const FIELD_ORDER = [
  "merchant",
  "customer",
  "document_id",
  "document_date",
  "subtotal",
  "discount",
  "tax",
  "adjustments",
  "total",
  "currency",
];

function formatDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function statusLabel(status: string): string {
  return status.replaceAll("_", " ");
}

function confidencePct(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function loadTheme(): Theme {
  const saved = localStorage.getItem("docustruct-theme");
  if (saved === "dark" || saved === "light") return saved;
  if (typeof window.matchMedia === "function") {
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  return "light";
}

function emptyLineItem(index: number): LineItem {
  return {
    index,
    description: "",
    quantity: null,
    unit_price: null,
    amount: null,
    flags: [],
    evidence: [],
    needs_review: false,
  };
}

function normalizeLineItems(items: LineItem[]): LineItem[] {
  return [...items]
    .sort((a, b) => a.index - b.index)
    .map((item, index) => ({ ...item, index }));
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(loadTheme);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [view, setView] = useState<View>("library");
  const [notice, setNotice] = useState<Notice>(null);

  const [items, setItems] = useState<DocumentSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [loadingList, setLoadingList] = useState(false);
  const [q, setQ] = useState("");
  const [category, setCategory] = useState("");
  const [validationStatus, setValidationStatus] = useState("");
  const [reviewOnly, setReviewOnly] = useState(false);
  const [page, setPage] = useState(1);
  const limit = 10;

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [editFields, setEditFields] = useState<Record<string, string>>({});
  const [editItems, setEditItems] = useState<LineItem[]>([]);
  const [editCategory, setEditCategory] = useState<string>("");
  const [reason, setReason] = useState("");
  const [saving, setSaving] = useState(false);
  const [activeEvidence, setActiveEvidence] = useState<Evidence | null>(null);
  const [selectedPage, setSelectedPage] = useState(0);
  const [showOriginal, setShowOriginal] = useState(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("docustruct-theme", theme);
  }, [theme]);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((value) => {
        setHealth(value);
        setHealthError(null);
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setHealth(null);
        setHealthError(error instanceof Error ? error.message : "Backend unreachable");
      });
    return () => controller.abort();
  }, []);

  const loadList = useCallback(async () => {
    setLoadingList(true);
    try {
      const response = await listDocuments({
        q: q || undefined,
        category: category || undefined,
        validation_status: validationStatus || undefined,
        review_required: reviewOnly ? "true" : undefined,
        sort: "updated_at",
        order: "desc",
        limit,
        offset: (page - 1) * limit,
      });
      setItems(response.items);
      setTotal(response.total);
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Failed to load documents" });
    } finally {
      setLoadingList(false);
    }
  }, [q, category, validationStatus, reviewOnly, page]);

  useEffect(() => {
    void loadList();
  }, [loadList]);

  const openDocument = useCallback(async (id: string) => {
    setSelectedId(id);
    setView("document");
    setLoadingDetail(true);
    setNotice(null);
    try {
      const value = await getDocument(id);
      setDetail(value);
      setSelectedPage(0);
      setActiveEvidence(null);
      setShowOriginal(false);
      const fields: Record<string, string> = {};
      for (const [name, field] of Object.entries(value.extraction.fields)) {
        fields[name] = field.value ?? "";
      }
      // ensure standard fields exist
      for (const name of FIELD_ORDER) if (!(name in fields)) fields[name] = "";
      setEditFields(fields);
      setEditItems(normalizeLineItems(value.extraction.line_items ?? []));
      setEditCategory(value.category_override ?? "");
      setReason("");
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Failed to load document" });
    } finally {
      setLoadingDetail(false);
    }
  }, []);

  const onUpload = async (file: File) => {
    setUploading(true);
    setUploadError(null);
    setNotice(null);
    try {
      const created = await uploadDocument(file);
      setNotice({ kind: "ok", text: `Processed and stored “${created.filename}”.` });
      setPage(1);
      await loadList();
      await openDocument(created.id);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Upload failed";
      setUploadError(message);
      setNotice({ kind: "error", text: message });
    } finally {
      setUploading(false);
    }
  };

  const onSave = async () => {
    if (!detail) return;
    setSaving(true);
    setNotice(null);
    try {
      const original = detail.extraction;
      const fieldPayload: Array<{ field: string; value: string | null }> = [];
      for (const [name, value] of Object.entries(editFields)) {
        const old = original.fields[name]?.value ?? "";
        if (value !== old) fieldPayload.push({ field: name, value: value.trim() === "" ? null : value });
      }
      const itemPayload = editItems.map((item) => {
        const old = original.line_items.find((line) => line.index === item.index);
        const payload: {
          index: number;
          description?: string | null;
          quantity?: string | null;
          unit_price?: string | null;
          amount?: string | null;
        } = { index: item.index };
        const nextDesc = item.description?.trim() || null;
        const oldDesc = old?.description ?? null;
        if (nextDesc !== oldDesc) payload.description = nextDesc;
        for (const key of ["quantity", "unit_price", "amount"] as const) {
          const nextVal = (item[key] || "").toString().trim() || null;
          const oldVal = old?.[key] ?? null;
          if (nextVal !== oldVal) payload[key] = nextVal;
        }
        return payload;
      }).filter((item) => Object.keys(item).length > 1);

      const categoryPayload = editCategory === "" ? null : editCategory;
      const categoryChanged = categoryPayload !== (detail.category_override ?? null);

      if (fieldPayload.length === 0 && itemPayload.length === 0 && !categoryChanged) {
        setNotice({ kind: "ok", text: "No changes to save." });
        return;
      }

      const updated = await saveCorrections(detail.id, {
        category: categoryChanged ? categoryPayload : undefined,
        fields: fieldPayload,
        line_items: itemPayload,
        reason: reason.trim() || undefined,
      });
      setDetail(updated);
      setEditCategory(updated.category_override ?? "");
      const fields: Record<string, string> = {};
      for (const [name, field] of Object.entries(updated.extraction.fields)) fields[name] = field.value ?? "";
      for (const name of FIELD_ORDER) if (!(name in fields)) fields[name] = "";
      setEditFields(fields);
      setEditItems(normalizeLineItems(updated.extraction.line_items ?? []));
      setReason("");
      setNotice({ kind: "ok", text: "Corrections saved and financial values revalidated." });
      await loadList();
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Save failed" });
    } finally {
      setSaving(false);
    }
  };

  const onDelete = async () => {
    if (!detail) return;
    if (!window.confirm(`Delete “${detail.filename}”? This removes the stored record and file.`)) return;
    try {
      await deleteDocument(detail.id);
      setNotice({ kind: "ok", text: "Document deleted." });
      setDetail(null);
      setSelectedId(null);
      setView("library");
      await loadList();
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Delete failed" });
    }
  };

  const onCategoryQuickSave = async () => {
    if (!detail) return;
    try {
      const updated = await patchCategory(detail.id, editCategory === "" ? null : editCategory, reason || undefined);
      setDetail(updated);
      setEditCategory(updated.category_override ?? "");
      setNotice({ kind: "ok", text: "Category override saved." });
      await loadList();
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Category update failed" });
    }
  };

  const currentExtraction: Extraction | null = detail ? (showOriginal ? detail.original_extraction : detail.extraction) : null;
  const pageImage = detail?.ocr.pages.find((p) => p.index === selectedPage) ?? detail?.ocr.pages[0] ?? null;
  const pageCount = Math.max(1, Math.ceil(total / limit));

  const reviewItems = useMemo(() => items.filter((item) => item.review_required), [items]);

  return (
    <div className="app">
      <a className="skip-link" href="#main">Skip to content</a>
      <header className="topbar">
        <div>
          <p className="eyebrow">Offline document intelligence</p>
          <h1>DocuStruct</h1>
        </div>
        <div className="topbar-actions">
          <div className={`health-pill ${health ? "ok" : "bad"}`} role="status" aria-live="polite">
            {health ? `API online · v${health.version}` : `API offline${healthError ? `: ${healthError}` : ""}`}
          </div>
          <button className="secondary" onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))} aria-label="Toggle color theme">
            {theme === "dark" ? "Light mode" : "Dark mode"}
          </button>
        </div>
      </header>

      <nav className="nav" aria-label="Primary">
        <button className={view === "library" ? "nav-btn active" : "nav-btn"} onClick={() => setView("library")}>Library</button>
        <button className={view === "review" ? "nav-btn active" : "nav-btn"} onClick={() => { setView("review"); setReviewOnly(true); setPage(1); }}>Review queue</button>
        <button className={view === "document" ? "nav-btn active" : "nav-btn"} onClick={() => setView("document")} disabled={!selectedId}>Document</button>
      </nav>

      {notice && (
        <div className={`notice ${notice.kind}`} role={notice.kind === "error" ? "alert" : "status"} aria-live="polite">
          <span>{notice.text}</span>
          <button className="ghost" onClick={() => setNotice(null)} aria-label="Dismiss message">×</button>
        </div>
      )}

      <main id="main" className="layout">
        <section className="panel upload-panel">
          <div className="panel-header">
            <div>
              <h2>Upload a document</h2>
              <p className="muted">Image or scanned PDF. Processed locally through OCR, classification, extraction, and stored in SQLite.</p>
            </div>
          </div>
          <UploadForm uploading={uploading} error={uploadError} onUpload={onUpload} />
        </section>

        <section className="panel library-panel">
          <div className="panel-header wrap">
            <div>
              <h2>{view === "review" ? "Review queue" : "Document library"}</h2>
              <p className="muted">{total} document{total === 1 ? "" : "s"}{reviewOnly ? " needing review (current filter)" : ""}.</p>
            </div>
            <div className="export-row">
              {EXPORT_FORMATS.map((format) => (
                <a key={format} className="secondary link-btn" href={libraryExportUrl(format, {
                  q: q || undefined,
                  category: category || undefined,
                  validation_status: validationStatus || undefined,
                  review_required: reviewOnly ? "true" : undefined,
                })}>
                  Export {format.toUpperCase()}
                </a>
              ))}
            </div>
          </div>

          <div className="filters" aria-label="Filters">
            <label>
              <span>Search</span>
              <input value={q} onChange={(e) => { setQ(e.target.value); setPage(1); }} placeholder="Filename, merchant, ID, text..." />
            </label>
            <label>
              <span>Category</span>
              <select value={category} onChange={(e) => { setCategory(e.target.value); setPage(1); }}>
                <option value="">All categories</option>
                {CATEGORIES.map((c) => <option key={c} value={c}>{statusLabel(c)}</option>)}
              </select>
            </label>
            <label>
              <span>Validation</span>
              <select value={validationStatus} onChange={(e) => { setValidationStatus(e.target.value); setPage(1); }}>
                <option value="">All statuses</option>
                {["ok", "mismatch", "insufficient_data", "not_applicable"].map((s) => <option key={s} value={s}>{statusLabel(s)}</option>)}
              </select>
            </label>
            <label className="checkbox">
              <input type="checkbox" checked={reviewOnly} onChange={(e) => { setReviewOnly(e.target.checked); setPage(1); if (e.target.checked) setView("review"); }} />
              <span>Review required only</span>
            </label>
            <button className="secondary" onClick={() => void loadList()} disabled={loadingList}>{loadingList ? "Loading…" : "Refresh"}</button>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Document</th>
                  <th>Category</th>
                  <th>Validation</th>
                  <th>Review</th>
                  <th>Total</th>
                  <th>Updated</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.length === 0 && !loadingList && (
                  <tr><td colSpan={7} className="empty">No documents found. Upload a document to begin.</td></tr>
                )}
                {items.map((item) => (
                  <tr key={item.id} className={item.id === selectedId ? "selected" : ""}>
                    <td>
                      <div className="doc-name">{item.filename}</div>
                      <div className="muted small">{item.extraction_summary.merchant || item.extraction_summary.document_id || item.source_type}</div>
                    </td>
                    <td><span className="pill">{statusLabel(item.category)}</span></td>
                    <td><span className={`pill ${item.validation_status}`}>{statusLabel(item.validation_status)}</span></td>
                    <td>{item.review_required ? <span className="pill warn">Needs review</span> : <span className="pill ok">Ready</span>}</td>
                    <td>{item.extraction_summary.total ? `${item.extraction_summary.total} ${item.extraction_summary.currency ?? ""}` : "—"}</td>
                    <td className="small">{formatDate(item.updated_at)}</td>
                    <td>
                      <div className="row-actions">
                        <button className="secondary small-btn" onClick={() => void openDocument(item.id)}>Open</button>
                        <a className="secondary small-btn link-btn" href={documentExportUrl(item.id, "json")}>JSON</a>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="pagination">
            <button className="secondary" disabled={page <= 1} onClick={() => setPage((p) => Math.max(1, p - 1))}>Previous</button>
            <span className="muted">Page {page} of {pageCount}</span>
            <button className="secondary" disabled={page >= pageCount} onClick={() => setPage((p) => Math.min(pageCount, p + 1))}>Next</button>
          </div>
          {view === "review" && !reviewOnly && reviewItems.length > 0 && (
            <p className="muted small">Tip: enable “Review required only” to focus the queue.</p>
          )}
        </section>

        <section className="panel detail-panel">
          <div className="panel-header wrap">
            <div>
              <h2>Verification workspace</h2>
              <p className="muted">Side-by-side original document and extracted data. Edits are saved as corrections and revalidated.</p>
            </div>
            {detail && (
              <div className="export-row">
                {EXPORT_FORMATS.map((format) => (
                  <a key={format} className="secondary link-btn" href={documentExportUrl(detail.id, format)}>Export {format.toUpperCase()}</a>
                ))}
                <button className="danger" onClick={() => void onDelete()}>Delete</button>
              </div>
            )}
          </div>

          {loadingDetail && <p className="muted" role="status">Loading document…</p>}
          {!detail && !loadingDetail && <p className="empty">Select a document from the library to review and edit.</p>}

          {detail && currentExtraction && (
            <>
              <div className="detail-meta">
                <div><span className="meta-label">File</span><strong>{detail.filename}</strong></div>
                <div><span className="meta-label">Category</span><strong>{statusLabel(detail.category)}</strong></div>
                <div><span className="meta-label">Validation</span><span className={`pill ${detail.validation_status}`}>{statusLabel(detail.validation_status)}</span></div>
                <div><span className="meta-label">Review</span>{detail.review_required ? <span className="pill warn">Needs review</span> : <span className="pill ok">Ready</span>}</div>
                <div><span className="meta-label">Confidence</span><strong>{confidencePct(detail.extraction.confidence)}</strong></div>
                <div><span className="meta-label">Corrections</span><strong>{detail.corrections.length}</strong></div>
              </div>

              <div className="workspace">
                <div className="viewer">
                  <div className="subhead">
                    <h3>Original document</h3>
                    <div className="row-actions">
                      {detail.ocr.pages.length > 1 && (
                        <label className="inline-select">Page
                          <select value={selectedPage} onChange={(e) => setSelectedPage(Number(e.target.value))}>
                            {detail.ocr.pages.map((p) => <option key={p.index} value={p.index}>{p.index + 1}</option>)}
                          </select>
                        </label>
                      )}
                      <a className="secondary small-btn link-btn" href={documentFileUrl(detail.id)} target="_blank" rel="noreferrer">Open file</a>
                    </div>
                  </div>
                  <DocumentViewer
                    detail={detail}
                    page={pageImage}
                    activeEvidence={activeEvidence}
                  />
                  <div className="ocr-text">
                    <h4>OCR text (original)</h4>
                    <pre>{pageImage?.ocr.text || detail.ocr.pages.map((p) => p.ocr.text).join("\n\n") || "(no text)"}</pre>
                  </div>
                </div>

                <div className="editor">
                  <div className="subhead">
                    <h3>Extracted data</h3>
                    <label className="checkbox">
                      <input type="checkbox" checked={showOriginal} onChange={(e) => setShowOriginal(e.target.checked)} />
                      <span>Show original extraction (read-only)</span>
                    </label>
                  </div>

                  <div className="editor-block">
                    <label>
                      <span>Category override</span>
                      <div className="inline-field">
                        <select value={editCategory} onChange={(e) => setEditCategory(e.target.value)} disabled={showOriginal}>
                          <option value="">Use classifier ({statusLabel(detail.classifier_category)})</option>
                          {CATEGORIES.map((c) => <option key={c} value={c}>{statusLabel(c)}</option>)}
                        </select>
                        <button className="secondary" onClick={() => void onCategoryQuickSave()} disabled={showOriginal || saving}>Apply</button>
                      </div>
                    </label>
                  </div>

                  <div className="editor-block">
                    <h4>Fields</h4>
                    <div className="fields-grid">
                      {FIELD_ORDER.map((name) => {
                        const field = currentExtraction.fields[name];
                        const value = showOriginal ? (field?.value ?? "") : (editFields[name] ?? "");
                        return (
                          <label key={name} className={`field ${field?.needs_review ? "needs-review" : ""}`}>
                            <div className="field-label">
                              <span>{statusLabel(name)}</span>
                              <span className="muted small">
                                {field ? `${statusLabel(field.status)}${field.confidence != null ? ` · ${confidencePct(field.confidence)}` : ""}` : "missing"}
                              </span>
                            </div>
                            <div className="field-input-row">
                              <input
                                value={value}
                                onChange={(e) => setEditFields((prev) => ({ ...prev, [name]: e.target.value }))}
                                readOnly={showOriginal}
                                aria-label={statusLabel(name)}
                              />
                              {field?.evidence?.[0] && (
                                <button
                                  type="button"
                                  className="ghost small-btn"
                                  onClick={() => { setActiveEvidence(field.evidence[0]); setSelectedPage(field.evidence[0].page); }}
                                  aria-label={`Show evidence for ${statusLabel(name)}`}
                                >
                                  Evidence
                                </button>
                              )}
                            </div>
                            {field?.needs_review && <div className="field-note">Needs review</div>}
                          </label>
                        );
                      })}
                    </div>
                  </div>

                  <div className="editor-block">
                    <div className="subhead">
                      <h4>Line items</h4>
                      {!showOriginal && (
                        <button className="secondary small-btn" onClick={() => setEditItems((prev) => [...prev, emptyLineItem(prev.length)])}>Add row</button>
                      )}
                    </div>
                    <div className="table-wrap">
                      <table className="data-table compact">
                        <thead>
                          <tr>
                            <th>#</th><th>Description</th><th>Qty</th><th>Unit price</th><th>Amount</th><th>Flags</th><th></th>
                          </tr>
                        </thead>
                        <tbody>
                          {(showOriginal ? (currentExtraction.line_items ?? []) : editItems).length === 0 && (
                            <tr><td colSpan={7} className="empty">No line items.</td></tr>
                          )}
                          {(showOriginal ? (currentExtraction.line_items ?? []) : editItems).map((item, idx) => (
                            <tr key={`${item.index}-${idx}`} className={item.needs_review ? "row-warn" : ""}>
                              <td>{item.index + 1}</td>
                              <td><input value={item.description ?? ""} readOnly={showOriginal} onChange={(e) => setEditItems((prev) => prev.map((r, i) => i === idx ? { ...r, description: e.target.value } : r))} aria-label={`Line item ${item.index + 1} description`} /></td>
                              <td><input value={item.quantity ?? ""} readOnly={showOriginal} onChange={(e) => setEditItems((prev) => prev.map((r, i) => i === idx ? { ...r, quantity: e.target.value } : r))} aria-label={`Line item ${item.index + 1} quantity`} /></td>
                              <td><input value={item.unit_price ?? ""} readOnly={showOriginal} onChange={(e) => setEditItems((prev) => prev.map((r, i) => i === idx ? { ...r, unit_price: e.target.value } : r))} aria-label={`Line item ${item.index + 1} unit price`} /></td>
                              <td><input value={item.amount ?? ""} readOnly={showOriginal} onChange={(e) => setEditItems((prev) => prev.map((r, i) => i === idx ? { ...r, amount: e.target.value } : r))} aria-label={`Line item ${item.index + 1} amount`} /></td>
                              <td className="small muted">{item.flags?.length ? item.flags.join(", ") : "—"}</td>
                              <td>
                                <div className="row-actions">
                                  {item.evidence?.[0] && <button type="button" className="ghost small-btn" onClick={() => { setActiveEvidence(item.evidence[0]); setSelectedPage(item.evidence[0].page); }}>Evidence</button>}
                                  {!showOriginal && <button type="button" className="ghost small-btn" onClick={() => setEditItems((prev) => normalizeLineItems(prev.filter((_, i) => i !== idx)))}>Remove</button>}
                                </div>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="editor-block">
                    <h4>Validation</h4>
                    {currentExtraction.validation.checks.length === 0 ? (
                      <p className="muted">No validation checks for this document.</p>
                    ) : (
                      <ul className="checks">
                        {currentExtraction.validation.checks.map((check) => (
                          <li key={check.name} className={`check ${check.status}`}>
                            <div className="check-head">
                              <span className={`pill ${check.status}`}>{statusLabel(check.status)}</span>
                              <strong>{check.name.replaceAll("_", " ")}</strong>
                            </div>
                            <div className="muted small">{check.formula}</div>
                            <div className="small">{check.message}</div>
                            {(check.expected || check.actual) && (
                              <div className="small muted">Expected: {check.expected ?? "—"} · Actual: {check.actual ?? "—"} {check.difference ? `· Diff: ${check.difference}` : ""}</div>
                            )}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>

                  {!showOriginal && (
                    <div className="editor-block save-row">
                      <label className="reason">
                        <span>Correction reason (optional)</span>
                        <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Why was this corrected?" />
                      </label>
                      <div className="row-actions">
                        <button className="primary" onClick={() => void onSave()} disabled={saving}>{saving ? "Saving…" : "Save corrections"}</button>
                      </div>
                    </div>
                  )}

                  <div className="editor-block">
                    <h4>Correction history</h4>
                    {detail.corrections.length === 0 ? (
                      <p className="muted">No corrections recorded.</p>
                    ) : (
                      <div className="table-wrap">
                        <table className="data-table compact">
                          <thead><tr><th>Time</th><th>Type</th><th>Target</th><th>Old</th><th>New</th><th>Reason</th></tr></thead>
                          <tbody>
                            {detail.corrections.map((c) => (
                              <tr key={c.id}>
                                <td className="small">{formatDate(c.created_at)}</td>
                                <td>{c.target_type}</td>
                                <td>{c.target_name}{c.item_index != null ? ` [${c.item_index + 1}]` : ""}</td>
                                <td className="small muted">{c.old_value ?? "—"}</td>
                                <td className="small">{c.new_value ?? "—"}</td>
                                <td className="small muted">{c.reason ?? "—"}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </>
          )}
        </section>
      </main>

      <footer className="footer">
        <span>DocuStruct — local, offline document processing.</span>
        <span className="muted">Original OCR evidence is preserved; corrections are stored as history.</span>
      </footer>
    </div>
  );
}

function UploadForm({
  uploading,
  error,
  onUpload,
}: {
  uploading: boolean;
  error: string | null;
  onUpload: (file: File) => Promise<void>;
}) {
  const [file, setFile] = useState<File | null>(null);
  return (
    <form
      className="upload-form"
      onSubmit={(e) => {
        e.preventDefault();
        if (file) void onUpload(file);
      }}
    >
      <label className="file-input">
        <span>Document file</span>
        <input
          type="file"
          accept="image/*,.pdf,application/pdf"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          aria-label="Choose a document file"
        />
      </label>
      <div className="upload-actions">
        <button type="submit" className="primary" disabled={!file || uploading}>
          {uploading ? "Processing…" : "Upload and process"}
        </button>
        {file && <span className="muted small">{file.name} ({Math.ceil(file.size / 1024)} KB)</span>}
      </div>
      {error && <p className="error-text" role="alert">{error}</p>}
    </form>
  );
}

function DocumentViewer({
  detail,
  page,
  activeEvidence,
}: {
  detail: DocumentDetail;
  page: DocumentDetail["ocr"]["pages"][number] | null;
  activeEvidence: Evidence | null;
}) {
  const isPdf = detail.source_type === "pdf";
  const url = documentFileUrl(detail.id);
  // For images we can overlay bboxes. For PDFs, show the file and evidence metadata.
  if (isPdf) {
    return (
      <div className="viewer-frame">
        <object data={url} type="application/pdf" className="doc-object" aria-label="Original PDF document">
          <p>PDF preview unavailable. <a href={url} target="_blank" rel="noreferrer">Open the file</a>.</p>
        </object>
        {activeEvidence && (
          <div className="evidence-note">
            <strong>Selected evidence</strong>
            <div className="small">Page {activeEvidence.page + 1} · {activeEvidence.method}</div>
            <div className="small muted">{activeEvidence.text}</div>
            <div className="small muted">BBox: [{activeEvidence.bbox.x0.toFixed(1)}, {activeEvidence.bbox.y0.toFixed(1)}, {activeEvidence.bbox.x1.toFixed(1)}, {activeEvidence.bbox.y1.toFixed(1)}]</div>
          </div>
        )}
      </div>
    );
  }

  const width = page?.width || 1;
  const height = page?.height || 1;
  const show = activeEvidence && page && activeEvidence.page === page.index;
  return (
    <div className="viewer-frame">
      <div className="image-wrap">
        <img src={url} alt={`Original document ${detail.filename}`} className="doc-image" />
        {show && activeEvidence && (
          <div
            className="bbox"
            style={{
              left: `${(activeEvidence.bbox.x0 / width) * 100}%`,
              top: `${(activeEvidence.bbox.y0 / height) * 100}%`,
              width: `${((activeEvidence.bbox.x1 - activeEvidence.bbox.x0) / width) * 100}%`,
              height: `${((activeEvidence.bbox.y1 - activeEvidence.bbox.y0) / height) * 100}%`,
            }}
            aria-label="Selected evidence region"
            title={activeEvidence.text}
          />
        )}
      </div>
      {activeEvidence && (
        <div className="evidence-note">
          <strong>Selected evidence</strong>
          <div className="small">Page {activeEvidence.page + 1} · {activeEvidence.method}{activeEvidence.label ? ` · ${activeEvidence.label}` : ""}</div>
          <div className="small muted">{activeEvidence.text}</div>
        </div>
      )}
      {!activeEvidence && <p className="muted small">Select “Evidence” on a field or line item to highlight its source location.</p>}
    </div>
  );
}
