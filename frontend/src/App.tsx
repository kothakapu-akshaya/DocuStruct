import { useCallback, useEffect, useState } from "react";

import {
  createTemplate,
  deleteDocument,
  downloadExport,
  documentExportUrl,
  documentFileUrl,
  fetchHealth,
  finalizeMedicalDocument,
  getDocumentAudit,
  getDocument,
  getMedicalVerification,
  getOcrEngines,
  getTemplateDetail,
  getTemplateVersions,
  libraryExportUrl,
  listReviewQueue,
  listDocuments,
  listTemplates,
  patchCategory,
  saveCorrections,
  setTemplateStatus,
  updateTemplate,
  uploadDocument,
  verifyMedicalDocument,
} from "./lib/api";
import type {
  DocumentDetail,
  DocumentSummary,
  Evidence,
  Extraction,
  HealthStatus,
  LineItem,
  DynamicTable,
  ReviewQueueItem,
  TemplateRecord,
} from "./types";

type View = "dashboard" | "library" | "review" | "document" | "templates";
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
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [notice, setNotice] = useState<Notice>(null);

  const [items, setItems] = useState<DocumentSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [loadingList, setLoadingList] = useState(true);
  const [q, setQ] = useState("");
  const [category, setCategory] = useState("");
  const [validationStatus, setValidationStatus] = useState("");
  const [reviewOnly, setReviewOnly] = useState(false);
  const [sourceType, setSourceType] = useState("");
  const [templateFilter, setTemplateFilter] = useState("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const [fieldName, setFieldName] = useState("");
  const [fieldValue, setFieldValue] = useState("");
  const [sort, setSort] = useState("updated_at");
  const [order, setOrder] = useState("desc");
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
  const [detailTab, setDetailTab] = useState<"text" | "fields" | "tables" | "review">("fields");
  const [templates, setTemplates] = useState<TemplateRecord[]>([]);
  const [templateError, setTemplateError] = useState<string | null>(null);
  const [selectedTemplate, setSelectedTemplate] = useState("");
  const [ocrEngines, setOcrEngines] = useState<string[]>([]);
  const [selectedEngine, setSelectedEngine] = useState("rapidocr");
  const [reviewRows, setReviewRows] = useState<ReviewQueueItem[]>([]);
  const [reviewTotal, setReviewTotal] = useState(0);
  const [dashboardCounts, setDashboardCounts] = useState<{ total: number | null; review: number | null; templates: number | null; financial: number | null }>({ total: null, review: null, templates: null, financial: null });
  const [dashboardLoading, setDashboardLoading] = useState(false);
  const [dashboardError, setDashboardError] = useState<string | null>(null);
  const [templatesLoading, setTemplatesLoading] = useState(false);
  const [medicalVerified, setMedicalVerified] = useState(false);
  const [medicalReviewer, setMedicalReviewer] = useState("");
  const [medicalAcknowledgements, setMedicalAcknowledgements] = useState<string[]>([]);
  const [medicalBusy, setMedicalBusy] = useState(false);
  const [auditItems, setAuditItems] = useState<Array<Record<string, unknown>>>([]);
  const [editTables, setEditTables] = useState<Record<string, DynamicTable>>({});
  const [activeSchemaFields, setActiveSchemaFields] = useState<TemplateRecord["schema"]["fields"]>([]);
  const [templateName, setTemplateName] = useState("");
  const [templateDescription, setTemplateDescription] = useState("");
  const [templateSchema, setTemplateSchema] = useState('{\n  "fields": [{"key": "title", "label": "Title", "type": "text"}],\n  "rules": [],\n  "meta": {"locale": "en"}\n}');
  const [editingTemplateId, setEditingTemplateId] = useState<string | null>(null);
  const [templateVersions, setTemplateVersions] = useState<Array<{ version: string; status: string; created_at: string }>>([]);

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

  const refreshTemplates = useCallback(async () => {
    setTemplatesLoading(true);
    try {
      const values = await listTemplates();
      setTemplates(values);
      setTemplateError(null);
    } catch (error) {
      setTemplateError(error instanceof Error ? error.message : "Failed to load templates");
    } finally {
      setTemplatesLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    getOcrEngines(controller.signal)
      .then((engines) => {
        setOcrEngines(engines);
        if (!engines.includes(selectedEngine) && engines[0]) setSelectedEngine(engines[0]);
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setNotice({ kind: "error", text: error instanceof Error ? error.message : "Unable to load OCR engines" });
      });
    void refreshTemplates();
    return () => controller.abort();
  }, [refreshTemplates]);

  const loadDashboard = useCallback(async () => {
    setDashboardLoading(true);
    setDashboardError(null);
    try {
      const [all, review, financial, actualTemplates] = await Promise.all([
        listDocuments({ limit: 1 }),
        listReviewQueue({ limit: 1 }),
        listDocuments({ financial: "true", limit: 1 }),
        listTemplates(),
      ]);
      setDashboardCounts({ total: all.total, review: review.total, templates: actualTemplates.length, financial: financial.total });
    } catch (error) {
      setDashboardError(error instanceof Error ? error.message : "Unable to load dashboard statistics");
    } finally {
      setDashboardLoading(false);
    }
  }, []);

  useEffect(() => {
    if (view === "dashboard") void loadDashboard();
  }, [view, loadDashboard]);

  const loadReviewQueue = useCallback(async () => {
    setLoadingList(true);
    try {
      const response = await listReviewQueue({ limit, offset: (page - 1) * limit });
      setReviewRows(response.items);
      setReviewTotal(response.total);
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Failed to load review queue" });
    } finally {
      setLoadingList(false);
    }
  }, [page]);

  useEffect(() => {
    if (view === "review") void loadReviewQueue();
  }, [view, loadReviewQueue]);

  const loadList = useCallback(async () => {
    setLoadingList(true);
    try {
      const response = await listDocuments({
        q: q || undefined,
        category: category || undefined,
        validation_status: validationStatus || undefined,
        review_required: reviewOnly ? "true" : undefined,
        source_type: sourceType || undefined,
        template_id: templateFilter || undefined,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
        field_name: fieldName || undefined,
        field_value: fieldName ? fieldValue || undefined : undefined,
        sort,
        order,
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
  }, [q, category, validationStatus, reviewOnly, sourceType, templateFilter, dateFrom, dateTo, fieldName, fieldValue, sort, order, page]);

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
      setEditTables(JSON.parse(JSON.stringify(value.extraction.tables ?? {})) as Record<string, DynamicTable>);
      setActiveSchemaFields([]);
      setEditCategory(value.category_override ?? "");
      setReason("");
      setDetailTab("fields");
      setMedicalReviewer("");
      setMedicalAcknowledgements([]);
      setMedicalVerified(false);
      setAuditItems([]);
      if (value.template_id) {
        try {
          const template = await getTemplateDetail(value.template_id, value.template_version);
          setActiveSchemaFields(template.schema.fields);
        } catch (error) {
          setNotice({ kind: "error", text: error instanceof Error ? error.message : "Unable to load the document schema" });
        }
      }
      if (value.extraction.medical?.human_verification_required) {
        try {
          const verification = await getMedicalVerification(id);
          setMedicalVerified(verification.verified);
        } catch (error) {
          setNotice({ kind: "error", text: error instanceof Error ? error.message : "Unable to check medical verification" });
        }
      }
      try {
        const audit = await getDocumentAudit(id);
        setAuditItems(audit.items);
      } catch (error) {
        setNotice({ kind: "error", text: error instanceof Error ? error.message : "Unable to load document audit history" });
      }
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
      const created = await uploadDocument(file, {
        engine: selectedEngine,
        templateId: selectedTemplate || undefined,
      });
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

  const onExport = async (url: string) => {
    try {
      await downloadExport(url);
      setNotice({ kind: "ok", text: "Export downloaded." });
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Export failed" });
    }
  };

  const onVerifyMedical = async () => {
    if (!detail?.extraction.medical) return;
    setMedicalBusy(true);
    try {
      const requiredIds = detail.extraction.medical.uncertain_entries.map((entry) => entry.id);
      if (!medicalReviewer.trim()) throw new Error("Enter the name of the human reviewer.");
      if (requiredIds.some((id) => !medicalAcknowledgements.includes(id))) {
        throw new Error("Acknowledge every uncertain medical entry before verification.");
      }
      const response = await verifyMedicalDocument(detail.id, medicalReviewer, medicalAcknowledgements);
      const finalized = await finalizeMedicalDocument(detail.id);
      setMedicalVerified(Boolean(response.verified && finalized.export_allowed));
      setNotice({ kind: "ok", text: "Medical verification recorded and finalization gate passed." });
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Medical verification failed" });
    } finally {
      setMedicalBusy(false);
    }
  };

  const onSaveTemplate = async () => {
    try {
      const schema = JSON.parse(templateSchema) as TemplateRecord["schema"];
      if (!Array.isArray(schema.fields)) throw new Error("Schema must include a fields array.");
      if (editingTemplateId) {
        await updateTemplate(editingTemplateId, { name: templateName, description: templateDescription || undefined, schema });
        setNotice({ kind: "ok", text: "A new template version was saved." });
      } else {
        await createTemplate({ name: templateName, description: templateDescription || undefined, status: "draft", schema });
        setNotice({ kind: "ok", text: "Template created as a draft." });
      }
      setEditingTemplateId(null);
      setTemplateName("");
      setTemplateDescription("");
      await refreshTemplates();
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Template could not be saved" });
    }
  };

  const onSetTemplateStatus = async (template: TemplateRecord, status: TemplateRecord["status"]) => {
    try {
      await setTemplateStatus(template.template_id, status);
      setNotice({ kind: "ok", text: `Template ${status}.` });
      await refreshTemplates();
    } catch (error) {
      setNotice({ kind: "error", text: error instanceof Error ? error.message : "Template status could not be changed" });
    }
  };

  const startTemplateEdit = (template: TemplateRecord) => {
    setEditingTemplateId(template.template_id);
    setTemplateName(template.name);
    setTemplateDescription(template.description ?? "");
    setTemplateSchema(JSON.stringify(template.schema, null, 2));
    setTemplateVersions([]);
    getTemplateVersions(template.template_id)
      .then(setTemplateVersions)
      .catch((error: unknown) => setNotice({ kind: "error", text: error instanceof Error ? error.message : "Unable to load template versions" }));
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
      const tableCells = Object.entries(editTables).flatMap(([tableName, table]) =>
        table.rows.flatMap((row) =>
          Object.entries(row.cells).flatMap(([column, cell]) => {
            const oldValue = detail.extraction.tables?.[tableName]?.rows.find((oldRow) => oldRow.index === row.index)?.cells[column]?.value ?? null;
            const nextValue = cell.value?.trim() || null;
            return nextValue === oldValue ? [] : [{ table: tableName, row: row.index, column, value: nextValue }];
          }),
        ),
      );

      const categoryPayload = editCategory === "" ? null : editCategory;
      const categoryChanged = categoryPayload !== (detail.category_override ?? null);

      if (fieldPayload.length === 0 && itemPayload.length === 0 && tableCells.length === 0 && !categoryChanged) {
        setNotice({ kind: "ok", text: "No changes to save." });
        return;
      }

      const updated = await saveCorrections(detail.id, {
        category: categoryChanged ? categoryPayload : undefined,
        fields: fieldPayload,
        line_items: itemPayload,
        table_cells: tableCells,
        reason: reason.trim() || undefined,
      });
      setDetail(updated);
      setEditCategory(updated.category_override ?? "");
      const fields: Record<string, string> = {};
      for (const [name, field] of Object.entries(updated.extraction.fields)) fields[name] = field.value ?? "";
      for (const name of FIELD_ORDER) if (!(name in fields)) fields[name] = "";
      setEditFields(fields);
      setEditItems(normalizeLineItems(updated.extraction.line_items ?? []));
      setEditTables(JSON.parse(JSON.stringify(updated.extraction.tables ?? {})) as Record<string, DynamicTable>);
      if (updated.extraction.medical?.human_verification_required) {
        setMedicalVerified(false);
        setMedicalAcknowledgements([]);
      }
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
  const visibleTables = showOriginal ? currentExtraction?.tables ?? {} : editTables;
  const pageImage = detail?.ocr.pages.find((p) => p.index === selectedPage) ?? detail?.ocr.pages[0] ?? null;
  const pageCount = view === "review"
    ? Math.max(1, Math.ceil(reviewTotal / limit))
    : Math.max(1, Math.ceil(total / limit));

  return (
    <div className={`app shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      <a className="skip-link" href="#main">Skip to content</a>
      <aside className="sidebar" aria-label="Application navigation">
        <div className="brand-lockup"><span className="brand-mark" aria-hidden="true">D</span><strong>DocuStruct</strong></div>
        <button className="sidebar-toggle" onClick={() => setSidebarCollapsed((value) => !value)} aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"} aria-expanded={!sidebarCollapsed}>☰</button>
        <nav className="nav" aria-label="Primary">
          {([
            ["dashboard", "Overview", "⌂"],
            ["library", "Documents", "▤"],
            ["review", "Review queue", "✓"],
            ["templates", "Templates", "▧"],
          ] as const).map(([target, label, icon]) => (
            <button key={target} className={view === target || (target === "library" && view === "document") ? "nav-btn active" : "nav-btn"} onClick={() => { setView(target); setPage(1); }} aria-label={label} aria-current={view === target ? "page" : undefined}>
              <span className="nav-icon" aria-hidden="true">{icon}</span><span className="nav-label">{label}</span>
            </button>
          ))}
          <button className={view === "document" ? "nav-btn active" : "nav-btn"} onClick={() => setView("document")} disabled={!selectedId} aria-label="Workspace" aria-current={view === "document" ? "page" : undefined}>
            <span className="nav-icon" aria-hidden="true">▣</span><span className="nav-label">Workspace</span>
          </button>
        </nav>
      </aside>
      <div className="main-column">
        <header className="topbar">
          <div>
            <p className="eyebrow">Local document intelligence</p>
            <h1>{view === "dashboard" ? "Overview" : view === "review" ? "Review queue" : view === "templates" ? "Templates" : view === "document" ? "Review workspace" : "Documents"}</h1>
          </div>
          <div className="topbar-actions">
            <span className={`health-pill ${health ? "ok" : "bad"}`} role="status" aria-live="polite">
              {health ? `API online · v${health.version}` : `API offline${healthError ? `: ${healthError}` : ""}`}
            </span>
            <button className="secondary theme-button" onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))} aria-label="Toggle color theme">
              {theme === "dark" ? "Light theme" : "Dark theme"}
            </button>
            <button className="primary" onClick={() => setView("library")}>+ Add document</button>
          </div>
        </header>

      {notice && (
        <div className={`notice ${notice.kind}`} role={notice.kind === "error" ? "alert" : "status"} aria-live="polite">
          <span>{notice.text}</span>
          <button className="ghost" onClick={() => setNotice(null)} aria-label="Dismiss message">×</button>
        </div>
      )}

      <main id="main" className="layout">
        {view === "dashboard" && (
          <section className="dashboard-content" aria-labelledby="dashboard-heading">
            <div className="section-intro"><div><h2 id="dashboard-heading">Your workspace</h2><p className="muted">Live totals from the local document and review APIs.</p></div><button className="secondary" onClick={() => void loadDashboard()}>Refresh</button></div>
            {dashboardLoading && <p className="muted" role="status">Loading workspace statistics…</p>}
            {dashboardError && <p className="error-text" role="alert">{dashboardError}</p>}
            <div className="stat-grid">
              <Stat label="Documents" value={dashboardCounts.total} />
              <Stat label="Needs review" value={dashboardCounts.review} tone={dashboardCounts.review ? "warning" : "normal"} />
              <Stat label="Financial records" value={dashboardCounts.financial} />
              <Stat label="Templates" value={dashboardCounts.templates} />
            </div>
            <p className="muted small">Counts are queried from the local API; no sample metrics are displayed.</p>
          </section>
        )}

        {(view === "library" || view === "dashboard") && <section className="panel upload-panel">
          <div className="panel-header">
            <div>
              <h2>Upload a document</h2>
              <p className="muted">Image or scanned PDF. Processed locally through OCR, classification, extraction, and stored in SQLite.</p>
            </div>
          </div>
          <UploadForm
            uploading={uploading}
            error={uploadError}
            onUpload={onUpload}
            templates={templates}
            templatesLoading={templatesLoading}
            templateError={templateError}
            selectedTemplate={selectedTemplate}
            onTemplateChange={setSelectedTemplate}
            engines={ocrEngines}
            selectedEngine={selectedEngine}
            onEngineChange={setSelectedEngine}
          />
        </section>}

        {(view === "library" || view === "review") && <section className="panel library-panel">
          <div className="panel-header wrap">
            <div>
              <h2>{view === "review" ? "Documents requiring attention" : "Document library"}</h2>
              <p className="muted">{view === "review" ? reviewTotal : total} document{(view === "review" ? reviewTotal : total) === 1 ? "" : "s"}{view === "review" ? " in the backend review queue." : " stored locally."}</p>
            </div>
            {view === "library" && <div className="export-row">
              <select aria-label="Library export format" id="library-export-format" defaultValue="csv">
                {EXPORT_FORMATS.map((format) => <option key={format} value={format}>{format.toUpperCase()}</option>)}
              </select>
              <button className="secondary" onClick={() => {
                const format = (document.getElementById("library-export-format") as HTMLSelectElement | null)?.value ?? "csv";
                void onExport(libraryExportUrl(format, {
                  q: q || undefined,
                  category: category || undefined,
                  validation_status: validationStatus || undefined,
                  review_required: reviewOnly ? "true" : undefined,
                  source_type: sourceType || undefined,
                  template_id: templateFilter || undefined,
                  date_from: dateFrom || undefined,
                  date_to: dateTo || undefined,
                  field_name: fieldName || undefined,
                  field_value: fieldName ? fieldValue || undefined : undefined,
                  sort,
                  order,
                }));
              }}>Export</button>
            </div>}
          </div>

          {view === "library" && <div className="filters" aria-label="Filters">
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
              <input type="checkbox" checked={reviewOnly} onChange={(e) => { setReviewOnly(e.target.checked); setPage(1); }} />
              <span>Review required only</span>
            </label>
            <button className="secondary" onClick={() => void loadList()} disabled={loadingList}>{loadingList ? "Loading…" : "Refresh"}</button>
            <details className="advanced-filters">
              <summary>More filters</summary>
              <div className="advanced-filter-grid">
                <label>File type<select value={sourceType} onChange={(event) => { setSourceType(event.target.value); setPage(1); }}><option value="">All types</option><option value="image">Image</option><option value="pdf">PDF</option></select></label>
                <label>Template<select value={templateFilter} onChange={(event) => { setTemplateFilter(event.target.value); setPage(1); }}><option value="">All templates</option>{templates.map((template) => <option key={template.template_id} value={template.template_id}>{template.name}</option>)}</select></label>
                <label>From date<input type="date" value={dateFrom} onChange={(event) => { setDateFrom(event.target.value); setPage(1); }} /></label>
                <label>To date<input type="date" value={dateTo} onChange={(event) => { setDateTo(event.target.value); setPage(1); }} /></label>
                <label>Field name<input value={fieldName} onChange={(event) => { setFieldName(event.target.value); setPage(1); }} placeholder="e.g. diagnosis" /></label>
                <label>Field value<input value={fieldValue} onChange={(event) => { setFieldValue(event.target.value); setPage(1); }} placeholder="Exact or partial value" disabled={!fieldName} /></label>
              </div>
            </details>
            <label className="sort-control">Sort<select value={sort} onChange={(event) => { setSort(event.target.value); setPage(1); }}><option value="updated_at">Recently updated</option><option value="created_at">Recently added</option><option value="filename">File name</option><option value="category">Category</option><option value="validation_status">Validation</option></select></label>
            <label className="sort-control">Order<select value={order} onChange={(event) => { setOrder(event.target.value); setPage(1); }}><option value="desc">Descending</option><option value="asc">Ascending</option></select></label>
          </div>}

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Document</th>
                  <th>Category</th>
                  <th>Validation</th>
                  <th>Review</th>
                  <th>{view === "review" ? "Confidence" : "Total"}</th>
                  <th>Updated</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {(view === "review" ? reviewRows : items).length === 0 && loadingList && (
                  <tr><td colSpan={7} className="empty" role="status">Loading documents…</td></tr>
                )}
                {(view === "review" ? reviewRows : items).length === 0 && !loadingList && (
                  <tr><td colSpan={7} className="empty">{view === "review" ? "The review queue is clear." : "No documents found. Upload a document to begin."}</td></tr>
                )}
                {(view === "review" ? reviewRows : items).map((item) => (
                  <tr key={item.id} className={item.id === selectedId ? "selected" : ""}>
                    <td>
                      <div className="doc-name">{item.filename}</div>
                      <div className="muted small">{"extraction_summary" in item ? item.extraction_summary.merchant || item.extraction_summary.document_id || item.source_type : item.template_id || item.category}</div>
                    </td>
                    <td><span className="pill">{statusLabel(item.category)}</span></td>
                    <td><span className={`pill ${item.validation_status}`}>{statusLabel(item.validation_status)}</span></td>
                    <td>{item.review_required ? <span className="pill warn">Needs review</span> : <span className="pill ok">Ready</span>}
                      {view === "review" && "reason_codes" in item && item.reason_codes.length ? <div className="muted small">{item.reason_codes.join(", ")}</div> : null}
                    </td>
                    <td>{"extraction_summary" in item ? item.extraction_summary.total ? `${item.extraction_summary.total} ${item.extraction_summary.currency ?? ""}` : "—" : item.confidence != null ? confidencePct(item.confidence) : "—"}</td>
                    <td className="small">{formatDate(item.updated_at)}</td>
                    <td>
                      <div className="row-actions">
                        <button className="secondary small-btn" onClick={() => void openDocument(item.id)}>Open</button>
                        <button className="secondary small-btn" onClick={() => void onExport(documentExportUrl(item.id, "json"))}>JSON</button>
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
          {view === "review" && <p className="muted small">Review reasons and verification requirements come from the backend queue.</p>}
        </section>}

        {view === "document" && <section className="panel detail-panel">
          <div className="panel-header wrap">
            <div>
              <h2>Verification workspace</h2>
              <p className="muted">Side-by-side original document and extracted data. Edits are saved as corrections and revalidated.</p>
            </div>
            {detail && (
              <div className="export-row">
                <select aria-label="Document export format" id="document-export-format" defaultValue="json">
                  {EXPORT_FORMATS.map((format) => <option key={format} value={format}>{format.toUpperCase()}</option>)}
                </select>
                <button className="secondary" disabled={Boolean(detail.extraction.medical?.human_verification_required && !medicalVerified)} onClick={() => {
                  const format = (document.getElementById("document-export-format") as HTMLSelectElement | null)?.value ?? "json";
                  void onExport(documentExportUrl(detail.id, format));
                }}>Export</button>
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

              <div className="detail-tabs" role="tablist" aria-label="Document extraction sections">
                {([
                  ["text", "Full text"],
                  ["fields", "Fields"],
                  ["tables", "Tables"],
                  ["review", "Review & history"],
                ] as const).map(([tab, label]) => (
                  <button key={tab} id={`tab-${tab}`} role="tab" aria-controls="document-tab-panel" aria-selected={detailTab === tab} className={detailTab === tab ? "detail-tab active" : "detail-tab"} onClick={() => setDetailTab(tab)}>{label}</button>
                ))}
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
                  <div className="ocr-text" hidden={detailTab !== "text"}>
                    <h4>OCR text (original)</h4>
                    <pre>{pageImage?.ocr.text || detail.ocr.pages.map((p) => p.ocr.text).join("\n\n") || "(no text)"}</pre>
                  </div>
                </div>

                <div className="editor" id="document-tab-panel" role="tabpanel" aria-labelledby={`tab-${detailTab}`}>
                  <div className="subhead">
                    <h3>{detailTab === "text" ? "Full document text" : detailTab === "fields" ? "Extracted fields" : detailTab === "tables" ? "Extracted tables" : "Review & history"}</h3>
                    <label className="checkbox">
                      <input type="checkbox" checked={showOriginal} onChange={(e) => setShowOriginal(e.target.checked)} />
                      <span>Show original extraction (read-only)</span>
                    </label>
                  </div>

                  {detailTab === "text" && <div className="editor-block">
                    <h4>Full text · {detail.full_text ? "stored" : "not available"}</h4>
                    <pre className="full-text">{detail.full_text || detail.ocr.pages.map((item) => item.ocr.text).join("\n\n") || "(No text was returned by the OCR engine.)"}</pre>
                  </div>}

                  {detailTab === "fields" && <><div className="editor-block">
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
                      {Object.keys(currentExtraction.fields).map((name) => {
                        const field = currentExtraction.fields[name];
                        const schemaField = activeSchemaFields.find((entry) => entry.key === name);
                        const fieldType = field?.type ?? schemaField?.type;
                        const value = showOriginal ? (field?.value ?? "") : (editFields[name] ?? "");
                        return (
                          <label key={name} className={`field ${field?.needs_review ? "needs-review" : ""}`}>
                            <div className="field-label">
                              <span>{schemaField?.label || statusLabel(name)}{schemaField?.required ? " *" : ""}</span>
                              <span className="muted small">
                                {field ? `${statusLabel(field.status)}${field.confidence != null ? ` · ${confidencePct(field.confidence)}` : ""}` : "missing"}
                              </span>
                            </div>
                            <div className="field-input-row">
                              {fieldType === "select" && schemaField?.options?.length ? (
                                <select value={value} onChange={(event) => setEditFields((previous) => ({ ...previous, [name]: event.target.value }))} disabled={showOriginal} aria-label={schemaField.label || statusLabel(name)}>
                                  <option value="">—</option>{schemaField.options.map((option) => <option key={option} value={option}>{option}</option>)}
                                </select>
                              ) : fieldType === "boolean" ? (
                                <select value={value} onChange={(event) => setEditFields((previous) => ({ ...previous, [name]: event.target.value }))} disabled={showOriginal} aria-label={schemaField?.label || statusLabel(name)}>
                                  <option value="">—</option><option value="true">True</option><option value="false">False</option>
                                </select>
                              ) : (
                                <input
                                  type={fieldType === "date" ? "date" : fieldType === "number" || fieldType === "currency" ? "number" : "text"}
                                  value={value}
                                  onChange={(e) => setEditFields((prev) => ({ ...prev, [name]: e.target.value }))}
                                  readOnly={showOriginal}
                                  aria-label={schemaField?.label || statusLabel(name)}
                                />
                              )}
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
                  </div></>}

                  {detailTab === "tables" && <><div className="editor-block">
                    <div className="subhead">
                      <h4>Line items</h4>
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
                                </div>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    {!showOriginal && <p className="muted small">Only existing line items can be corrected; the current API does not expose row insertion or deletion.</p>}
                  </div>

                  {Object.entries(visibleTables).map(([tableName, table]) => (
                    <div className="editor-block" key={tableName}>
                      <div className="subhead"><h4>{table.label || tableName}</h4><span className={`pill ${table.status === "ok" ? "ok" : "warn"}`}>{table.row_count} rows · {statusLabel(table.status)}</span></div>
                      <div className="table-wrap">
                        <table className="data-table compact dynamic-table">
                          <thead><tr><th>#</th>{table.columns.map((column) => <th key={column.key}>{column.label || statusLabel(column.key)}</th>)}</tr></thead>
                          <tbody>
                            {table.rows.length === 0 && <tr><td className="empty" colSpan={table.columns.length + 1}>No rows were extracted from this table.</td></tr>}
                            {table.rows.map((row) => <tr key={row.index} className={row.needs_review ? "row-warn" : ""}>
                              <th scope="row">{row.index + 1}</th>
                              {table.columns.map((column) => {
                                const cell = row.cells[column.key];
                                return <td key={column.key}>
                                  {column.type === "select" && column.options?.length
                                    ? <select aria-label={`${tableName} row ${row.index + 1} ${column.label || column.key}`} value={cell?.value ?? ""} disabled={showOriginal} onChange={(event) => setEditTables((previous) => ({ ...previous, [tableName]: { ...previous[tableName], rows: previous[tableName].rows.map((entry) => entry.index === row.index ? { ...entry, cells: { ...entry.cells, [column.key]: { ...entry.cells[column.key], value: event.target.value || null } } } : entry) } }))}>
                                      <option value="">—</option>{column.options.map((option) => <option key={option} value={option}>{option}</option>)}
                                    </select>
                                    : <input aria-label={`${tableName} row ${row.index + 1} ${column.label || column.key}`} value={cell?.value ?? ""} readOnly={showOriginal} onChange={(event) => setEditTables((previous) => ({ ...previous, [tableName]: { ...previous[tableName], rows: previous[tableName].rows.map((entry) => entry.index === row.index ? { ...entry, cells: { ...entry.cells, [column.key]: { ...entry.cells[column.key], value: event.target.value || null } } } : entry) } }))} />}
                                  <div className="cell-meta">{cell?.status ?? "missing"}{cell?.confidence != null ? ` · ${confidencePct(cell.confidence)}` : ""}
                                    {cell?.evidence?.[0] && <button className="ghost small-btn" onClick={() => { setActiveEvidence(cell.evidence[0]); setSelectedPage(cell.evidence[0].page); }}>Evidence</button>}
                                  </div>
                                </td>;
                              })}
                            </tr>)}
                          </tbody>
                        </table>
                      </div>
                      <p className="muted small">Existing cells are editable and corrections are audited. Row creation/deletion is not exposed by the current API.</p>
                    </div>
                  ))}
                  </>}

                  {detailTab === "review" && <><div className="editor-block">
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

                  {detail.extraction.medical?.human_verification_required && (
                    <div className="editor-block medical-gate">
                      <div className="subhead"><h4>Medical verification required</h4><span className={`pill ${medicalVerified ? "ok" : "warn"}`}>{medicalVerified ? "Verified" : "Not verified"}</span></div>
                      <p className="muted small">{detail.extraction.medical.policy}</p>
                      <label className="field-label reviewer-label">Human reviewer
                        <input value={medicalReviewer} onChange={(event) => setMedicalReviewer(event.target.value)} placeholder="Enter reviewer name" disabled={medicalVerified || showOriginal} />
                      </label>
                      {detail.extraction.medical.uncertain_entries.map((entry) => (
                        <label className="ack-row" key={entry.id}>
                          <input type="checkbox" checked={medicalAcknowledgements.includes(entry.id)} disabled={medicalVerified || showOriginal} onChange={(event) => setMedicalAcknowledgements((previous) => event.target.checked ? [...previous, entry.id] : previous.filter((id) => id !== entry.id))} />
                          <span><strong>{entry.id}</strong> · {statusLabel(entry.status)} · {entry.reasons.join(", ")}</span>
                        </label>
                      ))}
                      <button className="primary" onClick={() => void onVerifyMedical()} disabled={medicalBusy || medicalVerified || showOriginal || !medicalReviewer.trim() || medicalAcknowledgements.length !== detail.extraction.medical.uncertain_entries.length}>{medicalBusy ? "Verifying…" : medicalVerified ? "Verified and finalized" : "Verify and finalize"}</button>
                      {!medicalVerified && <p className="field-note">Export remains blocked until every uncertain entry is acknowledged and the backend confirms verification.</p>}
                    </div>
                  )}

                  <div className="editor-block">
                    <h4>Correction history</h4>
                    {detail.corrections.length === 0 ? <p className="muted">No corrections recorded.</p> : <div className="table-wrap">
                      <table className="data-table compact"><thead><tr><th>Time</th><th>Type</th><th>Target</th><th>Old</th><th>New</th><th>Reason</th></tr></thead>
                        <tbody>{detail.corrections.map((correction) => <tr key={correction.id}><td className="small">{formatDate(correction.created_at)}</td><td>{correction.target_type}</td><td>{correction.target_name}{correction.item_index != null ? ` [${correction.item_index + 1}]` : ""}</td><td className="small muted">{correction.old_value ?? "—"}</td><td className="small">{correction.new_value ?? "—"}</td><td className="small muted">{correction.reason ?? "—"}</td></tr>)}</tbody>
                      </table>
                    </div>}
                    <h4 className="audit-heading">Audit trail</h4>
                    {auditItems.length === 0 ? <p className="muted small">No audit events returned.</p> : <ol className="audit-list">{auditItems.map((item, index) => <li key={String(item.id ?? index)}><strong>{String(item.event_type ?? item.type ?? "event")}</strong><span className="muted small">{String(item.created_at ?? item.timestamp ?? "")}</span></li>)}</ol>}
                  </div></>}

                  {!showOriginal && (detailTab === "fields" || detailTab === "tables") && (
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
                </div>
              </div>
            </>
          )}
        </section>}

        {view === "templates" && <section className="panel template-panel">
          <TemplateManager
            templates={templates}
            loading={templatesLoading}
            error={templateError}
            name={templateName}
            description={templateDescription}
            schema={templateSchema}
            editingId={editingTemplateId}
            versions={templateVersions}
            onName={setTemplateName}
            onDescription={setTemplateDescription}
            onSchema={setTemplateSchema}
            onEdit={startTemplateEdit}
            onStatus={onSetTemplateStatus}
            onSave={() => void onSaveTemplate()}
            onCancel={() => { setEditingTemplateId(null); setTemplateName(""); setTemplateDescription(""); }}
            onRefresh={() => void refreshTemplates()}
          />
        </section>}
      </main>

      <footer className="footer">
        <span>DocuStruct — local, offline document processing.</span>
        <span className="muted">Original OCR evidence is preserved; corrections are stored as history.</span>
      </footer>
      </div>
    </div>
  );
}

function Stat({ label, value, tone = "normal" }: { label: string; value: number | null; tone?: "normal" | "warning" }) {
  return <div className={`stat-card ${tone}`}><span className="muted">{label}</span><strong>{value === null ? "—" : value.toLocaleString()}</strong></div>;
}

function TemplateManager({
  templates,
  loading,
  error,
  name,
  description,
  schema,
  editingId,
  versions,
  onName,
  onDescription,
  onSchema,
  onEdit,
  onStatus,
  onSave,
  onCancel,
  onRefresh,
}: {
  templates: TemplateRecord[];
  loading: boolean;
  error: string | null;
  name: string;
  description: string;
  schema: string;
  editingId: string | null;
  versions: Array<{ version: string; status: string; created_at: string }>;
  onName: (value: string) => void;
  onDescription: (value: string) => void;
  onSchema: (value: string) => void;
  onEdit: (template: TemplateRecord) => void;
  onStatus: (template: TemplateRecord, status: TemplateRecord["status"]) => void;
  onSave: () => void;
  onCancel: () => void;
  onRefresh: () => void;
}) {
  return <>
    <div className="panel-header wrap">
      <div><h2>Schema registry</h2><p className="muted">Templates are read from the local API; edits append a new immutable version.</p></div>
      <button className="secondary" onClick={onRefresh}>Refresh</button>
    </div>
    {error && <p className="error-text" role="alert">{error}</p>}
    {loading && <p className="muted" role="status">Loading templates…</p>}
    {templates.length === 0 && !error && !loading && <p className="empty">No templates were returned by the backend.</p>}
    <div className="template-list">
      {templates.map((template) => <article className="template-row" key={template.template_id}>
        <div><div className="template-title"><h3>{template.name}</h3><span className={`pill ${template.status === "active" ? "ok" : ""}`}>{template.status}</span></div>
          <p className="muted small">{template.template_id} · version {template.version} · {template.schema.fields.length} fields · {template.schema.fields.filter((field) => field.type === "table").length} tables</p>
          {template.description && <p className="small">{template.description}</p>}
        </div>
        <div className="row-actions">
          <button className="secondary small-btn" onClick={() => onEdit(template)}>Edit schema</button>
          {!template.template_id.startsWith("built_in.") && template.status !== "disabled" && <button className="secondary small-btn" onClick={() => onStatus(template, "disabled")}>Disable</button>}
          {!template.template_id.startsWith("built_in.") && template.status !== "active" && <button className="secondary small-btn" onClick={() => onStatus(template, "active")}>Activate</button>}
        </div>
      </article>)}
    </div>
    <div className="template-editor editor-block">
      <div className="panel-header"><div><h3>{editingId ? `New version of ${editingId}` : "Create a template"}</h3><p className="muted small">Schema JSON is validated by the backend. Invalid definitions are not saved.</p></div></div>
      <label className="template-input"><span>Name</span><input value={name} onChange={(event) => onName(event.target.value)} maxLength={255} required /></label>
      <label className="template-input"><span>Description</span><input value={description} onChange={(event) => onDescription(event.target.value)} maxLength={2000} /></label>
      <label className="template-input"><span>Schema definition (JSON)</span><textarea rows={14} spellCheck={false} value={schema} onChange={(event) => onSchema(event.target.value)} /></label>
      <div className="row-actions"><button className="primary" onClick={onSave} disabled={!name.trim()}>{editingId ? "Save new version" : "Create draft"}</button>{editingId && <button className="secondary" onClick={onCancel}>Cancel edit</button>}</div>
      {versions.length > 0 && <p className="muted small">History: {versions.map((version) => `v${version.version} (${version.status})`).join(" · ")}</p>}
    </div>
  </>;
}

function UploadForm({
  uploading,
  error,
  onUpload,
  templates,
  templatesLoading,
  templateError,
  selectedTemplate,
  onTemplateChange,
  engines,
  selectedEngine,
  onEngineChange,
}: {
  uploading: boolean;
  error: string | null;
  onUpload: (file: File) => Promise<void>;
  templates: TemplateRecord[];
  templatesLoading: boolean;
  templateError: string | null;
  selectedTemplate: string;
  onTemplateChange: (value: string) => void;
  engines: string[];
  selectedEngine: string;
  onEngineChange: (value: string) => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  return (
    <form
      className="upload-form"
      onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        const dropped = event.dataTransfer.files[0];
        if (dropped) setFile(dropped);
      }}
      onSubmit={(e) => {
        e.preventDefault();
        if (file) void onUpload(file);
      }}
    >
      <label className={`drop-zone ${dragging ? "dragging" : ""}`}>
        <span className="drop-icon" aria-hidden="true">↑</span>
        <strong>{file ? file.name : "Drop an image or PDF here"}</strong>
        <span className="muted small">{file ? `${Math.ceil(file.size / 1024)} KB · click to change` : "or choose a file from your device"}</span>
        <input
          type="file"
          accept="image/*,.pdf,application/pdf"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          aria-label="Choose a document file"
        />
      </label>
      <div className="upload-options">
        {templateError && <p className="error-text small" role="status">Templates unavailable: {templateError}</p>}
        <label><span>Template</span>
          <select value={selectedTemplate} onChange={(event) => onTemplateChange(event.target.value)} aria-label="Extraction template">
            <option value="">Automatic / default</option>
            {templatesLoading && <option disabled>Loading templates…</option>}
            {templates.filter((template) => template.status === "active").map((template) => (
              <option key={template.template_id} value={template.template_id}>{template.name} · v{template.version}</option>
            ))}
          </select>
        </label>
        <label><span>Recognition</span>
          <select value={selectedEngine} onChange={(event) => onEngineChange(event.target.value)} aria-label="OCR recognition mode" disabled={!engines.length}>
            {!engines.length && <option value="">Loading available engines…</option>}
            {engines.map((engine) => <option key={engine} value={engine}>{engine === "rapidocr" ? "Printed · RapidOCR" : engine === "tesseract" ? "Printed · Tesseract" : engine === "handwriting" ? "Handwritten" : engine === "mixed" ? "Mixed printed + handwritten" : engine}</option>)}
          </select>
        </label>
        <div className="upload-actions">
        <button type="submit" className="primary" disabled={!file || uploading}>
          {uploading ? "Processing…" : "Upload and process"}
        </button>
        </div>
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
