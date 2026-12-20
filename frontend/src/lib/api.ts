import type {
  CorrectionRequest,
  DocumentDetail,
  DocumentListResponse,
  HealthStatus,
  ReviewQueueResponse,
  TemplateRecord,
} from "../types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: string | unknown };
      if (typeof body.detail === "string") detail = body.detail;
      else if (body.detail) detail = JSON.stringify(body.detail);
    } catch {
      // ignore JSON parse errors
    }
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthStatus> {
  return request<HealthStatus>("/api/health", {
    signal,
    headers: { Accept: "application/json" },
  });
}

export interface ListParams {
  q?: string;
  category?: string;
  financial?: string;
  validation_status?: string;
  review_required?: string;
  sort?: string;
  order?: string;
  limit?: number;
  offset?: number;
  source_type?: string;
  template_id?: string;
  date_from?: string;
  date_to?: string;
  field_name?: string;
  field_value?: string;
}

export async function listDocuments(
  params: ListParams = {},
  signal?: AbortSignal,
): Promise<DocumentListResponse> {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === "") continue;
    search.set(key, String(value));
  }
  const qs = search.toString();
  return request<DocumentListResponse>(`/api/documents${qs ? `?${qs}` : ""}`, {
    signal,
    headers: { Accept: "application/json" },
  });
}

export async function getDocument(
  id: string,
  signal?: AbortSignal,
): Promise<DocumentDetail> {
  return request<DocumentDetail>(`/api/documents/${encodeURIComponent(id)}`, {
    signal,
    headers: { Accept: "application/json" },
  });
}

export async function uploadDocument(
  file: File,
  options: { engine?: string; preprocess?: boolean; templateId?: string; templateVersion?: string } = {},
): Promise<DocumentDetail> {
  const body = new FormData();
  body.append("file", file);
  body.append("engine", options.engine ?? "rapidocr");
  body.append("preprocess", String(options.preprocess ?? true));
  body.append("language", "en");
  if (options.templateId) body.append("template_id", options.templateId);
  if (options.templateVersion) body.append("template_version", options.templateVersion);
  return request<DocumentDetail>("/api/documents", { method: "POST", body });
}

export async function saveCorrections(
  id: string,
  payload: CorrectionRequest,
): Promise<DocumentDetail> {
  return request<DocumentDetail>(`/api/documents/${encodeURIComponent(id)}/corrections`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function listTemplates(signal?: AbortSignal): Promise<TemplateRecord[]> {
  const result = await request<{ items: Array<Omit<TemplateRecord, "schema">> }>("/api/templates", {
    signal,
    headers: { Accept: "application/json" },
  });
  return Promise.all(result.items.map((item) =>
    request<TemplateRecord>(`/api/templates/${encodeURIComponent(item.template_id)}`, {
      signal,
      headers: { Accept: "application/json" },
    }),
  ));
}

export async function getTemplateDetail(id: string, version?: string | null): Promise<TemplateRecord> {
  const query = version ? `?version=${encodeURIComponent(version)}` : "";
  return request<TemplateRecord>(`/api/templates/${encodeURIComponent(id)}${query}`);
}

export async function createTemplate(payload: {
  name: string;
  description?: string;
  status: "draft" | "active";
  schema: TemplateRecord["schema"];
}): Promise<TemplateRecord> {
  return request<TemplateRecord>("/api/templates", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function updateTemplate(
  id: string,
  payload: { name?: string; description?: string; status?: string; schema: TemplateRecord["schema"] },
): Promise<TemplateRecord> {
  return request<TemplateRecord>(`/api/templates/${encodeURIComponent(id)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function setTemplateStatus(id: string, status: TemplateRecord["status"]): Promise<TemplateRecord> {
  return request<TemplateRecord>(`/api/templates/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ status }),
  });
}

export async function getTemplateVersions(id: string): Promise<Array<{ version: string; status: string; created_at: string }>> {
  const result = await request<{ items: Array<{ version: string; status: string; created_at: string }> }>(
    `/api/templates/${encodeURIComponent(id)}/versions`,
  );
  return result.items;
}

export async function listReviewQueue(
  params: { limit?: number; offset?: number; reason?: string } = {},
): Promise<ReviewQueueResponse> {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) if (value !== undefined) search.set(key, String(value));
  return request<ReviewQueueResponse>(`/api/documents/review?${search.toString()}`);
}

export async function getDocumentAudit(id: string): Promise<{ items: Array<Record<string, unknown>>; total: number }> {
  return request(`/api/documents/${encodeURIComponent(id)}/audit`);
}

export async function getOcrEngines(signal?: AbortSignal): Promise<string[]> {
  const result = await request<{ engines: string[] }>("/api/ocr/engines", { signal });
  return result.engines;
}

export async function getMedicalVerification(
  id: string,
): Promise<{ verified: boolean; record: Record<string, unknown> | null }> {
  return request(`/api/processing/medical/verification?scope=document&subject_id=${encodeURIComponent(id)}`);
}

export async function verifyMedicalDocument(
  id: string,
  reviewedBy: string,
  acknowledged: string[],
): Promise<{ verified: boolean; record: Record<string, unknown> }> {
  return request("/api/processing/medical/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ scope: "document", document_id: id, reviewed_by: reviewedBy, acknowledged }),
  });
}

export async function finalizeMedicalDocument(id: string): Promise<{ finalized: boolean; export_allowed: boolean }> {
  return request("/api/processing/medical/finalize", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ document_id: id }),
  });
}

export async function downloadExport(url: string): Promise<void> {
  const response = await fetch(url);
  if (!response.ok) {
    let message = `Export failed with status ${response.status}`;
    try {
      const body = await response.json() as { detail?: unknown };
      message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? message);
    } catch {
      // The response may not be JSON; retain the HTTP error.
    }
    throw new Error(message);
  }
  const blob = await response.blob();
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = response.headers.get("Content-Disposition")?.match(/filename="?([^";]+)"?/i)?.[1] ?? "docustruct-export";
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

export async function patchCategory(
  id: string,
  category: string | null,
  reason?: string,
): Promise<DocumentDetail> {
  return request<DocumentDetail>(`/api/documents/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ category_override: category, reason }),
  });
}

export async function deleteDocument(id: string): Promise<void> {
  await request<void>(`/api/documents/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export function documentFileUrl(id: string): string {
  return `${API_BASE_URL}/api/documents/${encodeURIComponent(id)}/file`;
}

export function documentExportUrl(id: string, format: string): string {
  return `${API_BASE_URL}/api/documents/${encodeURIComponent(id)}/export?format=${encodeURIComponent(format)}`;
}

export function libraryExportUrl(format: string, params: ListParams = {}): string {
  const search = new URLSearchParams();
  search.set("format", format);
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === "" || key === "limit" || key === "offset") continue;
    search.set(key, String(value));
  }
  return `${API_BASE_URL}/api/documents/export?${search.toString()}`;
}
