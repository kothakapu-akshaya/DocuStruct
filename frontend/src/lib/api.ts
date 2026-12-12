import type {
  CorrectionRequest,
  DocumentDetail,
  DocumentListResponse,
  HealthStatus,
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
  options: { engine?: string; preprocess?: boolean } = {},
): Promise<DocumentDetail> {
  const body = new FormData();
  body.append("file", file);
  body.append("engine", options.engine ?? "rapidocr");
  body.append("preprocess", String(options.preprocess ?? true));
  body.append("language", "en");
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
