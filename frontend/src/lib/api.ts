export interface HealthStatus {
  status: string;
  service: string;
  version: string;
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";

/**
 * Query the backend liveness endpoint.
 *
 * The base URL is empty by default so that development and same-origin
 * production builds both use the relative `/api` path.
 */
export async function fetchHealth(signal?: AbortSignal): Promise<HealthStatus> {
  const response = await fetch(`${API_BASE_URL}/api/health`, {
    signal,
    headers: { Accept: "application/json" },
  });

  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }

  return (await response.json()) as HealthStatus;
}
