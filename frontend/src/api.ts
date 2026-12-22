import type {
  AnalyzeResponse,
  Dossier,
  DossierSummary,
  Health,
  RequestedMode,
  VideoItem,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = `Error ${response.status}`;
    try {
      const payload = await response.json();
      if (typeof payload?.detail === "string") {
        detail = payload.detail;
      } else if (Array.isArray(payload?.detail)) {
        detail = payload.detail
          .map((item: { msg?: string }) => item.msg ?? "dato invalido")
          .join("; ");
      }
    } catch {
      const text = await response.text().catch(() => "");
      if (text) detail = text;
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const api = {
  baseUrl: API_BASE,

  health: () => request<Health>("/api/health"),

  videos: () => request<VideoItem[]>("/api/videos"),

  dossiers: (limit = 50, sha256?: string, offset = 0) => {
    const params = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    });
    if (sha256) params.set("sha256", sha256);
    return request<DossierSummary[]>(`/api/dossiers?${params.toString()}`);
  },

  dossier: (id: string) =>
    request<Dossier>(`/api/dossiers/${encodeURIComponent(id)}`),

  deleteDossier: (id: string) =>
    request<{ message: string }>(`/api/dossiers/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  analyzeFile: (file: File, mode: RequestedMode) => {
    const body = new FormData();
    body.append("file", file);
    body.append("mode", mode);
    return request<AnalyzeResponse>("/api/analyze", { method: "POST", body });
  },

  analyzePath: (path: string, mode: RequestedMode) =>
    request<AnalyzeResponse>("/api/analyze/path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, mode }),
    }),

  downloadUrl: (id: string) =>
    `${API_BASE}/api/dossiers/${encodeURIComponent(id)}/download`,

  videoUrl: (id: string) =>
    `${API_BASE}/api/dossiers/${encodeURIComponent(id)}/video`,
};
