import type { Hybridization, RequestedMode } from "./types";

export const RULES = ["R0", "R1a", "R1b", "R2", "R3", "R4", "R5", "R6", "R7"];

export const MODE_LABEL: Record<RequestedMode, string> = {
  "as-is": "Matriz normal",
  "to-be": "Matriz ampliada",
  both: "Comparar ambas",
};

export const LOADING_PHRASES = [
  "Preparando el video...",
  "Revisando imagen y movimiento...",
  "Escuchando el audio...",
  "Buscando señales de edición...",
  "Transcribiendo lo que se dice...",
  "Contrastando la información...",
  "Armando el resultado...",
];

export function formatScore(value?: number | null): string {
  return typeof value === "number" ? value.toFixed(3) : "sin dato";
}

export function formatPct(value?: number | null): string {
  return typeof value === "number"
    ? `${(value * 100).toFixed(1)}%`
    : "sin dato";
}

export function formatBytes(value: number): string {
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  if (value < 1024 * 1024 * 1024)
    return `${(value / (1024 * 1024)).toFixed(1)} MB`;
  return `${(value / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function formatDate(value?: string | null): string {
  if (!value) return "sin dato";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("es");
}

export function formatDuration(value?: number | null): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "sin dato";
  const total = Math.max(0, Math.round(value));
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  return minutes > 0 ? `${minutes}m ${seconds}s` : `${seconds}s`;
}

export function formatExternalStatus(value?: string | null): string {
  const map: Record<string, string> = {
    true: "Con respaldo",
    false: "Con indicios de refutación",
    mixed: "Resultado mixto",
    found: "Información encontrada",
    not_found: "Sin evidencia concluyente",
    error: "No se pudo consultar",
    disabled: "Desactivada",
  };
  return value ? (map[value] ?? value) : "sin dato";
}

export function hybridizationClass(value?: Hybridization | null): string {
  return value ? `hib hib-${value}` : "hib hib-none";
}

export function hybridizationLabel(value?: Hybridization | null): string {
  const map: Record<string, string> = {
    organic: "Orgánico",
    augmented: "Aumentado",
    synthetic: "Sintético",
    inconclusive: "No concluyente",
  };
  return value ? (map[value] ?? value) : "Sin análisis de IA";
}

export function statusClass(status?: string | null): string {
  const normalized = (status ?? "unknown").toLowerCase();
  if (normalized === "ok") return "tag agent-ok";
  if (normalized === "degraded") return "tag agent-degraded";
  if (normalized === "failed") return "tag agent-failed";
  if (normalized === "skipped") return "tag agent-skipped";
  return "tag";
}
