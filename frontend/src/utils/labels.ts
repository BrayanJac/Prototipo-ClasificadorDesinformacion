export function modeLabelForDossier(mode: string): string {
  return mode === "As-Is" ? "Matriz normal" : "Matriz ampliada";
}

export function confidenceLevelLabel(level?: string): string {
  if (!level) return "sin dato";
  const map: Record<string, string> = {
    low: "baja",
    medium: "media",
    high: "alta",
  };
  return map[level] ?? level;
}

const RULE_LABELS: Record<string, string> = {
  "AS-IS": "Clasificación directa de la matriz normal",
  R0: "Datos insuficientes para concluir",
  R1a: "Voz sintética sobre escena real",
  R1b: "Voz sintética sobre escena generada",
  R2: "Escena generada por IA",
  R3: "Escena generada con retoque facial",
  R4: "Rostro editado sobre escena real",
  R5: "Voz sintética junto con edición visual",
  R6: "Contenido sin señales de IA",
  R7: "Señales mezcladas o no concluyentes",
};

const SIGNAL_LABELS: Record<string, string> = {
  category: "Categoría asignada",
  hybridization: "Tipo de contenido detectado",
  "S_man / S_gen": "Edición visual / generación de escena",
  "S_aud / lip_sync": "Voz sintética / coincidencia boca-audio",
  confidence: "Nivel de confianza",
  external: "Comprobación con fuentes externas",
};

const EVIDENCE_LABELS: Record<string, string> = {
  as_is_direct_mapping: "Clasificación directa de la matriz normal",
  synthetic_voice: "Voz generada por IA",
  real_camera_base: "Escena real de cámara",
  no_real_camera_base: "Sin escena real de cámara",
  generated_or_static_scene: "Escena generada o estática",
  synthetic_visual: "Imagen generada por IA",
  global_generation: "Escena completa generada",
  facial_manipulation: "Rostro manipulado",
  localized_edit: "Edición localizada",
  organic_av: "Audio y video sin señales de IA",
  full_coverage: "Análisis completo",
  gray_zone: "Señales en zona intermedia",
  unresolved_signals: "Señales sin resolver",
  manual_review: "Revisión manual",
  insufficient_evidence: "Evidencia insuficiente",
  no_usable_face: "Sin rostro analizable",
  no_analyzable_audio: "Sin audio analizable",
  critical_model_failure: "Fallo de los modelos de análisis",
  lip_sync_mismatch: "La boca no coincide con el audio",
  visual_edit: "Edición visual",
};

const AGENT_LABELS: Record<string, string> = {
  vision: "Análisis de imagen",
  audio_av: "Análisis de audio",
  text_pln: "Análisis del texto",
  external: "Comprobación externa",
  orchestrator: "Coordinación del análisis",
};

const AGENT_STATUS_LABELS: Record<string, string> = {
  ok: "correcto",
  degraded: "parcial",
  failed: "fallido",
  skipped: "omitido",
};

export function ruleLabel(id?: string | null): string {
  if (!id) return "Sin regla registrada";
  return RULE_LABELS[id] ?? RULE_LABELS[id.toUpperCase()] ?? `Regla ${id}`;
}

export function ruleWithCode(id?: string | null): string {
  if (!id) return "Sin regla registrada";
  return `${ruleLabel(id)} (${id})`;
}

export function evidenceTagLabel(tag?: string | null): string {
  if (!tag) return "Sin dato";
  return EVIDENCE_LABELS[tag] ?? tag;
}

export function signalLabel(metric?: string | null): string {
  if (!metric) return "sin dato";
  return SIGNAL_LABELS[metric] ?? metric;
}

export function agentLabel(name: string): string {
  return AGENT_LABELS[name] ?? name;
}

export function agentStatusLabel(status: string): string {
  return AGENT_STATUS_LABELS[status.toLowerCase()] ?? status;
}

const TEXT_REPLACEMENTS: { pattern: RegExp; replacement: string }[] = [
  { pattern: /\bR0\s*:/g, replacement: "Datos insuficientes:" },
  { pattern: /\bR1a\s*:/gi, replacement: "Voz sintética sobre escena real:" },
  { pattern: /\bR1b\s*:/gi, replacement: "Voz sintética sobre escena generada:" },
  { pattern: /\bR2\s*:/g, replacement: "Escena generada por IA:" },
  { pattern: /\bR3\s*:/g, replacement: "Escena generada con retoque facial:" },
  { pattern: /\bR4\s*:/g, replacement: "Rostro editado sobre escena real:" },
  { pattern: /\bR5\s*:/g, replacement: "Voz sintética junto con edición visual:" },
  { pattern: /\bR6\s*:/g, replacement: "Contenido sin señales de IA:" },
  { pattern: /\bR7\s*:/g, replacement: "Señales no concluyentes:" },
  {
    pattern: /\bseñales en zona gris\s*(?:\[TAU_MEDIO,\s*TAU_ALTO\))?/gi,
    replacement: "señales intermedias",
  },
  {
    pattern: /\[TAU_MEDIO,\s*TAU_ALTO\)/gi,
    replacement: "zona intermedia",
  },
  {
    pattern: /\s*[≥>]=?\s*TAU_GEN_ALTO\b/gi,
    replacement: " por encima del umbral de generación",
  },
  {
    pattern: /\s*[≥>]=?\s*TAU_MAN_ALTO\b/gi,
    replacement: " por encima del umbral de edición visual",
  },
  {
    pattern: /\s*[≥>]=?\s*TAU_ALTO\b/gi,
    replacement: " por encima del umbral alto",
  },
  {
    pattern: /\s*<\s*TAU_MEDIO\b/gi,
    replacement: " por debajo del umbral medio",
  },
  {
    pattern: /\s*<\s*TAU_ALTO\b/gi,
    replacement: " por debajo del umbral alto",
  },
  {
    pattern: /\bS_aud\s*=\s*([0-9.]+|n\/d)/gi,
    replacement: "probabilidad de voz sintética $1",
  },
  {
    pattern: /\bS_man\s*=\s*([0-9.]+|n\/d)/gi,
    replacement: "probabilidad de edición visual $1",
  },
  {
    pattern: /\bS_gen\s*=\s*([0-9.]+|n\/d)/gi,
    replacement: "probabilidad de generación de escena $1",
  },
  {
    pattern: /\s*\/\s*lip_sync\s*=\s*([0-9.]+|n\/d)/gi,
    replacement: " y coincidencia boca-audio $1",
  },
  {
    pattern: /\blip_sync\s*=\s*([0-9.]+|n\/d)/gi,
    replacement: "coincidencia boca-audio $1",
  },
  {
    pattern: /\bface_coverage\s*=\s*([0-9.]+|n\/d)/gi,
    replacement: "cobertura facial $1",
  },
  {
    pattern: /\baudio_quality\s*=\s*([0-9.]+|n\/d)/gi,
    replacement: "calidad de audio $1",
  },
  {
    pattern: /\brequires_human_review\s*=\s*true\b/gi,
    replacement: "se recomienda revisión humana",
  },
  { pattern: /\bnot_found\b/gi, replacement: "sin coincidencias encontradas" },
  { pattern: /\bAs-Is\b/gi, replacement: "matriz normal" },
  { pattern: /\bTo-Be\b/gi, replacement: "matriz ampliada" },
  { pattern: /\bModo matriz normal\b/gi, replacement: "Matriz normal" },
  { pattern: /\bModo matriz ampliada\b/gi, replacement: "Matriz ampliada" },
  { pattern: /\bD3\b/g, replacement: "detector complementario" },
  {
    pattern: /\bAASIST\b/gi,
    replacement: "modelo de detección de voz sintética",
  },
  {
    pattern: /\bRawNet2\b/gi,
    replacement: "modelo secundario de análisis de voz",
  },
  {
    pattern: /\bVideoMAE\b/gi,
    replacement: "modelo de análisis de video",
  },
  {
    pattern: /\bMFCC\s*\/\s*flatness\s*\/\s*prosodia\b/gi,
    replacement: "características básicas del audio",
  },
  {
    pattern: /\bS_man\s+heur[íi]stic[oa]\b/gi,
    replacement: "edición visual estimada de forma sencilla",
  },
  {
    pattern: /\bS_gen\s+heur[íi]stic[oa]\b/gi,
    replacement: "generación de escena estimada de forma sencilla",
  },
  {
    pattern: /\bS_aud\s+heur[íi]stic[oa]\b/gi,
    replacement: "voz sintética estimada de forma sencilla",
  },
  {
    pattern: /\bl[íi]nea\s+base\s+heur[íi]stica\b/gi,
    replacement: "línea base sencilla",
  },
  { pattern: /\bheur[íi]stic[oa]s?\b/gi, replacement: "aproximada" },
  {
    pattern: /\bsobre una base real de cámara\b/gi,
    replacement: "sobre una escena real grabada",
  },
  {
    pattern: /\bcon una base real de cámara\b/gi,
    replacement: "con una escena real grabada",
  },
  {
    pattern: /\bsin base real de cámara\b/gi,
    replacement: "sin una escena real grabada",
  },
  { pattern: /\bsobre base real\b/gi, replacement: "sobre una escena real" },
  {
    pattern: /\bGeneración global con manipulación facial localizada\b/gi,
    replacement:
      "toda la imagen parece generada por IA y el rostro tiene ediciones localizadas",
  },
  {
    pattern: /\bManipulación facial localizada sobre una escena real\b/gi,
    replacement: "edición localizada del rostro sobre una escena real",
  },
  { pattern: /['"]?\baugmented\b['"]?/gi, replacement: "aumentado" },
  {
    pattern: /\bGeneración visual sintética global\b/gi,
    replacement: "toda la imagen parece generada por IA",
  },
  {
    pattern: /\bVoz sintetizada sobre escena real\b/gi,
    replacement: "La voz parece sintetizada sobre una escena real",
  },
  {
    pattern: /\bVoz sintética sobre imagen generada o escena no real\b/gi,
    replacement: "La voz parece sintetizada sobre una imagen generada o una escena no real",
  },
  {
    pattern: /\bVoz sintética más edición visual\b/gi,
    replacement: "La voz parece sintetizada y la imagen tiene ediciones",
  },
  {
    pattern: /\bSin señales de hibridación\b/gi,
    replacement: "Sin señales claras de intervención de IA",
  },
  {
    pattern: /\bbase real validada por un detector forense\b/gi,
    replacement: "escena real confirmada por un detector especializado",
  },
  {
    pattern: /\bcontradicción entre modalidades\b/gi,
    replacement: "la imagen y el audio apuntan en direcciones distintas",
  },
  {
    pattern: /\bcobertura insuficiente\b/gi,
    replacement: "no se analizó suficiente imagen o audio",
  },
  {
    pattern: /\bcombinación de señales no cubierta por una regla concluyente\b/gi,
    replacement: "la combinación de señales no permite una conclusión clara",
  },
  {
    pattern: /\bsin operar la dimension de hibridacion tecnologica\b/gi,
    replacement: "sin analizar si hubo intervención de IA",
  },
  {
    pattern: /\bdimension de hibridacion tecnologica\b/gi,
    replacement: "dimensión de hibridación tecnológica",
  },
];

const ACCENT_FIXES: Record<string, string> = {
  analisis: "análisis",
  categoria: "categoría",
  clasificacion: "clasificación",
  configuracion: "configuración",
  decision: "decisión",
  deteccion: "detección",
  hibridacion: "hibridación",
  mas: "más",
  revision: "revisión",
  semantica: "semántica",
  tecnica: "técnica",
  verificacion: "verificación",
};

export function humanizeText(text?: string | null): string {
  if (!text) return "";

  let readable = text;
  for (const { pattern, replacement } of TEXT_REPLACEMENTS) {
    readable = readable.replace(pattern, replacement);
  }

  readable = readable
    .replace(/\breal_scene\s*=\s*true\b/gi, "la escena parece real")
    .replace(/\breal_scene\s*=\s*false\b/gi, "la escena no parece real")
    .replace(/\s*≥\s*([0-9.]+)/g, " por encima de $1")
    .replace(/\s*<\s*([0-9.]+)/g, " por debajo de $1")
    .replace(/\s{2,}/g, " ")
    .replace(/\s+([,.;:])/g, "$1")
    .replace(
      /(^|[.!?]\s+)([a-záéíóúñ])/g,
      (_, separator: string, letter: string) =>
        separator + letter.toUpperCase(),
    );

  for (const [wrong, right] of Object.entries(ACCENT_FIXES)) {
    readable = readable.replace(new RegExp(`\\b${wrong}\\b`, "gi"), right);
  }

  return readable.length > 0
    ? readable[0].toUpperCase() + readable.slice(1)
    : readable;
}

export function externalTone(status?: string | null): { label: string; tone: string } {
  switch (status) {
    case "true":
    case "found":
      return { label: "Con respaldo", tone: "text-success" };
    case "false":
      return { label: "Con indicios de refutación", tone: "text-light-error" };
    case "mixed":
      return { label: "Resultado mixto", tone: "text-warning" };
    case "not_found":
      return {
        label: "Sin evidencia concluyente",
        tone: "text-light-on-surface-variant",
      };
    case "error":
      return { label: "No se pudo consultar", tone: "text-warning" };
    case "disabled":
      return { label: "Desactivada", tone: "text-light-on-surface-variant" };
    default:
      return { label: "Sin datos", tone: "text-light-on-surface-variant" };
  }
}
