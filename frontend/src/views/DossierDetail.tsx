import { useEffect, useState } from "react";
import { api } from "../api";
import type { Dossier } from "../types";
import {
  formatBytes,
  formatDate,
  formatDuration,
  formatPct,
  formatScore,
  hybridizationLabel,
  readableNote,
  sanitizeNote,
} from "../utils";
import {
  agentLabel,
  agentStatusLabel,
  confidenceLevelLabel,
  evidenceTagLabel,
  externalTone,
  humanizeText,
  modeLabelForDossier,
  ruleLabel,
  ruleWithCode,
} from "../utils/labels";
import { StatusPill } from "../components/ui/StatusPill";

export function DossierDetail({ dossier }: { dossier: Dossier }) {
  const [tab, setTab] = useState<
    "resumen" | "senales" | "transcripcion" | "video" | "json"
  >("resumen");
  const [jsonOpen, setJsonOpen] = useState(false);
  const [videoError, setVideoError] = useState(false);
  useEffect(() => setVideoError(false), [dossier.id]);
  const vision = dossier.evidence.vision;
  const audio = dossier.evidence.audio;
  const text = dossier.evidence.text;
  const external = dossier.evidence.external;
  const meta = dossier.video;
  const ext = externalTone(dossier.external_fact_status ?? external.status);

  const visionModels = [vision.model_manip, vision.model_gen]
    .filter(Boolean)
    .map((m) => {
      const p = (m as string).replaceAll("\\", "/");
      return p.split("/").pop() || m;
    })
    .join(", ");
  const audioModels = [audio.model_synth, (audio as any).model_spoof]
    .filter(Boolean)
    .map((m) => {
      const p = (m as string).replaceAll("\\", "/");
      return p.split("/").pop() || m;
    })
    .join(", ");

  const tabBtn = (id: typeof tab, label: string, icon: string) => {
    const active = tab === id;
    return (
      <button
        role="tab"
        title={`Mostrar la sección: ${label}`}
        aria-selected={active}
        aria-controls={`panel-${id}`}
        tabIndex={active ? 0 : -1}
        onClick={() => setTab(id)}
        className={`inline-flex items-center gap-gutter-sm px-gutter-md py-gutter-md border-b-2 font-label text-label-lg transition-colors duration-tab-switch ease-tab-switch cursor-pointer ${
          active
            ? "border-light-primary text-light-primary"
            : "border-transparent text-light-on-surface-variant hover:text-light-on-surface"
        }`}
      >
        <span
          className="material-symbols-outlined text-body-lg"
          aria-hidden="true"
        >
          {icon}
        </span>
        <span>{label}</span>
      </button>
    );
  };

  return (
    <>
      {/* Verdict Banner */}
      <section className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-xl flex flex-col gap-gutter-lg">
        <div className="flex flex-wrap items-start justify-between gap-gutter-md">
          <div className="flex flex-col gap-gutter-xs">
            <div className="flex flex-wrap items-center gap-gutter-sm">
              <span className="font-label text-label-sm uppercase text-light-primary">
                {modeLabelForDossier(dossier.mode)}
              </span>
              <span className="text-light-outline-variant" aria-hidden="true">
                /
              </span>
              <span className="font-mono text-mono-sm text-light-on-surface-variant">
                {meta.filename}
              </span>
            </div>
            <h2 className="font-headline text-display-md text-light-on-surface text-balance">
              {dossier.category_label}
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-gutter-sm">
            <span className="inline-flex items-center gap-gutter-xs px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-low border border-light-outline-variant text-light-on-surface-variant font-label text-label-sm">
              {hybridizationLabel(dossier.hybridization)}
            </span>
            {dossier.requires_human_review ? (
              <span className="inline-flex items-center gap-gutter-xs px-gutter-sm py-gutter-xs rounded-sm bg-warning-container text-on-warning-container font-label text-label-sm">
                <span
                  className="material-symbols-outlined text-body-sm"
                  aria-hidden="true"
                >
                  visibility
                </span>
                <span>Conviene revisión humana</span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-gutter-xs px-gutter-sm py-gutter-xs rounded-sm bg-success-container text-on-success-container font-label text-label-sm">
                <span
                  className="material-symbols-outlined text-body-sm"
                  aria-hidden="true"
                >
                  check_circle
                </span>
                <span>Resultado más claro</span>
              </span>
            )}
          </div>
        </div>

        {/* 4 KPI Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-gutter-md pt-gutter-md border-t border-light-outline-variant">
          <div className="bg-light-surface-container-low rounded-sm p-gutter-md border border-light-outline-variant flex flex-col gap-gutter-xs">
            <span className="font-label text-label-sm uppercase text-light-on-surface-variant">
              Categoría
            </span>
            <span className="font-headline text-headline-sm text-light-on-surface">
              {dossier.category_label}
            </span>
            <span className="font-mono text-mono-sm text-light-on-surface-variant">
              {dossier.category}
            </span>
          </div>

          <div className="bg-light-surface-container-low rounded-sm p-gutter-md border border-light-outline-variant flex flex-col gap-gutter-xs">
            <span className="font-label text-label-sm uppercase text-light-on-surface-variant">
              Tipo de contenido
            </span>
            <span className="font-headline text-headline-sm text-light-on-surface">
              {hybridizationLabel(dossier.hybridization)}
            </span>
            <span className="font-body text-body-sm text-light-on-surface-variant">
              {dossier.mode === "As-Is"
                ? "Matriz normal"
                : ruleLabel(dossier.rule_id)}
            </span>
          </div>

          <div className="bg-light-surface-container-low rounded-sm p-gutter-md border border-light-outline-variant flex flex-col gap-gutter-xs">
            <div className="flex items-center justify-between gap-gutter-xs">
              <span className="font-label text-label-sm uppercase text-light-on-surface-variant">
                Nivel de confianza
              </span>
              <span className="font-mono text-mono-sm text-warning">
                {confidenceLevelLabel(dossier.confidence_level)}
              </span>
            </div>
            <span className="font-headline text-headline-lg text-light-on-surface tabular-nums">
              {formatPct(dossier.confidence)}
            </span>
            <div className="w-full h-1.5 bg-light-surface-container-high rounded-full overflow-hidden">
              <div
                className="h-full bg-warning rounded-full"
                style={{
                  width: `${Math.max(4, Math.min(100, (dossier.confidence || 0) * 100))}%`,
                }}
              />
            </div>
          </div>

          <div className="bg-light-surface-container-low rounded-sm p-gutter-md border border-light-outline-variant flex flex-col gap-gutter-xs">
            <span className="font-label text-label-sm uppercase text-light-on-surface-variant">
              Comprobación externa
            </span>
            <div className="flex items-center gap-gutter-xs">
              <span
                className={`material-symbols-outlined text-headline-sm ${ext.tone === "text-success" ? "text-success" : "text-light-on-surface-variant"}`}
                aria-hidden="true"
              >
                {ext.tone === "text-success" ? "verified" : "info"}
              </span>
              <span className="font-headline text-headline-sm text-light-on-surface">
                {ext.label}
              </span>
            </div>
            <span className="font-body text-body-sm text-light-on-surface-variant">
              {external.checked_claims ?? 0} frases consultadas
            </span>
          </div>
        </div>
      </section>

      {/* Tabbed Forensic Sections */}
      <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded flex flex-col">
        <div
          role="tablist"
          aria-label="Secciones del expediente"
          className="flex flex-wrap items-center gap-gutter-xs px-gutter-lg border-b border-light-outline-variant bg-light-surface-container-low"
        >
          {tabBtn("resumen", "Resumen", "fact_check")}
          {tabBtn("senales", "Señales IA", "analytics")}
          {tabBtn("transcripcion", "Transcripción y contraste", "graphic_eq")}
          {tabBtn("video", "Video", "play_circle")}
          {tabBtn("json", "Detalle JSON", "code")}
        </div>

        {/* PANEL 1: RESUMEN */}
        <div
          role="tabpanel"
          id="panel-resumen"
          aria-labelledby="tab-resumen"
          hidden={tab !== "resumen"}
          className="p-gutter-xl flex flex-col gap-gutter-xl"
        >
          <section className="flex flex-col gap-gutter-sm">
            <h3 className="font-label text-label-sm uppercase text-light-on-surface-variant">
              Detalles del archivo
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-gutter-md bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-md">
              <div className="flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Archivo
                </span>
                <span className="font-mono text-mono-md text-light-on-surface break-all">
                  {meta.filename}
                </span>
              </div>
              <div className="flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Tamaño
                </span>
                <span className="font-mono text-mono-md text-light-on-surface tabular-nums">
                  {formatBytes(meta.size_bytes)}
                </span>
              </div>
              <div className="flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Duración
                </span>
                <span className="font-mono text-mono-md text-light-on-surface tabular-nums">
                  {formatDuration(meta.duration_seconds)}
                </span>
              </div>
              <div className="flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Resolución
                </span>
                <span className="font-mono text-mono-md text-light-on-surface tabular-nums">
                  {meta.resolution ?? "Sin dato"}
                </span>
              </div>
              <div className="flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Fecha
                </span>
                <span className="font-mono text-mono-md text-light-on-surface tabular-nums">
                  {formatDate(dossier.generated_at)}
                </span>
              </div>
            </div>
          </section>

          <section className="grid grid-cols-1 md:grid-cols-2 gap-gutter-lg items-stretch">
            <article className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-lg flex flex-col gap-gutter-sm h-full">
              <div className="flex items-center justify-between gap-gutter-sm">
                <h3 className="font-headline text-headline-sm text-light-on-surface">
                  Cómo se llegó al resultado
                </h3>
                <span className="font-label text-label-sm text-light-primary">
                  {modeLabelForDossier(dossier.mode)}
                </span>
              </div>
              <p className="font-body text-body-md text-light-on-surface-variant text-pretty">
                {dossier.mode === "As-Is"
                  ? "La matriz normal clasifica el video con señales visibles y de audio, sin buscar contenido generado por IA."
                  : "La matriz ampliada combina señales visuales, de audio y contraste externo para explicar si hubo intervención de IA."}
              </p>
              {dossier.rule_explanation ? (
                <p className="font-body text-body-md text-light-on-surface text-pretty">
                  {humanizeText(dossier.rule_explanation)}
                </p>
              ) : null}
              <div className="pt-gutter-xs mt-auto flex flex-wrap gap-gutter-xs">
                <span className="inline-flex items-center px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-lowest border border-light-outline-variant font-mono text-mono-sm text-light-on-surface">
                  {ruleWithCode(dossier.rule_id)}
                </span>
                {dossier.rule_evidence_tags?.map((tag, i) => (
                  <span
                    key={`tag-${i}`}
                    className="inline-flex items-center px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-low border border-light-outline-variant font-label text-label-sm text-light-on-surface-variant"
                  >
                    {evidenceTagLabel(tag)}
                  </span>
                ))}
              </div>
            </article>

            <article className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-lg flex flex-col gap-gutter-sm h-full">
              <h3 className="font-headline text-headline-sm text-light-on-surface">
                Por qué se eligió esta categoría
              </h3>
              <p className="font-body text-body-md text-light-on-surface text-pretty">
                {humanizeText(dossier.category_rationale)}
              </p>
              {dossier.compatibility_notes?.length ? (
                <ul className="list-disc pl-gutter-lg text-body-sm text-light-on-surface-variant mt-auto">
                  {dossier.compatibility_notes.map((note, i) => (
                    <li key={`compat-${i}`}>{readableNote(note)}</li>
                  ))}
                </ul>
              ) : null}
            </article>
          </section>

          <section className="flex flex-col gap-gutter-md pt-gutter-md border-t border-light-outline-variant">
            <div className="flex flex-wrap items-center justify-between gap-gutter-md">
              <div className="flex flex-col gap-gutter-xs">
                <h3 className="font-headline text-headline-sm text-light-on-surface">
                  Estado del análisis
                </h3>
                <p className="font-body text-body-sm text-light-on-surface-variant">
                  Estado de los módulos que analizaron el video.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-gutter-sm">
                {dossier.agent_status &&
                Object.keys(dossier.agent_status).length > 0 ? (
                  Object.entries(dossier.agent_status).map(([name, status]) => (
                    <StatusPill
                      key={name}
                      ok={status === "ok"}
                      label={`${agentLabel(name)}: ${agentStatusLabel(status)}`}
                    />
                  ))
                ) : (
                  <span className="font-body text-body-sm text-light-on-surface-variant">
                    Sin datos del análisis.
                  </span>
                )}
              </div>
            </div>

            {dossier.warnings?.length ? (
              <div className="bg-warning-container border border-light-outline-variant rounded-sm p-gutter-md flex items-start gap-gutter-sm">
                <span
                  className="material-symbols-outlined text-body-lg text-on-warning-container shrink-0"
                  aria-hidden="true"
                >
                  warning
                </span>
                <div className="flex flex-col gap-gutter-xs">
                  {dossier.warnings.map((w, i) => (
                    <p
                      key={`w-${i}`}
                      className="font-body text-body-sm text-on-warning-container"
                    >
                      {readableNote(w)}
                    </p>
                  ))}
                </div>
              </div>
            ) : null}

            {dossier.limitations?.length ? (
              <details className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-md">
                <summary className="font-label text-label-md text-light-on-surface cursor-pointer select-none">
                  Limitaciones metodológicas ({dossier.limitations.length} notas
                  de auditoría)
                </summary>
                <ul className="list-disc pl-gutter-lg pt-gutter-md flex flex-col gap-gutter-xs text-body-sm text-light-on-surface-variant">
                  {dossier.limitations.map((limit, i) => (
                    <li key={`lim-${i}`}>{readableNote(limit)}</li>
                  ))}
                </ul>
              </details>
            ) : null}
          </section>
        </div>

        {/* PANEL 2: SEÑALES IA */}
        <div
          role="tabpanel"
          id="panel-senales"
          aria-labelledby="tab-senales"
          hidden={tab !== "senales"}
          className="p-gutter-xl grid grid-cols-1 md:grid-cols-2 gap-gutter-lg"
        >
          <article className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-lg flex flex-col gap-gutter-md">
            <header className="flex items-center justify-between gap-gutter-sm pb-gutter-sm border-b border-light-outline-variant">
              <h3 className="font-headline text-headline-md text-light-on-surface">
                Señales visuales
              </h3>
              <span className="px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-lowest border border-light-outline-variant font-mono text-mono-sm text-light-on-surface-variant">
                {(vision.backend ?? "—").toUpperCase()}
              </span>
            </header>

            <div className="grid grid-cols-2 gap-gutter-sm">
              <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Manipulación
                </span>
                <span className="font-mono text-headline-md text-light-on-surface tabular-nums">
                  {formatScore(vision.s_man)}
                </span>
              </div>
              <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Generación IA
                </span>
                <span className="font-mono text-headline-md text-light-on-surface tabular-nums">
                  {formatScore(vision.s_gen)}
                </span>
              </div>
              <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Cobertura facial
                </span>
                <span className="font-mono text-headline-md text-light-on-surface tabular-nums">
                  {formatScore(vision.face_coverage)}
                </span>
              </div>
              <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Fotogramas
                </span>
                <span className="font-mono text-headline-md text-light-on-surface tabular-nums">
                  {vision.frames_analyzed ?? 0}
                </span>
              </div>
            </div>

            <div className="flex flex-wrap gap-gutter-xs">
              <span className="px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-lowest border border-light-outline-variant font-label text-label-sm text-light-on-surface">
                Escena real:{" "}
                {vision.real_scene === null || vision.real_scene === undefined
                  ? "sin dato"
                  : vision.real_scene
                    ? "sí"
                    : "no"}
              </span>
              <span className="px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-lowest border border-light-outline-variant font-label text-label-sm text-light-on-surface-variant">
                Escena estática generada:{" "}
                {vision.scene_is_static_generated ? "sí" : "no"}
              </span>
            </div>

            {visionModels ? (
              <p className="font-mono text-mono-sm text-light-on-surface-variant">
                Modelos: {visionModels}
              </p>
            ) : null}

            {vision.notes?.length ? (
              <ul className="list-disc pl-gutter-lg flex flex-col gap-gutter-xs text-body-sm text-light-on-surface-variant">
                {vision.notes.map((note, i) => (
                  <li key={`vn-${i}`}>{readableNote(note)}</li>
                ))}
              </ul>
            ) : null}
          </article>

          <article className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-lg flex flex-col gap-gutter-md">
            <header className="flex items-center justify-between gap-gutter-sm pb-gutter-sm border-b border-light-outline-variant">
              <h3 className="font-headline text-headline-md text-light-on-surface">
                Señales de audio
              </h3>
              <span className="px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-lowest border border-light-outline-variant font-mono text-mono-sm text-light-on-surface-variant">
                {(audio.backend ?? "—").toUpperCase()}
              </span>
            </header>

            <div className="grid grid-cols-2 gap-gutter-sm">
              <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Audio sintético
                </span>
                <span className="font-mono text-headline-md text-light-on-surface tabular-nums">
                  {formatScore(audio.s_aud)}
                </span>
              </div>
              <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Sincronía labial
                </span>
                <span className="font-mono text-headline-md text-light-on-surface tabular-nums">
                  {formatScore(audio.lip_sync_score)}
                </span>
              </div>
              <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Calidad de audio
                </span>
                <span className="font-mono text-headline-md text-light-on-surface tabular-nums">
                  {formatScore(audio.audio_quality)}
                </span>
              </div>
              <div className="bg-light-surface-container-lowest border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm text-light-on-surface-variant">
                  Anomalías
                </span>
                <span className="font-mono text-headline-md text-light-on-surface tabular-nums">
                  {audio.anomalies?.length ?? 0}
                </span>
              </div>
            </div>

            <div className="flex flex-wrap gap-gutter-xs">
              <span className="px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-lowest border border-light-outline-variant font-label text-label-sm text-light-on-surface">
                Voz detectada:{" "}
                {audio.speech_detected === null ||
                audio.speech_detected === undefined
                  ? "sin dato"
                  : audio.speech_detected
                    ? "sí"
                    : "no"}
              </span>
              {audio.lip_sync_backend ? (
                <span className="px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-lowest border border-light-outline-variant font-mono text-mono-sm text-light-on-surface-variant">
                  {audio.lip_sync_backend}
                </span>
              ) : null}
            </div>

            {audioModels ? (
              <p className="font-mono text-mono-sm text-light-on-surface-variant">
                Modelos: {audioModels}
              </p>
            ) : null}

            {audio.notes?.length ? (
              <ul className="list-disc pl-gutter-lg flex flex-col gap-gutter-xs text-body-sm text-light-on-surface-variant">
                {audio.notes.map((note, i) => (
                  <li key={`an-${i}`}>{readableNote(note)}</li>
                ))}
              </ul>
            ) : null}
          </article>
        </div>

        {/* PANEL 3: TRANSCRIPCIÓN Y CONTRASTE */}
        <div
          role="tabpanel"
          id="panel-transcripcion"
          aria-labelledby="tab-transcripcion"
          hidden={tab !== "transcripcion"}
          className="p-gutter-xl flex flex-col gap-gutter-xl"
        >
          <section className="flex flex-col gap-gutter-md">
            <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
              <h3 className="font-headline text-headline-md text-light-on-surface">
                Lo que se dice en el audio
              </h3>
              <span className="px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-low border border-light-outline-variant font-mono text-mono-sm text-light-on-surface-variant">
                {(text.asr_backend ?? "SIN TRANSCRIPCIÓN").toUpperCase()}
              </span>
            </div>

            {text.transcript ? (
              <blockquote className="bg-light-surface-container-low border-l-2 border-light-primary p-gutter-md rounded-sm font-body text-body-lg text-light-on-surface text-pretty">
                «{text.transcript}»
              </blockquote>
            ) : (
              <p className="font-body text-body-md text-light-on-surface-variant">
                No se pudo obtener una transcripción del audio.
              </p>
            )}

            {text.claims?.length ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-gutter-md">
                {text.claims.map((claim, i) => (
                  <div
                    key={`claim-${i}`}
                    className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs"
                  >
                    <p className="font-body text-body-md text-light-on-surface">
                      {claim.text}
                    </p>
                    <span className="font-mono text-mono-sm text-light-on-surface-variant">
                      confianza {formatScore(claim.confidence)} ·{" "}
                      {claim.verifiable
                        ? "se puede comprobar"
                        : "difícil de comprobar"}
                    </span>
                  </div>
                ))}
              </div>
            ) : null}
          </section>

          <section className="flex flex-col gap-gutter-md pt-gutter-md border-t border-light-outline-variant">
            <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
              <div className="flex flex-col gap-gutter-xs">
                <h3 className="font-headline text-headline-md text-light-on-surface">
                  Comprobación en internet
                </h3>
                <p className="font-body text-body-sm text-light-on-surface-variant">
                  Contraste con fuentes abiertas (Wikipedia y noticias/GDELT)
                  mediante modelo NLI local.
                </p>
              </div>
              <span
                className={`px-gutter-sm py-gutter-xs rounded-sm font-label text-label-sm ${
                  ext.tone === "text-success"
                    ? "bg-success-container text-on-success-container"
                    : "bg-light-surface-container-low text-light-on-surface-variant border border-light-outline-variant"
                }`}
              >
                {ext.label}
              </span>
            </div>

            <div className="flex flex-col gap-gutter-sm">
              {external.fact_check_hits?.length ? (
                external.fact_check_hits.map((hit, i) => (
                  <article
                    key={`hit-${i}`}
                    className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
                      <span className="font-label text-label-md text-light-on-surface">
                        {hit.publisher ?? "Fuente"} · {hit.claim_text ?? ""}
                      </span>
                      <span
                        className={`font-mono text-mono-sm ${hit.rating?.toLowerCase().includes("support") ? "text-success" : "text-light-on-surface-variant"}`}
                      >
                        {hit.rating ?? "evidencia"}
                      </span>
                    </div>
                    {hit.url ? (
                      <a
                        href={hit.url}
                        target="_blank"
                        rel="noreferrer"
                        className="font-body text-body-sm text-light-primary hover:underline"
                      >
                        {hit.claim_reviewed ?? hit.url}
                      </a>
                    ) : (
                      <p className="font-body text-body-sm text-light-on-surface-variant">
                        {hit.claim_reviewed ?? hit.claim_text}
                      </p>
                    )}
                  </article>
                ))
              ) : (
                <p className="font-body text-body-sm text-light-on-surface-variant">
                  No se encontraron verificaciones externas para estas frases.
                </p>
              )}
            </div>

            {external.notes?.length ? (
              <ul className="list-disc pl-gutter-lg flex flex-col gap-gutter-xs text-body-sm text-light-on-surface-variant">
                {external.notes.map((note, i) => (
                  <li key={`en-${i}`}>{readableNote(note)}</li>
                ))}
              </ul>
            ) : null}
          </section>
        </div>

        {/* PANEL 4: VIDEO */}
        <div
          role="tabpanel"
          id="panel-video"
          aria-labelledby="tab-video"
          hidden={tab !== "video"}
          className="p-gutter-xl flex flex-col gap-gutter-md"
        >
          <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
            <h3 className="font-headline text-headline-md text-light-on-surface">
              Video analizado
            </h3>
            <span className="font-mono text-mono-sm text-light-on-surface-variant">
              {meta.filename}
            </span>
          </div>
          {videoError ? (
            <p
              className="font-body text-body-sm text-light-error bg-light-error-container border border-light-error/20 rounded-sm px-gutter-md py-gutter-sm"
              role="alert"
            >
              No se pudo reproducir el video. Puede que el archivo ya no esté
              disponible en el servidor.
            </p>
          ) : (
            <video
              className="w-full max-h-[70vh] rounded-sm bg-black"
              controls
              preload="metadata"
              src={api.videoUrl(dossier.id)}
              onError={() => setVideoError(true)}
            >
              Tu navegador no admite la reproducción de video.
            </video>
          )}
        </div>

        {/* PANEL 5: DETALLE JSON */}
        <div
          role="tabpanel"
          id="panel-json"
          aria-labelledby="tab-json"
          hidden={tab !== "json"}
          className="p-gutter-xl flex flex-col gap-gutter-md"
        >
          <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
            <h3 className="font-headline text-headline-md text-light-on-surface">
              Detalle técnico (JSON)
            </h3>
            <div className="flex items-center gap-gutter-sm">
              <button
                type="button"
                title={
                  jsonOpen
                    ? "Ocultar el detalle técnico en formato JSON"
                    : "Mostrar el detalle técnico en formato JSON"
                }
                onClick={() => setJsonOpen((v) => !v)}
                className="inline-flex items-center justify-center gap-gutter-sm px-gutter-md py-gutter-sm rounded bg-light-surface-container-lowest text-light-primary border border-light-outline-variant font-label text-label-md hover:bg-light-surface-container-low transition-colors duration-state-change cursor-pointer"
              >
                <span
                  className="material-symbols-outlined text-body-lg"
                  aria-hidden="true"
                >
                  {jsonOpen ? "visibility_off" : "visibility"}
                </span>
                <span>{jsonOpen ? "Ocultar" : "Ver JSON"}</span>
              </button>
              <a
                className="inline-flex items-center justify-center gap-gutter-sm px-gutter-md py-gutter-sm rounded bg-light-surface-container-lowest text-light-primary border border-light-outline-variant font-label text-label-md hover:bg-light-surface-container-low transition-colors duration-state-change cursor-pointer"
                href={api.downloadUrl(dossier.id)}
                target="_blank"
                rel="noreferrer"
              >
                <span
                  className="material-symbols-outlined text-body-lg"
                  aria-hidden="true"
                >
                  download
                </span>
                <span>Descargar informe (JSON)</span>
              </a>
            </div>
          </div>
          {jsonOpen ? (
            <pre className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-lg font-mono text-mono-sm text-light-on-surface overflow-x-auto">
              {sanitizeNote(JSON.stringify(dossier, null, 2))}
            </pre>
          ) : (
            <p className="font-body text-body-sm text-light-on-surface-variant">
              Pulsa "Ver JSON" para mostrar el expediente completo.
            </p>
          )}
        </div>
      </div>
    </>
  );
}
