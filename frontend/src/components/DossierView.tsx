import { useState } from "react";
import { api } from "../api";
import type { Dossier } from "../types";
import {
  displayModelName,
  formatBytes,
  formatDate,
  formatDuration,
  formatExternalStatus,
  formatPct,
  formatScore,
  hybridizationClass,
  hybridizationLabel,
  sanitizeNote,
  statusClass,
} from "../utils";
import { Metric } from "./Metric";
import { RuleTrack } from "./RuleTrack";

function externalVerdict(status: string | null | undefined): {
  label: string;
  tone: string;
} {
  switch (status) {
    case "true":
      return {
        label:
          "Resultado final: respaldo encontrado (la evidencia apoya la afirmación)",
        tone: "tag tag-ok",
      };
    case "false":
      return {
        label:
          "Resultado final: refutación encontrada (la evidencia contradice la afirmación)",
        tone: "tag tag-warn",
      };
    case "mixed":
      return {
        label: "Resultado final: evidencia mixta (hay apoyo y contradicción)",
        tone: "tag tag-warn",
      };
    case "not_found":
      return {
        label: "Resultado final: sin evidencia concluyente",
        tone: "tag",
      };
    case "error":
      return {
        label: "Resultado final: no se pudo completar la comprobación",
        tone: "tag tag-warn",
      };
    case "disabled":
      return {
        label: "Resultado final: comprobación externa desactivada",
        tone: "tag",
      };
    default:
      return { label: "Resultado final: sin datos", tone: "tag" };
  }
}

export function DossierView({ dossier }: { dossier: Dossier }) {
  const [jsonOpen, setJsonOpen] = useState(false);
  const vision = dossier.evidence.vision;
  const audio = dossier.evidence.audio;
  const text = dossier.evidence.text;
  const external = dossier.evidence.external;
  const meta = dossier.video;
  const verdict = externalVerdict(dossier.external_fact_status);

  const visionModels = [vision.model_manip, vision.model_gen]
    .filter(Boolean)
    .map((m) => displayModelName(m))
    .join(", ");
  const audioModels = [audio.model_synth]
    .filter(Boolean)
    .map((m) => displayModelName(m))
    .join(", ");

  return (
    <article className="dossier">
      <div className="summary-head">
        <div>
          <p className="eyebrow">
            {dossier.mode === "As-Is" ? "Matriz normal" : "Matriz ampliada"}
          </p>
          <h2>{dossier.category_label}</h2>
        </div>
        <div className="summary-badges">
          <span className={hybridizationClass(dossier.hybridization)}>
            {hybridizationLabel(dossier.hybridization)}
          </span>
          {dossier.requires_human_review ? (
            <span className="tag tag-warn">Conviene revisión humana</span>
          ) : (
            <span className="tag tag-ok">Resultado más claro</span>
          )}
        </div>
      </div>

      <section className="cards">
        <Metric
          label="Categoría"
          value={dossier.category_label}
          hint={`Categoría técnica: ${dossier.category}`}
        />
        <Metric
          label="Tipo de contenido"
          value={hybridizationLabel(dossier.hybridization)}
          hint={
            dossier.rule_id !== "As-Is"
              ? `Regla ${dossier.rule_id}`
              : "Matriz normal"
          }
        />
        <Metric
          label="Nivel de confianza"
          value={formatPct(dossier.confidence)}
          hint={dossier.confidence_level ?? undefined}
        />
        <Metric
          label="Comprobación externa"
          value={formatExternalStatus(dossier.external_fact_status)}
        />
      </section>

      <section className="panel-block">
        <h3>Detalles del archivo</h3>
        <div className="meta-grid">
          <Metric label="Archivo" value={meta.filename} />
          <Metric label="Tamaño" value={formatBytes(meta.size_bytes)} />
          <Metric
            label="Duración"
            value={formatDuration(meta.duration_seconds)}
          />
          <Metric label="Resolución" value={meta.resolution ?? "Sin dato"} />
          <Metric label="Fecha" value={formatDate(dossier.generated_at)} />
        </div>
      </section>

      <section className="panel-block">
        <h3>Estado del análisis</h3>
        <p className="muted small">
          Estado de los módulos que analizaron el video.
        </p>
        <div className="inline-row">
          {dossier.agent_status &&
          Object.keys(dossier.agent_status).length > 0 ? (
            Object.entries(dossier.agent_status).map(([name, status]) => (
              <span key={name} className={statusClass(status)}>
                {name}: {status}
              </span>
            ))
          ) : (
            <span className="muted">Sin datos del análisis.</span>
          )}
        </div>
        {dossier.warnings?.length ? (
          <>
            <h4>Avisos</h4>
            <ul className="notes warning-list">
              {dossier.warnings.map((warning, index) => (
                <li key={`warn-${index}`}>{sanitizeNote(warning)}</li>
              ))}
            </ul>
          </>
        ) : null}
        {dossier.limitations?.length ? (
          <>
            <h4>Limitaciones</h4>
            <ul className="notes">
              {dossier.limitations.map((limit, index) => (
                <li key={`limit-${index}`}>{sanitizeNote(limit)}</li>
              ))}
            </ul>
          </>
        ) : null}
      </section>

      <section className="panel-block">
        <div className="panel-block-head">
          <h3>Cómo se llegó al resultado</h3>
          <span className="muted small">
            {dossier.mode === "As-Is" ? "Matriz normal" : "Matriz ampliada"}
          </span>
        </div>
        <RuleTrack ruleId={dossier.rule_id} />
        {dossier.rule_explanation ? (
          <p className="explanation">{dossier.rule_explanation}</p>
        ) : null}
        {dossier.rule_evidence_tags?.length ? (
          <div className="inline-row">
            {dossier.rule_evidence_tags.map((tag) => (
              <span key={tag} className="tag">
                {tag}
              </span>
            ))}
          </div>
        ) : null}
      </section>

      <section className="panel-block">
        <h3>Por qué se eligió esta categoría</h3>
        <p className="explanation">{dossier.category_rationale}</p>
        {dossier.compatibility_notes?.length ? (
          <ul className="notes">
            {dossier.compatibility_notes.map((note, index) => (
              <li key={`compat-${index}`}>{sanitizeNote(note)}</li>
            ))}
          </ul>
        ) : null}
      </section>

      <section className="evidence-grid">
        <article className="evidence-card">
          <header>
            <h3>Señales visuales</h3>
            <span className="backend">{displayModelName(vision.backend)}</span>
          </header>
          <div className="metrics">
            <Metric
              label="Manipulación detectada"
              value={formatScore(vision.s_man)}
            />
            <Metric
              label="Generación por IA"
              value={formatScore(vision.s_gen)}
            />
            <Metric
              label="Cobertura facial"
              value={formatScore(vision.face_coverage)}
            />
            <Metric
              label="Fotogramas analizados"
              value={String(vision.frames_analyzed ?? 0)}
            />
          </div>
          <div className="inline-row">
            <span className="tag">
              Escena real:{" "}
              {vision.real_scene === null || vision.real_scene === undefined
                ? "sin dato"
                : vision.real_scene
                  ? "sí"
                  : "no"}
            </span>
            <span className="tag">
              Escena estática generada:{" "}
              {vision.scene_is_static_generated ? "sí" : "no"}
            </span>
          </div>
          {visionModels ? (
            <p className="muted small">Modelos: {visionModels}</p>
          ) : null}
          {vision.scene_is_static_generated ? (
            <p className="tag tag-warn">
              Parece una escena generada (no parece una grabación real)
            </p>
          ) : null}
          {vision.notes?.length ? (
            <ul className="notes">
              {vision.notes.map((note, index) => (
                <li key={`vn-${index}`}>{sanitizeNote(note)}</li>
              ))}
            </ul>
          ) : null}
        </article>

        <article className="evidence-card">
          <header>
            <h3>Señales de audio</h3>
            <span className="backend">{displayModelName(audio.backend)}</span>
          </header>
          <div className="metrics">
            <Metric label="Audio sintético" value={formatScore(audio.s_aud)} />
            <Metric
              label="Sincronía labial"
              value={formatScore(audio.lip_sync_score)}
            />
            <Metric
              label="Calidad de audio"
              value={formatScore(audio.audio_quality)}
            />
            <Metric
              label="Anomalías detectadas"
              value={String(audio.anomalies?.length ?? 0)}
            />
          </div>
          <div className="inline-row">
            <span className="tag">
              Voz detectada:{" "}
              {audio.speech_detected === null ||
              audio.speech_detected === undefined
                ? "sin dato"
                : audio.speech_detected
                  ? "sí"
                  : "no"}
            </span>
            {audio.lip_sync_backend ? (
              <span className="tag">
                Sincronía: {displayModelName(audio.lip_sync_backend)}
              </span>
            ) : null}
          </div>
          {audioModels ? (
            <p className="muted small">Modelos: {audioModels}</p>
          ) : null}
          {audio.notes?.length ? (
            <ul className="notes">
              {audio.notes.map((note, index) => (
                <li key={`an-${index}`}>{sanitizeNote(note)}</li>
              ))}
            </ul>
          ) : null}
        </article>

        <article className="evidence-card evidence-wide">
          <header>
            <h3>Lo que se dice en el audio</h3>
            <span className="backend">
              {text.asr_backend
                ? displayModelName(text.asr_backend)
                : "Sin transcripción"}
            </span>
          </header>
          <div className="metrics">
            <Metric
              label="Frases a revisar"
              value={String(text.claims?.length ?? 0)}
            />
            <Metric
              label="Nombres/lugares detectados"
              value={String(text.entities?.length ?? 0)}
            />
          </div>
          {text.transcript ? (
            <p className="transcript">{text.transcript}</p>
          ) : (
            <p className="muted">
              No se pudo obtener una transcripción del audio.
            </p>
          )}
          {text.claims?.length ? (
            <>
              <h4>Frases que podrían verificarse</h4>
              <ul className="claims">
                {text.claims.map((claim, index) => (
                  <li key={`claim-${index}`}>
                    <span>{claim.text}</span>
                    <em>
                      confianza {formatScore(claim.confidence)}
                      {claim.verifiable
                        ? " · se puede comprobar"
                        : " · difícil de comprobar"}
                    </em>
                  </li>
                ))}
              </ul>
            </>
          ) : null}
          {text.notes?.length ? (
            <ul className="notes">
              {text.notes.map((note, index) => (
                <li key={`tn-${index}`}>{sanitizeNote(note)}</li>
              ))}
            </ul>
          ) : null}
        </article>

        <article className="evidence-card evidence-wide">
          <header>
            <h3>Comprobación en internet</h3>
            <span className={statusClass(external.status)}>
              {formatExternalStatus(external.status)}
            </span>
          </header>
          <p className="muted small" style={{ marginTop: 0 }}>
            Se contrastan afirmaciones del audio con fuentes abiertas (Wikipedia
            y noticias/GDELT) usando un modelo NLI local.
          </p>
          <div className="inline-row" style={{ marginBottom: 12 }}>
            <span className={verdict.tone}>{verdict.label}</span>
          </div>
          <div className="metrics">
            <Metric
              label="Frases consultadas"
              value={String(external.checked_claims ?? 0)}
            />
            <Metric
              label="Coincidencias encontradas"
              value={String(external.fact_check_hits?.length ?? 0)}
            />
            <Metric
              label="Resultado"
              value={formatExternalStatus(external.status)}
              hint="Apoyo, refutación, mixto o sin evidencia concluyente."
            />
          </div>
          {external.fact_check_hits?.length ? (
            <ul className="claims">
              {external.fact_check_hits.map((hit, index) => (
                <li key={`hit-${index}`}>
                  <span>
                    <strong>{hit.rating ?? "evidencia"}</strong> ·{" "}
                    {hit.publisher ?? "fuente"}
                  </span>
                  <em>{hit.claim_text ?? ""}</em>
                  {hit.url ? (
                    <a href={hit.url} target="_blank" rel="noreferrer">
                      {hit.claim_reviewed ?? hit.url}
                    </a>
                  ) : (
                    <em>{hit.claim_reviewed ?? hit.claim_text}</em>
                  )}
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted small">
              No se encontraron verificaciones externas para estas frases.
            </p>
          )}
          {external.notes?.length ? (
            <ul className="notes">
              {external.notes.map((note, index) => (
                <li key={`en-${index}`}>{sanitizeNote(note)}</li>
              ))}
            </ul>
          ) : null}
        </article>
      </section>

      <section className="panel-block">
        <div className="panel-block-head">
          <h3>Detalle técnico (JSON)</h3>
          <div className="inline-row">
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => setJsonOpen((v) => !v)}
            >
              {jsonOpen ? "Ocultar detalle técnico" : "Ver detalle técnico"}
            </button>
            <a
              className="btn btn-ghost"
              href={api.downloadUrl(dossier.id)}
              target="_blank"
              rel="noreferrer"
            >
              Descargar informe (JSON)
            </a>
          </div>
        </div>
        {jsonOpen ? (
          <pre className="json-view">
            {sanitizeNote(JSON.stringify(dossier, null, 2))}
          </pre>
        ) : null}
      </section>
    </article>
  );
}
