import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { api } from "./api";
import type {
  Dossier,
  DossierSummary,
  Health,
  Hybridization,
  RequestedMode,
  VideoItem,
} from "./types";

const RULES = ["R0", "R1a", "R1b", "R2", "R3", "R4", "R5", "R6", "R7"];

const MODE_LABEL: Record<RequestedMode, string> = {
  "as-is": "As-Is",
  "to-be": "To-Be",
  both: "Comparativa",
};

function formatScore(value?: number | null): string {
  return typeof value === "number" ? value.toFixed(3) : "n/d";
}

function formatPct(value?: number | null): string {
  return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "n/d";
}

function formatBytes(value: number): string {
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  if (value < 1024 * 1024 * 1024) return `${(value / (1024 * 1024)).toFixed(1)} MB`;
  return `${(value / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatDate(value?: string | null): string {
  if (!value) return "n/d";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("es");
}

function formatDuration(value?: number | null): string {
  if (typeof value !== "number") return "n/d";
  const minutes = Math.floor(value / 60);
  const seconds = Math.round(value % 60);
  return minutes > 0 ? `${minutes} min ${seconds} s` : `${seconds} s`;
}

function humanizeFlag(name: string): string {
  return name.replaceAll("_", " ");
}

function hybridizationClass(value?: Hybridization | null): string {
  return `hib hib-${value ?? "none"}`;
}

function Metric({
  label,
  value,
  hint,
}: {
  label: string;
  value: string;
  hint?: string;
}) {
  return (
    <div className="metric">
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value}</strong>
      {hint ? <span className="metric-hint">{hint}</span> : null}
    </div>
  );
}

function RuleTrack({ ruleId }: { ruleId: string }) {
  if (!ruleId || ruleId === "As-Is") {
    return (
      <p className="muted">
        As-Is no activa la dimension de hibridacion: no aplica una regla R0-R7.
      </p>
    );
  }
  return (
    <div className="rule-track" aria-label="Regla de fusion activada">
      {RULES.map((rule) => (
        <span
          key={rule}
          className={
            rule.toLowerCase() === ruleId.toLowerCase()
              ? "rule-chip rule-active"
              : "rule-chip"
          }
        >
          {rule}
        </span>
      ))}
    </div>
  );
}

function EmptyState() {
  return (
    <section className="empty">
      <h2>Selecciona un video para comenzar</h2>
      <p>
        Sube un archivo o elige un video disponible en el servidor. Luego ejecuta
        el analisis en <strong>As-Is</strong>, <strong>To-Be</strong> o la
        comparativa de ambos modos.
      </p>
      <div className="empty-grid">
        <div>
          <h3>As-Is</h3>
          <p>Matriz tradicional de First Draft: mapeo directo de evidencia.</p>
        </div>
        <div>
          <h3>To-Be</h3>
          <p>
            Hibridacion tecnologica con reglas R0-R7 y restricciones de
            compatibilidad taxonomica.
          </p>
        </div>
        <div>
          <h3>Expediente JSON</h3>
          <p>
            Evidencia de cada agente, configuracion, regla activada y descarga
            auditable.
          </p>
        </div>
      </div>
    </section>
  );
}

function VisionPanel({ dossier }: { dossier: Dossier }) {
  const vision = dossier.evidence.vision;
  return (
    <article className="evidence-card">
      <header>
        <h3>Vision forense</h3>
        <span className="backend">{vision.backend ?? "n/d"}</span>
      </header>
      <div className="metrics">
        <Metric label="S_man" value={formatScore(vision.s_man)} hint="Manipulacion facial" />
        <Metric label="S_gen" value={formatScore(vision.s_gen)} hint="Generacion global" />
        <Metric label="Cobertura facial" value={formatPct(vision.face_coverage)} />
        <Metric label="Fotogramas" value={String(vision.frames_analyzed ?? 0)} />
      </div>
      <div className="inline-row">
        <span className="tag">
          Escena real: {vision.real_scene === null || vision.real_scene === undefined
            ? "n/d"
            : vision.real_scene
              ? "si"
              : "no"}
        </span>
        {vision.scene_is_static_generated ? (
          <span className="tag tag-warn">Escena estatica generada</span>
        ) : null}
        {vision.alert_regions?.length ? (
          <span className="tag">{vision.alert_regions.length} regiones de alerta</span>
        ) : null}
      </div>
      {vision.model_manip || vision.model_gen ? (
        <p className="muted small">
          Modelos: {[vision.model_manip, vision.model_gen].filter(Boolean).join(" / ")}
        </p>
      ) : null}
      {vision.notes?.length ? (
        <ul className="notes">
          {vision.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
    </article>
  );
}

function AudioPanel({ dossier }: { dossier: Dossier }) {
  const audio = dossier.evidence.audio;
  return (
    <article className="evidence-card">
      <header>
        <h3>Audio y sincronia</h3>
        <span className="backend">{audio.backend ?? "n/d"}</span>
      </header>
      <div className="metrics">
        <Metric label="S_aud" value={formatScore(audio.s_aud)} hint="Voz sintetica" />
        <Metric label="Lip-sync" value={formatScore(audio.lip_sync_score)} />
        <Metric label="Calidad audio" value={formatPct(audio.audio_quality)} />
        <Metric
          label="Habla"
          value={audio.speech_detected === null || audio.speech_detected === undefined
            ? "n/d"
            : audio.speech_detected
              ? "detectada"
              : "no"}
        />
      </div>
      {audio.model_synth ? (
        <p className="muted small">Modelo: {audio.model_synth}</p>
      ) : null}
      {audio.anomalies?.length ? (
        <ul className="notes">
          {audio.anomalies.slice(0, 6).map((item, index) => (
            <li key={`${item.reason}-${index}`}>
              {item.reason}: {item.start.toFixed(2)}s-{item.end.toFixed(2)}s
              (severidad {formatScore(item.severity)})
            </li>
          ))}
        </ul>
      ) : null}
      {audio.notes?.length ? (
        <ul className="notes">
          {audio.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
    </article>
  );
}

function TextPanel({ dossier }: { dossier: Dossier }) {
  const text = dossier.evidence.text;
  const flags = Object.entries(text.flags ?? {}).filter(([, value]) => value);
  return (
    <article className="evidence-card evidence-wide">
      <header>
        <h3>Transcripcion y PLN</h3>
        <span className="backend">{text.asr_backend ?? "sin ASR"}</span>
      </header>
      <div className="metrics">
        <Metric label="Idioma" value={text.language ?? "n/d"} />
        <Metric label="Encuadre" value={text.framing ?? "n/d"} />
        <Metric label="Afirmaciones" value={String(text.claims?.length ?? 0)} />
        <Metric label="Entidades" value={String(text.entities?.length ?? 0)} />
      </div>
      {flags.length ? (
        <div className="inline-row">
          {flags.map(([name]) => (
            <span className="tag tag-warn" key={name}>
              {humanizeFlag(name)}
            </span>
          ))}
        </div>
      ) : null}
      {text.transcript ? (
        <blockquote className="transcript">{text.transcript}</blockquote>
      ) : (
        <p className="muted">Sin transcripcion disponible.</p>
      )}
      {text.claims?.length ? (
        <div>
          <h4>Afirmaciones extraidas</h4>
          <ul className="claims">
            {text.claims.slice(0, 10).map((claim, index) => (
              <li key={`${claim.text}-${index}`}>
                <span>{claim.text}</span>
                <em>
                  confianza {formatScore(claim.confidence)}
                  {claim.verifiable ? " · verificable" : " · no verificable"}
                </em>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      {text.notes?.length ? (
        <ul className="notes">
          {text.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
    </article>
  );
}

function ExternalPanel({ dossier }: { dossier: Dossier }) {
  const external = dossier.evidence.external;
  return (
    <article className="evidence-card">
      <header>
        <h3>Contraste externo</h3>
        <span className="backend">{external.status ?? "n/d"}</span>
      </header>
      <div className="metrics">
        <Metric label="Afirmaciones" value={String(external.checked_claims ?? 0)} />
        <Metric label="Coincidencias" value={String(external.fact_check_hits?.length ?? 0)} />
        <Metric label="Deshabilitado" value={external.disabled ? "si" : "no"} />
        <Metric label="Errores" value={String(external.errors?.length ?? 0)} />
      </div>
      {external.fact_check_hits?.length ? (
        <ul className="notes">
          {external.fact_check_hits.slice(0, 8).map((hit, index) => (
            <li key={`${hit.url ?? hit.claim_text}-${index}`}>
              {hit.url ? (
                <a href={hit.url} target="_blank" rel="noreferrer">
                  {hit.publisher ?? "fuente"}: {hit.rating ?? "sin rating"}
                </a>
              ) : (
                `${hit.publisher ?? "fuente"}: ${hit.rating ?? "sin rating"}`
              )}
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted small">Sin coincidencias externas concluyentes.</p>
      )}
      {external.notes?.length ? (
        <ul className="notes">
          {external.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
    </article>
  );
}

function DossierView({ dossier }: { dossier: Dossier }) {
  const hybridization = dossier.hybridization ?? null;
  const agentStatus = Object.entries(dossier.agent_status ?? {});
  const [jsonOpen, setJsonOpen] = useState(false);

  return (
    <div className="dossier">
      <div className="summary-head">
        <div>
          <p className="eyebrow">{dossier.mode} · {dossier.rule_id}</p>
          <h2>{dossier.category_label}</h2>
          <p className="muted">{dossier.video.filename}</p>
        </div>
        <div className="summary-badges">
          <span className={hybridizationClass(hybridization)}>
            {hybridization ?? "sin hibridacion"}
          </span>
          {dossier.requires_human_review ? (
            <span className="tag tag-warn">Requiere revision humana</span>
          ) : (
            <span className="tag tag-ok">Sin revision obligatoria</span>
          )}
        </div>
      </div>

      <section className="cards">
        <Metric label="Categoria First Draft" value={dossier.category} />
        <Metric label="Regla activada" value={dossier.rule_id} />
        <Metric
          label="Confianza"
          value={formatPct(dossier.confidence)}
          hint={dossier.confidence_level ?? undefined}
        />
        <Metric label="Estado externo" value={dossier.external_fact_status ?? "n/d"} />
      </section>

      <section className="panel-block">
        <div className="panel-block-head">
          <h3>Regla de fusion R0-R7</h3>
          <span className="muted small">To-Be</span>
        </div>
        <RuleTrack ruleId={dossier.rule_id} />
        {dossier.rule_explanation ? (
          <p className="explanation">{dossier.rule_explanation}</p>
        ) : null}
        {dossier.rule_evidence_tags?.length ? (
          <div className="inline-row">
            {dossier.rule_evidence_tags.map((tag) => (
              <span className="tag" key={tag}>
                {humanizeFlag(tag)}
              </span>
            ))}
          </div>
        ) : null}
      </section>

      <section className="panel-block">
        <h3>Justificacion taxonomica</h3>
        {dossier.category_definition ? (
          <p className="muted">{dossier.category_definition}</p>
        ) : null}
        {dossier.category_rationale ? (
          <p className="explanation">{dossier.category_rationale}</p>
        ) : null}
        {dossier.compatibility_notes?.length ? (
          <ul className="notes">
            {dossier.compatibility_notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        ) : null}
      </section>

      <section className="evidence-grid">
        <VisionPanel dossier={dossier} />
        <AudioPanel dossier={dossier} />
        <ExternalPanel dossier={dossier} />
        <TextPanel dossier={dossier} />
      </section>

      <section className="panel-block">
        <div className="panel-block-head">
          <h3>Estado de agentes</h3>
        </div>
        <div className="inline-row">
          {agentStatus.length ? (
            agentStatus.map(([name, status]) => (
              <span className={`tag agent-${status}`} key={name}>
                {name}: {status}
              </span>
            ))
          ) : (
            <span className="muted">Sin datos de agentes.</span>
          )}
        </div>
        {dossier.warnings?.length ? (
          <>
            <h4>Advertencias</h4>
            <ul className="notes warning-list">
              {dossier.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          </>
        ) : null}
        {dossier.limitations?.length ? (
          <>
            <h4>Limitaciones</h4>
            <ul className="notes">
              {dossier.limitations.map((limitation) => (
                <li key={limitation}>{limitation}</li>
              ))}
            </ul>
          </>
        ) : null}
      </section>

      <section className="panel-block">
        <div className="panel-block-head">
          <h3>Expediente JSON</h3>
          <div className="inline-row">
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => setJsonOpen((value) => !value)}
            >
              {jsonOpen ? "Ocultar JSON" : "Ver JSON"}
            </button>
            <a className="btn" href={api.downloadUrl(dossier.id)} download>
              Descargar JSON
            </a>
          </div>
        </div>
        <div className="meta-grid">
          <Metric label="ID" value={dossier.id} />
          <Metric label="SHA-256" value={dossier.video.sha256.slice(0, 16)} hint={dossier.video.sha256} />
          <Metric label="Duracion" value={formatDuration(dossier.video.duration_seconds)} />
          <Metric label="Resolucion" value={dossier.video.resolution ?? "n/d"} />
          <Metric label="Generado" value={formatDate(dossier.generated_at)} />
          <Metric
            label="Tiempo total"
            value={`${Math.round(dossier.timings?.total_ms ?? 0)} ms`}
          />
        </div>
        {jsonOpen ? (
          <pre className="json-view">{JSON.stringify(dossier, null, 2)}</pre>
        ) : null}
      </section>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [history, setHistory] = useState<DossierSummary[]>([]);
  const [selectedVideo, setSelectedVideo] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<RequestedMode>("both");
  const [results, setResults] = useState<Dossier[]>([]);
  const [active, setActive] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const payload = await api.health();
      setHealth(payload);
      setHealthError(false);
    } catch {
      setHealth(null);
      setHealthError(true);
    }
  }, []);

  const refreshVideos = useCallback(async () => {
    try {
      setVideos(await api.videos());
    } catch {
      setVideos([]);
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await api.dossiers());
    } catch {
      setHistory([]);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshVideos();
    void refreshHistory();
  }, [refreshHealth, refreshVideos, refreshHistory]);

  const onFileChange = (next: File | null) => {
    setFile(next);
    if (next) {
      setSelectedVideo("");
    }
  };

  const runAnalysis = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    if (!file && !selectedVideo) {
      setError("Selecciona un video existente o sube un archivo.");
      return;
    }
    setLoading(true);
    try {
      const response = file
        ? await api.analyzeFile(file, mode)
        : await api.analyzePath(selectedVideo, mode);
      setResults(response.dossiers);
      setActive(0);
      await refreshHistory();
      await refreshHealth();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  };

  const loadDossier = async (id: string) => {
    setError(null);
    setLoading(true);
    try {
      const dossier = await api.dossier(id);
      setResults([dossier]);
      setActive(0);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  };

  const resetSource = () => {
    setFile(null);
    setSelectedVideo("");
    if (fileInput.current) fileInput.current.value = "";
  };

  const activeDossier = results[active] ?? results[0] ?? null;
  const online = Boolean(health) && !healthError;
  const gpu = health?.resolved_device === "cuda";

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">FD</span>
          <div>
            <h1>Desinformacion audiovisual</h1>
            <p>Matriz First Draft · As-Is vs To-Be</p>
          </div>
        </div>
        <div className="status">
          <span className={online ? "dot dot-ok" : "dot dot-bad"} />
          <span>
            {online
              ? `API conectada · ${health?.resolved_device}${gpu ? " (GPU)" : ""}`
              : "API no disponible"}
          </span>
          {health ? <span className="muted small">v{health.version}</span> : null}
          <button type="button" className="btn btn-ghost" onClick={() => void refreshHealth()}>
            Reintentar
          </button>
        </div>
      </header>

      <main className="layout">
        <aside className="sidebar">
          <form className="panel controls" onSubmit={runAnalysis}>
            <h2>Analizar video</h2>

            <label className="field">
              <span>Video del servidor</span>
              <select
                value={selectedVideo}
                onChange={(event) => {
                  setSelectedVideo(event.target.value);
                  if (event.target.value) {
                    onFileChange(null);
                    if (fileInput.current) fileInput.current.value = "";
                  }
                }}
              >
                <option value="">— Selecciona un video —</option>
                {videos.map((video) => (
                  <option value={video.path} key={video.path}>
                    {video.path} ({formatBytes(video.size_bytes)})
                  </option>
                ))}
              </select>
            </label>

            <button type="button" className="btn btn-ghost" onClick={() => void refreshVideos()}>
              Actualizar lista
            </button>

            <label className="field">
              <span>O sube un archivo</span>
              <input
                ref={fileInput}
                type="file"
                accept="video/*"
                onChange={(event) => onFileChange(event.target.files?.[0] ?? null)}
              />
            </label>
            {file ? (
              <p className="muted small">
                {file.name} · {formatBytes(file.size)}
              </p>
            ) : null}

            <fieldset className="field">
              <legend>Modo</legend>
              <div className="segmented">
                {(Object.keys(MODE_LABEL) as RequestedMode[]).map((item) => (
                  <button
                    type="button"
                    key={item}
                    className={mode === item ? "segment segment-active" : "segment"}
                    onClick={() => setMode(item)}
                  >
                    {MODE_LABEL[item]}
                  </button>
                ))}
              </div>
            </fieldset>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || (!file && !selectedVideo)}
            >
              {loading ? "Analizando…" : "Ejecutar analisis"}
            </button>
            <button type="button" className="btn btn-ghost" onClick={resetSource}>
              Limpiar seleccion
            </button>

            {error ? <p className="alert">{error}</p> : null}
            {loading ? (
              <p className="muted small">
                El analisis puede tardar varios minutos segun el video y el
                hardware.
              </p>
            ) : null}
          </form>

          <section className="panel history">
            <div className="panel-block-head">
              <h2>Historial</h2>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => void refreshHistory()}
              >
                Actualizar
              </button>
            </div>
            {history.length ? (
              <ul className="history-list">
                {history.map((item) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      className="history-item"
                      onClick={() => void loadDossier(item.id)}
                    >
                      <strong>{item.filename}</strong>
                      <span>
                        {item.mode} · {item.rule_id} · {item.category_label}
                      </span>
                      <span className="muted small">
                        {formatPct(item.confidence)} · {formatDate(item.generated_at)}
                        {item.requires_human_review ? " · revisar" : ""}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="muted small">Aun no hay expedientes persistidos.</p>
            )}
          </section>
        </aside>

        <section className="workspace">
          {loading ? (
            <div className="loading-bar">
              <span />
            </div>
          ) : null}

          {activeDossier ? (
            <>
              {results.length > 1 ? (
                <div className="tabs" role="tablist">
                  {results.map((item, index) => (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={index === active}
                      key={`${item.id}-${item.mode}`}
                      className={index === active ? "tab tab-active" : "tab"}
                      onClick={() => setActive(index)}
                    >
                      {item.mode}
                      <span className={hybridizationClass(item.hybridization)}>
                        {item.hybridization ?? "sin regla"}
                      </span>
                    </button>
                  ))}
                </div>
              ) : null}
              <DossierView dossier={activeDossier} key={activeDossier.id} />
            </>
          ) : (
            <EmptyState />
          )}
        </section>
      </main>

      <footer className="footer">
        <span>
          Persistencia JSON auditable · umbrales desde <code>.env</code>
        </span>
        {health ? (
          <span className="muted small">
            {health.models_configured
              ? "Modelos forenses configurados"
              : "Linea base heuristica (modelos no configurados)"}{" "}
            · {health.dossier_count} expedientes
          </span>
        ) : null}
      </footer>
    </div>
  );
}
