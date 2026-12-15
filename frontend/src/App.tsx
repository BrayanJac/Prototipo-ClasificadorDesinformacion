import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { api } from "./api";
import type {
  Dossier,
  DossierSummary,
  Health,
  RequestedMode,
  VideoItem,
} from "./types";
import {
  formatBytes,
  formatDate,
  hybridizationLabel,
  MODE_LABEL,
} from "./utils";
import { DossierView } from "./components/DossierView";
import { LoadingReview } from "./components/LoadingReview";

function RefreshIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M20 12a8 8 0 1 1-2.34-5.66"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
      <path
        d="M20 4v6h-6"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function ConnectionStatus({
  online,
  gpu,
  health,
  loading,
  onRefresh,
}: Readonly<{
  online: boolean;
  gpu: boolean;
  health: Health | null;
  loading: boolean;
  onRefresh: () => void;
}>) {
  return (
    <div className="status">
      <span className={online ? "dot dot-ok" : "dot dot-bad"} />
      <span>
        {online
          ? `Conectado${gpu ? " · con GPU" : ""}`
          : "Sin conexión con el servidor"}
      </span>
      {health ? <span className="muted small">v{health.version}</span> : null}
      <button
        type="button"
        className="btn btn-ghost"
        onClick={onRefresh}
        disabled={loading}
      >
        Reintentar
      </button>
    </div>
  );
}

function HistoryPanel({
  history,
  showHistory,
  loading,
  onToggle,
  onLoad,
}: Readonly<{
  history: DossierSummary[];
  showHistory: boolean;
  loading: boolean;
  onToggle: () => void;
  onLoad: (id: string) => void;
}>) {
  return (
    <div className="panel history">
      <div className="panel-block-head">
        <h2>Revisiones anteriores</h2>
        <button
          type="button"
          className="btn btn-ghost"
          disabled={loading}
          onClick={onToggle}
        >
          {showHistory ? "Ocultar historial" : "Ver historial"}
        </button>
      </div>
      {showHistory ? (
        history.length === 0 ? (
          <p className="muted small">Todavía no hay revisiones guardadas.</p>
        ) : (
          <ul className="history-list">
            {history.map((item) => (
              <li key={item.id}>
                <button
                  type="button"
                  className="history-item"
                  disabled={loading}
                  onClick={() => onLoad(item.id)}
                >
                  <strong>{item.filename}</strong>
                  <span>
                    {item.mode === "As-Is" ? "Matriz normal" : "Matriz ampliada"} ?{" "}
                    {item.category_label}
                  </span>
                  <span>
                    {formatDate(item.generated_at)} ?{" "}
                    {hybridizationLabel(item.hybridization)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )
      ) : (
        <p className="muted small">
          El historial está oculto para mantener la pantalla limpia.
        </p>
      )}
    </div>
  );
}

function Workspace({
  loading,
  results,
  active,
  activeDossier,
  onSelect,
  onClear,
}: Readonly<{
  loading: boolean;
  results: Dossier[];
  active: number;
  activeDossier: Dossier | null;
  onSelect: (index: number) => void;
  onClear: () => void;
}>) {
  return (
    <section className="workspace">
      {loading ? <LoadingReview /> : null}
      {!loading && results.length > 1 ? (
        <div className="tabs" role="tablist" aria-label="Resultados">
          {results.map((dossier, index) => (
            <button
              key={dossier.id}
              type="button"
              role="tab"
              aria-selected={index === active}
              className={index === active ? "tab tab-active" : "tab"}
              onClick={() => onSelect(index)}
            >
              {dossier.mode === "As-Is" ? "Matriz normal" : "Matriz ampliada"}
              <span className="muted small">
                {hybridizationLabel(dossier.hybridization)}
              </span>
            </button>
          ))}
        </div>
      ) : null}
      {!loading && activeDossier ? (
        <>
          <div className="workspace-actions">
            <button type="button" className="btn btn-ghost" onClick={onClear}>
              Limpiar resultado
            </button>
          </div>
          <DossierView dossier={activeDossier} />
        </>
      ) : null}
            {!loading && !activeDossier ? (
        <div className="empty">
          <p className="eyebrow">Análisis de desinformación audiovisual</p>
          <h2>Revisa un video con la matriz de desinformación</h2>
          <p>
            Sube un archivo o selecciona uno disponible. El sistema analiza el
            contenido y genera un expediente con señales, confianza y una
            conclusión clara.
          </p>
          <div className="empty-grid">
            <div>
              <h3>Matriz normal</h3>
              <p>
                Evalúa el video con criterios clásicos de desinformación
                (manipulación, contexto engañoso, suplantación, entre otros).
              </p>
            </div>
            <div>
              <h3>Matriz ampliada</h3>
              <p>
                Incorpora hibridación tecnológica para identificar cómo
                intervino la IA en el contenido.
              </p>
            </div>
            <div>
              <h3>Tipos de contenido (IA)</h3>
              <p>
                <strong>Orgánico:</strong> sin intervención de IA.{" "}
                <strong>Aumentado:</strong> contenido real editado o mejorado con IA.{" "}
                <strong>Sintético:</strong> contenido generado principalmente por IA.
              </p>
            </div>
          </div>
        </div>      ) : null}
    </section>
  );
}

function AppFooter({ health }: Readonly<{ health: Health | null }>) {
  return (
    <footer className="footer">
      <span>Los resultados se guardan para poder revisarlos después.</span>
      <span>
        {health
          ? health.models_configured
            ? "Modelos de análisis activos"
            : "Análisis básico (modelos avanzados no configurados)"
          : "?"}
      </span>
    </footer>
  );
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [selectedVideo, setSelectedVideo] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<RequestedMode>("both");
  const [loading, setLoading] = useState(false);
  const [loadingVideos, setLoadingVideos] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<Dossier[]>([]);
  const [active, setActive] = useState(0);
  const [history, setHistory] = useState<DossierSummary[]>([]);
  const [showHistory, setShowHistory] = useState(false);
  const fileInput = useRef<HTMLInputElement | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await api.health());
      setHealthError(null);
    } catch (error_) {
      setHealth(null);
      setHealthError(error_ instanceof Error ? error_.message : String(error_));
    }
  }, []);

  const refreshVideos = useCallback(async () => {
    setLoadingVideos(true);
    try {
      setVideos(await api.videos());
    } catch {
      setVideos([]);
    } finally {
      setLoadingVideos(false);
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await api.dossiers(20));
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
    if (next) setSelectedVideo("");
  };

  const clearReview = () => {
    if (loading) return;
    setResults([]);
    setActive(0);
    setError(null);
  };

  const runAnalysis = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (loading) return;
    setError(null);
    setResults([]);
    setActive(0);

    if (!file && !selectedVideo) {
      setError("Elige un video disponible o sube un archivo.");
      return;
    }

    setLoading(true);
    try {
      const response = file
        ? await api.analyzeFile(file, mode)
        : await api.analyzePath(selectedVideo, mode);
      setResults(response.dossiers);
      setActive(0);
      await Promise.all([refreshHistory(), refreshVideos()]);
    } catch (error_) {
      setError(error_ instanceof Error ? error_.message : String(error_));
    } finally {
      setLoading(false);
    }
  };

  const resetSource = () => {
    if (loading) return;
    setFile(null);
    setSelectedVideo("");
    if (fileInput.current) fileInput.current.value = "";
  };

  const loadHistoryDossier = async (id: string) => {
    if (loading) return;
    try {
      setError(null);
      const dossier = await api.dossier(id);
      setResults([dossier]);
      setActive(0);
    } catch (error_) {
      setError(error_ instanceof Error ? error_.message : String(error_));
    }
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
            <h1>Revisor de videos</h1>
            <p>Comprueba señales de manipulación y desinformación</p>
          </div>
        </div>
        <ConnectionStatus
          online={online}
          gpu={gpu}
          health={health}
          loading={loading}
          onRefresh={() => void refreshHealth()}
        />
      </header>

      <main className="layout">
        <aside className="sidebar">
          <form className="panel controls" onSubmit={runAnalysis}>
            <div className="panel-block-head">
              <h2>Revisar un video</h2>
              <button
                type="button"
                className="icon-btn"
                onClick={() => void refreshVideos()}
                disabled={loading || loadingVideos}
                aria-label="Actualizar lista de videos"
                title="Actualizar lista"
              >
                <RefreshIcon />
              </button>
            </div>

            <label className="field">
              <span>Video disponible</span>
              <select
                value={selectedVideo}
                disabled={loading}
                onChange={(event) => {
                  setSelectedVideo(event.target.value);
                  if (event.target.value) {
                    onFileChange(null);
                    if (fileInput.current) fileInput.current.value = "";
                  }
                }}
              >
                <option value="">? Elige un video ?</option>
                {videos.map((video) => (
                  <option key={video.path} value={video.path}>
                    {video.name} ({formatBytes(video.size_bytes)})
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>O sube tu archivo</span>
              <input
                ref={fileInput}
                type="file"
                accept="video/*,.mp4,.mkv,.avi,.mov,.webm,.m4v"
                disabled={loading}
                onChange={(event) =>
                  onFileChange(event.target.files?.[0] ?? null)
                }
              />
            </label>

            <fieldset className="field">
              <legend>Tipo de revisión</legend>
              <div
                className="segmented"
                role="radiogroup"
                aria-label="Tipo de revisión"
              >
                {(Object.keys(MODE_LABEL) as RequestedMode[]).map((option) => (
                  <button
                    key={option}
                    type="button"
                    role="radio"
                    aria-checked={mode === option}
                    disabled={loading}
                    className={
                      mode === option ? "segment segment-active" : "segment"
                    }
                    onClick={() => setMode(option)}
                  >
                    {MODE_LABEL[option]}
                  </button>
                ))}
              </div>
            </fieldset>

            {error ? (
              <p className="alert" role="alert">
                {error}
              </p>
            ) : null}

            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading}
            >
              {loading ? "Revisando..." : "Revisar video"}
            </button>

            <button
              type="button"
              className="btn btn-ghost"
              onClick={resetSource}
              disabled={loading}
            >
              Limpiar selección
            </button>

            {loading ? (
              <p className="muted small">
                El análisis está en curso. Espera a que termine para iniciar
                otro.
              </p>
            ) : (
              <p className="muted small">
                Puede tardar unos minutos según el tamaño del video y el equipo.
              </p>
            )}
          </form>

          <HistoryPanel
            history={history}
            showHistory={showHistory}
            loading={loading}
            onToggle={() => {
              const next = !showHistory;
              setShowHistory(next);
              if (next) void refreshHistory();
            }}
            onLoad={(id) => void loadHistoryDossier(id)}
          />
        </aside>

        <Workspace
          loading={loading}
          results={results}
          active={active}
          activeDossier={activeDossier}
          onSelect={setActive}
          onClear={clearReview}
        />
      </main>
      <AppFooter health={health} />
    </div>
  );
}
