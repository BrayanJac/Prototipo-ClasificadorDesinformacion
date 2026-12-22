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
import { LoadingReview } from "./components/feedback/LoadingReview";
import { AppHeader } from "./components/layout/AppHeader";
import { HistoryPanel } from "./components/panels/HistoryPanel";
import type { HistoryGroup } from "./components/panels/HistoryPanel";
import { ReviewForm } from "./components/forms/ReviewForm";
import { ResultsView } from "./views/ResultsView";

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
  const [historyError, setHistoryError] = useState<string | null>(null);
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
      const pageSize = 500;
      const dossiers: DossierSummary[] = [];
      let offset = 0;
      while (true) {
        const page = await api.dossiers(pageSize, undefined, offset);
        dossiers.push(...page);
        if (page.length < pageSize) break;
        offset += page.length;
      }
      setHistory(dossiers);
      setHistoryError(null);
    } catch (error_) {
      setHistoryError(
        error_ instanceof Error ? error_.message : String(error_),
      );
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

  const onSelectVideo = (path: string) => {
    setSelectedVideo(path);
    if (path) {
      onFileChange(null);
      if (fileInput.current) fileInput.current.value = "";
    }
  };

  const onToggleHistory = () => {
    const next = !showHistory;
    setShowHistory(next);
    if (next) {
      window.scrollTo({ top: 0, behavior: "smooth" });
      void refreshHistory();
    }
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

  const loadHistoryDossier = async (entries: DossierSummary[]) => {
    if (loading || entries.length === 0) return;
    try {
      setError(null);
      const ids = entries.map((entry) => entry.id);
      const dossiers = await Promise.all(ids.map((id) => api.dossier(id)));
      dossiers.sort((a, b) => a.mode.localeCompare(b.mode));
      setResults(dossiers);
      setActive(0);
      setShowHistory(false);
    } catch (error_) {
      setError(error_ instanceof Error ? error_.message : String(error_));
    }
  };

  const deleteHistoryDossiers = async (entries: DossierSummary[]) => {
    await Promise.all(entries.map((entry) => api.deleteDossier(entry.id)));
    const deletedIds = new Set(entries.map((entry) => entry.id));
    setHistory((current) => current.filter((entry) => !deletedIds.has(entry.id)));
  };

  const activeDossier =
    active > 0
      ? (results[active - 1] ?? results[0] ?? null)
      : (results[0] ?? null);

  const historyGroups: HistoryGroup[] = Object.values(
    history.reduce<Record<string, DossierSummary[]>>((groups, item) => {
      const key = item.filename || item.sha256;
      (groups[key] ??= []).push(item);
      return groups;
    }, {}),
  )
    .map((items) => ({
      key: items[0].filename || items[0].sha256,
      filename: items[0].filename,
      generated_at: items.reduce(
        (latest, item) =>
          new Date(item.generated_at) > new Date(latest)
            ? item.generated_at
            : latest,
        items[0].generated_at,
      ),
      items: [...items].sort((a, b) => a.mode.localeCompare(b.mode)),
    }))
    .sort((a, b) => b.generated_at.localeCompare(a.generated_at));

  const online = Boolean(health) && !healthError;
  const gpu = health?.resolved_device === "cuda";

  return (
    <div className="bg-light-surface text-light-on-surface font-body min-h-screen flex flex-col">
      <AppHeader
        health={health}
        online={online}
        gpu={gpu}
        historyCount={historyGroups.length}
        hasResults={results.length > 0}
        loading={loading}
        onRefreshHealth={() => void refreshHealth()}
        onToggleHistory={onToggleHistory}
        onClearReview={clearReview}
      />

      {showHistory ? (
        <HistoryPanel
          groups={historyGroups}
          loading={loading}
          error={historyError}
          onClose={() => setShowHistory(false)}
          onLoad={(items) => void loadHistoryDossier(items)}
          onDelete={deleteHistoryDossiers}
        />
      ) : null}

      <main className="flex-1 max-w-6xl w-full mx-auto px-page-margin py-section flex flex-col gap-gutter-xl">
        {results.length === 0 && !loading ? (
          <ReviewForm
            videos={videos}
            loadingVideos={loadingVideos}
            loading={loading}
            selectedVideo={selectedVideo}
            file={file}
            mode={mode}
            error={error}
            fileInput={fileInput}
            onSelectVideo={onSelectVideo}
            onFileChange={onFileChange}
            onRefreshVideos={() => void refreshVideos()}
            onModeChange={setMode}
            onSubmit={runAnalysis}
            onResetSource={resetSource}
          />
        ) : null}

        {loading ? <LoadingReview /> : null}

        {!loading && results.length > 0 ? (
          <ResultsView
            results={results}
            active={active}
            activeDossier={activeDossier}
            error={error}
            onActiveChange={setActive}
            onClear={clearReview}
          />
        ) : null}
      </main>

      <footer className="border-t border-light-outline-variant bg-light-surface-container-lowest px-page-margin py-gutter-md">
        <div className="max-w-6xl mx-auto flex flex-wrap items-center justify-between gap-gutter-md">
          <span className="font-body text-body-sm text-light-on-surface-variant">
            Los resultados se guardan para poder revisarlos después.
          </span>
          <span className="font-mono text-mono-sm text-light-on-surface-variant">
            {health
              ? health.models_configured
                ? "Modelos de análisis activos"
                : "Análisis básico"
              : "—"}
          </span>
        </div>
      </footer>
    </div>
  );
}
