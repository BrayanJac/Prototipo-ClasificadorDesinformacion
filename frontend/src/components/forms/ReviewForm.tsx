import type { FormEvent, RefObject } from "react";
import type { RequestedMode, VideoItem } from "../../types";
import { formatBytes, MODE_LABEL } from "../../utils";

type ReviewFormProps = {
  videos: VideoItem[];
  loadingVideos: boolean;
  loading: boolean;
  selectedVideo: string;
  file: File | null;
  mode: RequestedMode;
  error: string | null;
  fileInput: RefObject<HTMLInputElement | null>;
  onSelectVideo: (path: string) => void;
  onFileChange: (file: File | null) => void;
  onRefreshVideos: () => void;
  onModeChange: (mode: RequestedMode) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  onResetSource: () => void;
};

export function ReviewForm({
  videos,
  loadingVideos,
  loading,
  selectedVideo,
  file,
  mode,
  error,
  fileInput,
  onSelectVideo,
  onFileChange,
  onRefreshVideos,
  onModeChange,
  onSubmit,
  onResetSource,
}: ReviewFormProps) {
  return (
    <>
      <section className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-xl grid grid-cols-1 lg:grid-cols-12 gap-gutter-xl items-center">
        <div className="lg:col-span-6 flex flex-col gap-gutter-md">
          <div className="flex items-center gap-gutter-sm">
            <span
              className="material-symbols-outlined text-body-lg text-light-primary"
              aria-hidden="true"
            >
              policy
            </span>
            <span className="font-label text-label-sm uppercase text-light-primary">
              Análisis de desinformación audiovisual
            </span>
          </div>

          <h2 className="font-headline text-display-md text-light-on-surface text-balance">
            Revisa un video con la matriz de desinformación
          </h2>

          <p className="font-body text-body-lg text-light-on-surface-variant text-pretty max-w-prose">
            Sube un archivo o selecciona uno disponible. El sistema analiza
            señales visuales, de audio y texto para generar un expediente con
            nivel de confianza y respaldo externo.
          </p>

          <p className="font-body text-body-sm text-light-on-surface-variant">
            Puede tardar unos minutos según el tamaño del video y el equipo.
          </p>
        </div>

        <form
          onSubmit={onSubmit}
          className="lg:col-span-6 bg-light-surface-container-low border border-light-outline-variant rounded p-gutter-lg flex flex-col gap-gutter-md"
        >
          <div className="flex items-center justify-between gap-gutter-sm pb-gutter-sm border-b border-light-outline-variant">
            <span className="font-headline text-headline-md text-light-on-surface">
              Configurar análisis
            </span>
            <button
              type="button"
              aria-label="Actualizar lista de videos"
              title="Actualizar la lista de videos disponibles"
              onClick={onRefreshVideos}
              disabled={loading || loadingVideos}
              className="inline-flex items-center justify-center w-8 h-8 rounded bg-light-surface-container-lowest text-light-on-surface border border-light-outline-variant hover:bg-light-surface-container transition-colors duration-state-change cursor-pointer disabled:opacity-50"
            >
              <span
                className="material-symbols-outlined text-body-lg"
                aria-hidden="true"
              >
                refresh
              </span>
            </button>
          </div>

          <label className="flex flex-col gap-gutter-xs">
            <span className="font-label text-label-md text-light-on-surface">
              Video disponible
            </span>
            <select
              value={selectedVideo}
              disabled={loading}
              onChange={(event) => onSelectVideo(event.target.value)}
              className="w-full rounded-sm bg-light-surface-container-lowest border border-light-outline-variant px-gutter-md py-gutter-sm font-body text-body-md text-light-on-surface focus:border-light-primary focus:ring-1 focus:ring-light-primary"
            >
              <option value="">Elige un video…</option>
              {videos.map((video) => (
                <option key={video.path} value={video.path}>
                  {video.name} ({formatBytes(video.size_bytes)})
                </option>
              ))}
            </select>
          </label>

          <div className="flex flex-col gap-gutter-xs">
            <span className="font-label text-label-md text-light-on-surface">
              O sube tu archivo
            </span>
            <label className="flex items-center justify-between gap-gutter-sm rounded-sm bg-light-surface-container-lowest border border-dashed border-light-outline-variant px-gutter-md py-gutter-md hover:border-light-primary transition-colors duration-state-change cursor-pointer">
              <span className="inline-flex items-center gap-gutter-sm text-light-on-surface-variant">
                <span
                  className="material-symbols-outlined text-body-lg text-light-primary"
                  aria-hidden="true"
                >
                  upload_file
                </span>
                <span className="font-body text-body-md text-light-on-surface">
                  {file ? file.name : "Seleccionar archivo…"}
                </span>
              </span>
              <span className="font-mono text-mono-sm text-light-on-surface-variant">
                MP4 / M4V / MOV
              </span>
              <input
                ref={fileInput}
                type="file"
                accept="video/*,.mp4,.mkv,.avi,.mov,.webm,.m4v"
                disabled={loading}
                className="sr-only"
                onChange={(event) =>
                  onFileChange(event.target.files?.[0] ?? null)
                }
              />
            </label>
          </div>

          <div className="flex flex-col gap-gutter-xs">
            <span className="font-label text-label-md text-light-on-surface">
              Tipo de revisión
            </span>
            <div
              className="grid grid-cols-3 gap-gutter-xs bg-light-surface-container-lowest p-gutter-xs rounded border border-light-outline-variant"
              role="radiogroup"
              aria-label="Tipo de revisión"
            >
              {(Object.keys(MODE_LABEL) as RequestedMode[]).map((option) => {
                const active = mode === option;
                return (
                  <button
                    key={option}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    title={`Seleccionar el modo de revisión: ${MODE_LABEL[option]}`}
                    disabled={loading}
                    onClick={() => onModeChange(option)}
                    className={`px-gutter-sm py-gutter-sm rounded-sm font-label text-label-sm text-center transition-colors duration-state-change cursor-pointer ${
                      active
                        ? "bg-light-surface-container-low border border-light-primary text-light-primary"
                        : "text-light-on-surface-variant hover:text-light-on-surface border border-transparent"
                    }`}
                  >
                    {MODE_LABEL[option]}
                  </button>
                );
              })}
            </div>
          </div>

          {error ? (
            <p
              className="font-body text-body-sm text-light-error bg-light-error-container border border-light-error/20 rounded-sm px-gutter-md py-gutter-sm"
              role="alert"
            >
              {error}
            </p>
          ) : null}

          <div className="flex flex-wrap items-center gap-gutter-sm pt-gutter-xs">
            <button
              type="submit"
              title={
                loading
                  ? "El análisis del video está en curso"
                  : "Iniciar el análisis del video seleccionado o cargado"
              }
              disabled={loading}
              className="flex-1 inline-flex items-center justify-center gap-gutter-sm px-gutter-lg py-gutter-md rounded bg-light-primary text-light-on-primary font-label text-label-lg hover:bg-light-primary-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary transition-colors duration-state-change ease-state-change cursor-pointer disabled:opacity-60"
            >
              <span
                className="material-symbols-outlined text-body-lg"
                aria-hidden="true"
              >
                play_circle
              </span>
              <span>{loading ? "Revisando..." : "Revisar video"}</span>
            </button>
            <button
              type="button"
              title="Quitar el video seleccionado o cargado"
              onClick={onResetSource}
              disabled={loading}
              className="px-gutter-lg py-gutter-md rounded bg-light-surface-container-lowest text-light-on-surface-variant border border-light-outline-variant font-label text-label-md hover:bg-light-surface-container hover:text-light-on-surface transition-colors duration-state-change cursor-pointer disabled:opacity-50"
            >
              Limpiar selección
            </button>
          </div>
        </form>
      </section>

      <section className="flex flex-col gap-gutter-md">
        <h3 className="font-label text-label-sm uppercase text-light-on-surface-variant">
          Modos de evaluación y taxonomía
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-gutter-lg items-stretch">
          <article className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-lg flex flex-col gap-gutter-sm h-full">
            <div className="flex items-center justify-between gap-gutter-sm pb-gutter-xs border-b border-light-outline-variant">
              <span className="font-label text-label-sm uppercase text-light-primary">
                Matriz normal
              </span>
              <span className="font-mono text-mono-sm text-light-on-surface-variant">
                Clásica
              </span>
            </div>
            <p className="font-body text-body-md text-light-on-surface-variant text-pretty">
              Evalúa el video con criterios clásicos de desinformación
              (manipulación, contexto engañoso y suplantación, entre otros).
            </p>
          </article>

          <article className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-lg flex flex-col gap-gutter-sm h-full">
            <div className="flex items-center justify-between gap-gutter-sm pb-gutter-xs border-b border-light-outline-variant">
              <span className="font-label text-label-sm uppercase text-light-primary">
                Matriz ampliada
              </span>
              <span className="font-mono text-mono-sm text-light-on-surface-variant">
                Con IA
              </span>
            </div>
            <p className="font-body text-body-md text-light-on-surface-variant text-pretty">
              Incorpora hibridación tecnológica para identificar cómo intervino
              la inteligencia artificial en la imagen o el audio.
            </p>
          </article>

          <article className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-lg flex flex-col gap-gutter-sm h-full">
            <div className="flex items-center justify-between gap-gutter-sm pb-gutter-xs border-b border-light-outline-variant">
              <span className="font-label text-label-sm uppercase text-light-secondary">
                Tipos de contenido (IA)
              </span>
              <span className="font-mono text-mono-sm text-light-on-surface-variant">
                3 clases
              </span>
            </div>
            <ul className="flex flex-col gap-gutter-xs font-body text-body-sm text-light-on-surface-variant">
              <li>
                <strong className="text-light-on-surface">Orgánico:</strong> sin
                intervención de IA.
              </li>
              <li>
                <strong className="text-light-on-surface">Aumentado:</strong>{" "}
                contenido real editado o mejorado con IA.
              </li>
              <li>
                <strong className="text-light-on-surface">Sintético:</strong>{" "}
                contenido generado principalmente por IA.
              </li>
            </ul>
          </article>
        </div>
      </section>
    </>
  );
}
