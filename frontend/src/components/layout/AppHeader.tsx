import type { Health } from "../../types";
import logo from "../../assets/LogoDesinfo.png";

type AppHeaderProps = {
  health: Health | null;
  online: boolean;
  gpu: boolean;
  historyCount: number;
  hasResults: boolean;
  loading: boolean;
  onRefreshHealth: () => void;
  onToggleHistory: () => void;
  onClearReview: () => void;
};

export function AppHeader({
  health,
  online,
  gpu,
  historyCount,
  hasResults,
  loading,
  onRefreshHealth,
  onToggleHistory,
  onClearReview,
}: AppHeaderProps) {
  return (
    <header className="bg-light-surface-container-lowest border-b border-light-outline-variant px-page-margin py-gutter-md sticky top-0 z-20">
      <div className="max-w-6xl mx-auto flex flex-wrap items-center justify-between gap-gutter-lg">
        <div className="flex items-center gap-gutter-md">
          <div className="w-9 h-9 rounded bg-light-primary text-light-on-primary flex items-center justify-center shrink-0">
            <img
              src={logo}
              alt="Logo de DesinfoMatrix"
              className="w-full h-full rounded object-contain"
            />
          </div>
          <div className="flex flex-col">
            <h1 className="font-headline text-headline-md text-light-on-surface">
              DesinfoMatrix
            </h1>
            <p className="font-body text-body-sm text-light-on-surface-variant">
              Comprueba señales de manipulación y desinformación
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-gutter-sm">
          <div className="inline-flex items-center gap-gutter-sm px-gutter-md py-gutter-xs rounded-sm bg-light-surface-container-low border border-light-outline-variant">
            <span
              role="status"
              aria-label={
                online
                  ? gpu
                    ? "Conectado con GPU"
                    : "Conectado"
                  : "Sin conexión"
              }
              className={`inline-block w-2 h-2 rounded-full shrink-0 ${online ? "bg-success" : "bg-light-error"}`}
            />
            <button
              type="button"
              onClick={onRefreshHealth}
              title="Reintentar conexión"
              className="bg-transparent border-0 p-0 font-label text-label-md text-light-on-surface hover:text-light-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-light-primary transition-colors duration-state-change cursor-pointer"
            >
              {online ? `Conectado${gpu ? " · con GPU" : ""}` : "Sin conexión"}
            </button>
            {health ? (
              <span className="font-mono text-mono-sm text-light-on-surface-variant tabular-nums">
                v{health.version}
              </span>
            ) : null}
          </div>

          <button
            type="button"
            title="Abrir el historial de revisiones anteriores"
            onClick={onToggleHistory}
            className="inline-flex items-center justify-center gap-gutter-xs px-gutter-md h-8 rounded bg-light-surface-container-lowest text-light-on-surface border border-light-outline-variant font-label text-label-md hover:bg-light-surface-container-low focus-visible:outline focus-visible:outline-2 focus-visible:outline-light-primary transition-colors duration-state-change ease-state-change cursor-pointer"
          >
            <span
              className="material-symbols-outlined text-body-md"
              aria-hidden="true"
            >
              history
            </span>
            <span>Historial</span>
            <span className="px-gutter-xs rounded-sm bg-light-surface-container-high font-mono text-mono-sm text-light-on-surface tabular-nums">
              {historyCount}
            </span>
          </button>

          {hasResults && !loading ? (
            <button
              type="button"
              title="Iniciar una nueva revisión y limpiar los resultados actuales"
              onClick={onClearReview}
              className="inline-flex items-center justify-center gap-gutter-xs px-gutter-md h-8 rounded bg-light-primary text-light-on-primary font-label text-label-md hover:bg-light-primary-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary transition-colors duration-state-change ease-state-change cursor-pointer"
            >
              <span
                className="material-symbols-outlined text-body-md"
                aria-hidden="true"
              >
                add
              </span>
              <span>Nueva revisión</span>
            </button>
          ) : null}
        </div>
      </div>
    </header>
  );
}
