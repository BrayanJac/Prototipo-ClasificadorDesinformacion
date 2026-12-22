import type { Dossier } from "../types";
import { modeLabelForDossier } from "../utils/labels";
import { ComparisonView } from "./ComparisonView";
import { DossierDetail } from "./DossierDetail";

type ResultsViewProps = {
  results: Dossier[];
  active: number;
  activeDossier: Dossier | null;
  error: string | null;
  onActiveChange: (index: number) => void;
  onClear: () => void;
};

export function ResultsView({
  results,
  active,
  activeDossier,
  error,
  onActiveChange,
  onClear,
}: ResultsViewProps) {
  return (
    <>
      <div className="flex flex-col gap-gutter-lg">
        <div className="flex flex-wrap items-center justify-between gap-gutter-md">
          <div className="flex items-center gap-gutter-sm">
            {results.length > 1 ? (
              <div className="inline-flex items-center gap-gutter-xs bg-light-surface-container-low border border-light-outline-variant rounded p-gutter-xs">
                <button
                  type="button"
                  title="Comparar los resultados de ambos modos de revisión"
                  onClick={() => onActiveChange(0)}
                  className={`px-gutter-md py-gutter-sm rounded-sm font-label text-label-sm cursor-pointer transition-colors ${active === 0 ? "bg-light-surface-container-lowest border border-light-primary text-light-primary" : "text-light-on-surface-variant hover:text-light-on-surface"}`}
                >
                  Comparar ambas
                </button>
                {results.map((d, i) => (
                  <button
                    key={d.id}
                    type="button"
                    title={`Ver resultados de la revisión: ${modeLabelForDossier(d.mode)}`}
                    onClick={() => onActiveChange(i + 1)}
                    className={`px-gutter-md py-gutter-sm rounded-sm font-label text-label-sm cursor-pointer transition-colors ${active === i + 1 ? "bg-light-surface-container-lowest border border-light-primary text-light-primary" : "text-light-on-surface-variant hover:text-light-on-surface"}`}
                  >
                    {modeLabelForDossier(d.mode)}
                  </button>
                ))}
              </div>
            ) : null}
          </div>
          <button
            type="button"
            title="Limpiar los resultados de esta revisión"
            onClick={onClear}
            className="inline-flex items-center gap-gutter-xs px-gutter-md py-gutter-xs rounded bg-light-surface-container-lowest border border-light-outline-variant text-light-on-surface-variant hover:text-light-on-surface hover:bg-light-surface-container-low font-label text-label-sm transition-colors duration-state-change cursor-pointer"
          >
            <span
              className="material-symbols-outlined text-body-sm"
              aria-hidden="true"
            >
              close
            </span>
            <span>Limpiar resultado</span>
          </button>
        </div>

        {results.length > 1 && active === 0 ? (
          <ComparisonView dossiers={results} />
        ) : activeDossier ? (
          <DossierDetail dossier={activeDossier} />
        ) : null}
      </div>

      {error ? (
        <p
          className="font-body text-body-sm text-light-error bg-light-error-container border border-light-error/20 rounded-sm px-gutter-md py-gutter-sm"
          role="alert"
        >
          {error}
        </p>
      ) : null}
    </>
  );
}
