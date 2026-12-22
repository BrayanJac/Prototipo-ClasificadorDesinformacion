import { useEffect, useRef, useState } from "react";
import type { DossierSummary } from "../../types";
import { modeLabelForDossier } from "../../utils/labels";

export type HistoryGroup = {
  key: string;
  filename: string;
  generated_at: string;
  items: DossierSummary[];
};

type HistoryPanelProps = {
  groups: HistoryGroup[];
  loading: boolean;
  error: string | null;
  onClose: () => void;
  onLoad: (items: DossierSummary[]) => void;
  onDelete: (items: DossierSummary[]) => Promise<void>;
};

export function HistoryPanel({
  groups,
  loading,
  error,
  onClose,
  onLoad,
  onDelete,
}: HistoryPanelProps) {
  const [selectedForDeletion, setSelectedForDeletion] =
    useState<HistoryGroup | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (selectedForDeletion && !dialog.open) dialog.showModal();
    if (!selectedForDeletion && dialog.open) dialog.close();
  }, [selectedForDeletion]);

  const confirmDeletion = async () => {
    if (!selectedForDeletion || deleting) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      await onDelete(selectedForDeletion.items);
      setSelectedForDeletion(null);
    } catch (error_) {
      setDeleteError(
        error_ instanceof Error ? error_.message : String(error_),
      );
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="bg-light-surface-container-low border-b border-light-outline-variant px-page-margin py-gutter-md">
      <div className="max-w-6xl mx-auto flex flex-col gap-gutter-sm">
        <div className="flex items-center justify-between">
          <span className="font-label text-label-sm uppercase text-light-on-surface-variant">
            Revisiones anteriores
          </span>
          <button
            type="button"
            title="Cerrar el historial de revisiones"
            onClick={onClose}
            className="font-label text-label-sm text-light-primary hover:underline cursor-pointer bg-transparent border-0"
          >
            Cerrar
          </button>
        </div>
        {error ? (
          <p role="alert" className="m-0 font-body text-body-sm text-light-error">
            No se pudo cargar todo el historial: {error}
          </p>
        ) : null}
        {groups.length === 0 ? (
          <p className="font-body text-body-sm text-light-on-surface-variant">
            Todavía no hay revisiones guardadas.
          </p>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-gutter-sm">
            {groups.map((group) => (
              <article
                key={group.key}
                className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-md"
              >
                <div className="flex items-start gap-gutter-sm">
                  <button
                    type="button"
                    title={`Abrir la revisión de ${group.filename}`}
                    disabled={loading}
                    onClick={() => onLoad(group.items)}
                    className="min-w-0 flex-1 text-left bg-transparent border-0 p-0 flex flex-col gap-gutter-xs hover:text-light-primary transition-colors duration-state-change cursor-pointer disabled:opacity-50"
                  >
                    <span className="w-full font-headline text-headline-sm text-light-on-surface truncate">
                      {group.filename}
                    </span>
                    <span className="flex flex-col gap-gutter-xs">
                      {group.items.map((item) => (
                        <span
                          key={item.id}
                          className="font-body text-body-sm text-light-on-surface-variant"
                        >
                          {modeLabelForDossier(item.mode)} · {item.category_label}
                        </span>
                      ))}
                    </span>
                  </button>
                  <div className="flex items-center gap-gutter-xs shrink-0">
                    <span className="font-mono text-mono-sm text-light-on-surface-variant tabular-nums">
                      {new Date(group.generated_at).toLocaleTimeString("es", {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </span>
                    <button
                      type="button"
                      title={`Eliminar la revisión de ${group.filename}`}
                      aria-label={`Eliminar la revisión de ${group.filename}`}
                      disabled={loading}
                      onClick={() => {
                        setDeleteError(null);
                        setSelectedForDeletion(group);
                      }}
                      className="inline-flex items-center justify-center w-8 h-8 rounded bg-transparent border-0 text-light-error hover:bg-light-surface-container-low focus-visible:outline focus-visible:outline-2 focus-visible:outline-light-primary cursor-pointer disabled:opacity-50"
                    >
                      <span className="material-symbols-outlined" aria-hidden="true">
                        delete
                      </span>
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
      <dialog
        ref={dialogRef}
        aria-labelledby="delete-history-title"
        aria-describedby="delete-history-description"
        onCancel={(event) => {
          event.preventDefault();
          if (!deleting) setSelectedForDeletion(null);
        }}
        onClick={(event) => {
          if (event.target === dialogRef.current && !deleting) {
            setSelectedForDeletion(null);
          }
        }}
        className="w-[calc(100%-2rem)] max-w-sm rounded border border-light-outline-variant bg-light-surface-container-lowest p-gutter-lg text-light-on-surface shadow-xl backdrop:bg-black/40"
      >
        {selectedForDeletion ? (
          <div className="flex flex-col gap-gutter-md">
            <div className="flex flex-col gap-gutter-xs">
              <h2
                id="delete-history-title"
                className="m-0 font-headline text-headline-sm"
              >
                ¿Eliminar esta revisión?
              </h2>
              <p
                id="delete-history-description"
                className="m-0 font-body text-body-sm text-light-on-surface-variant"
              >
                Se eliminarán {selectedForDeletion.items.length} resultado(s) de
                “{selectedForDeletion.filename}”. Esta acción no se puede
                deshacer y no borrará el video original.
              </p>
            </div>
            {deleteError ? (
              <p role="alert" className="m-0 font-body text-body-sm text-light-error">
                No se pudo eliminar la revisión: {deleteError}
              </p>
            ) : null}
            <div className="flex justify-end gap-gutter-sm">
              <button
                type="button"
                disabled={deleting}
                onClick={() => setSelectedForDeletion(null)}
                className="px-gutter-md h-9 rounded bg-light-surface-container-low text-light-on-surface border border-light-outline-variant font-label text-label-md hover:bg-light-surface-container-high cursor-pointer disabled:opacity-50"
              >
                Cancelar
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={() => void confirmDeletion()}
                className="px-gutter-md h-9 rounded bg-light-error text-white border-0 font-label text-label-md hover:opacity-90 cursor-pointer disabled:opacity-50"
              >
                {deleting ? "Eliminando…" : "Eliminar"}
              </button>
            </div>
          </div>
        ) : null}
      </dialog>
    </div>
  );
}
