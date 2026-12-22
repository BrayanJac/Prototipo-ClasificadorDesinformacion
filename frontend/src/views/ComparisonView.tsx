import type { Dossier } from "../types";
import {
  formatBytes,
  formatDuration,
  formatExternalStatus,
  formatPct,
  formatScore,
  hybridizationLabel,
} from "../utils";
import {
  confidenceLevelLabel,
  externalTone,
  humanizeText,
  modeLabelForDossier,
  ruleLabel,
  ruleWithCode,
  signalLabel,
} from "../utils/labels";
import { DossierDetail } from "./DossierDetail";

export function ComparisonView({ dossiers }: { dossiers: Dossier[] }) {
  const normal = dossiers.find((d) => d.mode === "As-Is") ?? dossiers[0];
  const ampliada = dossiers.find((d) => d.mode !== "As-Is") ?? dossiers[1];
  if (!normal || !ampliada) return <DossierDetail dossier={dossiers[0]} />;

  const sameCategory = normal.category === ampliada.category;
  const meta = normal.video;

  return (
    <>
      <section className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-xl flex flex-col gap-gutter-md">
        <div className="flex flex-wrap items-start justify-between gap-gutter-md">
          <div className="flex flex-col gap-gutter-xs">
            <div className="flex items-center gap-gutter-sm flex-wrap">
              <span className="font-label text-label-sm uppercase text-light-primary">
                Comparar ambas matrices
              </span>
              <span className="text-light-outline-variant" aria-hidden="true">
                /
              </span>
              <span className="font-mono text-mono-sm text-light-on-surface-variant">
                {meta.filename} · {formatBytes(meta.size_bytes)} ·{" "}
                {formatDuration(meta.duration_seconds)} ·{" "}
                {meta.resolution ?? "—"}
              </span>
            </div>
            <h2 className="font-headline text-display-md text-light-on-surface text-balance">
              {sameCategory
                ? `Coincidencia de categoría: ${normal.category_label}`
                : `Diferencia de categoría: ${normal.category_label} vs ${ampliada.category_label}`}
            </h2>
          </div>
        </div>

        <div className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-md flex flex-wrap items-center justify-between gap-gutter-md">
          <div className="flex items-center gap-gutter-sm">
            <span
              className="material-symbols-outlined text-body-lg text-light-primary"
              aria-hidden="true"
            >
              compare_arrows
            </span>
            <p className="font-body text-body-md text-light-on-surface">
              {sameCategory ? (
                <>
                  Ambas matrices clasifican el video como{" "}
                  <strong>{normal.category_label}</strong>; la matriz ampliada
                  añade evaluación de hibridación tecnológica (
                  <strong>{hybridizationLabel(ampliada.hybridization)}</strong>
                  ).
                </>
              ) : (
                <>
                  La matriz normal indica{" "}
                  <strong>{normal.category_label}</strong> y la ampliada{" "}
                  <strong>{ampliada.category_label}</strong> (
                  {hybridizationLabel(ampliada.hybridization)}).
                </>
              )}
            </p>
          </div>
          {(normal.requires_human_review || ampliada.requires_human_review) && (
            <span className="px-gutter-sm py-gutter-xs rounded-sm bg-warning-container text-on-warning-container font-label text-label-sm">
              Conviene revisión humana
            </span>
          )}
        </div>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-2 gap-gutter-lg items-stretch">
        {[
          { d: normal, primary: false, tag: "Normal" },
          { d: ampliada, primary: true, tag: "Ampliada" },
        ].map(({ d, primary, tag }) => {
          const ext = externalTone(
            d.external_fact_status ?? d.evidence.external.status,
          );
          return (
            <article
              key={d.id}
              className={`bg-light-surface-container-lowest border rounded p-gutter-xl flex flex-col gap-gutter-lg h-full ${primary ? "border-light-primary" : "border-light-outline-variant"}`}
            >
              <header className="flex items-center justify-between gap-gutter-sm pb-gutter-md border-b border-light-outline-variant">
                <div className="flex flex-col gap-gutter-xs">
                  <span
                    className={`font-label text-label-sm uppercase ${primary ? "text-light-primary" : "text-light-on-surface-variant"}`}
                  >
                    {modeLabelForDossier(d.mode)}
                  </span>
                  <h3 className="font-headline text-headline-lg text-light-on-surface">
                    {d.category_label}
                  </h3>
                </div>
                <span
                  className={`px-gutter-sm py-gutter-xs rounded-sm font-mono text-mono-sm ${primary ? "bg-light-primary/10 text-light-primary border border-light-primary/30" : "bg-light-surface-container-low border border-light-outline-variant text-light-on-surface-variant"}`}
                >
                  {tag}
                </span>
              </header>

              <div className="grid grid-cols-2 gap-gutter-sm">
                <div className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                  <span className="font-label text-label-sm text-light-on-surface-variant">
                    Tipo de contenido
                  </span>
                  <span
                    className={`font-headline text-headline-sm ${primary ? "text-light-primary" : "text-light-on-surface"}`}
                  >
                    {hybridizationLabel(d.hybridization)}
                  </span>
                </div>
                <div className="bg-light-surface-container-low border border-light-outline-variant rounded-sm p-gutter-md flex flex-col gap-gutter-xs">
                  <span className="font-label text-label-sm text-light-on-surface-variant">
                    Confianza
                  </span>
                  <span className="font-headline text-headline-sm text-light-on-surface tabular-nums">
                    {formatPct(d.confidence)} (
                    {confidenceLevelLabel(d.confidence_level)})
                  </span>
                </div>
              </div>

              <div className="flex flex-col gap-gutter-xs">
                <span className="font-label text-label-sm uppercase text-light-on-surface-variant">
                  Regla aplicada
                </span>
                <p className="font-body text-body-md text-light-on-surface-variant text-pretty">
                  {humanizeText(d.rule_explanation ?? d.category_rationale)}
                </p>
                <span className="self-start mt-gutter-xs px-gutter-sm py-gutter-xs rounded-sm bg-light-surface-container-low border border-light-outline-variant font-mono text-mono-sm text-light-on-surface">
                  {ruleWithCode(d.rule_id)}
                </span>
              </div>

              <footer className="mt-auto pt-gutter-md border-t border-light-outline-variant flex items-center justify-between">
                <span className={`font-mono text-mono-sm ${ext.tone}`}>
                  Externo: {ext.label}
                </span>
                <span className="font-mono text-mono-sm text-light-on-surface-variant">
                  {ruleLabel(d.rule_id)}
                </span>
              </footer>
            </article>
          );
        })}
      </section>

      <section className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-xl flex flex-col gap-gutter-md">
        <h3 className="font-headline text-headline-md text-light-on-surface">
          Señales compartidas del análisis
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] text-left border-collapse">
            <thead>
              <tr className="border-b border-light-outline-variant">
                <th className="py-gutter-sm pr-gutter-md font-label text-label-sm uppercase text-light-on-surface-variant">
                  Dimensión
                </th>
                <th className="py-gutter-sm px-gutter-md font-label text-label-sm uppercase text-light-on-surface-variant">
                  Métrica
                </th>
                <th className="py-gutter-sm px-gutter-md font-label text-label-sm uppercase text-light-on-surface-variant">
                  Matriz normal
                </th>
                <th className="py-gutter-sm pl-gutter-md font-label text-label-sm uppercase text-light-on-surface-variant">
                  Matriz ampliada
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-light-outline-variant font-body text-body-sm">
              <tr>
                <td className="py-gutter-sm pr-gutter-md text-light-on-surface">
                  Categoría
                </td>
                <td className="py-gutter-sm px-gutter-md font-mono text-mono-sm text-light-on-surface-variant">
                  {signalLabel("category")}
                </td>
                <td className="py-gutter-sm px-gutter-md text-light-on-surface">
                  {normal.category_label}
                </td>
                <td className="py-gutter-sm pl-gutter-md text-light-on-surface">
                  {ampliada.category_label}
                </td>
              </tr>
              <tr>
                <td className="py-gutter-sm pr-gutter-md text-light-on-surface">
                  Hibridación IA
                </td>
                <td className="py-gutter-sm px-gutter-md font-mono text-mono-sm text-light-on-surface-variant">
                  {signalLabel("hybridization")}
                </td>
                <td className="py-gutter-sm px-gutter-md text-light-on-surface">
                  {hybridizationLabel(normal.hybridization)}
                </td>
                <td className="py-gutter-sm pl-gutter-md text-light-on-surface">
                  {hybridizationLabel(ampliada.hybridization)}
                </td>
              </tr>

              <tr>
                <td className="py-gutter-sm pr-gutter-md text-light-on-surface">
                  Señales Visuales
                </td>
                <th
                  scope="row"
                  className="py-gutter-md px-gutter-md text-left font-label text-label-md text-light-on-surface"
                >
                  <span className="mt-gutter-xs block font-body text-body-sm font-normal text-light-on-surface-variant">
                    Manipulación facial o localizada. (S_man)
                  </span>
                </th>
                <td className="py-gutter-md px-gutter-md text-light-on-surface tabular-nums">
                  {formatScore(normal.evidence.vision.s_man)}
                </td>
                <td className="py-gutter-md pl-gutter-md text-light-on-surface tabular-nums">
                  {formatScore(ampliada.evidence.vision.s_man)}
                </td>
              </tr>
              <tr>
                <td aria-hidden="true" />
                <th
                  scope="row"
                  className="py-gutter-md px-gutter-md text-left font-label text-label-md text-light-on-surface"
                >
                  <span className="mt-gutter-xs block font-body text-body-sm font-normal text-light-on-surface-variant">
                    Indicios de generación visual global. (S_gen)
                  </span>
                </th>
                <td className="py-gutter-md px-gutter-md text-light-on-surface tabular-nums">
                  {formatScore(normal.evidence.vision.s_gen)}
                </td>
                <td className="py-gutter-md pl-gutter-md text-light-on-surface tabular-nums">
                  {formatScore(ampliada.evidence.vision.s_gen)}
                </td>
              </tr>
              <tr>
                <td className="py-gutter-sm pr-gutter-md text-light-on-surface">
                  Voz y Soncronia
                </td>
                <th
                  scope="row"
                  className="py-gutter-md px-gutter-md text-left font-label text-label-md text-light-on-surface"
                >
                  <span className="mt-gutter-xs block font-body text-body-sm font-normal text-light-on-surface-variant">
                    Indicios de voz sintética o clonada. (S_aud)
                  </span>
                </th>
                <td className="py-gutter-md px-gutter-md text-light-on-surface tabular-nums">
                  {formatScore(normal.evidence.audio.s_aud)}
                </td>
                <td className="py-gutter-md pl-gutter-md text-light-on-surface tabular-nums">
                  {formatScore(ampliada.evidence.audio.s_aud)}
                </td>
              </tr>
              <tr>
                <td aria-hidden="true" />
                <th
                  scope="row"
                  className="py-gutter-md px-gutter-md text-left font-label text-label-md text-light-on-surface"
                >
                  <span className="mt-gutter-xs block font-body text-body-sm font-normal text-light-on-surface-variant">
                    Coherencia del movimiento labial con el audio. (Lip Sync)
                  </span>
                </th>
                <td className="py-gutter-md px-gutter-md text-light-on-surface tabular-nums">
                  {formatScore(normal.evidence.audio.lip_sync_score)}
                </td>
                <td className="py-gutter-md pl-gutter-md text-light-on-surface tabular-nums">
                  {formatScore(ampliada.evidence.audio.lip_sync_score)}
                </td>
              </tr>
              <tr className="border-t-2 border-light-outline-variant">
                <td className="py-gutter-sm pr-gutter-md text-light-on-surface">
                  Confianza
                </td>
                <td className="py-gutter-sm px-gutter-md font-mono text-mono-sm text-light-on-surface-variant">
                  {signalLabel("confidence")}
                </td>
                <td className="py-gutter-sm px-gutter-md text-light-on-surface">
                  {formatPct(normal.confidence)} (
                  {confidenceLevelLabel(normal.confidence_level)})
                </td>
                <td className="py-gutter-sm pl-gutter-md text-light-on-surface">
                  {formatPct(ampliada.confidence)} (
                  {confidenceLevelLabel(ampliada.confidence_level)})
                </td>
              </tr>
              <tr>
                <td className="py-gutter-sm pr-gutter-md text-light-on-surface">
                  Externo
                </td>
                <td className="py-gutter-sm px-gutter-md font-mono text-mono-sm text-light-on-surface-variant">
                  {signalLabel("external")}
                </td>
                <td className="py-gutter-sm px-gutter-md text-light-on-surface">
                  {formatExternalStatus(
                    normal.external_fact_status ??
                      normal.evidence.external.status,
                  )}
                </td>
                <td className="py-gutter-sm pl-gutter-md text-light-on-surface">
                  {formatExternalStatus(
                    ampliada.external_fact_status ??
                      ampliada.evidence.external.status,
                  )}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="font-body text-body-sm text-light-on-surface-variant">
          Las puntuaciones de señales van de 0 a 1: mientras más alto, más
          fuerte es la señal. «Sin dato» significa que el análisis no pudo
          medirla.
        </p>
      </section>

      {/* Full dossier for each, stacked */}
      <section className="flex flex-col gap-gutter-md">
        <h3 className="font-label text-label-sm uppercase text-light-on-surface-variant">
          Expedientes detallados
        </h3>
        <details className="bg-light-surface-container-lowest border border-light-outline-variant rounded">
          <summary className="px-gutter-xl py-gutter-md font-headline text-headline-sm text-light-on-surface cursor-pointer select-none">
            Expediente — Matriz normal
          </summary>
          <div className="p-gutter-lg border-t border-light-outline-variant flex flex-col gap-gutter-lg">
            <DossierDetail dossier={normal} />
          </div>
        </details>
        <details className="bg-light-surface-container-lowest border border-light-outline-variant rounded">
          <summary className="px-gutter-xl py-gutter-md font-headline text-headline-sm text-light-on-surface cursor-pointer select-none">
            Expediente — Matriz ampliada
          </summary>
          <div className="p-gutter-lg border-t border-light-outline-variant flex flex-col gap-gutter-lg">
            <DossierDetail dossier={ampliada} />
          </div>
        </details>
      </section>
    </>
  );
}
