import { RULES } from "../utils";

export function RuleTrack({ ruleId }: Readonly<{ ruleId: string }>) {
  if (ruleId === "As-Is") {
    return (
      <p className="muted">
        La vista directa no usa la detección de contenido generado por IA.
      </p>
    );
  }
  return (
    <div className="rule-track" aria-label="Resultado de la evaluación">
      {RULES.map((rule) => (
        <span
          key={rule}
          className={rule === ruleId ? "rule-chip rule-active" : "rule-chip"}
          aria-current={rule === ruleId ? "true" : undefined}
        >
          {rule}
        </span>
      ))}
    </div>
  );
}
