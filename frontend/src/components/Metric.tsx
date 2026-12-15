export function Metric(
  props: Readonly<{ label: string; value: string; hint?: string }>,
) {
  return (
    <div className="metric">
      <span className="metric-label">{props.label}</span>
      <span className="metric-value">{props.value}</span>
      {props.hint ? <span className="metric-hint">{props.hint}</span> : null}
    </div>
  );
}
