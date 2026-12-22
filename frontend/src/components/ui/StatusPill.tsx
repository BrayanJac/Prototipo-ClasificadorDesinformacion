export function StatusPill({ ok, label }: { ok: boolean; label: string }) {
  return (
    <span
      className={`inline-flex items-center px-gutter-sm py-gutter-xs rounded-sm font-mono text-mono-sm ${
        ok
          ? "bg-success-container text-on-success-container"
          : "bg-warning-container text-on-warning-container"
      }`}
    >
      {label}
    </span>
  );
}
