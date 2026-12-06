/** Small atoms: pills, chips, progress, empty states. */

import type { ReactNode } from "react";

export function StatusPill({ status }: { status: string }) {
  const cls =
    status === "pass"
      ? "pill ok"
      : status === "loop"
        ? "pill bad"
        : status === "timeout"
          ? "pill warn"
          : "pill";
  return <span className={cls}>{status}</span>;
}

export function MetricChip({
  label,
  value,
  tone,
  title,
}: {
  label: string;
  value: string;
  tone?: "ok" | "bad" | "warn" | "acc";
  title?: string;
}) {
  return (
    <div className={`chip ${tone ?? ""}`} title={title}>
      <span className="chip-label">{label}</span>
      <span className="chip-value">{value}</span>
    </div>
  );
}

export function ProgressBar({
  done,
  total,
}: {
  done: number;
  total: number;
}) {
  const w = total > 0 ? Math.min(100, (done / total) * 100) : 0;
  return (
    <div className="progress">
      <div className="progress-fill" style={{ width: `${w}%` }} />
    </div>
  );
}

export function EmptyState({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-title">{title}</div>
      {children && <div className="empty-body">{children}</div>}
    </div>
  );
}

export function Panel({
  title,
  right,
  children,
  className,
}: {
  title?: string;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className ?? ""}`}>
      {title && (
        <header className="panel-head">
          <h3>{title}</h3>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}
