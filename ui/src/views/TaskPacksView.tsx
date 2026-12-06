/** MCP task-pack run viewer: status and paired held-out report output. */

import { useMemo, useState } from "react";
import { demoTaskpackReport, demoTaskpackStatus } from "../demo/taskpack-demo";
import type { PassMetrics, TaskpackReportOutput, TaskpackStatusOutput } from "../types";
import { num, pct } from "../store";
import { EmptyState, Panel, StatusPill } from "../components/bits";

function MetricBar({ label, metrics }: { label: string; metrics?: PassMetrics }) {
  if (!metrics) return null;
  const value = metrics["pass@1"];
  return (
    <div className="taskpack-metric">
      <div className="taskpack-metric-head">
        <span>{label}</span>
        <strong>{pct(value)}</strong>
      </div>
      <div className="bar-track large">
        <span className="bar-fill autowsp" style={{ width: `${Math.max(2, value * 100)}%` }} />
      </div>
      <small>
        {metrics.passed}/{metrics.n} passed · 95% CI [{pct(metrics.ci95?.[0])}, {pct(metrics.ci95?.[1])}]
      </small>
    </div>
  );
}

function isReport(value: unknown): value is TaskpackReportOutput {
  return !!value && typeof value === "object" && "before" in value && "after" in value;
}

function isStatus(value: unknown): value is TaskpackStatusOutput {
  return !!value && typeof value === "object" && "run_id" in value && "status" in value;
}

export function TaskPacksView() {
  const [report, setReport] = useState<TaskpackReportOutput>(demoTaskpackReport);
  const [status, setStatus] = useState<TaskpackStatusOutput>(demoTaskpackStatus);
  const [sourceName, setSourceName] = useState("bundled example");
  const [error, setError] = useState<string | null>(null);

  const delta = useMemo(() => {
    if (!report.before || !report.after) return null;
    return report.after["pass@1"] - report.before["pass@1"];
  }, [report]);

  const loadFile = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    try {
      const parsed = JSON.parse(await file.text()) as unknown;
      if (isReport(parsed)) {
        setReport(parsed);
        if (isStatus(parsed)) setStatus(parsed);
        setSourceName(file.name);
      } else if (isStatus(parsed)) {
        setStatus(parsed);
        setSourceName(file.name);
      } else {
        setError("expected taskpack_status or taskpack_report JSON output");
      }
    } catch {
      setError("could not parse that JSON file");
    }
  };

  const reset = () => {
    setReport(demoTaskpackReport);
    setStatus(demoTaskpackStatus);
    setSourceName("bundled example");
    setError(null);
  };

  const manifest = report.edit_manifest ?? status.edit_manifest;
  const paired = report.paired_test;

  return (
    <div className="taskpack-view">
      <section className="hero-card taskpack-hero">
        <div>
          <p className="eyebrow">MCP task packs</p>
          <h2>Validation-selected edits, judged once on held-out tasks.</h2>
          <p>
            View the output shape returned by <code>taskpack_status</code> and
            <code> taskpack_report</code>. The MCP server itself is stdio; export JSON from your MCP client
            or use the bundled example here.
          </p>
        </div>
        <div className="file-actions">
          <label className="file-button">
            load JSON
            <input type="file" accept="application/json,.json" onChange={(e) => void loadFile(e.target.files?.[0])} />
          </label>
          <button className="ghost-btn" onClick={reset}>reset example</button>
        </div>
      </section>
      {error && <div className="error-banner">{error}</div>}

      <div className="metric-grid taskpack-status-grid">
        <div className="flag-card ok">
          <span>run</span>
          <strong className="mono">{status.run_id}</strong>
          <small>{sourceName}</small>
        </div>
        <div className="flag-card">
          <span>status</span>
          <strong><StatusPill status={status.status} /></strong>
          <small>{status.rounds_run != null ? `${status.rounds_run} edit rounds` : "artifact inspection"}</small>
        </div>
        <div className={`flag-card ${paired && paired.lost === 0 ? "ok" : "warn"}`}>
          <span>paired delta</span>
          <strong>{delta == null ? "—" : `${delta >= 0 ? "+" : ""}${pct(delta)}`}</strong>
          <small>{paired ? `+${paired.gained} / −${paired.lost}, McNemar p=${num(paired.mcnemar_p, 3)}` : "no paired test"}</small>
        </div>
      </div>

      <div className="taskpack-grid">
        <Panel title="held-out before / after" className="span-2">
          {report.before && report.after ? (
            <div className="taskpack-metrics">
              <MetricBar label="before editing" metrics={report.before} />
              <MetricBar label="after editing" metrics={report.after} />
            </div>
          ) : (
            <EmptyState title="no taskpack_report loaded">
              load JSON containing top-level <code>before</code> and <code>after</code> metrics
            </EmptyState>
          )}
        </Panel>

        <Panel title="validation trajectory">
          {status.baseline_val || status.distilled_val ? (
            <div className="taskpack-metrics">
              <MetricBar label="validation before" metrics={status.baseline_val} />
              <MetricBar label="validation after" metrics={status.distilled_val} />
            </div>
          ) : (
            <EmptyState title="no validation metrics in this JSON" />
          )}
        </Panel>

        <Panel title="edit manifest">
          {manifest ? (
            <dl className="detail-list">
              <div><dt>type</dt><dd>{manifest.type ?? "—"}</dd></div>
              <div><dt>rank</dt><dd>{manifest.rank ?? "—"}</dd></div>
              <div><dt>Σ ‖ΔW‖</dt><dd>{num(manifest.delta_fro_sum, 4)}</dd></div>
              <div><dt>tensors</dt><dd>{manifest.tensors?.length ?? 0}</dd></div>
            </dl>
          ) : (
            <EmptyState title="no edit manifest" />
          )}
          {manifest?.tensors?.length ? (
            <ul className="tensor-list">
              {manifest.tensors.map((name) => <li key={name}>{name}</li>)}
            </ul>
          ) : null}
        </Panel>

        <Panel title="caveats" className="span-3">
          {report.caveats?.length ? (
            <ul className="caveat-list">
              {report.caveats.map((c) => <li key={c}>{c}</li>)}
            </ul>
          ) : (
            <EmptyState title="no caveats recorded" />
          )}
        </Panel>
      </div>
    </div>
  );
}
