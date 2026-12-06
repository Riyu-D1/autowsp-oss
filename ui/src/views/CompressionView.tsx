/** Compression evidence: bundled v18 results plus the current local REST API. */

import { useEffect, useState, type FormEvent } from "react";
import v18SummaryJson from "../data/v18-summary.json";
import type { BackendState } from "../api";
import type { BenchResultSummary, CompressionMember } from "../types";
import { num, pct } from "../store";
import { EmptyState, MetricChip, Panel, StatusPill } from "../components/bits";

const V18_SUMMARY = v18SummaryJson as unknown as BenchResultSummary;

function boolLabel(v: boolean | null | undefined): string {
  return v == null ? "unknown" : v ? "true" : "false";
}

function Flag({
  label,
  value,
  source,
  caution,
}: {
  label: string;
  value: boolean | null | undefined;
  source?: string;
  caution?: string;
}) {
  const tone = value ? "ok" : value === false ? "bad" : "warn";
  return (
    <div className={`flag-card ${tone}`} title={source ? `source: ${source}` : undefined}>
      <span>{label}</span>
      <strong>{boolLabel(value)}</strong>
      {caution && <small>{caution}</small>}
    </div>
  );
}

function AccuracyBars({ members }: { members: CompressionMember[] }) {
  const rows = [...members].sort((a, b) => (b.accuracy ?? -1) - (a.accuracy ?? -1));
  const max = Math.max(0.01, ...rows.map((r) => r.accuracy ?? 0));
  return (
    <div className="bar-list" role="img" aria-label="accuracy by compression method">
      {rows.map((row) => (
        <div className="bar-row" key={row.method}>
          <span className="bar-name" title={row.method}>
            {row.method}
          </span>
          <span className="bar-track">
            <span
              className={`bar-fill ${row.role}`}
              style={{ width: `${Math.max(2, ((row.accuracy ?? 0) / max) * 100)}%` }}
            />
          </span>
          <span className="bar-value">{pct(row.accuracy)}</span>
        </div>
      ))}
    </div>
  );
}

function BucketTable({ members }: { members: CompressionMember[] }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>method</th>
            <th>role</th>
            <th>accuracy</th>
            <th>KL</th>
            <th>ppl</th>
            <th>bpw</th>
          </tr>
        </thead>
        <tbody>
          {members.map((row) => (
            <tr key={row.method} className={row.role === "autowsp" ? "our-row" : ""}>
              <td>{row.method}</td>
              <td>{row.role}</td>
              <td>{pct(row.accuracy)}</td>
              <td>{num(row.kl, 3)}</td>
              <td>{num(row.ppl, 2)}</td>
              <td>{num(row.repair_inclusive_bpw, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function QualityTable({ summary }: { summary: BenchResultSummary }) {
  const rows = summary.quality_rows ?? [];
  if (!rows.length) return <EmptyState title="no generation-quality rows" />;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>method</th>
            <th>state</th>
            <th>acc</th>
            <th>strict</th>
            <th>loop</th>
            <th>semantic loop</th>
            <th>natural EOS</th>
            <th>refusal</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.method} className={row.method.startsWith("autowsp") ? "our-row" : ""}>
              <td>{row.method}</td>
              <td>{row.state ?? "—"}</td>
              <td>{pct(row.accuracy)}</td>
              <td>{pct(row.strict_accuracy)}</td>
              <td>{pct(row.loop_rate)}</td>
              <td>{pct(row.semantic_loop_rate)}</td>
              <td>{pct(row.natural_eos_rate)}</td>
              <td>{pct(row.refusal_rate)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function LocalApiPanel({
  backend,
  apiKey,
  setApiKey,
}: {
  backend: BackendState;
  apiKey: string;
  setApiKey: (v: string) => void;
}) {
  const [model, setModel] = useState("");
  const [method, setMethod] = useState("hqq");
  const [kind, setKind] = useState<"compress" | "eval">("compress");
  const [busy, setBusy] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const online = backend.status === "online";
  const quantizeMethods = backend.methods?.quantize_methods ?? [];
  const benchmarks = backend.methods?.benchmarks ?? ["math500"];

  useEffect(() => {
    if (quantizeMethods.length && !quantizeMethods.some((m) => m.name === method)) {
      setMethod(quantizeMethods[0].name);
    }
  }, [quantizeMethods, method]);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!model.trim()) {
      setFormError("enter a Hugging Face model id or local checkpoint path");
      return;
    }
    setBusy(true);
    setFormError(null);
    try {
      if (kind === "compress") {
        await backend.startCompress({ model: model.trim(), method, bits: 4 });
      } else {
        await backend.startEval({ model: model.trim(), benchmark: benchmarks[0] ?? "math500", n: 16 });
      }
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "job submission failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Panel
      title="local API"
      right={
        <span className={`conn-text ${backend.status}`}>
          {backend.status === "online" ? `online · v${backend.health?.version}` : backend.status}
        </span>
      }
      className="api-panel"
    >
      {online ? (
        <>
          <form className="api-form" onSubmit={submit}>
            <label>
              API key <span className="muted">(only if configured)</span>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                autoComplete="off"
                placeholder="session only"
              />
            </label>
            <label>
              model / checkpoint
              <input
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="Qwen/Qwen2.5-0.5B"
              />
            </label>
            <div className="form-row">
              <label>
                job
                <select value={kind} onChange={(e) => setKind(e.target.value as "compress" | "eval")}>
                  <option value="compress">compress · 4 bit</option>
                  <option value="eval">evaluate · n=16</option>
                </select>
              </label>
              {kind === "compress" && (
                <label>
                  method
                  <select value={method} onChange={(e) => setMethod(e.target.value)}>
                    {quantizeMethods.map((m) => (
                      <option key={m.name} value={m.name} title={m.description}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <button className="primary-btn" disabled={busy} type="submit">
                {busy ? "starting…" : "start local job"}
              </button>
            </div>
            <p className="form-note">
              Jobs run on your machine through `autowsp serve`; large models may download weights and take a long time.
            </p>
            {formError && <p className="error-text">{formError}</p>}
          </form>
          <div className="job-list">
            {backend.jobs.length ? (
              backend.jobs.map((job) => (
                <div className="job-row" key={job.id}>
                  <span className="mono">{job.id}</span>
                  <span>{job.kind}</span>
                  <StatusPill status={job.status} />
                  <span className="job-detail">
                    {job.error ?? (job.result ? "result written" : "in progress")}
                  </span>
                </div>
              ))
            ) : (
              <p className="muted">No jobs started from this browser session.</p>
            )}
          </div>
        </>
      ) : (
        <EmptyState title="local API offline">
          <p>
            Start <code>autowsp serve</code> in another terminal, then use this panel through
            <code> npm run dev</code>. The OSS backend exposes REST endpoints
            <code> /health</code>, <code>/methods</code>, <code>/jobs/*</code>, and
            <code> /results</code>; the old private event WebSocket no longer exists.
          </p>
          {backend.error && <p className="error-text">{backend.error}</p>}
          <button className="ghost-btn" onClick={() => void backend.refresh()}>
            retry connection
          </button>
        </EmptyState>
      )}
    </Panel>
  );
}

export function CompressionView({
  backend,
  apiKey,
  setApiKey,
}: {
  backend: BackendState;
  apiKey: string;
  setApiKey: (v: string) => void;
}) {
  const [source, setSource] = useState<"v18" | "local">("v18");
  const localAvailable = backend.results != null;
  const summary = source === "local" && localAvailable ? backend.results! : V18_SUMMARY;
  const buckets = Object.entries(summary.buckets ?? {});
  const [bucket, setBucket] = useState("");

  useEffect(() => {
    if (!buckets.length) return;
    if (!buckets.some(([name]) => name === bucket)) {
      setBucket(buckets.some(([name]) => name.includes("4.25")) ? "~4.25-4.5" : buckets[0][0]);
    }
  }, [buckets, bucket]);

  const active = bucket ? summary.buckets?.[bucket] : undefined;
  const fp = summary.fp16_reference ?? {};

  return (
    <div className="compression-view">
      <section className="hero-card compression-hero">
        <div>
          <p className="eyebrow">compression evidence</p>
          <h2>Honest compression results, not a victory lap.</h2>
          <p>
            {summary.model ?? "unknown model"} · {summary.benchmark ?? "unknown benchmark"} · test n=
            {summary.splits?.test ?? "—"} · fp16 accuracy {pct(fp.accuracy)}
          </p>
        </div>
        <div className="source-switch" role="group" aria-label="results source">
          <button className={source === "v18" ? "on" : ""} onClick={() => setSource("v18")}>
            bundled v18
          </button>
          <button
            className={source === "local" ? "on" : ""}
            disabled={!localAvailable}
            title={localAvailable ? "live /results from autowsp serve" : backend.resultsError ?? "no local results"}
            onClick={() => setSource("local")}
          >
            local API
          </button>
        </div>
      </section>

      <div className="metric-grid">
        <Flag
          label="autowsp_certified_win"
          value={summary.autowsp_certified_win}
          source={summary.autowsp_certified_win_source}
          caution="hard gate; includes fp16"
        />
        <Flag
          label="compress certified flag"
          value={summary.autowsp_compress_certified_win}
          source={summary.autowsp_compress_certified_win_source}
          caution="matched-bit flag; not a win"
        />
        <MetricChip label="fp16 accuracy" value={pct(fp.accuracy)} tone="acc" />
        <MetricChip label="fp16 ppl" value={num(fp.ppl, 2)} />
      </div>
      <p className="honesty-note">
        The compression flag excludes the fp16 reference and does not require statistically significant accuracy leads.
        Most external accuracy leads in this evidence are not significant at n=96.
      </p>

      <div className="compression-grid">
        <Panel
          title={`accuracy — ${bucket || "bucket"}`}
          right={
            <div className="bucket-switch">
              {buckets.map(([name]) => (
                <button key={name} className={name === bucket ? "on" : ""} onClick={() => setBucket(name)}>
                  {name} bpw
                </button>
              ))}
            </div>
          }
          className="span-2"
        >
          {active?.members?.length ? (
            <AccuracyBars members={active.members} />
          ) : (
            <EmptyState title="no compression bucket data" />
          )}
          {active && (
            <p className="muted small-print">
              champion {active.champion ?? "—"} · AutoWSP rank vs external {active.autowsp_rank_vs_external ?? "—"}
              {active.significant_vs?.length ? ` · significant vs ${active.significant_vs.join(", ")}` : ""}
            </p>
          )}
        </Panel>

        <LocalApiPanel backend={backend} apiKey={apiKey} setApiKey={setApiKey} />

        <Panel title="bucket detail" className="span-2">
          {active?.members?.length ? <BucketTable members={active.members} /> : <EmptyState title="no rows" />}
        </Panel>

        <Panel title="generation quality">
          <QualityTable summary={summary} />
        </Panel>
      </div>
    </div>
  );
}
