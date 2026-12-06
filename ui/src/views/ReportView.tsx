/** Report tab: certificate badge + reasons, eval table, bench table. */

import type { RunState } from "../store";
import { num, pct, signed } from "../store";
import { EmptyState, Panel } from "../components/bits";

function VerdictBadge({ verdict }: { verdict: string | null | undefined }) {
  const v = verdict ?? "pending";
  const cls = v === "pass" ? "ok" : v === "pending" ? "warn" : "bad";
  return <div className={`verdict ${cls}`}>{v.toUpperCase()}</div>;
}

function ci(v: unknown): string {
  // paired-stats entries look like {mean, ci95:[lo,hi], p} — render compactly
  if (v == null || typeof v !== "object") return num(v, 3);
  const o = v as Record<string, unknown>;
  const mean = num(o.mean ?? o.d ?? o.diff, 3);
  const c = o.ci95 ?? o.ci;
  if (Array.isArray(c) && c.length === 2)
    return `${mean} [${num(c[0], 3)}, ${num(c[1], 3)}]`;
  return mean;
}

export function ReportView({ state }: { state: RunState }) {
  const r = state.report;
  const cert = state.cert;
  const bench = state.bench;
  const diag = (r?.diagnose ?? {}) as Record<string, number | null>;
  const edited = (r?.edited ?? {}) as Record<string, unknown>;
  const paired = (r?.paired_stats_vs_unedited ?? {}) as Record<string, unknown>;
  const verdict = (cert?.verdict ?? r?.verdict ?? null) as string | null;
  const reasons = (cert?.reasons ?? r?.reasons ?? []) as string[];

  return (
    <div className="report-view">
      <Panel title="certificate" className="cert-panel">
        <VerdictBadge verdict={verdict} />
        {reasons.length > 0 ? (
          <ul className="reasons">
            {reasons.map((x, i) => (
              <li key={i}>{x}</li>
            ))}
          </ul>
        ) : (
          <EmptyState title={verdict ? "no reasons recorded" : "waiting for the evaluation"} />
        )}
        {state.commit && (
          <div className="guardrails">
            <div className="g-row">
              <span>PPL</span>
              <b>{num(state.commit.ppl_baseline, 2)} → {num(state.commit.ppl_measured, 2)}</b>
              <em className={Math.abs(state.commit.ppl_degradation_pct ?? 0) < 3 ? "ok" : "bad"}>
                {signed(state.commit.ppl_degradation_pct, 1)}%
              </em>
            </div>
            <div className="g-row">
              <span>refusal</span>
              <b>{pct(state.commit.refusal_before)} → {pct(state.commit.refusal_after)}</b>
              <em className={state.commit.safety_ok ? "ok" : "bad"}>
                {state.commit.safety_ok ? "safe" : "flagged"}
              </em>
            </div>
          </div>
        )}
      </Panel>

      <Panel title="evaluation" className="grow">
        {r ? (
          <table className="eval-table">
            <thead>
              <tr><th>metric</th><th>base</th><th>edited</th><th>Δ [95% CI]</th></tr>
            </thead>
            <tbody>
              {(["accuracy", "loop_rate", "timeout_rate"] as const).map((k) => (
                <tr key={k}>
                  <td>{k.replace(/_/g, " ")}</td>
                  <td>{pct(diag[k])}</td>
                  <td>{pct(edited[k])}</td>
                  <td className="mono">{ci(paired[k])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <EmptyState title="no report yet">
            the final report lands here — held-out accuracy, loops, KL, PPL,
            refusal, paired statistics
          </EmptyState>
        )}
        {r?.chosen_candidate && (
          <div className="chosen">
            chosen candidate: {JSON.stringify(r.chosen_candidate)}
          </div>
        )}
      </Panel>

      <Panel title="benchmark" className="wide">
        {bench.done || Object.keys(bench.rows).length ? (
          <>
            <table className="bench-table">
              <thead>
                <tr>
                  <th>rank</th><th>method</th><th>accuracy</th><th>loop</th><th>timeout</th><th></th>
                </tr>
              </thead>
              <tbody>
                {(bench.done?.leaderboard ?? []).map((row) => {
                  const m = bench.rows[row.method] ?? {};
                  const ours = row.method.startsWith("autowsp");
                  return (
                    <tr key={row.method} className={ours ? "our-row" : ""}>
                      <td>{row.rank}</td>
                      <td>{row.method}</td>
                      <td>{pct(m.accuracy)}</td>
                      <td>{pct(m.loop_rate)}</td>
                      <td>{pct(m.timeout_rate)}</td>
                      <td>{row.beats_unedited === false ? "" : "✓"}</td>
                    </tr>
                  );
                })}
                {!bench.done &&
                  Object.entries(bench.rows).map(([name, m]) => (
                    <tr key={name}>
                      <td>·</td><td>{name}</td>
                      <td>{pct(m.accuracy)}</td><td>{pct(m.loop_rate)}</td><td>{pct(m.timeout_rate)}</td><td />
                    </tr>
                  ))}
              </tbody>
            </table>
            {bench.done && (
              <div className={`bench-verdict ${bench.done.beats_all ? "ok" : ""}`}>
                {bench.done.beats_all
                  ? `autowsp ${bench.done.autowsp_best} beats every baseline`
                  : `best autowsp method: ${bench.done.autowsp_best ?? "—"}`}
              </div>
            )}
          </>
        ) : (
          <EmptyState title="no benchmark yet">
            the benchmark leaderboard renders here when the run finishes
          </EmptyState>
        )}
      </Panel>
    </div>
  );
}
