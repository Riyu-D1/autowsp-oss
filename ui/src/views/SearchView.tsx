/**
 * Search tab: live scatter of trials (loop proxy vs KL) with the Pareto
 * front drawn as a line, a trial timeline below, and a best-candidate card.
 */

import { useMemo } from "react";
import type { RunState, TrialRow } from "../store";
import { num, pct, shortTensor } from "../store";
import { Scatter, type ScatterSeries } from "../components/Scatter";
import { EmptyState, Panel } from "../components/bits";

function best(trials: TrialRow[]): TrialRow | null {
  // "best" = the Pareto trial with the lowest loop rate (ties -> lowest KL)
  const front = trials.filter((t) => t.pareto);
  const pool = front.length ? front : trials;
  if (!pool.length) return null;
  return pool.reduce((a, b) =>
    b.loop < a.loop || (b.loop === a.loop && b.kl < a.kl) ? b : a
  );
}

function paramStr(p: Record<string, unknown>): string {
  return Object.entries(p)
    .map(([k, v]) => `${k}=${typeof v === "number" ? num(v, 3) : String(v)}`)
    .join("  ");
}

export function SearchView({ state }: { state: RunState }) {
  const trials = state.trials;
  const b = best(trials);

  // trials array is mutated in place by the reducer — memo on state.v
  const scatter = useMemo<ScatterSeries[]>(() => {
    const pts = trials.map((t) => ({ x: t.loop, y: t.kl }));
    const paretoPts = trials
      .filter((t) => t.pareto)
      .map((t) => ({ x: t.loop, y: t.kl }))
      .sort((a, c) => a.x - c.x);
    return [
      { label: "trials", color: "#4be3c3", pts },
      ...(paretoPts.length > 1
        ? [{ label: "pareto", color: "#ffd166", line: true, pts: paretoPts } as ScatterSeries]
        : []),
    ];
  }, [state.v]); // eslint-disable-line react-hooks/exhaustive-deps

  const timeline = useMemo<ScatterSeries[]>(() => {
    return [
      {
        label: "loop proxy",
        color: "#4be3c3",
        pts: trials.map((t) => ({ x: t.trial, y: t.loop })),
      },
      {
        label: "KL ×10",
        color: "#b48cff",
        pts: trials.map((t) => ({ x: t.trial, y: t.kl * 10 })),
      },
    ];
  }, [state.v]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="search-view">
      <Panel title="trials — loop proxy vs KL" className="grow">
        {trials.length === 0 ? (
          <EmptyState title="no trials yet">
            {state.stage === "search"
              ? "first trial in flight…"
              : "the edit search fills this chart"}
          </EmptyState>
        ) : (
          <Scatter series={scatter} height={380} xLabel="loop proxy ↓" yLabel="KL ↓" />
        )}
      </Panel>

      <Panel title="best candidate" className="side">
        {b ? (
          <div className="best">
            <div className="best-trial">trial {b.trial}</div>
            <div className="best-row"><span>loop proxy</span><b className={b.loop < 0.5 ? "ok" : "bad"}>{pct(b.loop)}</b></div>
            <div className="best-row"><span>KL</span><b>{num(b.kl, 5)}</b></div>
            <div className="best-row"><span>layers</span><b>{b.layers.join(", ") || "—"}</b></div>
            <div className="best-row"><span>columns</span><b>{b.n_columns}</b></div>
            <div className="best-params">{paramStr(b.params)}</div>
            {state.searchDone && (
              <div className="best-foot">
                {state.searchDone.pareto.length} on the Pareto front ·{" "}
                {state.searchDone.trials} trials
              </div>
            )}
          </div>
        ) : (
          <EmptyState title="—" />
        )}
        {state.commit && (
          <div className={`commit-banner ${state.commit.committed ? "ok" : "bad"}`}>
            {state.commit.committed
              ? `committed candidate ${state.commit.candidate}`
              : `rolled back: ${state.commit.reason ?? "guardrails"}`}
          </div>
        )}
      </Panel>

      <Panel title="timeline" className="wide">
        {trials.length === 0 ? (
          <EmptyState title="—" />
        ) : (
          <Scatter series={timeline} height={170} xLabel="trial #" yLabel="objective" />
        )}
      </Panel>

      <Panel title="recent trials" className="table">
        <table>
          <thead>
            <tr><th>#</th><th>tensor</th><th>cols</th><th>loop</th><th>KL</th><th></th></tr>
          </thead>
          <tbody>
            {[...trials].reverse().slice(0, 14).map((t) => (
              <tr key={t.trial} className={t.pareto ? "pareto-row" : ""}>
                <td>{t.trial}</td>
                <td>{shortTensor(String(t.params.tensor ?? ""))}</td>
                <td>{t.n_columns}</td>
                <td className={t.loop < 0.5 ? "ok" : ""}>{pct(t.loop)}</td>
                <td>{num(t.kl, 5)}</td>
                <td>{t.pareto ? "◆ pareto" : t.trial === state.currentTrial ? "…" : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </div>
  );
}
