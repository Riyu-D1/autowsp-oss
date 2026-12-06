/**
 * Central run-state reducer: one WspEvent stream -> the state every view
 * renders. Events arrive in animation-frame batches; `v` bumps per batch
 * so views can memo on it. Column edits live in Maps keyed `layer:col`
 * (and `layer:tensor` for heatmaps) — mutated in place, cheap at 60fps.
 */

import type {
  BenchDone,
  BenchMethod,
  CausalProbe,
  Certificate,
  Commit,
  Diagnose,
  Meta,
  ModelLoaded,
  ParetoRow,
  Report,
  Revert,
  RunStatus,
  SampleOutput,
  SearchDone,
  TrialEnd,
  TrialStart,
  WeightEdit,
  WeightsDelta,
  WspEvent,
} from "./types";

export interface ColState {
  norm: number;
  live: boolean; // still applied (false after revert -> fades out)
  committed: boolean;
  seq: number;
}

export interface HeatState extends WeightEdit {
  seq: number;
}

export interface ProbeState extends CausalProbe {
  seq: number;
}

export interface TrialRow {
  trial: number;
  params: Record<string, unknown>;
  layers: number[];
  n_columns: number;
  loop: number;
  kl: number;
  score: Record<string, number>;
  pareto: boolean;
}

export interface SampleGen {
  prompt: string;
  before: { tokens: { text: string; loop: boolean }[]; status: string | null; done: boolean };
  after: { tokens: { text: string; loop: boolean }[]; status: string | null; done: boolean };
}

export interface RunState {
  v: number;
  meta: Meta | null;
  connected: "connecting" | "live" | "closed";
  stage: string;
  stageMsg: string;
  progress: { done: number; total: number } | null;
  model: ModelLoaded | null;
  diag: {
    samples: { idx: number; status: string; prompt?: string }[];
    running: Record<string, number>;
    done: Diagnose | null;
    doctor: { idx: number; status: string; prompt?: string }[];
  };
  probes: ProbeState[];
  trials: TrialRow[];
  currentTrial: number | null;
  searchDone: SearchDone | null;
  cols: Map<string, ColState>; // "layer:col"
  colMax: Map<string, number>; // peak ||dW|| per col for the heat view
  heatmaps: Map<string, HeatState>; // "layer:tensor"
  layerPulse: Map<number, number>; // layer -> seq of last pulse
  probeHit: Set<number>;
  commit: Commit | null;
  committed: boolean;
  cert: Certificate | null;
  report: Report["summary"] | null;
  samples: Map<number, SampleGen>;
  bench: { rows: Record<string, Record<string, unknown>>; done: BenchDone | null };
  ticker: WspEvent[];
}

/** Pristine state each call — `initialState` itself gets mutated in place
 * by apply(), so resets must build a fresh object, not copy it. */
export function freshState(): RunState {
  return {
    v: 0,
    meta: null,
    connected: "connecting",
    stage: "idle",
    stageMsg: "waiting for events",
    progress: null,
    model: null,
    diag: { samples: [], running: {}, done: null, doctor: [] },
    probes: [],
    trials: [],
    currentTrial: null,
    searchDone: null,
    cols: new Map(),
    colMax: new Map(),
    heatmaps: new Map(),
    layerPulse: new Map(),
    probeHit: new Set(),
    commit: null,
    committed: false,
    cert: null,
    report: null,
    samples: new Map(),
    bench: { rows: {}, done: null },
    ticker: [],
  };
}

export const initialState: RunState = freshState();

export type Action =
  | { type: "meta"; meta: Meta }
  | { type: "conn"; connected: RunState["connected"] }
  | { type: "reset" }
  | { type: "batch"; events: WspEvent[] };

const TICKER_MAX = 30;

export function reduce(state: RunState, action: Action): RunState {
  switch (action.type) {
    case "meta":
      return { ...state, meta: action.meta };
    case "conn":
      return { ...state, connected: action.connected };
    case "reset":
      return { ...freshState(), meta: state.meta, connected: state.connected };
    case "batch": {
      for (const ev of action.events) apply(state, ev);
      const t = state.ticker.concat(action.events.slice(-4));
      state.ticker = t.slice(-TICKER_MAX);
      return { ...state, v: state.v + 1 };
    }
    default:
      return state;
  }
}

function sampleGen(s: RunState, idx: number): SampleGen {
  let g = s.samples.get(idx);
  if (!g) {
    g = {
      prompt: "",
      before: { tokens: [], status: null, done: false },
      after: { tokens: [], status: null, done: false },
    };
    s.samples.set(idx, g);
  }
  return g;
}

function apply(s: RunState, ev: WspEvent): void {
  const d = ev.data as never;
  switch (ev.type) {
    case "model_loaded": {
      s.model = ev.data as unknown as ModelLoaded;
      break;
    }
    case "run_status": {
      const r = d as RunStatus;
      if (r.stage === "replay") {
        // replay looped back to the start — wipe everything derived
        const fresh = freshState();
        for (const k of Object.keys(fresh) as (keyof RunState)[]) {
          if (k !== "v" && k !== "meta" && k !== "connected") {
            (s[k] as unknown) = fresh[k];
          }
        }
      }
      s.stage = r.stage;
      s.stageMsg = r.message;
      s.progress =
        r.done != null && r.total != null ? { done: r.done, total: r.total } : null;
      break;
    }
    case "diagnose": {
      const x = d as Diagnose;
      if (x.phase === "doctor" || x.phase === "sample") {
        const rec = { idx: x.idx ?? 0, status: x.status ?? "?", prompt: x.prompt ?? undefined };
        if (x.phase === "doctor") s.diag.doctor.push(rec);
        else s.diag.samples.push(rec);
        if (x.running) s.diag.running = x.running;
        s.progress =
          x.total != null && x.idx != null ? { done: x.idx + 1, total: x.total } : s.progress;
      } else if (x.phase === "done") {
        s.diag.done = x;
      }
      break;
    }
    case "causal_probe": {
      const p = d as CausalProbe;
      s.probes.push({ ...p, seq: ev.seq });
      s.layerPulse.set(p.layer, ev.seq);
      if (p.d_fail > 0) s.probeHit.add(p.layer);
      break;
    }
    case "trial_start": {
      const t = d as TrialStart;
      s.currentTrial = t.trial;
      break;
    }
    case "trial_end": {
      const t = d as TrialEnd;
      const row: TrialRow = {
        trial: t.trial,
        params: t.params,
        layers: t.layers,
        n_columns: t.n_columns,
        loop: t.loop_proxy,
        kl: t.kl,
        score: t.score ?? {},
        pareto: false,
      };
      const i = s.trials.findIndex((r) => r.trial === row.trial);
      if (i >= 0) s.trials[i] = row;
      else s.trials.push(row);
      markPareto(s.trials);
      break;
    }
    case "weights_delta": {
      const w = d as WeightsDelta;
      const committed = w.reason === "commit";
      for (const e of w.edits) {
        s.heatmaps.set(`${e.layer}:${e.tensor}`, { ...e, seq: ev.seq });
        s.layerPulse.set(e.layer, ev.seq);
        e.columns.forEach((c, j) => {
          const norm = e.col_norms[j] ?? 0;
          const key = `${e.layer}:${c}`;
          const prev = s.cols.get(key);
          s.cols.set(key, {
            norm: Math.max(norm, prev?.committed ? prev.norm : 0),
            live: true,
            committed: committed || (prev?.committed ?? false),
            seq: ev.seq,
          });
          const m = s.colMax.get(key) ?? 0;
          if (norm > m) s.colMax.set(key, norm);
        });
      }
      break;
    }
    case "revert": {
      const r = d as Revert;
      for (const l of r.layers) {
        for (const [key, c] of s.cols) {
          if (key.startsWith(`${l}:`) && !c.committed) c.live = false;
        }
      }
      break;
    }
    case "commit": {
      const c = d as Commit;
      s.commit = c;
      s.committed = c.committed || s.committed;
      break;
    }
    case "sample_output": {
      const x = d as SampleOutput;
      const g = sampleGen(s, x.idx);
      const side = x.side === "after" ? g.after : g.before;
      if (x.phase === "begin") {
        g.prompt = x.prompt ?? "";
        side.tokens = [];
        side.done = false;
      } else if (x.phase === "token") {
        side.tokens.push({ text: x.text ?? "", loop: x.loop ?? false });
      } else if (x.phase === "end") {
        side.status = x.status ?? null;
        side.done = true;
      }
      break;
    }
    case "search_done": {
      const r = d as SearchDone;
      s.searchDone = r;
      const order = new Map(r.pareto.map((p, i) => [p.trial, i]));
      for (const t of s.trials) t.pareto = order.has(t.trial);
      s.trials.sort(
        (a, b) =>
          (order.get(a.trial) ?? 1e9) - (order.get(b.trial) ?? 1e9) ||
          a.trial - b.trial
      );
      break;
    }
    case "certificate": {
      s.cert = d as Certificate;
      break;
    }
    case "report": {
      s.report = (d as Report).summary;
      break;
    }
    case "bench_method": {
      const m = d as BenchMethod;
      if (m.row) s.bench.rows[m.name] = m.row;
      break;
    }
    case "bench_done": {
      s.bench.done = d as BenchDone;
      break;
    }
    default:
      break;
  }
}

/** Non-dominated set on (loop desc is worse, kl asc is worse): keep the front. */
export function markPareto(rows: TrialRow[]): void {
  const pareto = new Set<number>();
  for (const a of rows) {
    let dominated = false;
    for (const b of rows) {
      if (a === b) continue;
      if (b.loop <= a.loop && b.kl <= a.kl && (b.loop < a.loop || b.kl < a.kl)) {
        dominated = true;
        break;
      }
    }
    if (!dominated) pareto.add(a.trial);
  }
  for (const r of rows) r.pareto = pareto.has(r.trial);
}

/** Human-readable one-liner for the ticker. */
export function describeEvent(ev: WspEvent): string {
  const d = ev.data as Record<string, unknown>;
  switch (ev.type) {
    case "model_loaded":
      return `model loaded: ${d.model_id} — ${d.num_layers} layers, ${fmtParams(d.params as number)}`;
    case "run_status":
      return `${d.stage}: ${d.message}`;
    case "diagnose":
      if (d.phase === "done")
        return `diagnose done — loop ${pct(d.loop_rate)}, ppl ${num(d.base_ppl, 1)}`;
      return `diagnose ${d.phase} ${d.idx ?? ""}/${d.total ?? ""}: ${d.status ?? ""}`;
    case "causal_probe":
      return `probe ${num(d.idx, 0)}/${d.total}: L${d.layer} ${shortTensor(
        d.tensor as string
      )} Δfail ${signed(d.d_fail)}`;
    case "trial_start":
      return `trial ${d.trial} ${d.strategy ?? ""} ${shortTensor(d.tensor as string)}`;
    case "trial_end":
      return `trial ${d.trial} → loop ${pct(d.loop_proxy)} kl ${num(d.kl, 5)}`;
    case "weights_delta": {
      const n = ((d.edits as WeightEdit[]) ?? []).reduce(
        (a, e) => a + e.columns.length,
        0
      );
      return `ΔW ${d.reason}: ${n} cols across ${(d.edits as WeightEdit[])?.length ?? 0} layers`;
    }
    case "revert":
      return `revert (${d.reason}) layers ${(d.layers as number[])?.join(",")}`;
    case "commit":
      return d.committed
        ? `COMMITTED candidate ${d.candidate} — pplΔ ${signed(d.ppl_degradation_pct)}%`
        : `commit rolled back (${d.reason ?? "guardrails"})`;
    case "sample_output":
      return d.phase === "begin" ? `generating ${d.side}: ${clip(d.prompt, 40)}` : "";
    case "search_done":
      return `search done — ${d.trials} trials, ${(d.pareto as unknown[])?.length ?? 0} Pareto`;
    case "certificate":
      return `CERTIFICATE: ${d.verdict} ${(d.reasons as string[])?.[0] ?? ""}`;
    case "report":
      return "final report ready";
    case "bench_done":
      return `bench done — best: ${d.autowsp_best}`;
    default:
      return "";
  }
}

export const shortTensor = (t?: string | null) =>
  t === "mlp.down_proj" ? "mlp↓" : t === "self_attn.o_proj" ? "attn·o" : (t ?? "?");

export const pct = (x: unknown) =>
  x == null || typeof x !== "number" ? "—" : `${(x * 100).toFixed(1)}%`;

export const num = (x: unknown, dp = 2) =>
  x == null || typeof x !== "number" ? "—" : x.toFixed(dp);

export const signed = (x: unknown, dp = 3) =>
  x == null || typeof x !== "number" ? "—" : `${x >= 0 ? "+" : ""}${x.toFixed(dp)}`;

export const clip = (x: unknown, n: number) => {
  const s = String(x ?? "");
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
};

export function fmtParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B params`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M params`;
  return `${(n / 1e3).toFixed(0)}K params`;
}
