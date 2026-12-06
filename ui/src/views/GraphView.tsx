/**
 * Graph tab: left = layer × column ΔW heatmap (canvas), right = the
 * node-link graph of layers coloured by loop-direction strength.
 * Click a layer row/node to focus its latest ΔW heatmap.
 */

import { useMemo, useRef, useState, useEffect } from "react";
import type { RunState, HeatState } from "../store";
import { num, shortTensor } from "../store";
import { EmptyState, Panel } from "../components/bits";

/** inferno-ish ramp: dark slate -> accent -> hot white */
function ramp(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t));
  const stops: [number, [number, number, number]][] = [
    [0, [18, 28, 48]],
    [0.35, [38, 110, 140]],
    [0.65, [75, 227, 195]],
    [0.85, [255, 209, 102]],
    [1, [255, 255, 240]],
  ];
  for (let i = 1; i < stops.length; i++) {
    if (x <= stops[i][0]) {
      const f = (x - stops[i - 1][0]) / (stops[i][0] - stops[i - 1][0]);
      const a = stops[i - 1][1];
      const b = stops[i][1];
      return [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
      ];
    }
  }
  return [255, 255, 240];
}

function HeatCanvas({
  heat,
  maxNorm,
}: {
  heat: HeatState;
  maxNorm: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!;
    const ctx = cv.getContext("2d")!;
    const { heat_rows: R, heat_cols: C, heatmap } = heat;
    const cell = Math.max(3, Math.min(10, Math.floor(360 / Math.max(R, C))));
    cv.width = C * cell;
    cv.height = R * cell;
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        const v = heatmap[r * C + c] / (heat.heat_max || maxNorm || 1);
        const [rr, gg, bb] = ramp(v);
        ctx.fillStyle = `rgb(${rr | 0},${gg | 0},${bb | 0})`;
        ctx.fillRect(c * cell, r * cell, cell, cell);
      }
    }
  }, [heat, maxNorm]);
  return <canvas ref={ref} className="heat-canvas" />;
}

function ColMatrix({
  state,
  selected,
  onSelect,
}: {
  state: RunState;
  selected: number | null;
  onSelect: (l: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const n = state.model?.num_layers ?? 0;
  const inFeat = Math.max(
    8,
    ...Object.values(state.model?.tensors ?? {}).map((s) => s[1] ?? 64)
  );
  const maxNorm = Math.max(1e-6, ...state.colMax.values());

  useEffect(() => {
    const cv = ref.current;
    if (!cv || n === 0) return;
    const ctx = cv.getContext("2d")!;
    const CW = 64; // column buckets
    const W = (cv.width = cv.clientWidth * devicePixelRatio);
    const rowH = Math.max(14 * devicePixelRatio, Math.min(34 * devicePixelRatio, (cv.clientHeight || 320) * devicePixelRatio / Math.max(n, 1)));
    const H = rowH * n;
    cv.height = H;
    ctx.fillStyle = "#0a0e15";
    ctx.fillRect(0, 0, W, H);
    const cw = W / CW;
    for (const [key, norm] of state.colMax) {
      const i = key.indexOf(":");
      const l = Number(key.slice(0, i));
      const j = Number(key.slice(i + 1));
      const bucket = Math.min(CW - 1, Math.floor((j / inFeat) * CW));
      const [r, g, b] = ramp(norm / maxNorm);
      ctx.fillStyle = `rgb(${r | 0},${g | 0},${b | 0})`;
      ctx.fillRect(bucket * cw, l * rowH + 1, cw - 1, rowH - 2);
    }
    // labels + selection
    ctx.font = `${10 * devicePixelRatio}px ui-monospace, Menlo, monospace`;
    for (let l = 0; l < n; l++) {
      ctx.fillStyle = "#4d5a75";
      ctx.fillText(`L${l}`, 4 * devicePixelRatio, l * rowH + rowH * 0.68);
      if (l === selected) {
        ctx.strokeStyle = "#4be3c3";
        ctx.lineWidth = devicePixelRatio;
        ctx.strokeRect(1, l * rowH + 1, W - 2, rowH - 2);
      }
    }
  }, [state.v, n, inFeat, maxNorm, selected, state.colMax]);

  return (
    <canvas
      ref={ref}
      className="colmatrix"
      onClick={(e) => {
        const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
        const l = Math.floor(
          ((e.clientY - rect.top) / rect.height) * Math.max(1, n)
        );
        onSelect(Math.max(0, Math.min(n - 1, l)));
      }}
    />
  );
}

function LayerGraph({
  state,
  selected,
  onSelect,
}: {
  state: RunState;
  selected: number | null;
  onSelect: (l: number) => void;
}) {
  const n = state.model?.num_layers ?? 0;
  const norms = state.diag.done?.dir_norms?.residual ?? [];
  const maxDir = Math.max(1e-6, ...norms);
  const probeDelta = useMemo(() => {
    const m = new Map<number, number>();
    for (const p of state.probes) m.set(p.layer, Math.max(m.get(p.layer) ?? 0, p.d_fail));
    return m;
  }, [state.v]); // eslint-disable-line react-hooks/exhaustive-deps
  const H = 520;
  const pad = 34;

  if (n === 0) return <EmptyState title="no model yet" />;
  const y = (l: number) => pad + (l / Math.max(1, n - 1)) * (H - 2 * pad);
  return (
    <svg viewBox={`0 0 120 ${H}`} className="layergraph" role="img" aria-label="layer graph">
      {Array.from({ length: n - 1 }, (_, i) => (
        <line
          key={i}
          x1={60}
          y1={y(i)}
          x2={60}
          y2={y(i + 1)}
          stroke="#263353"
          strokeWidth={2}
        />
      ))}
      {Array.from({ length: n }, (_, l) => {
        const dn = norms[l] ?? 0;
        const r = 7 + 14 * (dn / maxDir);
        const probed = state.probeHit.has(l);
        const [rr, gg, bb] = ramp(Math.min(1, dn / maxDir));
        return (
          <g key={l} onClick={() => onSelect(l)} style={{ cursor: "pointer" }}>
            <circle
              cx={60}
              cy={y(l)}
              r={r}
              fill={`rgb(${rr | 0},${gg | 0},${bb | 0})`}
              fillOpacity={0.85}
              stroke={selected === l ? "#fff" : probed ? "#ffd166" : "#263353"}
              strokeWidth={selected === l ? 2.4 : probed ? 2 : 1}
            />
            <text x={20} y={y(l) + 3.5} fill="#8794ad" fontSize={10} fontFamily="ui-monospace, Menlo, monospace">
              L{l}
            </text>
            {(probeDelta.get(l) ?? 0) > 0 && (
              <text x={86} y={y(l) + 3.5} fill="#ffd166" fontSize={9} fontFamily="ui-monospace, Menlo, monospace">
                {num(probeDelta.get(l), 2)}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

export function GraphView({ state }: { state: RunState }) {
  const [selected, setSelected] = useState<number | null>(null);
  const n = state.model?.num_layers ?? 0;
  const sel = selected ?? (state.probes.length ? state.probes[state.probes.length - 1].layer : Math.floor((n - 1) / 2));
  const heats = [...state.heatmaps.values()]
    .filter((h) => h.layer === sel)
    .sort((a, b) => b.seq - a.seq);
  const heat = heats[0] ?? null;
  const maxNorm = Math.max(1e-6, ...state.colMax.values());

  return (
    <div className="graph-view">
      <Panel title="ΔW magnitude — layer × column" className="grow">
        {state.colMax.size === 0 ? (
          <EmptyState title="no edits yet">
            run a search — column edits land here as a heatmap
          </EmptyState>
        ) : (
          <ColMatrix state={state} selected={sel} onSelect={setSelected} />
        )}
        <div className="ramp">
          <span>0</span>
          <div className="ramp-bar" />
          <span>‖ΔW‖ {num(maxNorm, 3)}</span>
        </div>
      </Panel>

      <Panel title="layers — direction strength" className="side">
        <LayerGraph state={state} selected={sel} onSelect={setSelected} />
      </Panel>

      <Panel title={`L${sel} latest ΔW ${heat ? `(${shortTensor(heat.tensor)})` : ""}`} className="wide">
        {heat ? (
          <HeatCanvas heat={heat} maxNorm={maxNorm} />
        ) : (
          <EmptyState title={`no ΔW captured on layer ${sel}`}>
            probes and trials paint their weight deltas here
          </EmptyState>
        )}
        {heat && (
          <div className="heat-meta">
            {heat.tensor} · {heat.shape.join("×")} · {heat.columns.length} cols ·
            max {num(heat.heat_max, 4)}
          </div>
        )}
      </Panel>
    </div>
  );
}
