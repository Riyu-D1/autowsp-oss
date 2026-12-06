/** Thin uPlot wrapper: scatter series + optional Pareto line, dark themed. */

import { useEffect, useMemo, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

export interface ScatterSeries {
  label: string;
  color: string;
  /** connected line instead of points (pareto front) */
  line?: boolean;
  pts: { x: number; y: number; tip?: string }[];
}

export function Scatter({
  series,
  height = 360,
  xLabel,
  yLabel,
}: {
  series: ScatterSeries[];
  height?: number;
  xLabel: string;
  yLabel: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);

  const data = useMemo<uPlot.AlignedData>(() => {
    const xs = new Set<number>();
    for (const s of series) for (const p of s.pts) xs.add(p.x);
    const x = [...xs].sort((a, b) => a - b);
    const pos = new Map(x.map((v, i) => [v, i]));
    const cols: (number | null)[][] = [];
    for (const s of series) {
      const col: (number | null)[] = new Array(x.length).fill(null);
      for (const p of s.pts) col[pos.get(p.x)!] = p.y;
      cols.push(col);
    }
    return [x, ...cols] as uPlot.AlignedData;
  }, [series]);

  const options = useMemo<uPlot.Options>(
    () => ({
      width: 640,
      height,
      legend: { show: true, live: false },
      cursor: { show: true, points: { size: 9 } },
      scales: { x: { time: false }, y: { auto: true } },
      axes: [
        {
          label: xLabel,
          labelSize: 14,
          stroke: "#8794ad",
          grid: { stroke: "#161d2e", width: 1 },
          ticks: { stroke: "#263353" },
          font: "11px ui-monospace, SF Mono, Menlo, monospace",
        },
        {
          label: yLabel,
          labelSize: 14,
          stroke: "#8794ad",
          grid: { stroke: "#161d2e", width: 1 },
          ticks: { stroke: "#263353" },
          font: "11px ui-monospace, SF Mono, Menlo, monospace",
          values: (_u, splits) =>
            splits.map((v) =>
              Math.abs(v) < 0.01 ? v.toExponential(1) : String(v)
            ),
        },
      ],
      series: [
        { label: xLabel, value: (_u, v) => (v == null ? "—" : v.toPrecision(3)) },
        ...series.map<uPlot.Series>((s) => ({
          label: s.label,
          stroke: s.color,
          width: 1.5,
          paths: s.line
            ? uPlot.paths.linear!()
            : uPlot.paths.points!(),
          points: s.line
            ? { show: false }
            : {
                show: true,
                size: 7,
                stroke: s.color,
                fill: "rgba(6,8,12,.9)",
                width: 2,
              },
        })),
      ],
    }),
    [series, height, xLabel, yLabel]
  );

  useEffect(() => {
    if (!ref.current) return;
    const u = new uPlot(options, data, ref.current);
    plot.current = u;
    const ro = new ResizeObserver(() => {
      const w = ref.current?.clientWidth ?? 640;
      u.setSize({ width: w, height });
    });
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      u.destroy();
      plot.current = null;
    };
  }, [options, data, height]);

  return <div ref={ref} className="scatter" />;
}
