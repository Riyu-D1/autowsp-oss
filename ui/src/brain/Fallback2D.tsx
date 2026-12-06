/**
 * 2D canvas fallback for the brain view when WebGL is unavailable:
 * the same layer stack drawn as ellipses with column dots, pulses and
 * edit flares animated on requestAnimationFrame.
 */

import { useEffect, useMemo, useRef } from "react";
import type { RunState } from "../store";

const ACC = "#4be3c3";
const HOT = "#ffd166";

export function Fallback2D({ state }: { state: RunState }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const st = useRef(state);
  st.current = state;
  const pulses = useRef(new Map<number, { seq: number; t0: number }>());
  const strengths = useRef(new Map<string, number>());

  const n = Math.max(1, state.model?.num_layers ?? 8);
  const maxNorm = Math.max(1e-6, ...state.colMax.values());
  const inFeat = Math.max(
    8,
    ...Object.values(state.model?.tensors ?? {}).map((s) => s[1] ?? 64)
  );
  const deps = useMemo(() => ({ n, inFeat }), [n, inFeat]);

  useEffect(() => {
    const cv = ref.current!;
    const ctx = cv.getContext("2d")!;
    let raf = 0;
    const draw = (tms: number) => {
      const t = tms / 1000;
      const s = st.current;
      const W = (cv.width = cv.clientWidth * devicePixelRatio);
      const H = (cv.height = cv.clientHeight * devicePixelRatio);
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#05070b";
      ctx.fillRect(0, 0, W, H);

      const nL = deps.n;
      const cy = H * 0.5;
      const cx = W * 0.44;
      const stackH = Math.min(H * 0.78, nL * 56 * devicePixelRatio);
      const rot = Math.sin(t * 0.14) * 0.10;

      // new pulses: layerPulse stores the event seq; remember the wall
      // time each layer last pulsed so rings can decay
      for (const [l, seq] of s.layerPulse) {
        const prev = pulses.current.get(l) ?? { seq: -1, t0: 0 };
        if (seq > prev.seq) pulses.current.set(l, { seq, t0: t });
      }

      for (let i = 0; i < nL; i++) {
        const yy = cy - stackH / 2 + (i / Math.max(1, nL - 1)) * stackH;
        const prof = 0.66 + 0.34 * Math.sin(Math.PI * (0.06 + 0.88 * (i / Math.max(1, nL - 1))));
        const r = W * 0.20 * prof * (1 + 0.02 * Math.sin(t * 1.2 + i));
        const squash = 0.24 + Math.abs(rot);
        const ox = Math.sin((i / Math.max(1, nL - 1)) * 4.7) * 18 * devicePixelRatio;
        const pt = pulses.current.get(i);
        const pulse = pt ? Math.max(0, 1 - (t - pt.t0) / 1.4) : 0;

        ctx.save();
        ctx.translate(cx + ox, yy);
        ctx.scale(1, squash);
        // disc
        const g = ctx.createRadialGradient(0, 0, 0, 0, 0, r);
        g.addColorStop(0, "rgba(75,227,195,0.10)");
        g.addColorStop(0.8, "rgba(75,227,195,0.03)");
        g.addColorStop(1, "rgba(75,227,195,0.30)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(0, 0, r, 0, Math.PI * 2);
        ctx.fill();
        // rim (brightens on pulse)
        ctx.strokeStyle = `rgba(75,227,195,${0.45 + 0.5 * pulse})`;
        ctx.lineWidth = (1.4 + 2.2 * pulse) * devicePixelRatio;
        ctx.beginPath();
        ctx.arc(0, 0, r, 0, Math.PI * 2);
        ctx.stroke();

        // columns
        const S = 120;
        for (let k = 0; k < S; k++) {
          const a = k * 2.399963;
          const rr = r * Math.sqrt((k + 0.5) / S) * 0.96;
          const j = Math.round((k / (S - 1)) * (deps.inFeat - 1));
          const key = `${i}:${j}`;
          const c = s.cols.get(key);
          const goal = c?.live ? Math.min(1, c.norm / maxNorm) : 0;
          const cur = strengths.current.get(key) ?? 0;
          const nv = cur + (goal - cur) * 0.12;
          strengths.current.set(key, nv);
          const shimmer = 0.5 + 0.5 * Math.sin(t * 1.4 + k * 0.7 + i);
          const rad = (1.2 + shimmer + nv * 3.2) * devicePixelRatio;
          ctx.fillStyle =
            nv > 0.02
              ? c?.committed
                ? ACC
                : HOT
              : `rgba(90,140,190,${0.25 + 0.35 * shimmer})`;
          ctx.beginPath();
          ctx.arc(Math.cos(a) * rr, Math.sin(a) * rr, rad, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [deps, maxNorm]);

  return <canvas ref={ref} className="brain-2d" />;
}
