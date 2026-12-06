/** Top chrome: brand, replay stage, key metrics, and transport controls. */

import type { Meta } from "../types";
import type { ReplayControls } from "../replay";
import { num, pct } from "../store";
import { MetricChip, ProgressBar } from "./bits";

const STAGE_LABEL: Record<string, string> = {
  idle: "idle",
  loading: "loading model",
  splits: "splits",
  doctor: "doctor",
  diagnose: "diagnose",
  causal: "causal probes",
  search: "edit search",
  commit: "commit",
  samples: "before/after",
  report: "report",
  done: "done",
  error: "error",
  replay: "replay",
};

export function TopBar({
  meta,
  stage,
  stageMsg,
  progress,
  connected,
  loopRate,
  trials,
  bestKl,
  verdict,
  replayCtl,
}: {
  meta: Meta | null;
  stage: string;
  stageMsg: string;
  progress: { done: number; total: number } | null;
  connected: string;
  loopRate: number | null;
  trials: number;
  bestKl: number | null;
  verdict: string | null;
  replayCtl: ReplayControls | null;
}) {
  const label = STAGE_LABEL[stage] ?? stage;
  return (
    <header className="topbar">
      <div className="brand">
        <svg viewBox="0 0 32 32" className="brand-mark" aria-hidden="true">
          <circle cx="16" cy="16" r="13" fill="none" stroke="var(--acc)" strokeWidth="1.6" opacity=".85" />
          <circle cx="16" cy="16" r="4.5" fill="var(--acc)" />
          <circle cx="9" cy="11" r="1.6" fill="var(--acc)" opacity=".7" />
          <circle cx="23" cy="10" r="1.6" fill="var(--acc)" opacity=".7" />
          <circle cx="24" cy="21" r="1.6" fill="var(--acc)" opacity=".7" />
        </svg>
        <div>
          <div className="brand-name">AutoWSP</div>
          <div className="brand-sub">
            {meta?.demo ? "toy replay fixture" : meta?.model ?? "local research UI"}
          </div>
        </div>
      </div>

      <div className={`stage stage-${stage}`} aria-live="polite">
        <span className="stage-dot" aria-hidden="true" />
        <span className="stage-name">{label}</span>
        {stageMsg && <span className="stage-msg">{stageMsg}</span>}
        {progress && <ProgressBar done={progress.done} total={progress.total} />}
      </div>

      <div className="chips">
        <MetricChip label="loop rate" value={pct(loopRate)} tone={loopRate != null && loopRate < 0.5 ? "ok" : "bad"} />
        <MetricChip label="trials" value={String(trials)} />
        <MetricChip label="best KL" value={num(bestKl, 4)} tone="acc" />
        {verdict && (
          <MetricChip label="verdict" value={verdict.toUpperCase()} tone={verdict === "pass" ? "ok" : "bad"} />
        )}
        <span className={`conn ${connected}`} title={`event source: ${connected}`} aria-label={`event source ${connected}`} />
        {replayCtl && (
          <div className="transport" aria-label="replay controls">
            <button onClick={replayCtl.toggle} className="tbtn" title={replayCtl.playing ? "pause replay" : "play replay"}>
              {replayCtl.playing ? "pause" : "play"}
            </button>
            <button onClick={replayCtl.restart} className="tbtn" title="restart replay">restart</button>
            {[1, 4, 8].map((s) => (
              <button
                key={s}
                onClick={() => replayCtl.setSpeed(s)}
                className={`tbtn ${replayCtl.speed === s ? "on" : ""}`}
                title={`${s}× speed`}
              >
                {s}×
              </button>
            ))}
            <span className="replay-time mono" title={`${replayCtl.eventCount} events`}>
              {replayCtl.position.toFixed(1)} / {replayCtl.duration.toFixed(1)}s
            </span>
          </div>
        )}
      </div>
    </header>
  );
}
