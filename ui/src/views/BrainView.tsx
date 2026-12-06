/** Brain tab: WebGL brain + HUD overlays (model card, legend, hint). */

import { useMemo, useState } from "react";
import { BrainScene } from "../brain/BrainScene";
import { Fallback2D } from "../brain/Fallback2D";
import type { RunState } from "../store";
import { fmtParams, shortTensor } from "../store";
import { EmptyState } from "../components/bits";

function webglAvailable(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}

export function BrainView({ state }: { state: RunState }) {
  const [gl] = useState(webglAvailable);
  const m = state.model;
  const edits = useMemo(
    () => [...state.cols.values()].filter((c) => c.live).length,
    [state.v] // eslint-disable-line react-hooks/exhaustive-deps
  );
  const tensors = Object.keys(m?.tensors ?? {});

  return (
    <div className="brain-view">
      {gl ? <BrainScene state={state} /> : <Fallback2D state={state} />}

      <div className="hud hud-left">
        <div className="hud-card">
          <div className="hud-title">{m?.model_id ?? "no model yet"}</div>
          {m ? (
            <div className="hud-grid">
              <span>layers</span>
              <b>{m.num_layers}</b>
              <span>hidden</span>
              <b>{m.hidden_size}</b>
              <span>params</span>
              <b>{fmtParams(m.params)}</b>
              <span>tensors</span>
              <b>{tensors.map(shortTensor).join(" · ") || "—"}</b>
            </div>
          ) : (
            <EmptyState title="waiting for model_loaded" />
          )}
        </div>
      </div>

      <div className="hud hud-right">
        <div className="legend">
          <div><i className="dot dot-acc" /> layer pulse — probe / edit</div>
          <div><i className="dot dot-hot" /> edited columns ∝ ‖ΔW‖</div>
          <div><i className="dot dot-commit" /> committed edit</div>
          <div className="legend-note">
            {edits} live column{edits === 1 ? "" : "s"}
          </div>
        </div>
      </div>

      <div className="hud hud-bottom">
        <span className="hint">drag to orbit · scroll to zoom</span>
        {!gl && <span className="hint">2D fallback — WebGL unavailable</span>}
      </div>
    </div>
  );
}
