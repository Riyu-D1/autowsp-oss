/** Before/after tab: same prompt through base vs patched model. */

import { useMemo, useState } from "react";
import type { RunState } from "../store";
import { clip } from "../store";
import { LoopText } from "../components/LoopText";
import { EmptyState, Panel, StatusPill } from "../components/bits";

export function CompareView({ state }: { state: RunState }) {
  const gens = useMemo(
    () => [...state.samples.entries()].sort((a, b) => a[0] - b[0]),
    [state.v] // eslint-disable-line react-hooks/exhaustive-deps
  );
  const [sel, setSel] = useState<number | null>(null);
  const active = sel ?? gens[gens.length - 1]?.[0] ?? null;
  const g = active != null ? state.samples.get(active) : null;

  return (
    <div className="compare-view">
      <Panel
        title="generation — before vs after the patch"
        right={
          gens.length > 1 && (
            <div className="gen-tabs">
              {gens.map(([idx, gg]) => (
                <button
                  key={idx}
                  className={`tbtn ${idx === active ? "on" : ""}`}
                  onClick={() => setSel(idx)}
                  title={clip(gg.prompt, 90)}
                >
                  prompt {idx + 1}
                </button>
              ))}
            </div>
          )
        }
        className="grow"
      >
        {g ? (
          <>
            <div className="gen-prompt">{g.prompt}</div>
            <div className="gen-cols">
              <div className="gen-col">
                <div className="gen-head">
                  <span className="gen-label">base model</span>
                  {g.before.status && <StatusPill status={g.before.status} />}
                </div>
                <LoopText gen={g.before} />
              </div>
              <div className="gen-col after">
                <div className="gen-head">
                  <span className="gen-label">after patch</span>
                  {g.after.status && <StatusPill status={g.after.status} />}
                </div>
                {g.after.tokens.length || g.after.done ? (
                  <LoopText gen={g.after} />
                ) : (
                  <div className="looptext dim">waiting for the patched model…</div>
                )}
              </div>
            </div>
          </>
        ) : (
          <EmptyState title="no generations yet">
            sample outputs stream here after the search commits a candidate —
            looped spans glow red
          </EmptyState>
        )}
      </Panel>
    </div>
  );
}
