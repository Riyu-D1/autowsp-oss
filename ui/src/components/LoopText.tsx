/** Token stream with repeated-n-gram loop spans highlighted in red. */

import { StatusPill } from "./bits";

export interface GenView {
  tokens: { text: string; loop: boolean }[];
  status: string | null;
  done: boolean;
}

export function LoopText({ gen }: { gen: GenView }) {
  return (
    <div className="looptext" aria-live="polite">
      {gen.tokens.map((t, i) =>
        t.loop ? (
          <span key={i} className="tok loop" title="inside a repeated n-gram">
            {t.text}
          </span>
        ) : (
          <span key={i} className="tok">
            {t.text}
          </span>
        )
      )}
      {!gen.done && <span className="caret" />}
      {gen.done && gen.status && (
        <span className="gen-status">
          <StatusPill status={gen.status} />
        </span>
      )}
    </div>
  );
}
