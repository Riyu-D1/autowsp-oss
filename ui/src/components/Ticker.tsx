/** Bottom strip: the last meaningful events, newest on the right. */

import { describeEvent } from "../store";
import type { WspEvent } from "../types";

export function Ticker({
  events,
  label = "LIVE",
}: {
  events: WspEvent[];
  label?: string;
}) {
  const items = events
    .map((ev) => ({ seq: ev.seq, text: describeEvent(ev) }))
    .filter((x) => x.text)
    .slice(-14);
  return (
    <div className="ticker" aria-label="event log">
      <span className="ticker-label">{label}</span>
      <div className="ticker-items">
        {items.map((it) => (
          <span key={it.seq} className="ticker-item">
            {it.text}
          </span>
        ))}
      </div>
    </div>
  );
}
