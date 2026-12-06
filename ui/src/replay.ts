/** Client-side replay clock for a bundled or user-supplied event log. */

import { useEffect, useMemo, useRef, useState, type Dispatch } from "react";
import type { Action } from "./store";
import type { WspEvent } from "./types";

export function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(
    () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false,
  );
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  return reduced;
}

export interface ReplayControls {
  playing: boolean;
  speed: number;
  position: number;
  duration: number;
  eventCount: number;
  toggle: () => void;
  restart: () => void;
  setSpeed: (speed: number) => void;
}

export function useReplay(
  events: WspEvent[],
  dispatch: Dispatch<Action>,
): ReplayControls {
  const reduced = usePrefersReducedMotion();
  const [playing, setPlaying] = useState(!reduced);
  const [speed, setSpeed] = useState(4);
  const [position, setPosition] = useState(0);
  const index = useRef(0);
  const elapsed = useRef(0);
  const startTs = events[0]?.ts ?? 0;
  const duration = Math.max(0, (events[events.length - 1]?.ts ?? startTs) - startTs);

  useEffect(() => {
    if (reduced) setPlaying(false);
  }, [reduced]);

  useEffect(() => {
    index.current = 0;
    elapsed.current = 0;
    setPosition(0);
  }, [events]);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      elapsed.current += 0.1 * speed;
      const batch: WspEvent[] = [];
      while (
        index.current < events.length &&
        events[index.current].ts - startTs <= elapsed.current
      ) {
        batch.push(events[index.current]);
        index.current += 1;
      }
      if (batch.length) dispatch({ type: "batch", events: batch });
      setPosition(Math.min(duration, elapsed.current));
      if (index.current >= events.length) setPlaying(false);
    }, 100);
    return () => window.clearInterval(id);
  }, [playing, speed, events, startTs, duration, dispatch]);

  return useMemo(
    () => ({
      playing,
      speed,
      position,
      duration,
      eventCount: events.length,
      toggle: () => {
        if (!playing && index.current >= events.length) {
          index.current = 0;
          elapsed.current = 0;
          dispatch({ type: "reset" });
          setPosition(0);
        }
        setPlaying((p) => !p);
      },
      restart: () => {
        index.current = 0;
        elapsed.current = 0;
        dispatch({ type: "reset" });
        setPosition(0);
        setPlaying(true);
      },
      setSpeed,
    }),
    [playing, speed, position, duration, events.length, dispatch],
  );
}
