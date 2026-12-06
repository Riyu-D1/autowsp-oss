/** App shell: navigation, replay pump, backend client, and view routing. */

import { useEffect, useMemo, useReducer, useState } from "react";
import sampleEventsJson from "./demo/sample-events.json";
import { initialState, reduce, type RunState } from "./store";
import { useAutowspApi } from "./api";
import { useReplay } from "./replay";
import type { WspEvent } from "./types";
import { TopBar } from "./components/TopBar";
import { Ticker } from "./components/Ticker";
import { BrainView } from "./views/BrainView";
import { GraphView } from "./views/GraphView";
import { SearchView } from "./views/SearchView";
import { CompareView } from "./views/CompareView";
import { ReportView } from "./views/ReportView";
import { CompressionView } from "./views/CompressionView";
import { TaskPacksView } from "./views/TaskPacksView";

type Tab =
  | "brain"
  | "deltas"
  | "search"
  | "compare"
  | "report"
  | "compression"
  | "taskpacks";

const TABS: { id: Tab; label: string }[] = [
  { id: "brain", label: "Brain" },
  { id: "deltas", label: "ΔW" },
  { id: "search", label: "Search" },
  { id: "compare", label: "Compare" },
  { id: "report", label: "Run report" },
  { id: "compression", label: "Compression" },
  { id: "taskpacks", label: "Task packs" },
];

const SAMPLE_EVENTS = sampleEventsJson as WspEvent[];

const validTab = (h: string): Tab =>
  (TABS.some((t) => t.id === h) ? h : "brain") as Tab;

export function App() {
  const [state, dispatch] = useReducer(reduce, initialState);
  const [tab, setTabRaw] = useState<Tab>(() =>
    validTab(window.location.hash.replace(/^#/, "")),
  );
  const [apiKey, setApiKey] = useState("");
  const backend = useAutowspApi(apiKey);
  const replay = useReplay(SAMPLE_EVENTS, dispatch);

  const setTab = (t: Tab) => {
    setTabRaw(t);
    window.location.hash = t;
  };

  useEffect(() => {
    const onHash = () => setTabRaw(validTab(window.location.hash.replace(/^#/, "")));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    dispatch({
      type: "meta",
      meta: {
        mode: "replay",
        demo: true,
        model: "demo-qwen2-tiny",
        benchmark: "toy-replay",
        trials: 12,
        n_events: SAMPLE_EVENTS.length,
        schema: 1,
      },
    });
    dispatch({ type: "conn", connected: "live" });
  }, []);

  const bestKl = useMemo(() => {
    if (!state.trials.length) return null;
    return Math.min(...state.trials.map((t) => t.kl));
  }, [state.v]); // eslint-disable-line react-hooks/exhaustive-deps

  const view = (s: RunState) => {
    switch (tab) {
      case "brain":
        return <BrainView state={s} />;
      case "deltas":
        return <GraphView state={s} />;
      case "search":
        return <SearchView state={s} />;
      case "compare":
        return <CompareView state={s} />;
      case "report":
        return <ReportView state={s} />;
      case "compression":
        return <CompressionView backend={backend} apiKey={apiKey} setApiKey={setApiKey} />;
      case "taskpacks":
        return <TaskPacksView />;
    }
  };

  const onTabKeyDown = (e: React.KeyboardEvent<HTMLElement>) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft" && e.key !== "Home" && e.key !== "End") return;
    e.preventDefault();
    const i = TABS.findIndex((t) => t.id === tab);
    const next =
      e.key === "Home"
        ? 0
        : e.key === "End"
          ? TABS.length - 1
          : (i + (e.key === "ArrowRight" ? 1 : -1) + TABS.length) % TABS.length;
    setTab(TABS[next].id);
    document.getElementById(`tab-${TABS[next].id}`)?.focus();
  };

  return (
    <div className="app">
      <a className="skip-link" href="#main-view">
        Skip to content
      </a>
      <TopBar
        meta={state.meta}
        stage={state.stage}
        stageMsg={state.stageMsg}
        progress={state.progress}
        connected={state.connected}
        loopRate={state.diag.done?.loop_rate ?? null}
        trials={state.trials.length}
        bestKl={bestKl}
        verdict={state.cert?.verdict ?? state.report?.verdict ?? null}
        replayCtl={replay}
      />
      <nav className="tabs" role="tablist" aria-label="AutoWSP views" onKeyDown={onTabKeyDown}>
        {TABS.map((t) => (
          <button
            key={t.id}
            id={`tab-${t.id}`}
            role="tab"
            aria-selected={tab === t.id}
            aria-controls="main-view"
            tabIndex={tab === t.id ? 0 : -1}
            className={`tab ${tab === t.id ? "on" : ""}`}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>
      <main className="view" id="main-view" role="tabpanel" aria-labelledby={`tab-${tab}`}>
        {view(state)}
      </main>
      <Ticker events={state.ticker} label="DEMO REPLAY" />
    </div>
  );
}
