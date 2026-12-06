/** Client for the current OSS local API (`autowsp serve`). */

import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ApiHealth,
  ApiJob,
  ApiMethods,
  BenchResultSummary,
} from "./types";

const API_BASE = (import.meta.env.VITE_AUTOWSP_API ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  constructor(message: string, status = 0) {
    super(message);
    this.status = status;
  }
}

async function request<T>(
  path: string,
  apiKey: string,
  init?: RequestInit,
): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body) headers.set("Content-Type", "application/json");
  if (apiKey) headers.set("X-API-Key", apiKey);
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch {
    throw new ApiError("local API unreachable — start it with `autowsp serve`");
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : detail;
    } catch {
      /* keep HTTP status */
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export interface CompressJobInput {
  model: string;
  method: string;
  bits: number;
}

export interface EvalJobInput {
  model: string;
  benchmark: string;
  n: number;
}

export interface BackendState {
  status: "loading" | "online" | "offline";
  health: ApiHealth | null;
  methods: ApiMethods | null;
  results: BenchResultSummary | null;
  resultsError: string | null;
  error: string | null;
  jobs: ApiJob[];
  refresh: () => Promise<void>;
  startCompress: (input: CompressJobInput) => Promise<void>;
  startEval: (input: EvalJobInput) => Promise<void>;
}

export function useAutowspApi(apiKey: string): BackendState {
  const [status, setStatus] = useState<BackendState["status"]>("loading");
  const [health, setHealth] = useState<ApiHealth | null>(null);
  const [methods, setMethods] = useState<ApiMethods | null>(null);
  const [results, setResults] = useState<BenchResultSummary | null>(null);
  const [resultsError, setResultsError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<ApiJob[]>([]);
  const active = useRef(true);

  const refreshJob = useCallback(
    async (id: string) => {
      try {
        const job = await request<ApiJob>(`/jobs/${id}`, apiKey);
        if (!active.current) return;
        setJobs((rows) => rows.map((j) => (j.id === id ? job : j)));
        return job;
      } catch {
        return null;
      }
    },
    [apiKey],
  );

  const refresh = useCallback(async () => {
    try {
      const h = await request<ApiHealth>("/health", apiKey);
      if (!active.current) return;
      setHealth(h);
      setStatus("online");
      setError(null);
      const [m, r] = await Promise.allSettled([
        request<ApiMethods>("/methods", apiKey),
        request<BenchResultSummary>("/results", apiKey),
      ]);
      if (!active.current) return;
      if (m.status === "fulfilled") setMethods(m.value);
      if (r.status === "fulfilled") {
        setResults(r.value);
        setResultsError(null);
      } else {
        setResults(null);
        setResultsError(
          r.reason instanceof ApiError
            ? r.reason.message
            : "no bench results directory configured",
        );
      }
    } catch (e) {
      if (!active.current) return;
      setStatus("offline");
      setHealth(null);
      setMethods(null);
      setResults(null);
      setError(e instanceof Error ? e.message : "local API unreachable");
    }
  }, [apiKey]);

  useEffect(() => {
    active.current = true;
    refresh();
    const id = window.setInterval(refresh, 10000);
    return () => {
      active.current = false;
      window.clearInterval(id);
    };
  }, [refresh]);

  useEffect(() => {
    const pending = jobs.filter((j) => j.status === "queued" || j.status === "running");
    if (!pending.length) return;
    const id = window.setInterval(() => {
      for (const j of pending) void refreshJob(j.id);
    }, 1800);
    return () => window.clearInterval(id);
  }, [jobs, refreshJob]);

  const submit = useCallback(
    async (kind: "compress" | "eval", body: object) => {
      const job = await request<ApiJob>(`/jobs/${kind}`, apiKey, {
        method: "POST",
        body: JSON.stringify(body),
      });
      setJobs((rows) => [job, ...rows.filter((j) => j.id !== job.id)]);
      window.setTimeout(() => void refreshJob(job.id), 300);
    },
    [apiKey, refreshJob],
  );

  const startCompress = useCallback(
    async (input: CompressJobInput) => {
      await submit("compress", input);
    },
    [submit],
  );

  const startEval = useCallback(
    async (input: EvalJobInput) => {
      await submit("eval", input);
    },
    [submit],
  );

  return {
    status,
    health,
    methods,
    results,
    resultsError,
    error,
    jobs,
    refresh,
    startCompress,
    startEval,
  };
}
