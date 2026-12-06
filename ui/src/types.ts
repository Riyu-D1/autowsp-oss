/**
 * Replay-event schema mirrored by the demo log, plus the small TypeScript
 * shapes used for the current local HTTP API. The OSS backend does not
 * expose the old private `/ws` stream; replay events are a client-side
 * visualization format, while live integration uses the REST API.
 */

export interface WspEvent<T = Record<string, unknown>> {
  seq: number;
  ts: number;
  type: string;
  data: T;
}

export interface Meta {
  mode: "replay" | "live";
  demo?: boolean;
  model?: string;
  benchmark?: string;
  trials?: number;
  path?: string;
  n_events?: number;
  speed?: number;
  schema?: number;
}

export interface ModelLoaded {
  model_id: string;
  num_layers: number;
  hidden_size: number;
  params: number;
  vocab_size: number;
  tensors: Record<string, number[]>;
}

export interface RunStatus {
  stage: string;
  message: string;
  done?: number | null;
  total?: number | null;
}

export interface Diagnose {
  phase: string;
  idx?: number | null;
  total?: number | null;
  sample_id?: number | string | null;
  status?: string | null;
  prompt?: string | null;
  running?: Record<string, number> | null;
  accuracy?: number | null;
  loop_rate?: number | null;
  timeout_rate?: number | null;
  proxy_loop_rate?: number | null;
  base_ppl?: number | null;
  dir_norms?: Record<string, number[]> | null;
  cosine_adjacent?: Record<string, number[]> | null;
}

export interface CausalProbe {
  idx: number;
  total: number;
  tensor: string;
  layer: number;
  columns: number[];
  corr_score: number;
  d_fail: number;
  d_loop?: number | null;
  d_timeout?: number | null;
  hit?: boolean;
}

export interface TrialStart {
  trial: number;
  total?: number | null;
  params: Record<string, unknown>;
}

export interface TrialEnd {
  trial: number;
  params: Record<string, unknown>;
  layers: number[];
  n_columns: number;
  loop_proxy: number;
  kl: number;
  score: Record<string, number>;
}

export interface ParetoRow {
  trial: number;
  loop_rate: number;
  kl: number;
  params: Record<string, unknown>;
  layers?: number[];
  full?: {
    accuracy?: number | null;
    loop_rate?: number | null;
    timeout_rate?: number | null;
    n?: number;
  } | null;
}

export interface SearchDone {
  trials: number;
  pareto: ParetoRow[];
  proxy_correlation: Record<string, unknown>;
}

export interface WeightEdit {
  layer: number;
  tensor: string;
  shape: number[];
  columns: number[];
  col_norms: number[];
  heat_rows: number;
  heat_cols: number;
  heat_max: number;
  heatmap: number[];
}

export interface WeightsDelta {
  reason: string;
  trial?: number | null;
  edits: WeightEdit[];
}

export interface Revert {
  reason: string;
  trial?: number | null;
  layers: number[];
  tensor?: string | null;
}

export interface Commit {
  committed: boolean;
  candidate?: number | null;
  params?: Record<string, unknown>;
  ppl_baseline?: number | null;
  ppl_measured?: number | null;
  ppl_degradation_pct?: number | null;
  refusal_before?: number | null;
  refusal_after?: number | null;
  safety_ok?: boolean | null;
  reason?: string | null;
}

export interface SampleOutput {
  phase: string;
  side: string;
  idx: number;
  prompt?: string | null;
  text?: string | null;
  loop?: boolean | null;
  status?: string | null;
}

export interface Certificate {
  verdict: string;
  reasons: string[];
  cert: Record<string, unknown>;
}

export interface Report {
  summary: {
    model?: string | null;
    benchmark?: string | null;
    seed?: number | null;
    verdict?: string | null;
    reasons?: string[];
    diagnose?: Record<string, number | null>;
    baselines?: Record<string, Record<string, unknown> | null>;
    edited?: Record<string, unknown> | null;
    paired_stats_vs_unedited?: Record<string, unknown> | null;
    paired_stats_vs_prompt_baseline?: Record<string, unknown> | null;
    side_benchmarks?: Record<string, unknown>;
    chosen_candidate?: Record<string, unknown> | null;
    search_trials?: number;
    pareto?: ParetoRow[];
    causal_hits?: { tensor: string; layer: number; d_fail: number }[];
  };
}

export interface BenchMethod {
  name: string;
  phase: string;
  row?: Record<string, unknown> | null;
}

export interface BenchDone {
  leaderboard: { rank: number; method: string; beats_unedited?: boolean }[];
  autowsp_best?: string | null;
  beats_all: boolean;
  table: string;
}

export interface CompressionMember {
  method: string;
  role: string;
  accuracy: number | null;
  kl: number | null;
  ppl: number | null;
  repair_inclusive_bpw: number | null;
}

export interface CompressionBucket {
  champion?: string;
  n_applied?: number;
  n_external?: number;
  autowsp_rank_overall?: number;
  autowsp_rank_vs_external?: number | null;
  significant_vs?: string[];
  significantly_worse_than?: string[];
  members: CompressionMember[];
}

export interface QualityRow {
  method: string;
  state?: string;
  accuracy?: number | null;
  strict_accuracy?: number | null;
  loop_rate?: number | null;
  semantic_loop_rate?: number | null;
  natural_eos_rate?: number | null;
  refusal_rate?: number | null;
  rank?: number;
  [key: string]: unknown;
}

export interface BenchResultSummary {
  source_dir?: string;
  has_bench_report?: boolean;
  model?: string;
  benchmark?: string;
  seed?: number;
  splits?: Record<string, number>;
  autowsp_certified_win?: boolean | null;
  autowsp_certified_win_source?: string;
  autowsp_compress_certified_win?: boolean | null;
  autowsp_compress_certified_win_source?: string;
  fp16_reference?: {
    accuracy?: number;
    kl?: number;
    ppl?: number;
    state?: string;
  };
  buckets?: Record<string, CompressionBucket>;
  quality_rows?: QualityRow[];
}

export interface ApiHealth {
  status: string;
  version: string;
}

export interface ApiMethods {
  quantize_methods: { name: string; description: string }[];
  benchmarks: string[];
  registry: Record<string, unknown>[];
}

export interface ApiJob {
  id: string;
  kind: string;
  status: "queued" | "running" | "succeeded" | "failed";
  created_at?: string;
  started_at?: string | null;
  finished_at?: string | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
}

export interface PassMetrics {
  "pass@1": number;
  passed: number;
  n: number;
  ci95: [number, number];
  [key: string]: unknown;
}

export interface TaskpackReportOutput {
  run_id: string;
  before?: PassMetrics;
  after?: PassMetrics;
  paired_test?: { gained: number; lost: number; mcnemar_p: number };
  caveats?: string[];
  artifact?: string;
  report_md?: string;
  cached?: boolean;
  pack_name?: string;
  model?: string;
  edit_manifest?: {
    type?: string;
    rank?: number;
    tensors?: string[];
    delta_fro_sum?: number;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface TaskpackStatusOutput {
  run_id: string;
  status: string;
  error?: string;
  edit_manifest?: TaskpackReportOutput["edit_manifest"];
  baseline_val?: PassMetrics;
  distilled_val?: PassMetrics;
  rounds_run?: number;
  artifact?: string;
  [key: string]: unknown;
}
