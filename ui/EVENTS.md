# Replay event schema

The OSS UI does **not** use the obsolete private `/ws` backend stream. It has a client-side replay clock for bounded event logs. This document preserves the visualization contract so future instrumentation can emit the same schema deliberately instead of through a compatibility shim.

An event log is newline-delimited JSON or a JSON array of envelopes:

```json
{"seq":0,"ts":0.0,"type":"model_loaded","data":{"model_id":"...","num_layers":12}}
```

- `seq` is a monotonically increasing integer.
- `ts` is seconds relative to the start of the replay.
- `type` is the event name.
- `data` is type-specific and must not contain raw weight tensors.

A replay reset clears visualization state. Speeds multiply replay time; the bundled log lasts about 32 seconds at 1× and about 8 seconds at 4×.

## Event types

- `model_loaded`: model id, layer count, hidden size, parameter count, vocab size, tensor shapes.
- `run_status`: `{stage,message,done?,total?}`; drives progress and stage labels.
- `diagnose`: per-prompt progress and final baseline metrics (`accuracy`, loop/timeout rates, direction norms, cosine-adjacent summaries).
- `causal_probe`: layer/tensor/columns plus correlation and failure deltas; no tensors.
- `trial_start`: trial number and audit parameters.
- `weights_delta`: privacy-preserving summaries only: edited column indices, column norms, a flattened downsampled heatmap, dimensions, max magnitude, layer/tensor/shape, and reason (`probe`, `trial`, `commit`, `preview`).
- `revert`: edited layers/trial being rolled back.
- `trial_end`: proxy/failure metrics, KL, layers, column count, and score.
- `search_done`: trial count, Pareto rows, proxy-correlation summary.
- `commit`: chosen candidate metadata and safety/perplexity checks.
- `sample_output`: prompt/token/end events for before/after text; loop flags annotate tokens.
- `certificate`: certificate verdict and explicit reasons.
- `report`: final run report summary.
- `bench_method` / `bench_done`: legacy visualization fields accepted by the reducer but not used in the bundled replay.

## Live backend boundary

The current public Python backend exposes REST endpoints for packaging jobs and result evidence. It does not stream these events. The Compression view calls that REST API directly; replay views do not pretend that the REST API is a live event stream.
