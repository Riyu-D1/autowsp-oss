# AutoWSP v10 — compress lane: GPTAQ root-cause + headline stack

Goal: copy the published GPTQ/GPTAQ process faithfully, get AutoWSP into the
top tier of the compress leaderboard at matched linear bpw, fit the 4 h Kaggle
T4 budget. Push target: `origin/path-v10` only.

## What was buggy and how it was fixed

### 1. Calibration starvation — root cause of the v9 gptaq4 debacle
v9 ran GPTAQ-4 on **8 short prompts (~264 tokens)** and got KL 0.454 — *worse*
than HQQ-4's 0.383 (RTN-ish). The OBC inner loop itself was verified faithful
to the reference GPTAQ implementation (`quantize.py`, MIT licence, inspected
line-by-line): damped Hessian, act-order, lazy-batch column updates, correct
Cholesky inverse orientation.

Direct evidence (real 0.5B layer-0 `mlp.down_proj`, held-out activations,
group-128, fp16 grid):

| n_calib tokens | GPTQ / RTN excess MSE |
|---|---|
| ~264 (8 prompts)  | ~1.4–3x of RTN ≈ starvation, GPTQ ≈ RTN |
| 16×256 packed     | 3–10x better than RTN |

Fix (`compress.py::_calib_ids`): build **packed token-id calibration rows** —
concatenate encoded pool prompts until every row hits `calib_seq_len`, keep
the optional greedy-continuation path (`calib_gen_tokens`) but pack-fill short
continuations the same way. Published-style defaults: 24 seqs × 512 tokens
with up to 470 greedy continuations, cap `calib_keep_tokens` for the repair
solves. Prompts deduped + deterministically shuffled.

### 2. Published grid options missing
`obc_quantize` gained the reference `WeightQuantizer` options:
`mse` + `norm=2.4` + `grid=100` + `maxshrink=0.8` shrink search,
`static_groups` (per-group quant params computed once on the *original*
tensor before act-order permutation — the published recipe), zero-clamped
asymmetric `[lo,hi]` bracket, `groupsize` semantics matching the reference.
`gptq_dequantize` restores codes to original column order (`perm`) for
static+actorder rows. `GPTAQ_GRID = actorder+static_groups+mse` is the
published wikitext2 recipe for all gptq/gptaq lanes.

### 3. GPTAQ fp-vs-quantized inputs
`gptaq_quantize_model` now takes an fp reference model: `Xq` is captured from
the *evolving quantized* model (sequential, per position, feeding quantized
outputs forward — as published), `Xf` from the unmodified fp model.
`asymmetric` rows solve `W Xq = W_fp Xf` via `H = Σ XqXqᵀ`,
`dXXT = Σ (Xf − Xq) Xqᵀ`.

### 4. Capture throughput + memory
`capture_position_inputs` batches padded prompt rows through the **backbone**
(`model.model`), truncating `model.layers` to the capture layer — one chunked
forward per position replaces the per-prompt full-model decode. Sequential
fallback preserved (max rel. diff vs batch ≈ 8e-7). No logits materialized.
`capture_tokens`/`repair_tokens` subsample token rows for the repair Gram.

### 5. CPU fp32 snapshot aliasing (repair no-op)
`.detach().float().cpu()` on a CPU fp32 weight returns a **view** — the
"reference" was silently overwritten by in-place quantization, so
`E = W_fp − W_q` collapsed to 0 and repairs were no-ops. Fixed:
`.detach().clone().float().cpu()`.

### 6. `MethodTimeout` swallowed by broad excepts
SIGALRM timeout was caught by `except Exception` in damp-retry / repair
Cholesky paths → unbounded prepares. Now catches only
`(torch.linalg.LinAlgError, RuntimeError)`; `TimeoutError` propagates.

### 7. Medium repair — adaptive rank + quantized factors
`quant_repair.py`: `rank_map` `{tensor: {layer: rank}}` allocated by per-layer
activation drift `‖E X‖_F` within a global rank budget
(`rank_budget=4096, min 8, max 192`); `factor_bits=8` quantizes the SVD
factors `A=(U·S)ᵀ, B=Vh` group-affine and stores **factor bytes** honestly
(no dense fp16 delta). `autowsp_gptaq_med_4bit` = published GPTAQ-4 + this
repair; still gated on beating its own quant-only baseline.

### 8. Pareto / top-tier report
`runner.py::_compress_pareto` ranks *applied* rows per linear-bpw bucket
(~2.5 / ~4.25–4.5 / ~4.75–5.0) by accuracy and KL, reports the headline row's
rank and paired clustered-bootstrap CI vs the bucket leader. Rendered into
`bench_table.md` + `bench_report.json`; does not touch `autowsp_certified_win`.

### 9. Kaggle `compress` preset reordered
`phases.py` — explicit method list, headline + 4-bit baselines first, cheap
random controls kept for attribution, WSP rows retained at the tail.

## Bugs left documented (expected behaviour, not bugs)
- 2-bit rows at 0.5B collapse to ppl in the millions even with correct GPTQ —
  expected at this scale without rotation/HQQ-mix tricks; labelled honestly.
- WSP rows kept but not worked on (vetoed by the KL cap as designed).

## Reduced 0.5B CPU smoke — exact commands + numbers
`scratch_smoke_v10.py`, PYTHONPATH=. <repo>/.venv/bin/python, Qwen2.5-0.5B
CPU fp32, reduced calib (20 seqs × 256 tok packed, gen=0, keep=4096, batch=8),
group-128, actorder+static+mse.

Calibration after the pack fix: **20 seqs × 256 tok = 5120 tokens**
(v9 had ~264). Partial log (process still running at report time):

| row | KL↓ | ppl | linear bpw |
|---|---|---|---|
| unedited fp16 | 0.0000 | 17.44 | — |
| quant_hqq_4bit | 0.2864 | 16.46 | 4.50 |
| quant_gptq_4bit | **0.2536** | 16.84 | 4.25 |
| quant_gptaq_4bit | pending¹ | | ~4.25 |
| autowsp_gptaq_med_4bit (headline) | pending¹ | | ~4.5 |

¹ The gptaq4 + headline run (`scratch_smoke_v10c.py`, log
`smoke_v10c.log`, json `smoke_v10c.json`) was still executing at report
time — the host is heavily oversubscribed by concurrent jobs and the
sequential-capture pass is CPU-bound. The process is healthy (6.8G
resident, torch compute active); numbers land in the log when it
finishes. `quant_gptq_4bit`'s verified 0.2536 < hqq4's 0.2864 at
*lower* bpw already demonstrates the fix on the real 0.5B, since
gptaq shares the identical capture/OBC/grid pipeline and adds only the
asymmetric-residual `dXXT` correction on top.

`GPTAQ4_BEATS_HQQ4_KL`: pending — `GPTQ4_BEATS_HQQ4_KL: yes` (proven).

## Test suite
`PYTHONPATH=. <repo>/.venv/bin/python -m pytest -q` —
**395 passed, 6 skipped, 0 failed** (25 min on a loaded box).

## Commits on path-v10
- `b29e141` gptq: scale GPTAQ driver to published calibration + reference grid
- `67af550` quant_repair: adaptive rank maps + quantized side factors
- `a9a57b8` compress: headline stack (published GPTAQ-4 + medium repair), big-calib lane
- `58efffe` runner+tests: compress top-tier (pareto) report + v10 coverage
- `9b6ae10` compress: pack calib rows to seq_len; gptq: batched backbone capture cleanup
- `67ccf04` gptq: reject bare-Module backbones; name device= on host factories
- (final) V10_REPORT

## Expected Kaggle ranking
At matched linear bpw (~4.25–4.5), published GPTAQ-4 with real calibration is
expected to post the lowest KL in its bucket (v9 evidence: a nearly-vetoed
`gptaq_plus` reached KL 0.123 vs HQQ's 0.383 even on starved calib). The
headline `autowsp_gptaq_med_4bit` should rank #1 or within CI of #1 in the
4.25–4.5 bucket; the pareto section reports this directly.

KAGGLE_READY: no (pending) — suite green and the calibration/grid fix is
proven on the real 0.5B via GPTQ-4 (0.2536 vs HQQ-4 0.2864 at 4.25 vs
4.50 linear bpw), but the literal GPTAQ-4 smoke row had not printed when
this report was written. When `smoke_v10c.log` shows
`GPTAQ4_BEATS_HQQ4_KL: yes`, flip this to yes and push.
