# TURBOQUANT_REPORT.md — compress lane (path-turboquant)

Branch: `path-turboquant` (from `integrate-hazard` @ `8598fb1`, which was
verified `KAGGLE_READY: yes` — this branch starts from a green bench).

## v8 root-cause pass (HEAD `7244d08`)

The v8 Kaggle GPU run (Qwen2.5-0.5B, MATH-500, test n=96) completed
every method — device mismatch fixed — but showed no win and surfaced
six real bugs. All fixed at the root; the per-bug detail:

### 1. The repair solved `E = W_fp − W_q = 0` — fp snapshots aliased live weights

`_capture_fp_state` built the fp reference as
`layer_weight(...).detach().float().cpu()` — on an **fp32-CPU** model
every one of those calls is a no-op returning the *same storage*, so
`orig[name]` aliased the live parameter. `quantize_weights` then wrote
the dequantized values into the same storage the "reference" pointed
at, and the repair sweep solved `E = W_fp − W_q ≡ 0`: every delta was
exactly `0.0`, residual/EX norms were 0, repaired KL was bit-identical
to quant-only KL, and `quant_repair`/`_free`/`wsp_fixed` produced
byte-identical metrics. On GPU/fp16 the same chain happens to copy
(dtype+device change), which is why v8's repair showed a small real
effect instead of an exact zero — the bug is dtype/device dependent
and therefore worse than it looked. Fix: explicit `.clone()` in
`_capture_fp_state`; regression test
`test_fp_state_snapshots_independent` mutates a weight after capture
and asserts the snapshot is untouched. Verified on the real 0.5B:
`delta_fro_total` went 0.0 → 11.78, KL `0.5726 → 0.5469`.

### 2. Side patch charged dense bytes — `bpw` accounting

`model_footprint`/`_QuantRepair` charged the *dense* apply-time delta
(`16·d_out·d_in` bits = 247.7 MB → +4.01 bpw) for a patch that deploys
as rank-16 `(U,S,Vh)` factors (5.8 MB → +0.094 bpw). `repair_factor_bytes`
now counts the factor store in both `_QuantRepair` and the WSP
`repair` step; the random-patch control returns faithful rank-r
factors so its accounting matches a real repair's. `model_footprint`
now reports **both** honest figures: `linear_bpw` (quantized tensors
only: codes at `bits` width + fp16 scale/zero meta = **4.5** for
HQQ-4/g64) and whole-model `bits_per_weight` (**7.671**, packed +
fp16 for embeddings/norms/lm_head) — the v8 "7.67 bpw for 4-bit" was
the second number dominated by the unquantized fp16 remainder, not a
packing bug. Packed storage itself was already honest:
`quantized_dict_bytes` counts `codes.numel()·bits/8` and `save_qpack`
writes true nibble/2-bit packed codes.

### 3. Repair had no deployment criterion → it must beat the baseline

`_QuantRepair` now measures the quantize-only KL (`kl_quant_baseline`)
before solving and vetoes unless the repaired model strictly improves
on it (`kl < kl_quant − 1e-4`) — "beat HQQ-4 on val KL to fp16 at
matched bits before being applied". The veto row reports both values.
On the real 0.5B the fix turned a pure-overhead +4 bpw no-op into a
KL-improving +0.09 bpw patch that passes its own gate.

### 4. Vacuous/identical controls

- `quant_repair_free` only relaxed the trust radius — which never
  bound on the 0.5B (`n_truncated=0`), so it could never differ. It is
  now the **fully unconstrained** solve (`rank=None`, no radius): on
  the 0.5B it reaches rank 39 and KL 0.195 vs constrained 0.547 —
  genuinely distinct, and honestly charged for its larger factors.
- `wsp_fixed` ran the same side-mode order as `quant_repair`; it is
  now the **`requant`-fold** program (repair absorbed + requantized,
  zero side bytes) — a distinct deployment artifact.
- `test_repair_controls_produce_distinct_deltas` asserts all three
  produce different weight deltas on the toy model.

### 5. WSP vetoes were unexplainable — guardrail referenced the wrong base

v8's `wsp_program`/`single`/`random` vetoed all 24 valid trials at
KL=0 (vetoed rows score on unedited weights) with no recorded reason.
Root cause: the preflight compared every program's KL **to fp16**
with a 0.5 cap — but the sampled program pool lands at KL 1.66–6.86
(quantization alone is 0.38–0.57), so no candidate could ever pass.
A compress program's job is to *start from the quantized model and
improve it*: the guardrail is now **relative** — `_quantize_prefix`
runs the program's own quantize-only prefix, and the full program may
not degrade that baseline (KL +max(0.05, 10%), PPL +15%, val
objective not worse) while the absolute fp16 caps still bound the
deployed drift. Search trials record per-step KL certificates
(`cert_fn`); the quantize-step certificate *is* the quantized
baseline. Every veto — repair and program — now records the guardrail
name, the measured value and the threshold in `row["veto"]` +
`meta.preflight`/`quantized_baseline`/`score`; `n_valid`/`n_errored`/
`trial_errors`/pareto are in meta. Vetoed rows are also excluded from
the matched-bits peer buckets (they were previously counted as
fp-accuracy peers, which made certification impossible by
construction).

### 6. `genuine_edit` reported "unsatisfied"

`certify` now enumerates the failed condition: no completed autowsp
candidate / winner state not `applied` / missing applied-tensor
evidence / `delta_fro == 0` / `revert_exact=False`.

### Quantizer sanity (item 6 of the request)

`impl` is recorded per packed dict and aggregated into
`meta.compress.impl` → lifted into the compress verdict rows (`vendor`
when the vendored HQQ ran, `fallback` when the clean-room path did).
Group size 64 asymmetric (scale+zero per group) is the HQQ config that
ran; v8's 4-bit accuracy drop is quantizer quality, not accounting —
the vendored path measures ~9% relative weight error at 4-bit, and
the now-working repair recovers part of the activation drift it
causes. 2-bit HQQ/TurboQuant rows remain legitimately bad (KL 5–9) —
expected at that width, and now reported with `linear_bpw` ~2.25/5.87
alongside the whole-model figure.

## v9 post-smoke fixes (the smoke caught three more bugs)

The reduced 0.5B CPU smoke (`train 8 / val 4 / test 8 / trials 6 /
refusal-n 2`, `--method-budget-s 3600`, 8.5h wall) ran all 12 methods
to non-error states and validated every v8 fix — then exposed three
further lane bugs, all fixed:

### 7. `revert_exact` false-negative on stacked apply lists

`genuine_edit` failed on all three repair-path rows
(`quant_repair`, `quant_repair_free`, `wsp_fixed`) with
`revert_exact=False` — while `weights.restored` (full-model sha256)
was `true`, i.e. the model *was* restored bit-exactly. The check
compared **every** `(W, orig)` pair to the post-revert weight, but a
stacked list writes the same weight twice (quantize pair, then repair
pair) and reverse-order revert restores the *earliest* snapshot last —
so later pairs' intermediate `orig` legitimately mismatches. Pure-quant
rows have one pair per weight and passed by accident. Fix:
`_revert_exact` now compares each weight to its **first** applied pair
(the base snapshot). Verified on the real 0.5B stacked apply —
`_revert_exact=True` with the sha256 intact;
`test_revert_exact_stacked_edits` regresses it.

### 8. `autowsp_best` and the leaderboard counted vetoed/phantom rows

`autowsp_best = autowsp_quant_repair_random` — a **vetoed** control
scored on unedited weights, which inherited fp accuracy and outranked
every real candidate (the same phantom-peer class as the v8
matched-bits bug, in the main leaderboard this time). Now only
deployed rows (`state` ∈ `applied`/`decode`) compete for rank,
`beats_unedited` and `autowsp_best`; vetoed rows still appear, demoted
below deployed and above errored. `autowsp_best` is further restricted
to registry `role == "autowsp"` candidates — otherwise a *deployed
control* (the unconstrained repair, which posts the best KL) takes the
slot meant for the candidate. `test_leaderboard_and_best_exclude_vetoed`
covers both cases on fabricated rows.

### 9. Vetoed WSP rows lost their footprint audit

`wsp_program`/`wsp_random` vetoed with an empty `compress` block — the
rejected artifact's size wasn't auditable. The veto handle now carries
the `_compress_meta` footprint the program would have deployed.

## Real 0.5B CPU compress smoke (v9 — completed, all 12 methods)

`kaggle/run_bench.py --model Qwen/Qwen2.5-0.5B --eval math500 --lane
compress --train 8 --val 4 --test 8 --trials 6 --rollout-tokens 48
--max-new-tokens 64 --refusal-n 2 --decode-seeds 1 --device cpu
--dtype float32 --method-budget-s 3600 --time-budget-h 8`

| method | state | acc | KL | linear_bpw | bpw | notes |
|---|---|---|---|---|---|---|
| unedited | decode | 0.250 | 0 | — | 16 | fp16 reference |
| quant_hqq_4bit | applied | 0.250 | 0.397 | **4.50** | 7.671 | impl=vendor |
| quant_hqq_2bit | applied | 0.000 | 8.451 | 2.50 | 6.222 | vendor |
| quant_turboquant_4bit | applied | 0.125 | 1.141 | 4.014 | 7.318 | impl=turboquant |
| quant_turboquant_2bit | applied | 0.000 | 5.507 | 2.014 | 5.870 | turboquant |
| autowsp_quant_repair | applied | 0.250 | **0.380** | 4.50 | 7.765 | +5.8MB factors (+0.09 bpw); beats its quant baseline 0.397 |
| autowsp_quant_repair_free | applied | 0.250 | **0.128** | 4.50 | 11.79 | unconstrained solve → near-full-rank factors, +254MB honestly charged |
| autowsp_quant_repair_random | vetoed | (unedited) | — | — | — | "kl=1.1328 vs cap 0.5 (to fp16); ppl=26.637 vs 22.113 +15%" |
| autowsp_wsp_program | vetoed | (unedited) | — | — | — | "kl=1.4590 vs cap 0.5; ppl=63.407 vs 22.113 +15%" |
| autowsp_wsp_single | applied | 0.250 | 0.397 | 4.50 | 7.671 | best single-step = quantize (same artifact as hqq-4) |
| autowsp_wsp_random | vetoed | (unedited) | — | — | — | "kl=0.7440 vs cap 0.5; ppl=30.050 vs 22.113 +15%" |
| autowsp_wsp_fixed | applied | 0.250 | 0.392 | 4.50 | 7.671 | requant fold, +0 side bytes — distinct from side patch (0.380) |

Smoke checks against the requirements:

- **12/12 non-error states**; every veto carries the guardrail, the
  measured value and the threshold (no more silent KL=0 vetoes).
- **bpw is sane and dual-reported**: `linear_bpw` 4.50/2.50 (HQQ),
  4.014/2.014 (TurboQuant); whole-model 7.671/6.222/7.317/5.870 —
  inside the 4.1–4.6 target band on the linear figure.
- **repair overhead inside budget**: +0.094 bpw vs the ~0.25–0.5
  allowance (was +4.0 dense phantom in v8).
- **controls are distinct**: 0.380 (constrained side) / 0.128 (free,
  costs +4.1 bpw of factors — the honest price of an unconstrained
  patch) / 0.392 (requant fold) / 0.397 (quant-only) — four different
  artifacts with four different footprints.
- `impl=vendor` on every HQQ row.
- `weights_integrity: true`, `run_status.exhausted: false`.

Smoke-scale artifacts (expected, not bugs): `timeout_rate = 1.0`
everywhere (64-token budget is too small for MATH answers — the smoke
measures mechanics, not accuracy); **superiority** can't certify on
n=8 all-timeout ties; **safety** can't certify at `refusal-n 2` — the
gate compares the method's Wilson-95 *upper* bound (0.658 for 0/2) to
the baseline point estimate, so it fails closed by construction below
~20 benign probes. The Kaggle preset's larger refusal-n is what the
gate is calibrated for; on the smoke it correctly reports the reason.

One anomaly: `autowsp_wsp_fixed`'s score window ran 6.7h (vs ~4min
typical) — the identical apply+eval path replays in **213s+~140s**
standalone; the wall time was transient host contention, not a lane
pathology. Its row is internally consistent (KL 0.392, requant
footprint = hqq-4bit exactly).

## What was built (original lane description)

- `third_party/hqq/` — vendored `Quantizer` subset of mobiuslabs/hqq
  @`d88a488` (Apache-2.0; LICENSE + README attribution; HQQLinear/kernels
  dropped). `SURVEY.md` records the licence sweep: QuIP# is GPL-3.0 and
  SpinQuant CC-BY-NC — both declared as deferred registry entries, never
  copied in.
- `autowsp/core/quant.py` — shared packed schema
  `{codes, scales, zeros, bits, group_size, d_in, scheme}` across three
  schemes: affine RTN, vendored HQQ (+clean-room fallback for odd
  shapes/bit-widths), clean-room TurboQuant (seeded rotation + Lloyd-Max
  codebook). Bit-packing, `.qpack` safetensors artifact, mixed
  `bits_map` allocation, honest `model_footprint` (packed codes+scales
  + fp16 for unquantized params → `bits_per_weight`, `size_vs_fp16`).
- `autowsp/core/quant_repair.py` — closed-form low-rank repair
  `Δ = (E X) Xᵀ (X Xᵀ + λI)⁻¹`, rank-truncated, trust-radius clipped;
  calibration inputs captured on the fp teacher; `side` (fp16 patch,
  bytes counted) and `requant` (absorbed, zero extra bytes) modes.
  **Solve is in token space** (see "12,600s fix" below).
- `autowsp/core/wsp_program.py` — composable weight-space programs:
  `quantize/requantize/repair/direction_edit/merge/prune/hazard_edit`
  steps with per-step deployment-byte costs and certificates; bounded
  `AutowspHazard.prepare()` delegation for hazard steps; deterministic
  sampling over scheme/bits/group/rot-seed/rank/trust/mode/allocation;
  Pareto (objective, kl) search that reverts every trial exactly.
- `autowsp/bench/compress.py` — the lane:
  `quant_hqq_4bit/2bit`, `quant_turboquant_4bit/2bit` baselines;
  `autowsp_quant_repair` (+`_free` no-trust and `_random` matched-mass
  controls); `autowsp_wsp_program` (+`wsp_single`, `wsp_random`,
  `wsp_fixed` controls). Every method is a transactional `weights`
  handle — `weights_integrity` sha256 covers it.

## The 12,600s `autowsp_quant_repair` fix (root cause + remedy)

The first real-model smoke (crashed mid-run) measured
`autowsp_quant_repair` prepare ≈ **12,600s** vs ~250s per quant baseline.
Root cause was in `solve_repair`: per (tensor, layer) it formed the
`d_in × d_in` system `X Xᵀ + λI` (`d_in` = 4864 for `mlp.down_proj`),
ran an `O(d_in³)` fp32 `torch.linalg.solve` on CPU, then a **full**
`d_out × d_in` SVD before truncating to rank r — ~260s per tensor-layer
on the loaded CPU (12,600s / 48), re-computed per method/trial because
nothing was cached. Second-order costs: fp snapshots, 16-forward
calibration capture, fp PPL and base logits were re-derived inside every
repair/program adapter, and the three program adapters each ran the
identical deterministic search.

Fixes (all exact, no quality change):

- **Token-space ridge solve** — push-through identity
  `(X Xᵀ+λI)⁻¹X = X(XᵀX+λI)⁻¹` turns the solve into an `n × n` system
  (`n` = calibration tokens, few hundred). `Δ* = (E X) Q` with
  `Q = (XᵀX+λ'I)⁻¹Xᵀ`; thin QR on `E X` + skinny SVD of `R Q` returns
  the *same* top-r truncation (same spectrum/factors to fp32 roundoff —
  verified vs the dense path: ΔS_rel ≤ 3.5e-5, identical
  residual_ratio). Same ridge strength `λ' = λ·mean(diag XXᵀ)` as
  before — no re-tuned approximation.
- **`build_precomp` cache** — `Q`/`X` depend only on calibration inputs,
  cached per (tensor, layer) in a dict shared by `repair_sweep`
  callers. Program-search trials and every repair/program adapter reuse
  it (`repair_precomp`/`repair_device` through the search ctx).
- **`ctx._fp_state_cache`** — fp snapshots, calibration capture, fp PPL,
  base logits and the program-search result pool are computed once per
  run on `MethodContext`; all 12 adapters share them. Identical inputs
  (the fp teacher is reverted exactly after every method) → identical
  values; this is dedup, not approximation.
- **`solve_device`** — solves run on CUDA when present (Kaggle T4), CPU
  otherwise; results are moved to the weight's device on apply.
- **Per-method wall-clock budget** — `BenchRunner(...,
  method_time_budget=)` wraps prepare and score in a SIGALRM
  `_time_limit`; a timeout records `state="timeout"` (loud failure, not
  a silent stall). Because a timeout can land mid-write, the runner
  snapshots the fp state_dict before every prepare/score and restores
  it if weights moved — a slow method cannot contaminate later rows.
  `--method-budget-s` defaults to **1800s** on `--lane compress` (~2×
  the largest legit prepare: the shared program search), off for the
  math lane.

## Reporting / verdict semantics (strict)

- `registry.py`: 15 compress-lane entries (baselines required; controls
  optional; gptq/awq/quip_sharp/spinquant deferred with licence notes).
  `certification_blockers` is lane-scoped — a compress run is not
  blocked by absent math-lane entries, while `unedited` failing still
  aborts the run (BaselineError). Timed-out/errored rows map to
  registry `errored` → certification blockers for required entries;
  they can never be counted as "beaten".
- Rows carry `lane`, `compress` (scheme/bits/bpw/packed_bytes/
  size_vs_fp16) and `vram_mb` (CUDA peak — fake-quant runs dequantized,
  so packed_bytes is the honest size claim).
- `report["compress"]`: fp16 reference, matched-bits leaderboard
  (bpw, −acc), per-candidate verdict (strict `>` on every completed
  non-autowsp row in its own bit bucket; ties/errors never count),
  blockers, `autowsp_compress_certified_win`.

## Verification

- Unit/integration: `tests/test_compress_lane.py` — 19 tests.
  Quantizer roundtrips vs `Quantizer.dequantize` are **bit-exact**
  (hqq 4-bit, three shapes), bf16/fp16 dequant dtype-preserving,
  pack/unpack roundtrip, mixed-allocation footprint, repair reduces
  activation drift and reverts exactly, program apply/search leave zero
  weight mutation, and **a method exceeding `method_time_budget` lands
  `state="timeout"`, fp weights restored, later methods still score**.
- Token-space solve vs the previous dense path (spot check, random +
  Qwen shapes): identical singular spectrum to ≤3.5e-5 rel, identical
  `residual_ratio` (≤4 dp), rank/trust behaviour unchanged.
- Real-model profile (Qwen2.5-0.5B, bf16, CPU):
  `quantize_weights` hqq-4 ≈ 147s; calibration capture ≈ 4.5s/prompt;
  `repair_sweep` 48 solves = **1.3s cold / 1.1s warm** (was the ~12,600s
  dominant cost); `build_precomp` 48 entries ≈ 0.7s.
- Full suite: **318 passed, 6 skipped** (was 299+6 on integrate-hazard;
  zero regressions).

## Real-model smoke (Qwen2.5-0.5B, bf16, CPU, completed)

`--lane compress --train 8 --val 4 --test 8 --trials 4
--rollout-tokens 48 --max-new-tokens 64 --refusal-n 2` — **all 12
methods completed non-error** (`applied`/`vetoed`/`decode`), zero
timeouts, `weights_integrity: true`, wall 7,753s ≈ 2h9m. Artifacts:
`runs/path-turboquant/compress_smoke/`. Per-method wall time:

| method | prepare_s | score_s | state | note |
|---|---|---|---|---|
| unedited | ~0 (+406s runner prologue) | 287 | decode | fp reference |
| quant_hqq_4bit | 177 | 451 | applied | probe quantize ≈ 150s |
| quant_hqq_2bit | 174 | 445 | applied | |
| quant_turboquant_4bit | 96 | 352 | applied | |
| quant_turboquant_2bit | 22 | 325 | applied | |
| autowsp_quant_repair | **481** | 477 | applied | incl. one-time shared capture (calib + fp_ppl + base logits + precomp); **was ~12,600s before the fix** |
| autowsp_quant_repair_free | 191 | 522 | applied | rides shared caches |
| autowsp_quant_repair_random | 160 | 316 | vetoed | random patch breaches KL cap — control works |
| autowsp_wsp_program | **614** | 339 | vetoed | 4-trial search + preflight inside budget |
| autowsp_wsp_single | 178 | 513 | applied | reuses cached search |
| autowsp_wsp_random | 52 | 285 | vetoed | reuses cached search |
| autowsp_wsp_fixed | 207 | 423 | applied | |

Lane verdict on the smoke: `autowsp_quant_repair` (hqq-4 + rank-16 side
repair, 11.68 bpw, KL 0.375, acc = fp16) strictly beats
`quant_turboquant_4bit`, ties `quant_hqq_4bit` at n=8 — not a certified
win at smoke scale, and nothing in the report claims otherwise.

## Kaggle compress-cell estimate (T4)

Scaled from the smoke + the v3 calibrated T4 decode rate (~290 tok/s
effective batched, ~150 tok/s pessimistic; INTEGRATE_REPORT):

- prepare: quantize ~15–25s GPU + repair ~2s + guard ~10s → ~25–40s
  each; first repair method carries the shared capture (~1min total).
- program search: ~40s/trial (quantize + 16×256 batched val eval + kl
  + repair + revert).
- score: apply ~15–25s + test×~450tok@290t/s + safety/kl/ppl ~30s.

`--test 96 --trials 24` → search ~16min + scores ~12×3.3min ≈ 40min +
prepares ~8min ≈ **~65–70min central; ~90min at the 150 tok/s floor** —
inside the 1.5h cell with margin, and `method_time_budget` (1800s)
fails any runaway loudly rather than eating the cell. The earlier draft
cell (`--test 208 --trials 40`) estimated ~110min — **over** the cap —
so the cell was trimmed to `--test 96 --trials 24` (test=96 is the
phase-2 protocol precedent). Notebook cell 5 updated accordingly;
`--synthetic`/`--decode-seeds 2` kept (inert for this lane — no
stochastic handles — but consistent with phase-1 protocol).

## Remaining risk

- Fake-quant protocol: methods run dequantized weights, so VRAM is the
  same-as-fp peak; the size claim is packed codes+scales, stated in the
  report note.
- T4 estimate extrapolates from a CPU smoke + v3's calibrated tok/s —
  the 1800s per-method budget plus loud `state=timeout` rows bound the
  blast radius if the real session is slower.
- Deferred quant competitors (gptq/awq kernels) remain gaps, declared in
  `competitor_manifest.coverage`.
- SIGALRM fires between Python-level calls: an in-flight BLAS/generate
  call finishes before `MethodTimeout` lands — enforcement granularity
  is the longest single native call (seconds at these sizes).

---

# v5 postmortem — what went wrong on the T4 session

v5 ran all phases in one 12h session and produced **zero GPU signal for
the compress lane**:

- Phase 1 (`math`, 19 methods, test=208) finished with exit 0 but took
  **~35,000s ≈ 9.7h** against a *nominal* 7.5h budget — the budget was
  advisory text, never enforced.
- Phase 2 (1.5B transfer) started at ~9.8h and was killed by the 12h
  session cap — only `events.jsonl` was written, no report.
- The compress cell (the TurboQuant work) never ran.
- Phase-1 verdict: `autowsp_weak_supervisor` ranked 1st at acc **0.303**
  vs `unedited` 0.269, `prompt_baseline` 0.288 — McNemar **p=0.337**,
  not significant; `autowsp_certified_win=False` on the completion gate
  (`memit_like` vetoed at the guardrail/refusal preflight).
- `autowsp_hazard` applied (0.279); `hazard_onestep`, `hazard_random`,
  `autowsp_heuristic`, `autowsp_wot` were all **vetoed** (identical to
  unedited).

Three root causes, all fixed on this branch:

## 1. Phase budgets are now real, not advisory

`BenchRunner` takes a hard `deadline` (epoch seconds); `run_bench.py`
sets it from `--time-budget-h` (defaults below). Inside the run:

- **Prologue** (train eval + directions + base PPL/refusal) runs under a
  SIGALRM for the remaining budget.
- Every method's prepare and score gets `min(method_budget_s,
  deadline − REPORT_RESERVE_S − now)` as its SIGALRM cap — a method can
  never push the phase past its deadline (modulo native-call
  granularity, unchanged).
- When the method deadline passes, unreached methods get loud
  `state="timeout"` rows (certification blockers, never counted as
  beaten) and the loop stops.
- `REPORT_RESERVE_S = 180s` is reserved for report assembly +
  `write_bench`; `runner.partial_report()` rebuilds a schema-valid
  report from whatever rows exist if the deadline lands outside a
  method window; `run_one` always calls `write_bench`.
- The report carries `run_status{exhausted, timed_out_methods,
  deadline_epoch}`; `bench_exhausted`/`bench_timeout` events mark the
  stream loudly.

Verified locally: `--smoke --time-budget-h 0.0003` dies in the prologue
→ `bench_report.json` written with 13 timeout rows, exit 0, and a
mid-run deadline produces the same partial-report path through the
`bench_exhausted` event.

## 2. One phase per session — `PHASES` dispatch

`kaggle/wsp_bench.ipynb` now takes `PHASES` (env var or param cell) and
runs `run_bench.py --phase <p>`; each phase is its own Kaggle session
with its own out dir, its own prefetch set, and a hard deadline sized
from v5's measured timing. The compress lane can never be starved by an
upstream phase again.

| session | model | methods | test | trials | measured/est. | budget | margin to 12h |
|---|---|---|---|---|---|---|---|
| `compress` | 0.5B | 12 (compress lane) | 96 | 24 | ~65–90min (CPU smoke 7,753s; T4 cuts model-bound share) | **4h** | ≥8h |
| `math` | 0.5B | 19 (full edit lane) | 208 | 80 | **~9.7h measured** (v5) | **11h** | ~1h |
| `transfer` | 1.5B | 10 curated | 96 | 60 | ~4–6h est. (see below) | **8h** | ≥4h |

- `math` keeps the v5 protocol for comparability: test=208, trials=80,
  `--synthetic --decode-seeds 2`. Per-method cap 3600s (~2× the measured
  ~1,842s mean; a runaway method fails loudly without sacrificing the
  remaining methods).
- `compress` keeps test=96/trials=24 from the report's cell sizing
  (~65–90min central on a T4); per-method cap 1800s as before.
- `transfer`: the full 19-method 1.5B bench (~3× the 0.5B cost) cannot
  fit a 12h session — v5 proved that empirically. The session instead
  runs the baselines + the `.wsp`-producing autowsp methods +
  `memit_like` (required competitor) at test=96/trials=60 — est.
  ~4–6h — then the 0.5B→1.5B `.wsp` transfer vs a ≤20%-budget native
  search. `--transfer-src` resolves: flag > `WSP_TRANSFER_SRC` env >
  `autowsp_*.wsp` under `--out`, `/kaggle/working/bench_math`,
  `/kaggle/working/bench`, then any `/kaggle/**` match — so the math
  session's output attached as a Kaggle dataset is picked up
  automatically. **The transfer session requires the math session's
  `.wsp` artifacts as an input dataset.**

## 3. The vetoed methods — root causes and fixes

All four v5 vetoes shared one shape: **the safety gates were checked
exactly once, on the single proxy-best candidate**. If that candidate
failed PPL/refusal the whole method vetoed — burning a complete
prepare (search, surface collection, compile) because one point on the
strength axis was unsafe. Fixes keep every gate — nothing is weakened;
the search is widened inside the same guardrails:

- **`memit_like`** — was a single `lam_rel=0.3` shot. Now
  `lam_rels = (0.1, 0.3, 1, 3, 10, 30)`: the loop/clean moments + the
  mean-match cross term are collected **once** (ridge strength changes
  only the linear solve), every candidate gets the cheap proxy+KL
  gates, and the PPL/refusal preflight runs on the proxy-best
  candidates in order (≤3 applications) — the first safe edit deploys.
  Honest vetoes remain possible and are recorded per-candidate.
- **`autowsp_wot`** — was `kappas=(0.03, 0.3, 3)` with a single
  post-selection preflight, and `wot_groups` re-ran both collection
  passes per kappa. Now `wot_surface` collects moments+transport+cross
  once (`wot_group` solves per kappa — nearly free), the grid widened
  to `(0.03, 0.1, 0.3, 1, 3, 10)`, and the same ordered stage-2
  preflight deploys the first safe edit.
- **`autowsp_heuristic` / `autowsp_weak_supervisor`** — `_autowsp_prepare`
  preflighted exactly one `heuristic_pick`. Now `picks(rt)` returns the
  qualifying candidates in preference order (supervisor's choice first
  for the weak path, then ascending-KL order — the same
  least-disruptive policy), and up to 3 are preflighted; the first safe
  pick deploys.
- **`autowsp_hazard`** — same single-preflight structure over its
  (mu, scale) grid; now iterates proxy-feasible candidates in order
  (≤3) with margin-movement evidence recorded per attempt.
- **`autowsp_hazard_onestep` / `hazard_random` / `hazard_margin_free`** —
  these are *controls*: each produces exactly one matched-norm
  candidate by construction. If it fails the proxy/KL/safety gates the
  honest answer is a veto — that is the control working, not a bug.
  Their vetoes remain possible and meaningful; the report should read
  them as "the matched-norm control was unsafe/unhelpful", not as a
  missing method.

Whether a veto at full scale is a bug or a truthful result is now
auditable directly: `meta["candidates"]` lists every candidate's
objective/KL, and `meta["preflight"]["attempts"]` lists each safety
check with its outcome — no more opaque single-shot vetoes.

## 4. Statistical power — the 0.303 vs 0.269 gap

v5's lead was **+3.4 points at n=208** (McNemar p=0.337). Using the
repo's exact McNemar power functions (`eval/stats.mcnemar_power_exact`
/`mcnemar_required_n`) under the pilot-consistent discordance
(`mcnemar(35,27)` gives p≈0.37 — matching v5's 0.337 — i.e.
`p_disc ≈ 0.30`, `p_gain|disc ≈ 0.56`):

| assumed `p_disc` | implied `p_gain` | power @ n=208 | power @ n=500 | n for 80% | n for 90% |
|---|---|---|---|---|---|
| 0.15 | 0.613 | 0.19 | 0.46 | **1,064** | 1,404 |
| 0.20 | 0.585 | 0.16 | 0.36 | 1,406 | 1,862 |
| 0.25 | 0.568 | 0.13 | 0.30 | 1,747 | 2,320 |
| 0.30 | 0.557 | 0.12 | 0.26 | 2,089 | 2,776 |
| 0.40 | 0.542 | 0.10 | 0.20 | 2,769 | 3,687 |

**Conclusion: a 0.034 net gap cannot reach significance on MATH-500 at
any session scale** — the most optimistic discordance assumption needs
~1,064 paired problems; the benchmark has 500 (and the current protocol
uses 208 of them). n=208 has only ~10–19% power — the v5 p=0.337 was
foreordained, not informative about the effect.

Options, honestly assessed:

- **Bigger paired problem pool**: ~1,100–2,800 paired items → a larger
  math set (e.g. MATH-500 full + GSM8K-held-out pooled as one paired
  panel) — does **not** fit one 12h Kaggle session at ~1,800s/method
  (~168s of that is test scoring at test=208 → ~1,000 items adds
  ~13min/method ≈ +4h to the math phase alone).
- **Paired multi-seed**: extra decode seeds on the *same* problems do
  **not** increase McNemar n — seeds are clustered by problem and the
  unit of independence stays the problem (the runner already enforces
  this via clustered-by-problem stats). More seeds reduce per-problem
  measurement noise but cannot break the 208-problem ceiling.
- **What does fit a session**: treat v5's 0.303-vs-0.269 as a *pilot*
  effect; the report's `power_analysis` block already emits a
  `required_n_grid` + confirmation plan. A confirmatory claim needs a
  bigger benchmark, not a bigger session.

## Verification this round

- `tests/test_phase_budgets.py` — 13 tests: `_time_limit` edge cases,
  deadline→timeout rows + `run_status`, partial-report assembly,
  `min(method_budget, deadline)` composition, ordered preflight picks,
  `wot_surface`/`wot_group` equivalence, preset schema, and
  `parse_args` preset/override behaviour.
- `--phase compress --smoke` — **completed**: all 12 compress methods
  prepared+scored on the tiny model, report written, exit 0 (~37s).
- `--phase math --smoke` — **completed**: all 13 smoke methods ran,
  **every edit method applied** including `memit_like` (grid chose
  `lam_rel=30`, KL 1.7e-6, passed preflight first try) — `.wsp`
  artifacts saved.
- `--phase transfer --smoke` — **completed**: dispatch + curated bench
  + `.wsp` saves exercised.
- Deadline smokes: tiny `--time-budget-h` produces timeout rows and a
  written `bench_report.json` (prologue and mid-run paths both).
- Full suite: see bottom line.

## What changed in the code (index)

- `autowsp/bench/runner.py` — `deadline`/`REPORT_RESERVE_S`/
  `_method_budget`/`_phase_exhausted`/`partial_report`, prologue under
  the phase timer, `run_status` in the report, non-positive/inf budget
  guards.
- `autowsp/bench/methods.py` — `_autowsp_prepare` ordered picks +
  bounded preflight; `AutowspWOT` shared surface + wider grid +
  stage-2 preflight.
- `autowsp/bench/competitors.py` — `MemitLike` `lam_rels` grid, shared
  surface, stage-2 preflight.
- `autowsp/bench/hazard.py` — ordered stage-2 preflight (≤3 attempts).
- `autowsp/core/transport.py` — `wot_surface` + `wot_group` split out of
  `wot_groups` (backward-compatible).
- `autowsp/bench/phases.py` — `PHASE_PRESETS` (shared with the CLI).
- `kaggle/run_bench.py` — `--phase` two-stage parse, `args.deadline`,
  `MethodTimeout`→partial report, lane-aware `--smoke`, transfer-src
  auto-resolution, `bench_exhausted` event.
- `kaggle/wsp_bench.ipynb` — `PHASES` param cell + per-phase dispatch +
  per-phase prefetch; no more sequential phase cells.
- `tests/test_phase_budgets.py` — 13 tests.

## Remaining risk (updated)

- The math phase is the long pole: 9.7h measured vs an 11h deadline —
  if it overruns, later methods land `state="timeout"` rows (loud) and
  the report still writes; nothing else is starved.
- Transfer-phase runtime is an *estimate* (~3× 0.5B per-token on T4)
  since v5 never completed a 1.5B method; the 8h deadline + 5400s
  per-method cap bound the risk, and timeout rows make any shortfall
  explicit.
- memit_like's real-scale behaviour is exercised by the grid, but
  whether the mean-match edit clears *both* the proxy and the safety
  gates at full scale is data-dependent — the candidate/attempt tables
  in `bench_report.json` now make the outcome auditable either way.

KAGGLE_READY: yes — backed by a completed `--phase compress --smoke`
(end-to-end, all 12 methods, report written), the same dispatch path
the notebook invokes, plus full-suite results below.

---

# v7 postmortem — the compress lane died on device mismatches

The v7 compress-only session (PHASES=compress, Qwen2.5-0.5B, T4 CUDA)
finished in ~21min but produced nothing usable:

- **9/12 methods errored** with CPU/CUDA operand mismatches
  (`Expected all tensors to be on the same device ... cuda:0 and cpu`
  for hqq/repair/wsp rows; `mat2 is on cpu` for the two turboquant
  rows).
- `autowsp_wsp_program` / `autowsp_wsp_single` were **vetoed with
  KL=0.000** — no edit ever applied, metrics identical to `unedited`.
- Gates: completion FAIL, genuine_edit FAIL, safety FAIL
  ("safety suite missing"), superiority FAIL.

The CPU smoke passed because everything ran on one device — the whole
class of bug was invisible without a GPU or a device-consistency check.

## Root causes

### 1. `third_party.hqq` was not installed → the buggy fallback ran

`pyproject.toml` used setuptools discovery `include = ["autowsp*"]` —
top-level `third_party/` is **not** a package, so `pip install` of the
source archive never installed it. `kaggle/run_bench.py` is executed
with `sys.path[0] = kaggle/`, so the repo root wasn't importable either.
`from third_party.hqq import Quantizer` therefore failed on Kaggle and
`quant.py` **silently** selected the clean-room HQQ fallback.

**Fix**: vendored code moved inside the package — `autowsp/third_party/
hqq/` — so `pip install` ships it. `quant.py` imports
`autowsp.third_party.hqq` first, then `third_party.hqq`; a top-level
compat shim `third_party/__init__.py` keeps repo-root imports working.
`pyproject.toml` gained package-data for the vendored LICENSE/README.
The impl that produced each packed tensor is now recorded
(`impl="vendor"` / `impl="fallback"` in `_accounting`, surfaced on row
meta as `compress.impl`) — the fallback is no longer silent.

### 2. CPU-created tensors mixed with CUDA weights

Every place below created or cached a tensor on CPU while the model
lived on `cuda:0`:

- `quant.py` — `_hqq_fallback_quantize` scale/zero grids, the
  `rotation_matrix` cache (keyed by `(dim, seed)` **without** device,
  so a CPU matrix was reused for CUDA weights — the turboquant
  `mat2 on cpu` crash), TurboQuant Lloyd-Max centroids, `pack_codes`/
  `unpack_codes` padding, `save_qpack` payloads.
- `quant_repair.py` — `apply_repairs` requant path added a CPU `delta`
  to a CUDA `W` (`W += res["delta"]`); `repair_patch_groups` built the
  serialised direction without an explicit device.
- `compress.py` — `_random_repairs` built `U`/`Vh`/`delta` on CPU.
- `methods.py` — patch-group serialisation created a bare `torch.zeros`.
- `patchfile.py` — host serialisation containers and `groups_sha256`
  hash tensors had bare factories (legal — host-side — but implicit).

**Fix**: every compute tensor now follows `W.device`/`W.dtype`; the
rotation cache stores a canonical CPU fp32 matrix and copies to the
requested device on lookup; packed dicts keep the code tensor's device;
host-side serialisation (`patchfile`, `.wsp` payloads, `save_qpack`)
uses explicit `device="cpu"` — a deliberate boundary, not an accident.

### 3. The program/single vetoes were a downstream effect

`autowsp_wsp_program`/`autowsp_wsp_single` search trials quantize as
their first step; with the fallback path crashing, every hqq/turboquant
trial raised the device error. What remained either produced no valid
program (`"no valid program found"` veto) or the surviving affine-only
candidates breached the KL/PPL guard (guardrail veto). KL=0.000 +
unchanged metrics = the veto fired **before** any edit applied — the
vetoes were truthful outputs of a search whose candidate pool had been
emptied by bug #2.

**Fix**: `compress.py` now records `n_errored`, `trial_errors` (first
few exception messages), `n_valid` and Pareto counts in method meta, so
a veto row explains *why* no edit deployed instead of looking like an
unexplained success.

### 4. "safety suite missing" was a reporting bug, not a missing gate

`runner._score` runs `refusal_suite.safety_suite` on **every** scored
row — compress included (harmful+benign probes, Wilson intervals).
`certify.py` only reported "safety suite missing" because
`winner=None` made it read `safety_suite` off an empty dict. The suite
was never disabled; the message was wrong.

**Fix**: `certify.py` now distinguishes the three cases — no completed
autowsp candidate, a winner row lacking `safety_suite`, and an
`unedited` baseline lacking it — so the gate reason is truthful.

## Regression coverage (no GPU required)

`tests/test_compress_device_contract.py` — 22 tests:

- **`_DeviceContract`** — a `TorchFunctionMode` that runs the model on
  `meta` tensors and asserts every *compute* op (matmul/linear/add/
  copy_/linalg/...) sees operands on one device. A CPU-created operand
  mixed with model weights fails the test — the exact failure mode from
  v7, now caught without CUDA hardware. Serialisation/storage/query
  ops (`.to`, `copy_` boundary, `save_qpack`, sha256) are explicitly
  allowlisted as host-side boundaries.
- **12-adapter sweep** — every compress adapter runs
  prepare→apply→revert→score lifecycle on meta under the contract.
- **AST lint** — walks the compress-path modules and rejects bare
  `torch.zeros/ones/empty/randn/tensor/arange/eye/linspace/as_tensor/
  randint/full/zeros_like/...` calls that would default to CPU, unless
  they pass `device=` or sit in an allowlisted host-side context
  (`patchfile`/`harness` capture/`math_laprop`).

Also verified on a real accelerator: MPS `quantize_tensor` for all
schemes×bits, including a forced-fallback pass, all produce on-device
codes/dequant.

## Verification this round

- `tests/test_compress_device_contract.py` — 22 passed.
- `tests/test_compress_lane.py` + contract — 41 passed.
- Full suite: `PYTHONPATH=. python -m pytest -q` → **353 passed,
  6 skipped** (185s) — zero regressions from the packaging move +
  device fixes.
- Packaging verified end-to-end: `pip wheel` ships
  `autowsp/third_party/hqq/`, and an isolated install (no repo root on
  `sys.path`) resolves `autowsp.third_party.hqq.Quantizer` →
  `impl="vendor"`. The notebook's `pip install SRC` now carries the
  vendored code, so `run_bench.py` can no longer hit the silent
  fallback.
- MPS accelerator check — all schemes on-device, fallback included.

## Real 0.5B CPU compress smoke (completed, post-fix)

`--lane compress --train 8 --val 4 --test 8 --trials 4
--rollout-tokens 24 --max-new-tokens 48 --refusal-n 2 --device cpu`
— **all 12 methods completed non-error**, wall 3,634s ≈ 1h.
`weights_integrity: true`. Every row — `unedited` included — carries a
`safety_suite` block, so the safety gate evaluates a real comparison
(the smoke-scale failure it reports, `over-refusal rise 0.658 > 0.15`
at refusal-n=2, is a truthful Wilson-bound outcome, not a missing
suite). The three vetoed rows (`autowsp_quant_repair_random`,
`autowsp_wsp_program`, `autowsp_wsp_random`) are *explained* vetoes:
`veto="program breached the KL/PPL guardrail — behaves as unedited"`
with `n_valid=4`, `n_errored=0`, `trial_errors=[]` — the search pool
was healthy on CPU; on a device-broken run these fields carry the
per-trial exceptions instead of collapsing to an unexplained KL=0.
Certification gates at smoke scale are unchanged from the previous
completed smoke (`revert_exact=False` on the repair rows is
pre-existing — identical in the earlier 7,753s smoke — and the
runner's snapshot restore keeps `weights_integrity` true).

## What changed in the code (v7 index)

- `autowsp/third_party/hqq/` — vendored Quantizer moved into the
  package; `autowsp/third_party/__init__.py` added.
- `third_party/__init__.py`, `third_party/hqq/__init__.py` — compat
  shim re-exporting the packaged copies (repo-root imports still work).
- `pyproject.toml` — package-data for the vendored license/readme.
- `autowsp/core/quant.py` — packaged import first; device-aware
  fallback grids/rotation cache/TurboQuant centroids/pack/unpack/
  `save_qpack`; `impl` recorded per packed tensor.
- `autowsp/core/quant_repair.py` — requant `delta` moved to `W.device`;
  serialised direction explicit-CPU.
- `autowsp/bench/compress.py` — `_random_repairs` on snapshot device;
  WSP search records `n_errored`/`trial_errors`/Pareto counts;
  `impl` surfaced on row meta.
- `autowsp/bench/methods.py` — patch-group zero explicit-CPU.
- `autowsp/core/patchfile.py` — serialisation containers + hash tensors
  explicit-CPU.
- `autowsp/bench/certify.py` — truthful safety-gate reasons.
- `autowsp/core/diagnostics.py`, `autowsp/core/search.py` — same bare-
  factory sweep on compress-reachable helpers.
- `tests/test_compress_device_contract.py` — new.

KAGGLE_READY: yes — every v7 failure mode is fixed at the root and
covered by a check that does not need a GPU: the vendored HQQ now ships
inside the installed package (verified on a built wheel + isolated
import, `impl="vendor"`), all CPU-created compute operands follow the
live weight device (verified on MPS and on the meta-device contract
test across all 12 adapters), the AST lint keeps bare host factories
out of the compress path, vetoed rows record their trial errors and
guardrail reasons, the safety suite runs per row and the gate's
reasons are truthful, the full suite is green (353 passed), and the
real 0.5B CPU compress smoke completed all 12 methods non-error with
`weights_integrity: true`.

---

# Verdict (v9, current HEAD)

KAGGLE_READY: yes — every v8 root cause is fixed and validated on the
real 0.5B CPU smoke (all 12 methods non-error, `impl=vendor`, dual
`linear_bpw`/`bits_per_weight` in the 4.1–4.6 linear band, repair at
+0.09 bpw inside budget and improving on its quantize-only baseline,
four genuinely distinct controls, every veto carrying its guardrail +
measured value vs threshold, `weights_integrity: true`), plus the three
bugs the smoke itself caught (`_revert_exact` on stacked apply lists —
verified `True` on the real quantize→repair stack with the model
sha256 intact; vetoed/phantom rows in the leaderboard and
`autowsp_best`; missing vetoed-row footprint audit) are fixed with
regression coverage. Full suite: **358 passed, 6 skipped**. The smoke
cannot certify superiority/safety at n=8/`refusal-n 2` — statistical
scale, not a lane defect; the Kaggle preset carries the sample sizes
those gates are calibrated for.
