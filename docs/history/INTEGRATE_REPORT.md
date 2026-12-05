# INTEGRATE_REPORT — paths 1+6+2 on `integrate-hazard`

Branch: `integrate-hazard` (worktree `<worktree>/integrate-hazard`),
created from frozen base `a3d9b29` (`origin/kaggle`). Pushed to
`origin/integrate-hazard`. Never touched `master`/`kaggle`.

Merged in order with `git merge --no-ff`:

1. `7551f5d` merge `path-device-fix` — device contract (`align_operand`),
   transactional apply + fail-closed `srch.revert`, bench lifecycle
   instrumentation (`weights` block, sha256 restore, `weights_integrity`).
2. `7d3922d` merge `path-eval-audit` — schema v2 records, competitor
   registry, `certify` gates, 6 audit adapters, safety suite, power
   analysis.
3. `390ce2e` merge `path-hazard-compiler` — `core/hazard_compiler.py`,
   `bench/hazard.py`, `tests/test_hazard.py`, `runs/…/REPORT.md`.
4. `a6dbc1c` integration commit — registration, CUDA hardening, Kaggle
   config (details below).

## Merge conflicts and resolution

Only two files conflicted, both on the eval-audit merge (hazard merged
clean — purely additive):

- **`REPORT.md` (add/add).** Both device-fix and eval-audit added a root
  report. Kept both verbatim as `REPORT-device-fix.md` and
  `REPORT-eval-audit.md`; hazard's report already lives at
  `runs/path-hazard-compiler/REPORT.md`.
- **`autowsp/bench/runner.py` (5 hunks — union resolution, no dead code).**
  - imports: kept `patchfile`, `TENSOR_INPUT_KIND` (device-fix) **and**
    `steer`, `loop_sem`/`eval_manifest`/`power`/`refusal_suite`
    (eval-audit).
  - helpers: kept `_weight_names`/`_applied_stats` **and** `_problem_id`.
  - `_score`: eval-audit's schema-v2 body (multi-seed eval via
    `_eval_method(handle, check, extract, decode_seed)`, `state` field,
    `safety_suite`, `policy_kl`, `neutral_completion`, `budget_lanes`,
    `score_wall_s`, `applied.revert_exact`) **wrapped in device-fix's
    lifecycle**: `_weights_ok` fail-closed gate, `fp_before`
    state-dict fingerprint, `weights{applied,delta,logit_maxdiff,noop,
    restored}` block, `artifact` sha256 block, `RevertError`-aware
    finally that flips `_weights_ok` and marks downstream rows
    `contaminated`. Error rows keep eval-audit's `state:"error"`.

## Post-merge integration work (`a6dbc1c`)

- **Registration.** `bench/hazard.py` self-registers `HAZARD_ADAPTERS`
  into `ADAPTERS` on import (the `competitors.py` pattern);
  `bench/__init__.py` imports it and extends `ALL_METHODS` →
  `--methods all` now covers **19 methods**. `bench/registry.py` gains
  4 entries: `autowsp_hazard` (role=autowsp), `autowsp_hazard_margin_free`
  (role=control, **required** — a hazard win without its matched control
  can't be attributed), `autowsp_hazard_random` + `autowsp_hazard_onestep`
  (controls, optional). `kaggle/run_bench.py --smoke` list includes all
  four.
- **Device contract on the hazard path.** `hz.apply_group` is now
  transactional (`srch._rollback` on mid-apply failure); probe reverts
  use shared `srch.revert` (reverse-order, best-effort, `RevertError`);
  deltas stay fp32 and are cast to `W.device`/`W.dtype` only at the
  indexed write — the same contract as `search.apply_candidate`.
- **OOV guard (bug found by the integrated smoke).** The scripted "T"
  decode emits ids up to `max_new_tokens` — 512 > the tiny model's
  vocab 256 — and hazard's stats/probe replay sequences through the
  embedding → `IndexError`. `find_direction`/`wot_groups` never crashed
  because they mask-skip repeat-free sequences. Fix: `hz.in_vocab` skips
  non-replayable sequences in `AutowspHazard.prepare` (consistent
  `seq_idx`) and `site_output_stats`. Real tokenizers always emit
  in-vocab ids; nothing is clamped or silently changed.
- **`_RecordingRunner._eval_method`** (hazard.py `--real` diagnostic)
  updated to the schema-v2 signature — delegates to `super()` and slices
  rich records, instead of reimplementing the old minimal-record path.
- **Registry test updated** (`test_hazard.py`): the hazard family is now
  asserted *in* `bm.ADAPTERS`.

## New tests (2, in `tests/test_hazard.py`)

- `test_apply_group_casts_cpu_fp32_deltas_to_fp16_weights` — fp16 weights
  + fp32 CPU deltas: the dtype/device-mismatch fixture the task asked
  for (apply casts at write; revert exact).
- `test_apply_group_is_transactional` — mid-apply failure (layer_weight
  raises on layer 1) restores layer 0 bitwise.

## Verification

```
pytest tests -x -q                     -> 266 passed, 6 skipped (82.6s)
pytest test_hazard/test_bench/reliability (rerun on final code)
                                       -> 75 passed, 5 skipped (33.9s)
python kaggle/run_bench.py --smoke     -> all 13 methods prepared+scored,
     weights_integrity=true, hazard applied delta_fro=0.113,
     revert_exact=true, noop=false, autowsp_hazard*.wsp saved.
```

Smoke flags: `autowsp_beats_all_baselines=false`,
`autowsp_certified_win=false` — completion gate correctly fails on
not-run required methods (scripted smoke is plumbing only; no win is
or can be claimed from it).

## Kaggle run configuration (v4)

v3 baseline: n=48 test, 0.5B+1.5B, ~1h47m T4, ~10 methods (2 errored,
WOT vetoed). v4 ships the full 19-method field + hazard pipeline.

| phase | model | splits | tokens | notes |
|---|---|---|---|---|
| 1 | Qwen2.5-0.5B | 32/16/**208** | rollout 256, mnt 512 | trials 80, synthetic, decode-seeds 2, time-budget 8h |
| 2 | Qwen2.5-1.5B | 32/16/96 | same | + `--transfer` of 0.5B .wsp, time-budget 4h |

- ≥200 paired test items on 0.5B: **208** (target met).
- Hazard runs at REPORT-recommended real settings (adapter defaults:
  mus 0/0.3/3.0, scales 1.0/0.3, γ=1, λrel=1e-2, KL cap 0.15,
  margin_target 1.0, max_sites 12, top_k 8, horizon 24, k=256,
  n_layers 4, include_wot).
- **Estimate:** v3 ≈1.85M tokens/2 models in 107 min → ~290 tok/s
  effective; pessimistic ~100–150 tok/s (per-prompt decode for weight
  methods). v4 0.5B ≈ 2.4–3.0M tokens → ~3–6h; 1.5B ≈ 1.5–2.0M →
  ~2.5–4h. **Total ≈ 6–9h typical, headroom to the 12h limit.** Script
  prints a measured ETA early; `--time-budget-h` guards optional phases.

## Kaggle status

**Auth failed** — `kaggle kernels list --mine` and `datasets status`
return "Authentication required" (`~/.kaggle/kaggle.json` exists but is
rejected; `datasets list` answers only because it's anonymous). Per task
rules no credential fix was attempted and no key material was printed.
Exact commands (build → `datasets version` → `kernels push` →
`status`/`output`) are in **`KAGGLE_NEXT.md`**. Dataset + kernel metadata
are already pointed at `riyanshd1/autowsp-src` /
`riyanshd1/autowsp-wsp-bench-gpu`, private, GPU+internet on.

## Flag status

No win is claimed. `autowsp_beats_all_baselines`/`autowsp_certified_win`
remain **false** until produced by the completed Kaggle run's
`bench_report.json`.
