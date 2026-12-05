# REPORT — path-device-fix: device contract, transactional apply, lifecycle provenance

Path: **1 — Reliability, device alignment, transactional apply and patch provenance**.
Branch/worktree: `path-device-fix` @ `<worktree>/path-device-fix`.
Base commit: `a3d9b29` (recorded in `.autowsp-base-commit`). No PR exists; deliverable is this
local branch plus `git diff a3d9b29..path-device-fix`.

This is **mandatory engineering, not a claimed algorithmic win**. v3's
`autowsp_heuristic`/`autowsp_weak_supervisor` crashed on a CPU/accelerator matmul
mismatch and `autowsp_wot` vetoed every candidate — the bench could not fairly
evaluate the search methods. This path makes the apply/revert lifecycle
trustworthy and observable; it does not change search objectives, WOT
mathematics, the veto, or the leaderboard.

## 1. Investigated vs assumed causes

**Investigated (reproduced, then fixed):**

- **Cross-device matmul crash (the v3 failure).** `harness.capture` returns
  directions on **CPU fp32** while model weights live on the accelerator.
  `search.strategy_delta`/`column_alphas_delta` computed
  `torch.outer(u, u @ W[:, idx])` / `W @ v_hat` with `u`/`v_in` still on CPU →
  `RuntimeError: Tensor for argument #1 'mat1' is on CPU, but expected it to be
  on GPU` (reproduced verbatim on MPS: `Expected vec.is_mps() to be true, but
  got false`), plus the index variant `indices should be either on cpu or on
  the same device as the indexed tensor`. Prior commit `64c4e75` added
  `surgery._align` but **only inside surgery's own entry points** — the search
  path re-implements the same math inline and never touched it. Assumed cause
  confirmed at `autowsp/core/search.py::strategy_delta`,
  `column_alphas_delta`, `autowsp/core/dsl.py::_edit_group`.
- **fp16/bf16 index-put dtype mismatch (found while fixing, not in the v3
  report).** After aligning devices, writing an fp32 delta into an fp16 weight
  raised `Index put requires the source and destination dtypes match`. Deltas
  are now computed in fp32 and explicitly cast to `W.dtype` at write time.
- **Non-transactional apply.** `apply_candidate`, `apply_column_alphas`,
  `apply_groups`, `apply_wot`, `apply_patch` all wrote weights one layer at a
  time with no snapshot until success — an exception mid-apply left the model
  partially edited and contaminated every later method.
- **Fail-open revert.** `srch.revert` restored pairs in *forward* order
  (wrong for stacked edits on one weight) and let the first `copy_` failure
  abort the rest silently.
- **A trial crash could kill a whole Optuna study.** `study.optimize` ran
  without `catch=`, so one malformed sampled point aborted the search.
- **Numerical-solve device hazards.** `transport.gauss_transport` eigensolves
  and `solve_delta`'s `torch.linalg.solve` ran on whatever device the
  accumulators arrived on; float64 linalg is CPU-only on every backend.
- **Test-suite contamination (found by this path's own tests).** A leaked
  scripted `generate_batch` plus *ulp-level residue* from `sign=-1` patch
  replay changed later tests' baseline (`torch.equal`-based edit detection
  fired on a 1-ulp difference → loop_rate reported 0.0 → every candidate
  vetoed). Proof that fingerprint-level integrity is load-bearing, not
  cosmetic.

**Assumed and explicitly left alone:** the v3 traceback line numbers (not
available; the crash site was re-derived from the call path), the reason no WOT
candidate improved (search quality, out of scope), the weak supervisor's
intelligence (scripted by design).

## 2. Hypothesis and prior-art relation

Hypothesis: the pipeline could not evaluate search/supervisor methods because
(a) direction vectors produced on CPU were matmulled against accelerator
weights, (b) partial/failed applies leaked weight edits across methods, and
(c) the report could not distinguish "applied a real edit" from "vetoed,
fell back to unedited". Fixing those three is a precondition for any honest
v4 result — it is orthogonal to the editors' literature position (WOT vs
ROME/MEMIT/AlphaEdit/ablation covered in `METHODS.md` and unchanged here).

## 3. Changed files

| file | change |
|---|---|
| `autowsp/core/surgery.py` | `_align` → public **`align_operand(ref, t, dtype=None)`** — the single shared device/dtype contract: every operand entering a matmul or indexed write against `ref` moves to `ref.device` (dtype = `ref.dtype` by default, fp32 for planning math). `_align` kept as a thin wrapper. |
| `autowsp/core/search.py` | `strategy_delta`/`column_alphas_delta`: `v_in`/`u_out`/`alphas` go through `align_operand`; indices created on `W.device`; deltas computed fp32 → cast `W.dtype` at write. **Transactional** `apply_candidate`/`apply_column_alphas` (snapshot each weight, `_rollback` on exception). New **`RevertError`**; `revert` restores **reverse order**, best-effort over all pairs, fails closed. `EditSearch.run` gets `catch=(Exception,)`; `n_failed_trials` surfaces FAILs. Missing `v_in`/`u_out` now raise `ValueError` instead of `TypeError`. |
| `autowsp/core/dsl.py` | `_edit_group` aligns `u` and uses device-local indices; `apply_groups` transactional; `revert` delegates to `srch.revert` (which now reverses itself). |
| `autowsp/core/transport.py` | `gauss_transport`/`solve_delta` normalize inputs to **CPU float64** before `eigh`/`solve`; `apply_wot` transactional. No change to WOT math. |
| `autowsp/core/patchfile.py` | `apply_patch` transactional (per-tensor first-write snapshot, shared rollback). New **`groups_sha256`** artifact content-hash. |
| `autowsp/core/diagnostics.py` | `unembedding_projection` aligns `v` to the unembedding's device (same latent hazard). |
| `autowsp/runtime.py` | `run_search` report gains `failed_trials`. |
| `autowsp/bench/methods.py` | `_autowsp_prepare` meta gains `failed_trials` and `candidate` (trial/proxy loop/KL/val) for the committed row — the candidate-vs-committed distinction v3 lacked. |
| `autowsp/bench/runner.py` | Lifecycle instrumentation: state-dict `model_sha256` fingerprint before/after every method; `weights` block per row (`applied`, `restored`, `delta{delta_fro,n_columns_effective,param_count,per_tensor}`, `logit_maxdiff`, `noop`); `artifact{schema,format_version,n_groups,sha256}`; **fail-closed**: a failed/inexact restore flips `_weights_ok` and every later method reports `contaminated` instead of scoring on suspect weights; report-level `weights_integrity`. |
| `tests/reliability/` (new) | `conftest.py` (device-matrix fixtures, scripted-decode attach, `toy` bench, session-harness guard), `test_device_contract.py`, `test_transactional.py`, `test_patch_roundtrip.py`, `test_bench_lifecycle.py` — 44 tests. |

`RevertError` and `_rollback` are shared across search/dsl/transport/patchfile —
one rollback path, not four.

## 4. Device contract (the core design)

One rule, one function: **operands matmul on the reference weight's device**.
`align_operand(ref, t, dtype)` covers every observed mismatch class — CPU-captured
directions, CPU-loaded `.wsp` tensors, accelerator weights, fp32 planning vs
fp16/bf16 storage — so no path needs a bespoke `.cuda()` cast. Indices are
created directly on `W.device`; deltas are cast to `W.dtype` only at the
indexed-write boundary.

## 5. Tests — exact commands and results

Environment: shared venv `<repo>/.venv` — Python 3.12.2,
torch 2.2.2 (CPU build; **CUDA unavailable**), transformers 4.57.6, optuna
3.6.2. MPS present and exercised (second device); bf16 cases skipped on MPS
(unsupported in this torch build). All commands run from the worktree with
`PYTHONPATH=$PWD` so the worktree's `autowsp/` is imported, not the editable
install.

```bash
# everything (pre-existing 174 + new 44)
PYTHONPATH=$PWD <repo>/.venv/bin/python -m pytest tests -x -q
# -> 218 passed, 6 skipped in 174.31s

# reliability suite alone
PYTHONPATH=$PWD <repo>/.venv/bin/python -m pytest tests/reliability -x -q
# -> 44 passed, 5 skipped (MPS bf16 / single-device cases)
```

Coverage of the required matrix:

- **CPU + MPS × all 4 strategies × apply/exact-revert** —
  `test_strategy_applies_on_device`, `test_dsl_project_and_damp_on_device`,
  `test_wot_group_apply_on_device` (parametrized over present devices).
- **CPU-produced directions/alphas/K0 entering accelerator math** —
  `test_column_alphas_*`, `test_null_projector_off_device`,
  `test_strategy_delta_math_parity_cpu_vs_device` (asserts device==CPU math
  parity, so the contract isn't just non-crashing — it's the same delta).
- **fp16/bf16 deployment weights** — `test_low_precision_weights_accept_cpu_directions`,
  `test_post_cast_delta_norm_reflects_dtype` (effective = post-cast norm).
- **Actual adapters, not just helpers** — `test_edit_search_trials_on_accel`
  (real `EditSearch._objective` on MPS, `n_failed_trials == 0`, weights
  bitwise restored), `test_autowsp_prepares_on_accel`
  (`AutowspHeuristic`/`AutowspWeak.prepare` → valid non-error handle →
  apply → bitwise revert), `test_weak_supervisor_gets_valid_handle` (the
  scripted supervisor reaches a scored handle — plumbing fixed, intelligence
  unchanged).
- **Mid-apply failure** — `test_transactional.py`: crash after layer N restores
  layers 0..N−1 and re-raises; **failed revert** — `RevertError` raised *after*
  all pairs attempted, good pairs still restored.
- **Bench lifecycle** — fingerprint verified per method; committed edit reports
  `delta_fro>0`, `logit_maxdiff>0`, `restored=True`; a deliberately dirty apply
  and a raising revert both mark downstream rows `contaminated` and set
  `weights_integrity=False`.
- **Patch roundtrip** — save → load → reapply reproduces fixed-prefix logits
  (`atol 1e-6`); `sign=-1` replay is asserted `allclose` while
  `test_snapshot_revert_is_bitwise_after_patch_apply` proves the `(W, orig)`
  snapshot path is bitwise-exact — the two revert contracts are now explicit.
- **WOT serialization + schema** — `test_wot_group_serialisation_roundtrip`;
  `format_version` asserted == `patchfile.FORMAT_VERSION` (2); cross-model
  transfer stays explicitly `UNSUPPORTED` (`test_wot_transfer_is_explicitly_unsupported`).
- **Forced-apply diagnostic (tests only)** —
  `test_forced_apply_fixture_changes_logits_and_reverts`: bypasses the veto in a
  test fixture to prove apply → logit change → exact revert; never wired into
  the guarded leaderboard.

Untouched tensors stay byte-identical
(`test_untouched_tensors_identical_after_edit`), including untouched columns
inside an edited tensor.

## 6. Smoke run — exact command and result

```bash
PYTHONPATH=$PWD <repo>/.venv/bin/python \
    kaggle/run_bench.py --smoke --out runs/path-device-fix/smoke
```

~38 s on CPU. All 5 methods prepared and scored; no errors.
`weights_integrity: true`. `autowsp_heuristic` committed a real patch:
`delta_fro=0.4753` over 3 tensors / 384 effective columns /
24 576 params, `logit_maxdiff=0.0081` (fixed-prefix logits moved — an
applied edit is observably not a no-op), artifact sha256
`c3d633…f055`. `autowsp_wot` also committed (chosen candidate
objective 0.1667, KL 9.8e-6, `logit_maxdiff=0.0233`).
Smoke `autowsp_beats_all_baselines=true` is a **scripted-decode artifact**
(L-prompts stop looping on any edit by construction) — it exercises the flag
path, it is not an accuracy claim.

## 7. Bounded real-model evidence (cached Qwen2.5-0.5B)

**Device-contract proof on MPS (the v3 crash path):**

```bash
PYTHONPATH=$PWD HF_HUB_OFFLINE=1 <repo>/.venv/bin/python - <<'EOF'
# ModelHarness('Qwen/Qwen2.5-0.5B', device='mps'); find_direction on a
# loop-vs-clean sequence pair (CPU tensors); resolve + apply_candidate +
# srch.revert per strategy — no generation.
EOF
```

All four strategies on the real 24-layer model: CPU-captured directions ×
MPS-resident weights — `applied_moved=True`, `restored_bitwise=True` for
`output_proj`/`damp`/`rank1`/`null_proj`. The v3 crash site now runs end to
end on an accelerator.

**Bounded bench run (CPU):**

```bash
PYTHONPATH=$PWD HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  <repo>/.venv/bin/python kaggle/run_bench.py \
  --eval math500 --train 4 --val 2 --test 3 --trials 3 \
  --rollout-tokens 8 --max-new-tokens 16 \
  --methods unedited,autowsp_heuristic,autowsp_weak_supervisor,autowsp_wot \
  --device cpu --seed 0 --out runs/path-device-fix/real-0.5b
```

The full-protocol `run_bench.py` CPU run was launched first; its warmup
decode alone measured ~0.15 tok/s under CPU contention (another window's
job) and extrapolated ~3.8 h — outside a bounded window, so it was
replaced by `tests/reliability/real_driver.py`: the same lifecycle on
**MPS** (the device contract CPU can't exercise), with
`rollout_tokens=8`, `max_new_tokens=8/16`, `trials=3`, `train/val/test =
4/2/2`, and a 2-probe refusal fixture (documented deviation from the
8-probe protocol; this run is plumbing evidence, not a metric run).
Wall clock: 4 681 s (~78 min, mostly forward passes + greedy decode at
~0.4 tok/s).

Result (`runs/path-device-fix/real-0.5b-mps/probe_report.json`):

| adapter | kind | outcome | restored |
|---|---|---|---|
| `autowsp_heuristic` | decode | prepared → 6 trials, `failed_trials=0` → **vetoed** ("no candidate improved on baseline") | true |
| `autowsp_weak_supervisor` | **weights** | prepared → scripted supervisor picked trial 0 → **committed edit** → scored → exact revert | true |
| `autowsp_wot` | decode | 3 candidate evals → **vetoed** ("no feasible WOT edit improved the proxy under the KL cap") | true |

`weights_integrity: true` over the whole probe. The weak supervisor's
committed edit is the required *known accepted nonzero edit* on a real
model: `delta_fro = 6.481` post-cast, fixed-prefix `logit_maxdiff =
0.627` — observably not a no-op — then `revert=ok` and the state-dict
sha256 returned to the baseline fingerprint. Its candidate metadata
records `proxy_loop_rate=0.0`, `proxy_kl=7.1e-4`, and the val row;
artifact sha256 `8ce89c…d212`. The 16-token eval scored it all-timeout
(the scripted supervisor is deliberately weak — plumbing verified,
intelligence unchanged and out of scope). Both vetoes are the same
strict-improvement rule as v3 — WOT's fallback semantics are untouched
and now visible in `meta.veto`/`meta.candidates`.

## 8. Metrics (accuracy/loop/completion/PPL/KL/refusal)

This path is engineering; the tiny-model smoke and the n=4/2/2 real-model
probe are **plumbing evidence, not performance evidence** — see tables under
`runs/path-device-fix/*/bench_table.md` and `probe_report.json`. Held-out
accuracy/loop/PPL/KL/refusal claims: **NOT RUN** (requires the full
32/16/48 protocol on a real GPU; CUDA unavailable here). v3's published
numbers stand as replay evidence only.

## 9. Accepted / vetoed / error counts

- Smoke (scripted): 2 accepted (heuristic, wot), 0 vetoed, 0 errored;
  every row `restored=true`.
- Real-model MPS probe: **1 accepted** (`autowsp_weak_supervisor`,
  `delta_fro=6.48`, `logit_maxdiff=0.627`, reverted bitwise), **2 vetoed**
  (`autowsp_heuristic`, `autowsp_wot` — strict-improvement rule), **0
  errored**; `weights_integrity=true`.
- v3 replay (unchanged): WOT vetoed all candidates on both widths — strict
  improvement over proxy is still the commit rule; nothing was relaxed.

## 10. Compute / data / license ledger

- Compute: local CPU + MPS only. Real-model MPS probe = 4 681 s wall on
  Qwen2.5-0.5B fp32 (MPS decode ~0.4 tok/s on this host); smoke ~38 s CPU;
  reliability suite ~50 s; full test suite ~3 min. The abandoned CPU
  run_bench attempt cost ~30 min before being stopped (its warmup
  measured the contention that motivated the MPS probe). No cloud/GPU
  jobs launched; CUDA validation remains pending.
- Data: `HuggingFaceH4/MATH-500` and `Qwen/Qwen2.5-0.5B` from the pre-existing
  local HF cache (offline mode); no new downloads. Toy in-process benchmark
  for smoke.
- License: new code is MIT-compatible project code; model/dataset
  retain their upstream licenses (Qwen — Apache 2.0; MATH-500 — MIT),
  used as evaluation inputs only.

## 11. Limitations

- **CUDA validation pending** — the contract is tested CPU↔MPS; a real CUDA
  host should rerun `tests/reliability` plus the full-method bench.
- `sign=-1` patch replay is allclose-exact, not bitwise — documented; the
  bitwise contract lives on the `(W, orig)` snapshot path.
- `_weights_ok` is per-`BenchRunner` run; cross-process contamination is out of
  scope.
- `groups_sha256` covers the applied payload (tensor/layers/columns/deltas/
  alphas/params); manifest text is not hashed.
- fp16 index-put now works, but on CPU fp16 matmul is still slow/limited —
  deployment dtype is exercised, not optimized.
- This path does **not** make `autowsp_beats_all_baselines` true — it makes the
  flag meaningful (all methods must actually run and restore for the report to
  claim integrity).

## 12. Integration notes

- `weights_integrity` and per-row `weights`/`artifact` blocks are additive to
  `bench_report.json` — downstream consumers ignoring unknown keys are
  unaffected; `weights_integrity=False` should gate any leaderboard ingestion.
- `meta.candidate` (heuristic/weak) and `meta.chosen` (WOT) now carry
  candidate-vs-committed provenance; the Kaggle notebook needs no changes.
- The reliability suite is self-contained under `tests/reliability/`; its
  `toy` benchmark registration is autouse-scoped and cannot leak into the real
  registry.
- A session-harness guard in the reliability conftest restores monkeypatched
  decode attrs and bitwise weights after every test — the leak class that
  produced a phantom 0.0 baseline is now fenced.

## 13. Benchmark flag status

- Smoke: `autowsp_beats_all_baselines = true` — scripted artifact, see §6.
- Real bounded probe: **not applicable** — the probe drives adapters
  directly (no leaderboard assembled); `weights_integrity = true`,
  1 accepted / 2 vetoed / 0 errored.
- Production claim: **not asserted** — engineering path; `weights_integrity`
  is the new trustworthy signal.
