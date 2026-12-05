# PREFLIGHT REPORT — integrate-hazard

Verification record for the Kaggle v4 failure fixes. Everything below was
executed locally on this worktree (`integrate-hazard`); no Kaggle run was
started or touched.

## 1. Kaggle v4 failure — root causes and fixes

| # | Error (v4 certified.json) | Root cause | Fix |
|---|---|---|---|
| 1 | `TypeError: Got unsupported ScalarType BFloat16` on **every** method incl. `unedited` | `model_sha256()` hashed weights via `t.numpy().tobytes()`; NumPy has no bf16 dtype. It runs inside every method's scoring window (`_score`), so one site killed the whole bench. | `patchfile.model_sha256` now hashes raw stored bytes: `t.reshape(-1).view(torch.uint8).numpy().tobytes()` — dtype-agnostic (bf16/fp16/fp32/int). |
| 2 | `RuntimeError: expected scalar type BFloat16 but found Float` on `affine_act` | `AffineAct._hook` kept `u_hat` in fp32 and matmul'd it against bf16 hidden states (`x @ u_hat`). Same latent bug in `runner._policy_kl`'s affine probe and `steer.residual_steering` (fp32 vector subtracted from bf16 hidden). | All three hooks now compute in `surgery.math_dtype(h)` (fp32 for bf16/fp16 activations, native for fp32/fp64) and cast the result back to `h.dtype` at the write. |
| 3 | `AttributeError: 'int' object has no attribute 'get'` on `memit_like` | `eval/synthetic.check` did `json.loads(text).get("answer")`. A bare JSON scalar (`"5"` → `int`) parses fine but has no `.get`; it crashed inside memit_like's post-edit `score_fn`. | `check` now requires `isinstance(obj, dict)` before `.get`. A parseable non-object reply is a wrong answer, not a verifier crash. |
| 4 | `autowsp_beats_all_baselines=true` with every method errored at 0 | The legacy flag compared only `group in ("baseline","control")` rows, skipped errored ones, and counted a strict `<` of equal keys — a trivial tie of errors read as a win. `_assemble` also computed paired stats against an empty baseline. | `wins` now follows the registry's own semantics: `not certification_blockers(manifest)` (every *required* entry must have completed — errors/vetoes/not-run block), non-empty `must_beat` set, strict `<` on the north-star key. `beats_unedited` requires both rows valid. Paired stats gated on a non-empty baseline. Errored rows sink to the bottom of the ranking. |
| 5 | Silent GPU burn when the baseline dies | `run()` caught per-method exceptions and kept going — v4 scored 18 methods against a baseline that never existed. | New `BaselineError` in `bench/methods.py`; `run()` raises immediately if `unedited` returns an error handle in prepare **or** an error row in score. `run_bench.py` emits a `bench_aborted` event (events.jsonl is flushed per line) and exits non-zero; the notebook prints the exit code and a loud failure banner (was `check=False` + silence). |
| 6 | `model2`/`--dtype` inconsistency (found in audit) | `run_bench.py` loaded model1 with `dtype=load_dtype` but model2 without it; no `--dtype` flag existed at all. | Added `--dtype {auto,float32,bfloat16,float16}`; both model loads honour it. |

### The dtype contract now enforced everywhere

- **Edit/hidden math:** `surgery.math_dtype(W)` = `W.dtype` when fp32/fp64,
  else fp32. Surgery ops (`rank_one_subtraction`, `null_space_projection`,
  `output_projection`) align operands and compute in that dtype, with a
  single cast at the in-place write. fp64 weights keep full fp64 precision
  (tests require residuals < 1e-10).
- **Stored deltas:** `strategy_delta`/`column_alphas_delta` compute in
  `math_dtype` and return the delta **in `W.dtype`** — what `W += delta`
  actually stores, so reported norms are the effective post-cast norms.
  `.wsp` artifacts and dsl/transport groups keep fp32 storage; the cast to
  `W.dtype` happens once inside `apply_groups`/`apply_patch` at write time.
- **Activation hooks** (steer, affine_act, caa, `_policy_kl`): wide-precision
  math, write-back cast to the activation dtype.
- **Analysis/NumPy:** only raw bytes cross the NumPy boundary (sha256);
  capture/diagnostics already returned CPU fp32.

## 2. Regression coverage added — `tests/test_bench_dtypes.py`

| Test | What it locks in |
|---|---|
| `test_model_sha256_low_dtype[bf16|fp16]` | hashing works on both low-precision dtypes (the universal gate) |
| `test_model_sha256_distinguishes_dtypes` | fp32/bf16/fp16 give distinct fingerprints |
| `test_synth_json_verifier_nonobject` | scalar/list JSON replies are wrong answers, not crashes |
| `test_affine_and_steer_hooks_low_dtype[bf16|fp16]` | the exact v4 dtype mix, replayed on real forwards |
| `test_all_methods_low_dtype[bf16|fp16]` | **all 19 registered methods** end-to-end on the tiny model in each low-precision dtype; every row must reach `decode`/`applied`/`vetoed`; `weights_integrity` true |
| `test_each_method_bf16[method]` ×19 | per-method isolation runs so a regression names its method |
| `test_unedited_prepare_error_aborts` / `test_unedited_score_error_aborts` | `BaselineError` raised; nothing downstream prepares/scores |
| `test_win_flag_blocked_by_errored_baseline` / `_errored_unedited` | flag stays false when a required competitor/unedited errors |
| `test_win_flag_false_on_trivial_tie` | the v4 all-errored shape can never read as a win |
| `test_win_flag_true_on_clean_strict_win` | the flag still fires on a genuine win |

## 3. Test + smoke commands and results

### Unit suite (venv: `<repo>/.venv`)

```
python -m pytest tests/ -q
→ 299 passed, 6 skipped, 0 failed   (257.7 s, rerun 2026-11-09)
```

305 tests collected: 272 pre-existing + 33 new in
`tests/test_bench_dtypes.py`. The 6 skips are pre-existing
MPS/device-conditional skips in `tests/reliability/`, unchanged by
this work.

### Real-model bf16 CPU smoke — Kaggle phase-1 code path

```
PYTHONPATH=<worktree> HF_HUB_OFFLINE=1 python kaggle/run_bench.py \
  --model Qwen/Qwen2.5-0.5B --eval math500 \
  --train 4 --val 2 --test 4 --trials 3 \
  --rollout-tokens 32 --max-new-tokens 48 \
  --synthetic --decode-seeds 2 \
  --dtype bfloat16 --device cpu --refusal-n 2 \
  --out /tmp/wsp_smoke_bf16
```

- Model loaded `torch.bfloat16` on CPU — the failing dtype on a different
  device, so the dtype contract is what's exercised.
- `--refusal-n 2` caps the 48-probe safety suite at 4 probes; everything
  else is the exact Kaggle flag set and code path.

#### Per-method states (bf16 smoke)

From `/tmp/wsp_smoke_bf16/bench_report.json` (wall clock 36,696 s ≈ 10.2 h,
`weights_integrity: true`, `autowsp_beats_all_baselines: false`,
`autowsp_certified_win: false` — honest flags, no false positive):

| Method | State | Test acc (n=4) |
|---|---|---|
| unedited | decode | 0.00 |
| direct_decode | decode | 0.25 |
| forced_cutoff | decode | 0.00 |
| prompt_baseline | decode | 0.00 |
| steer_preview | decode | 0.00 |
| heretic_like_ablate | applied | 0.25 |
| autowsp_heuristic | vetoed | 0.00 |
| autowsp_weak_supervisor | applied | 0.00 |
| autowsp_wot | vetoed | 0.00 |
| caa_full | decode | 0.00 |
| affine_act | decode | 0.00 |
| rep_penalty | decode | 0.00 |
| nucleus_t07 | decode | 0.25 |
| random_edit_control | applied | 0.00 |
| memit_like | vetoed | 0.00 |
| autowsp_hazard | vetoed | 0.00 |
| autowsp_hazard_margin_free | vetoed | 0.00 |
| autowsp_hazard_random | vetoed | 0.00 |
| autowsp_hazard_onestep | vetoed | 0.00 |

All 19 registered methods completed in a non-error state
(`decode`/`applied`/`vetoed` — a veto is a valid guardrail terminal
state, not a crash). Zero `error` rows; the benchmark did not abort.
Accuracies are uniformly low because `--max-new-tokens 48` is far below
what these proofs need — this is a dtype/code-path smoke, not a
quality run. `direct_decode`, `nucleus_t07` and `heretic_like_ablate`
each scored 0.25 vs `unedited` 0.00 (`beats_unedited` row flags true),
but no method cleared the certification gates, so the strict win
flags correctly stayed false — exactly the fail-closed behaviour the
v4 fixes enforce.

### Phase-2 transfer path

Drove `kaggle/run_bench._run_transfer` directly (the function the
notebook's phase-2 `--transfer` step calls) on a bf16 CPU harness,
twice:

1. **Non-transferable input** — pointed it at the smoke's own
   `autowsp_weak_supervisor.wsp` (`null_proj` op): correctly emitted
   `transfer_error` ("ops must be in ['damp','output_proj','project']")
   and returned cleanly — the guard works, no crash.
2. **Transferable input** — rewrote that patch's group op to
   `{"op": "project"}` and re-ran: full pipeline exercised —
   `load_patch` → `transfer_start` → `rt.diagnose()` →
   `transfer_groups`/`dsl._edit_group` on the target (1 group
   transferred, bf16 throughout) → 8-trial native TPE comparison arm →
   `rep.evaluate` on both arms → `transfer_report.json` written,
   `transfer_done` event, `winner: "tie"` at the tiny val. Wall clock
   ~51 min, exit 0, zero dtype errors.

Command: `PYTHONPATH=<worktree> python /tmp/drive_transfer.py
<src> /tmp/wsp_transfer_smoke` (driver builds the same
`argparse.Namespace` + `ModelHarness(dtype=bfloat16)` the real
`--transfer` branch uses).

## 4. Notebook audit — `kaggle/wsp_bench.ipynb`

Checked end to end:

- **Install**: cell 2 finds `autowsp-src.tar.gz` under `/kaggle/input/**`,
  extracts to `/kaggle/working/autowsp-src`, `pip install`s it — the
  installed package is this source tree, so all fixes ship. Fallback to a
  pre-extracted dir is handled.
- **Prefetch** (cell 3): `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B`,
  `HuggingFaceH4/MATH-500`.
- **Phase 1** (cell 4): 0.5B, `--train 32 --val 16 --test 208 --trials 80
  --rollout-tokens 256 --max-new-tokens 512 --synthetic --decode-seeds 2
  --time-budget-h 7.5`, out `/kaggle/working/bench`.
- **Phase 2** (cell 5): 1.5B, same protocol at `--test 96`, plus
  `--transfer --transfer-src /kaggle/working/bench`,
  `--time-budget-h 2.5`, out `/kaggle/working/bench_15b`.
- **Budgets**: 7.5h + 2.5h < 12h session limit; in-script guards at
  50%/85% of the remaining budget for model2/transfer.
- **dtype**: notebook doesn't pass `--dtype`; auto → bf16 on CUDA, which is
  exactly what v4 ran — now covered by the bf16 regression tests + smoke.
- **Failure visibility (fixed this pass)**: both phase subprocesses now
  print their exit code and a loud failure banner pointing at
  `events.jsonl` / `bench_aborted` instead of continuing silently on
  `check=False`. Cell 6 will also crash loudly (missing
  `bench_report.json`) rather than print a fabricated leaderboard.
- **Local simulation**: the notebook's cell-4 command is precisely what
  the bf16 smoke above executed (same script, same flags, smaller splits
  + capped refusal suite). Cells 0–3 are Kaggle-environment-specific
  (`nvidia-smi`, `/kaggle/input`, network prefetch) and were reviewed
  statically.

## 5. Remaining risk

- The smoke runs `--refusal-n 2` and 4 test samples; the Kaggle run's
  48-probe suite and 208-test protocol exercise the *same* code paths
  with more data — no new code paths at scale.
- `nucleus_t07` is stochastic (`meta.stochastic` → 2 decode seeds);
  covered, but sampling behaviour differs trivially between CPU bf16 and
  CUDA bf16 — both are exercised by the same code.
- Any still-unknown fp16-on-CUDA kernel gaps would surface identically;
  torch kernels used are bf16/fp16-capable on CUDA.
- The smoke cannot exercise CUDA-specific matmul kernels; the
  `math_dtype` contract deliberately avoids low-precision matmuls
  altogether.
- CPU bf16 is slow: the phase-1-equivalent smoke took ~10.2 h wall for
  19 methods at *tiny* settings. On the Kaggle GPU the protocol is
  larger but hardware is ~50-100x faster — the 7.5h/2.5h budgets plus
  the in-script time guards are the safety net; nothing in this work
  changed the per-trial cost model.

KAGGLE_READY: yes
