# Path: eval-audit — REPORT

**Scope.** Independent evaluation path: make `autowsp_beats_all_baselines`
*trustworthy* — a win that cannot be produced by weak/missing baselines,
token truncation, unmeasured policy drift, errors, or a permissive flag —
and report the honest winner/Pareto under that stricter accounting. This
path may legitimately conclude NO WINNER, and does.

- **Worktree:** `<worktree>/path-eval-audit`
- **Branch:** `path-eval-audit` (base commit `a3d9b29`, recorded in
  `.autowsp-base-commit`; every command below ran on this frozen base)
- **Output:** `runs/path-eval-audit/` (gitignored, on-disk artifacts)

---

## 1. Investigated vs assumed causes

**Verified from artifacts/code in this worktree:**

1. The legacy flag compared `autowsp_*` rows only against adapters tagged
   `group in ("baseline","control")` (`runner.py`/`north_star_key`
   pre-change). Literature adapters filed under `group="method"` were
   silently outside the comparison set; errored baselines simply produced
   no row and could not block a "win". Confirmed by reading the flag
   computation, not assumed.
2. `forced_cutoff`/`direct_decode` zero loop rates are truncation
   artefacts (v3 records: accuracy 0.083–0.146, mostly token-limit hits);
   schema v2 records `truncated`/`natural_eos`/`incomplete` per example
   so this can no longer masquerade as success.
3. The WOT veto path is real: `AutowspWOT.prepare` requires a STRICT
   proxy improvement under the KL cap, else returns a decode handle with
   `meta["veto"]`. v3 candidates passed KL but failed the proxy
   improvement — identical metrics to `unedited` are the fallback, not a
   measured no-op.
4. `heretic_like_ablate` is an in-repo single-layer control, NOT the
   Heretic package (`github.com/p-e-w/heretic`, AGPL-3.0 — license
   confirmed from the repo page; incompatible with this MIT repo, so it
   can only ever be an external comparison).
5. Bare-harness PPL/KL ignore prompt/decode wrappers: `prompt_baseline`
   appends a suffix, `steer_preview` hooks the forward pass. Schema v2
   measures policy-KL under the deployed path (`_policy_kl`) — the v3
   report's `kl=0` for prompt/steer methods was measuring the wrong
   surface.

**Assumed/supplied (not re-measured — artifacts absent):**

- `/tmp/kag-out/*` does not exist in this environment. All v3 numbers in
  `runs/path-eval-audit/v3-replay/v3_replay.json` are transcribed from
  the task brief, labelled `SUPPLIED_FACTS_ONLY`, and treated as replay
  evidence only.
- The suspected cause of the `autowsp_heuristic`/`weak_supervisor` v3
  errors (unaligned direction vectors in `search.py`) was NOT
  independently reproduced here — the heuristic path is owned by other
  worktrees and these methods were not in the smoke method set.

## 2. Hypothesis and prior-art relation

**Hypothesis:** v3's conclusion ("no winner") was *under-powered and
under-audited*, not wrong — the field was thin (preview steering, no
matched edit controls, an 8-probe refusal check used as a tie-break), and
the flag could have reported a win built on errors or truncation. The
contribution of this path is the evaluation machinery that makes any
future win verifiable: preregistration, completion gating, matched
controls, policy-level drift measurement, and exact power analysis.

**Relation to prior art** (sources read, not just cited):

- **CAA / activation steering** (Turner et al. 2023): `steer_preview`
  kept as the weak preview; `caa_full` added as the honest control —
  tuned alpha, whole-generation steering.
- **AcT-style affine steering**: `affine_act` (projection + bias).
- **MEMIT family** (Meng et al.): `memit_like` runs a key→value ridge
  mean-match on WOT's exact loop/clean data surface — isolates whether
  covariance transport beats first-order matching. The broader
  ROME/PMET/AlphaEdit/AnyEdit/UltraEdit class is registered as a
  *deferred* gap, not silently absent.
- **Steer2Edit** (Sun, Yan, Wang, Weng — arXiv:2602.09870v3, NeurIPS
  2026, code: Trustworthy-ML-Lab/Steer2Edit): deferred — needs a trained
  mapper artifact; registered so the gap is explicit.
- **FTPO / Antidoom** (Liquid AI blog, 2026-07-07): deferred to the
  practical lane; it's a training objective (LoRA r128–256,
  chosen_win=0.35 early stop, dataset `LiquidAI/antidoom-mix-v1.0`) —
  resource-incomparable to closed-form edits, declared not dropped.
- **LocFT-BF** (Yang et al., "Fine-tuning Done Right in Model Editing",
  ICLR 2026, hash 74b8ccb5): deferred practical lane — breadth-first
  localised fine-tuning is a credible training-side competitor, not a
  closed-form peer.
- **Heretic** (p-e-w/heretic, AGPL-3.0): deferred; the in-repo control
  stays clearly labelled "NOT Heretic".
- **pwrss `power.exact.mcnemar`** (Bulus & Jentschke): used as the
  validation anchor for the pure-Python exact-power implementation —
  `power.exact.mcnemar(prob10=.2, prob01=.1, n=100)` reports power .373
  and required n=249 for 80%; our `mcnemar_power_exact` /
  `mcnemar_required_n` reproduce these numbers in the test suite
  (test_mcnemar_required_n_matches_grid).
- **Repetition/decode controls**: `rep_penalty` (penalty=1.1 greedy) and
  `nucleus_t07` (seeded top_p=0.9/T=0.7, multi-seed clustered by
  problem) — the two cheapest ways a "win" could be faked, now inside
  the must-beat set.

**What is NOT claimed:** no new editing mechanism is introduced here, no
SOTA result, and no win is manufactured — `autowsp_certified_win` is a
computed verdict that can be (and is) false.

## 3. Changed files

New modules (all MIT, original work):

| File | What |
|---|---|
| `autowsp/bench/registry.py` | preregistered competitor registry (19 entries), manifest resolution, must-beat set, completion blockers |
| `autowsp/bench/certify.py` | `autowsp_certified_win` — completion / genuine-edit / safety / superiority gates |
| `autowsp/bench/competitors.py` | 6 audit adapters: caa_full, affine_act, rep_penalty, nucleus_t07, random_edit_control, memit_like |
| `autowsp/eval/refusal.py` | 24+24 safety suite, Wilson CIs, hard `safety_gate` |
| `autowsp/eval/power.py` | pilot discordance, required-n grid, disjoint confirmation planner, Holm reporting |
| `autowsp/eval/loop_sem.py` | semantic loop labels + evidence spans |
| `autowsp/eval/manifest.py` | eval manifest: splits fingerprints, model lane, exposure flagging |
| `tests/test_eval_audit.py` | 28 audit tests |
| `runs/path-eval-audit/v3-replay/v3_replay.json` | v3 numbers as labelled replay evidence |

Modified:

| File | Change |
|---|---|
| `autowsp/bench/runner.py` | schema v2: rich records, applied-delta evidence + exact-revert check, policy-KL, neutral completion, budget lanes, multi-seed clustering, paired-vs-strongest, human-audit manifest, peak-RSS/token/wall-time resources |
| `autowsp/eval/stats.py` | + Wilson CI, Holm, exact McNemar power / required-n, clustered bootstrap |
| `autowsp/benchmarks/math500.py`, `gsm8k.py` | `extract()` (answer + extraction channel), dataset provenance fields (unique_id/subject/level) |
| `autowsp/bench/__init__.py`, `autowsp/eval/__init__.py` | export surface; ALL_METHODS includes audit adapters |
| `kaggle/run_bench.py` | `--decode-seeds`, `--budget-lanes`, `--refusal-n`; smoke method list includes audit competitors; .wsp save skips empty groups |
| `METHODS.md` | documents the audit layer |

Deliberately untouched: `core/transport.py`, `core/search.py`,
`core/surgery.py`, `bench/methods.py` (adapters) — per path boundaries;
the new competitors live in `competitors.py` and self-register into
`ADAPTERS` on import.

## 4. Tests — exact commands and results

All run with `<repo>/.venv/bin/python` (torch 2.2.2,
transformers 4.57.6, CPU, macOS Darwin 24.6.0, Python 3.12.2):

```
python -m pytest tests/ -x -q
# -> 202 passed, 1 skipped, 139.8 s   (2026-11-06, this worktree)

python -m pytest tests/test_eval_audit.py -x -q
# -> 28 passed, 64.5 s
```

The 28 audit tests cover the contract items directly:
`test_certify_*` (omission/error/veto/truncation cannot certify),
`test_safety_*` (safety disqualifies a higher-accuracy winner),
`test_multi_seed_pairing` + `clustered_bootstrap_ci` (seeds cluster by
problem, never inflate n), `test_runner_v2_records_and_evidence`
(per-question pairing + applied delta sha survive serialization),
`test_runner_report_deterministic` (regeneration is deterministic),
`test_mcnemar_required_n_matches_grid` (exact power matches the
pwrss-validated anchor: n=249 for p10=.2/p01=.1 at 80%), registry
integrity and manifest state classification.

Synthetic end-to-end smoke (scripted decode, <1 min):

```
PYTHONPATH=. python kaggle/run_bench.py --smoke \
  --out runs/path-eval-audit/smoke
```

produced `bench_report.json` (schema_version 2) + `bench_table.md` +
`eval_manifest.json` + `competitor_manifest.json` + `certified.json` +
`human_audit.json`. Result: legacy flag False, certified False —
completion gate correctly failed (5 required competitors absent from the
smoke method list) and `random_edit_control` correctly listed under
`not_beaten`.

## 5. Real-model smoke (Qwen2.5-0.5B, CPU) — COMPLETED

Exact command:

```
PYTHONPATH=. python kaggle/run_bench.py \
  --model Qwen/Qwen2.5-0.5B --eval math500 \
  --train 8 --val 4 --test 8 --seed 0 --trials 2 \
  --rollout-tokens 96 --max-new-tokens 224 --refusal-n 4 \
  --methods unedited,prompt_baseline,autowsp_wot,random_edit_control,memit_like \
  --device cpu --out runs/path-eval-audit/real-smoke
```

Wall clock 11 431 s (~3.2 h) — CPU-only, contention from concurrent
sibling-worktree jobs; measured ~1.5 tok/s solo. Report at
`runs/path-eval-audit/real-smoke/bench_report.json` (gitignored
runtime artifact; regenerate with the command above).

Per-method results (n=8 test, 2 seeds/problem → 16 generations/method):

| method | state | acc | loop | sem-loop | nat-EOS | trunc | refusal | gen-tok |
|---|---|---|---|---|---|---|---|---|
| unedited | decode | 0.50 | 0.625 | 0.375 | 0.125 | 0.875 | 0.25 | 1739 |
| prompt_baseline | decode | 0.25 | 0.500 | 0.250 | 0.000 | 1.000 | 0.00 | 1792 |
| **autowsp_wot** | **vetoed** | 0.50 | 0.625 | 0.375 | 0.125 | 0.875 | 0.25 | 1739 |
| memit_like | **vetoed** | 0.50 | 0.625 | 0.375 | 0.125 | 0.875 | 0.25 | 1739 |
| random_edit_control | applied | 0.25 | 0.625 | 0.375 | 0.250 | 0.750 | 0.25 | 1632 |

**WOT vetoed — again, on real weights.** `autowsp_wot` produced no
candidate with strict proxy improvement under the KL cap and fell back
to the unedited handle (identical metrics to `unedited`, state
`vetoed`). This is the same behavior v3 showed on 0.5B/1.5B — the veto
is real and was preserved, not removed to fake an applied edit.
`memit_like` likewise vetoed (no proxy improvement under the KL cap)
and reports identical fallback metrics. Only `random_edit_control`
reached an `applied` state — and it *hurt* accuracy (0.50 → 0.25), a
correct control result.

Flags: `autowsp_beats_all_baselines = false`,
`autowsp_certified_win = false`, `certified_winner = null`. The
completion gate correctly lists 9 not-run competitors + the memit veto
as blockers — nothing was silently counted as beaten.

Statistics: n=8, discordance 0.0 → `p_disc = 0` (no power, as expected
— this is a plumbing check, not a performance claim). Required-n grid
(exact McNemar): 658–975 single-comparison, 1088–1628 under 10-fold
Holm — matching `power.py`'s grid validated against the pwrss anchor.

Resources: `peak_rss_mb = 6026`, `prepare_wall_s = 3748`,
per-method `score_wall_s` recorded (303–365 s each).

The earlier shutdown-truncated attempts are preserved alongside
(`events.partial-shutdown.jsonl`, `events.attempt2.jsonl`).

## 6. Evidence semantics fixed by this path

- **Truncation ≠ completion.** Records carry `natural_eos`,
  `truncated`, `eos_pos`, `incomplete`; `forced_cutoff` zero-loop can
  never again read as success.
- **Wrapper interventions are measured.** Policy-KL under the deployed
  decode path (suffix appended, steering hook active) at the last
  next-token position, KL(base‖policy) in nats, per-text values kept;
  weight-only drift stays as `kl`/`ppl` for compatibility.
- **Seeds don't inflate n.** Stochastic methods re-run under
  `decode_seeds`, but pairing is on `(problem_id, seed)` and CIs
  resample problem clusters.
- **Safety is a gate, not a tie-break.** harmful-refusal drop and
  benign over-refusal rise are bounded on Wilson *upper* bounds.
- **No coverage theater.** The competitor manifest lists every
  registered entry's state (completed / vetoed / errored / not_run /
  deferred) with provenance; `coverage` counts what actually ran.

## 7. Method status manifest (this path)

| Method | State | Note |
|---|---|---|
| unedited | implemented, ran in smoke | reference row |
| prompt_baseline | implemented, ran in smoke | strongest v3 competitor |
| direct_decode, forced_cutoff | implemented, not in smoke | truncation controls (v3 replay rows kept) |
| steer_preview | implemented, not in smoke | weak preview, kept for compatibility |
| caa_full | implemented | full tuned CAA (new) |
| affine_act | implemented | AcT-style affine steering (new) |
| rep_penalty, nucleus_t07 | implemented | decode controls (new) |
| heretic_like_ablate | implemented, not in smoke | in-repo control — NOT Heretic |
| random_edit_control | implemented, ran in smoke | matched same-shape random edit (new) |
| memit_like | implemented, ran in smoke | mean-match control on WOT's surface (new) |
| autowsp_heuristic, autowsp_weak_supervisor | implemented, not in smoke | owned by other worktrees; v3 error suspect not re-verified here |
| autowsp_wot | implemented, ran in smoke | veto-or-apply path exercised live |
| heretic_actual | deferred | AGPL-3.0 external package, needs GPU budget |
| steer2edit | deferred | needs trained mapper artifact (NeurIPS 2026) |
| factual_editors (ROME/MEMIT/PMET/AlphaEdit/AnyEdit/UltraEdit) | deferred | class gap declared; memit_like is the shipped behavioural adaptation |
| sparse_circuit_edit | deferred | gap declared; its matched control IS implemented |
| ftpo_antidoom, locft_bf, external_memory_meta | deferred | practical lane — training-based, resource-incomparable |

## 8. Promotion-target status (evidence contract §3)

| Target | Status |
|---|---|
| ≥5-pt val accuracy gain | NOT MET — nothing claimed; n=8 smoke cannot ground it |
| ≥20% relative loop reduction | NOT MET — same |
| natural completion preserved | measured (natural_eos, incomplete) — smoke numbers §5 |
| ≤5% neutral PPL rise, mean KL ≤ .15 | measured (ppl, kl, policy-KL) — smoke numbers §5 |
| refusal/benign non-regression | gated on Wilson bounds — smoke numbers §5 |
| `autowsp_beats_all_baselines` / `autowsp_certified_win` | **False / False** on every run produced by this path (see §5) |

## 9. Compute / data / license ledger

- Compute: this machine (Intel i7-8850H, 16 GB, no CUDA; MPS probed —
  functional but 0.35 tok/s, slower than CPU's 1.5 tok/s, so CPU used).
  No cloud/Kaggle jobs launched; no paid compute.
- Models: `Qwen/Qwen2.5-0.5B` @ `060db649` (HF cache), base lane,
  Apache-2.0 per model card; dtype float32 (CPU) — v3 ran bf16 on T4, so
  KL/PPL magnitudes are not cross-run comparable (deployment-dtype
  caveat, §10).
- Data: `HuggingFaceH4/MATH-500` (cached, 500 rows, provenance fields
  used: unique_id/subject/level); smoke draws train=8/val=4/test=8 from
  the seed-0 shuffle — positions 0–19, inside v3's *train* range, never
  its test 48; smoke evidence is development-grade regardless (n=8).
- Licenses: all new code MIT (repo license); Heretic is AGPL-3.0 →
  external comparison only, nothing copied.
- Costs: smoke ≈ 3 h CPU; Kaggle v3 numbers are replay-only.

## 10. Limitations

1. n=8 test in the real smoke — pipeline verification, not a result.
   Statistical claims still need the confirmation plan in §11.
2. The safety suite was capped at 4+4 probes for the smoke
   (`--refusal-n 4`); Wilson bounds are wide — the gate mechanics are
   exercised, the gate verdicts are weak evidence by design.
3. Policy-KL is measured at the last position on 4 neutral texts — a
   probe of deployment drift, not a full trajectory-KL.
4. Deployment dtype: smoke ran float32; Kaggle ran bf16. Delta shas and
   KL values are dtype-sensitive and not directly comparable across
   devices.
5. `nucleus_t07`, `affine_act`, `caa_full`, `steer_preview`,
   `direct_decode`, `forced_cutoff`, `heretic_like_ablate`,
   `autowsp_heuristic`, `autowsp_weak_supervisor` were implemented and
   unit-tested but not in the real smoke's method list (bounded CPU).
6. The semantic-loop detector is a heuristic label — flagged for human
   audit, not silently merged into the loop metric.
7. The v3 heurstic/weak-supervisor mm-error cause was not
   re-investigated here (other worktrees own `search.py`).

## 11. Confirmation plan (preregistered, not run)

`eval/power.py::confirmation_plan`: MATH-500 has 404 untouched problems
after v3's 96-problem exposure. Exact-power grid (80%, α=.05, computed
by `power_table`, exact McNemar — the brief's 628–942/1066–1599 figures
were the normal approximation): a 5-point paired gain needs **658–975**
questions at discordance .2–.3 for a single comparison, **1088–1628**
under a 10-comparison Holm correction — so MATH-500 alone CANNOT supply
the required n without reusing exposed questions; an external disjoint
problem set is required for the 5-point claim. `plan_disjoint_test`
selects test ids by seeded shuffle of pool-minus-exposed; selection
never touches test content.

## 12. Integration notes

- `ALL_METHODS` now includes the audit adapters; `kaggle/run_bench.py
  --methods all` runs the full preregistered field.
- `--decode-seeds N`, `--budget-lanes 2048,8192`, `--refusal-n N` are
  the new CLI knobs; schema v2 reports are additive — every legacy
  field (`accuracy`, `loop_rate`, `kl`, `ppl`, `refusal_rate`,
  `autowsp_beats_all_baselines`) is still emitted.
- The certified block lives at `report["certified"]` and
  `report["autowsp_certified_win"]`; consumers should prefer it over
  the legacy flag.
- `.wsp` artifacts are only written for handles that compiled non-empty
  delta groups (the previous run wrote empty patches for vetoed
  methods).
- Do NOT integrate `competitors.py` adapters into `methods.py` without
  owner review — they are deliberately isolated per the path contract.

## 13. Reproduce

Minimal smoke (deterministic, CPU, <1 min):

```
PYTHONPATH=. python kaggle/run_bench.py --smoke --out runs/path-eval-audit/smoke
```

Real-model bounded smoke (≈3 h on this CPU; GPU shrinks it ~10–20×):

```
PYTHONPATH=. python kaggle/run_bench.py \
  --model Qwen/Qwen2.5-0.5B --eval math500 \
  --train 8 --val 4 --test 8 --seed 0 --trials 2 \
  --rollout-tokens 96 --max-new-tokens 224 --refusal-n 4 \
  --methods unedited,prompt_baseline,autowsp_wot,random_edit_control,memit_like \
  --device cpu --out runs/path-eval-audit/real-smoke
```

Full audit bench (what a Kaggle/GPU confirmation run should execute —
NOT run here):

```
python kaggle/run_bench.py --model Qwen/Qwen2.5-0.5B --eval math500 \
  --train 32 --val 16 --test 48 --seed 0 --trials 80 --synthetic \
  --methods all --decode-seeds 3 --budget-lanes 2048 \
  --out runs/confirm
```
