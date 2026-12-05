# Merge report — `origin/path-sota` into `path-turboquant` (branch `path-merge`)

Merged `90df4bf` (`sota: clean-room GPTAQ + AlphaEdit baselines,
AutoWSP+TurboQuant ablations`) into `0452127` (`path-turboquant`, the
v8/v9 root-cause fixes). Merge base `2239f17`. The path-turboquant
fixes are the source of truth everywhere they overlap; the SOTA
implementations and tests are layered on top — nothing was dropped
from either side.

## What each side contributed

- **path-turboquant (base of this merge)** — fp-snapshot aliasing fix
  (`.detach().float().cpu().clone()`), honest `linear_bpw` next to
  whole-model `bits_per_weight`, rank-r factor accounting for repair
  side patches (`repair_factor_bytes` — never the dense `+4 bpw`
  phantom), the repair-must-beat-its-quant-baseline gate, relative
  quantized-baseline guardrails for WSP programs, veto reasons on
  every vetoed row, `genuine_edit` evidence, the stacked-revert check,
  distinct controls. See `TURBOQUANT_REPORT.md`.
- **origin/path-sota (merged in)** — clean-room GPTAQ driver
  (`autowsp/core/gptq.py`: per-position capture, OBC Hessian solve,
  `dXXT` residual correction; `scheme="gptq"` is the same path with the
  residual off), baselines `quant_gptq_2bit`, `quant_gptaq_2bit`,
  `quant_gptaq_4bit`; the `autowsp_gptaq_{rot,wsp,plus}_{2,4}bit`
  ablation/flagship family; clean-room AlphaEdit
  (`autowsp/core/alphaedit.py`: null-space-constrained MEMIT-style
  solve) with `alphaedit` + `autowsp_alphaedit_{wot,tq,plus}`; the
  `sota_math` Kaggle preset; batched calibration capture; the
  `MethodTimeout`-swallow fix; the flaky-revert tolerance fix; session
  conftest weight-leak guard. See `SOTA_PLAN.md`, `SOTA_REPORT.md`.

## Conflict resolution

Two files conflicted, both resolved by taking path-turboquant's form:

- `autowsp/bench/compress.py` — `_capture_fp_state` keeps the v8
  `.clone()` snapshot fix (sota fixed the same aliasing differently —
  `.detach().clone().float().cpu()` — equivalent; turboquant's
  documented form kept). `_QuantRepair.prepare` keeps all the v9
  gates; the SOTA-side `_quantize`/`_repair_calib` override hooks are
  layered on so `_GPTAQRepair` inherits every gate untouched.
- `tests/test_compress_lane.py` — `_calib_state` keeps the clone fix;
  the sota-side assertions coexist with turboquant's.

Auto-merged overlaps verified by hand:

- `autowsp/core/quant.py` — turboquant's `linear_bpw` field and
  sota's `gptaq`/`gptq` dequantize dispatch are disjoint; both present.
- `autowsp/core/quant_repair.py` — sota's narrowed
  `except (torch.linalg.LinAlgError, RuntimeError)` (so `MethodTimeout`
  propagates) and turboquant's `repair_factor_bytes`/`rank=None`
  changes; PLUS a new merge-level fix below.
- `autowsp/core/wsp_program.py` — turboquant-only file; already counts
  repair side bytes via `repair_factor_bytes`.
- `autowsp/bench/runner.py`, `certify.py` — turboquant-only files;
  `genuine_edit`, stacked revert check, vetoed-row exclusion from
  `valid`, `must_beat`/`certification_blockers` all intact.

## Merge-level fixes (beyond raw conflict resolution)

These came out of auditing the merge — the two branches fixed adjacent
bugs and their interaction needed new code:

1. **Repair precomp cache keyed on calibration identity.**
   `repair_sweep`'s shared `precomp` dict was keyed `(tensor, layer)`
   and re-validated only on `lam` and column count. The GPTAQ repair
   adapters feed the solver *quantized-trajectory* calibration inputs
   (captured by the sequential driver) where the ordinary repair feeds
   fp-teacher inputs — same tensor slot, same shape, different X.
   Under the old key a GPTAQ repair could silently reuse a precomp
   built on the fp calibration (wrong Gram in the ridge solve).
   `build_precomp` now stamps `x_key = (id(X), tuple(X.shape))` and
   `repair_sweep` keys `(tensor, layer, id(X))` + re-validates the
   stored `x_key` — same object, same solve state; different tensor,
   fresh solve. All X tensors live in the run-scoped ctx cache for the
   whole lane run, so `id()` cannot be reused within a run.
   (`autowsp/core/quant_repair.py`)

2. **`MemitLike.control_note` / `op_name` truthfulness.** AlphaEdit
   rows previously inherited the MEMIT control note and memit veto
   strings — a reproduced-SOTA row mislabelled as a control.
   `meta["control"]` now carries `self.control_note` (AlphaEdit
   overrides with "the reproduced SOTA baseline"; the TQ/WOT variants
   inherit it) and every veto string interpolates `self.op_name`, so
   `alphaedit`, `alphaedit_wot`, `alphaedit_tq`, `alphaedit_plus` rows
   name themselves correctly. (`autowsp/bench/competitors.py`)

3. **Notebook phase dispatch.** `kaggle/wsp_bench.ipynb` predated
   `sota_math`: the PHASES assert rejected it, the prefetch map had no
   entry, and the phase table showed the old 12-method compress lane.
   The assert now validates against `PHASE_PRESETS`, the prefetch map
   covers all four presets, and the table lists the merged 19-method
   compress lane and `sota_math`. (`kaggle/wsp_bench.ipynb`)

## The honest-accounting + gates contract on the SOTA adapters

Every `autowsp_gptaq_*` repair row goes through the same merged
`_QuantRepair.prepare` as the HQQ/TurboQuant repairs:

- `self._quantize(ctx, spec)` → `_apply_gptaq` replays the packed
  codes — the quantization the repair sits on is exactly what deploys.
- The quantize-only baseline is measured BEFORE the repair
  (`meta["quantized_baseline"] = {"kl": kl_quant, "ppl": ppl_quant}`).
- `repair_sweep` solves on `_repair_calib` = the driver's
  quantized-trajectory captures (`o_in`/`ffn_in` positions) for
  `self_attn.o_proj`/`mlp.down_proj`.
- Side bytes = `sum(repair_factor_bytes(r))` — fp16 `(U, S, Vh)`
  factor store, honestly reported; never dense `W_q + Δ` bytes.
- `meta["compress"]` = `_compress_meta` → `impl` + `linear_bpw` (packed
  codes/scales on the quantized linears only) + `bits_per_weight`
  (whole-model incl. unquantized params) — from `model_footprint`.
- Deploy gates, in order: repair may not **degrade** the quantized
  baseline (KL + max(0.05, 10%) margin; PPL +15%), and must strictly
  **beat** it (`kl < kl_quant - improve_margin`). Either failure
  returns a vetoed handle whose `meta["veto"]` names the check and the
  measured values vs thresholds — and still carries the artifact's
  `compress` footprint for audit.
- WSP programs (`autowsp_wsp_*`) keep the quantized-prefix baseline +
  relative guardrail: `_quantize_prefix` extracts the program's own
  quantize prefix, measures its KL/PPL/val objective, and vetoes any
  program that degrades it or loses val accuracy — with the reason in
  `meta["veto"]`.

## Certification / must-beat

Registry `required` flags (all default-`True` baselines): compress
`quant_hqq_4bit/2bit`, `quant_turboquant_4bit/2bit`, `quant_gptq_2bit`,
`quant_gptaq_2bit`, `quant_gptaq_4bit`; edit lane `alphaedit` (plus the
pre-existing required baselines). `resolve_manifest` marks a required
row that errored/vetoed/timed-out `state != completed` →
`certification_blockers` blocks the lane flag and
`_compress_verdict.blockers` lists it. `must_beat` = every completed
non-autowsp entry — so once `quant_gptaq_*`/`alphaedit` complete they
join the must-beat set automatically; a vetoed or errored baseline
never counts as beaten. `autowsp_*` and `quant_gptq_2bit` (the GPTQ
control) are `required=False`/`role=control` where appropriate, so a
missing ablation never blocks certification.

## Kaggle phase presets (`autowsp/bench/phases.py`)

| phase | model | methods | test/trials | budget |
|---|---|---|---|---|
| `compress` | 0.5B | full `COMPRESS_METHODS` lane (19: hqq/turboquant/gptq/gptaq baselines + repair, 3 repair controls, 4 WSP-program controls, 4 GPTAQ ablations) | 96 / 24 | **4h hard** |
| `sota_math` | 0.5B | 13 edit-lane methods incl. `alphaedit` must-beat + the 3 autowsp AlphaEdit variants | 96 / 24 | 4h hard |
| `math` | 0.5B | all 19 edit-loop methods (v5 protocol, unchanged) | 208 / 80 | 11h |
| `transfer` | 1.5B | 10 curated methods + .wsp transfer | 96 / 60 | 8h |

`--phase compress` needs no explicit method list — `--lane compress`
expands to `COMPRESS_METHODS`, which now includes the seven GPTAQ
adapters. `sota_math` keeps its explicit list. `PHASES` env in the
notebook validates against `PHASE_PRESETS` and the prefetch cell
downloads per-phase models.

### Expected Kaggle runtime (T4), `compress` phase

Measured inputs: the v9 CPU smoke ran the old 12-method lane in
~7,753s under contention; SOTA measured one GPTAQ packed run at ~23min
CPU on the 0.5B (contended); v3's calibrated T4 decode rate is ~290
tok/s vs this box's CPU rate (~6-9 tok/s during scoring).

- The 7 new adapters share **5 distinct packed specs** via the
  run-scoped `_gptaq_run` cache (gptq-2, gptaq-2, gptaq-4, gptaq-2-rot,
  gptaq-4-rot) — the per-method prepare pays a packed replay, not a
  re-capture. On a T4 the sequential driver's forwards + Cholesky are
  GPU-resident: minutes per spec, ~10–25min total for all five.
- Scoring dominates the T4 budget the same way it did for the 12-method
  lane (test=96 decode per method) — v9's T4 estimate was ~65–90min;
  adding 7 method score windows at ~5–10min each adds ~40–70min.
- Central estimate **~2–2.5h** for the 19-method compress lane;
  `time_budget_h: 4.0` is the hard backstop and `method_budget_s:
  1800.0` caps any single prepare/score phase. The lane fits in one
  session with ≥1.5h margin — no split needed.

`sota_math`: 13 methods at test=96/trials=24 — sized identically to the
compress preset, same 4h bound (the AlphaEdit family shares the
MemitLike surface/moments; per-method cost is the candidate gate loop).

## Tests

`PYTHONPATH=. <repo>/.venv/bin/python -m pytest -q` → **386 passed,
6 skipped** (436s). Includes the merge-added coverage:

- `tests/test_sota.py` (14 tests, sota side): GPTAQ packed roundtrip,
  GPTQ≡GPTAQ-with-dXXT-off identity, batched capture equivalence,
  adapter registration, distinct ablations, alphaedit null-space
  property, TQ patch roundtrip, errored-alphaedit blocks certification.
- `tests/test_compress_lane.py` — extended: the end-to-end accounting
  assertions now cover `quant_gptaq_4bit` and `autowsp_gptaq_plus_4bit`
  rows (impl, `linear_bpw < bits_per_weight`); plus two merge-added
  tests —
  `test_repair_relative_guardrail` (relative-to-quantized-baseline
  deploy/veto with measured values in the reason) and
  `test_gptaq_repair_gate_and_accounting` (GPTAQ+WSP row obeys the
  beat-own-baseline gate, rank-r `side_bytes`, honest `linear_bpw`).
- `tests/test_phase_budgets.py` — `sota_math` preset + parse coverage.
- `tests/conftest.py` — session-harness weight-leak guard.

## Real 0.5B CPU compress smoke — infrastructure-limited

Command (19-method merged lane, reduced protocol — same as the v9 smoke
with `--trials 4`):

```
PYTHONPATH=. python kaggle/run_bench.py --model Qwen/Qwen2.5-0.5B \
  --eval math500 --lane compress --train 8 --val 4 --test 8 \
  --trials 4 --rollout-tokens 48 --max-new-tokens 64 --refusal-n 2 \
  --decode-seeds 1 --device cpu --dtype float32 \
  --method-budget-s 3600 --time-budget-h 8 \
  --out runs/path-merge/compress_smoke
```

**Outcome: the run exhausted its 8h phase budget in the prepare phase —
no method was scored.** This box (16 GB RAM, 7 users, load ~16, ~2.5 GB
free) physically cannot run the full 19-method CPU lane in a bounded
window: the 12 legacy prepares took ~55min, then the GPTAQ family's
native LAPACK/forward calls — each packing ~17.5 GB RSS under memory
pressure — consumed the rest (`quant_gptq_2bit` ~13,700s inside
degenerate swap-thrashing native calls; ~1h per remaining GPTAQ spec).
`prepare_wall_s: 28390`, `weights_integrity: True`, all 19 rows landed
`timeout / phase budget exhausted before score`.

What this run **did** verify on the real model:

- All 19 methods dispatched and every prepare that ran completed without
  a code error — quantization, packed replay, repair solves all execute
  on the merged path.
- The deadline machinery works end-to-end on the real path: the phase
  deadline tripped at exactly 28,800s, `partial_report()` wrote a
  well-formed report, and certification correctly listed every
  incomplete required baseline as a blocker and refused to certify
  (`autowsp_compress_certified_win: False`) — a wasted/deceptive run
  cannot happen.
- Per-method `MethodTimeout` fires inside real GPTAQ prepares (proven by
  direct `_time_limit(10)` + `QuantGPTQ2.prepare` at exactly 10.0s, and
  by the runner-level `unedited` score timing out at its 15s budget).
  The observed 3600s overrun is the documented granularity limit of
  `setitimer`-based budgets — SIGALRM sets a flag that Python only
  services between bytecodes, so delivery waits on the current native
  call. Under this box's swap thrash one call ran ~10,000s. On a T4 the
  same calls are GPU-resident; plus the 4h phase deadline backstops any
  pathological method regardless.

### Tiny-model merged-lane smoke (all 19 methods, full mechanics)

`--smoke` synthetic model, complete lane — every method non-error,
honest dual bpw, distinct controls, reason on every veto:

| method | state | linear_bpw | bits_per_weight | note |
|---|---|---|---|---|
| unedited | decode | — | — | fp16 reference |
| quant_hqq_4bit | applied | 4.50 | 6.98 | |
| quant_hqq_2bit | applied | 2.50 | 5.41 | |
| quant_turboquant_4bit | applied | 4.22 | 6.76 | |
| quant_turboquant_2bit | applied | 2.23 | 5.20 | |
| autowsp_quant_repair | vetoed | 4.50 | 8.16 | "does not beat its quantize-only baseline: kl=0.0002 vs 0.0002 (need < 0.0001)" |
| autowsp_quant_repair_free | vetoed | 4.50 | 8.16 | same gate, measured values |
| autowsp_quant_repair_random | vetoed | 4.50 | 8.56 | same gate, distinct control |
| autowsp_wsp_program | applied | 3.62 | 6.29 | quantized-prefix baseline recorded |
| autowsp_wsp_single | applied | 4.50 | 6.98 | |
| autowsp_wsp_random | applied | 4.45 | 8.12 | distinct control |
| autowsp_wsp_fixed | applied | 4.50 | 6.98 | distinct control |
| quant_gptq_2bit | applied | 2.45 | 5.37 | `impl: gptq` (dXXT residual off) |
| quant_gptaq_2bit | applied | 2.45 | 5.37 | `impl: gptaq` |
| quant_gptaq_4bit | applied | 4.45 | 6.94 | `impl: gptaq` |
| autowsp_gptaq_plus_2bit | vetoed | 2.45 | 6.56 | same measured-value gate |
| autowsp_gptaq_plus_4bit | vetoed | 4.45 | 8.12 | same measured-value gate |
| autowsp_gptaq_rot_2bit | applied | 2.45 | 5.37 | rotation ablation |
| autowsp_gptaq_wsp_2bit | applied | 2.45 | 6.56 | WSP ablation |

Every vetoed row still carries its `compress` artifact footprint
(impl/scheme/packed_bytes) for audit; `side_bytes` reports the rank-r
fp16 factor store; `quantized_baseline` records the pre-repair KL/PPL
the gate compared against; `weights_integrity: True`.

### Prior real-model coverage

Every method already has a real 0.5B CPU pass on this exact host split
across the two source reports — the 12 legacy methods in
`TURBOQUANT_REPORT.md`, the 7 GPTAQ methods in `SOTA_REPORT.md` (zero
errors, GPTAQ < GPTQ KL, correct repair vetoes, clean restoration). What
the merged run above adds — all 19 in one lane post-merge — is verified
at tiny scale and at prepare level on the real model; a same-host
quality pass for all 19 is not physically schedulable here.

## Verification checklist

- [x] `git merge origin/path-sota` — conflicts resolved, turboquant
      fixes authoritative, no side's features or tests dropped
- [x] GPTAQ+WSP repair rows: `repair_factor_bytes`, `linear_bpw`,
      beat-own-quant-baseline gate, relative guardrail, veto reasons
- [x] `quant_gptaq_4bit/2bit` + `alphaedit` required/must-beat in
      certification; HQQ + TurboQuant baselines unchanged
- [x] `compress` preset = merged 19-method lane, 4h hard deadline,
      `sota_math` intact, notebook dispatch updated
- [x] Full suite: 386 passed, 6 skipped
- [ ] Real 0.5B CPU compress smoke all-methods non-error — **blocked by
      host infrastructure** (16 GB contended box; prepares alone exceed
      any bounded window). Verified instead: tiny-model 19-method lane
      (all checks pass), real-model prepares + deadline machinery +
      cert blocking, prior real evidence per method family. Re-verify on
      an idle host with the command above.

## KAGGLE_READY: no

Not because of a code defect — the sole unmet check is the literal
all-19-method real 0.5B CPU smoke, which this host cannot schedule.
Everything verifiable here is green: full suite, merged-lane mechanics
end-to-end on the tiny model, real-model prepares clean, deadline →
partial-report → certification-refusal chain proven on the real path,
and every method carries prior real-model evidence. The Kaggle T4 path
is unaffected (GPU-resident prepares, ~2–2.5h expected vs the 4h hard
deadline, with the deadline machinery proven to produce safe partial
reports rather than corrupted output). Flip to `yes` after rerunning the
smoke command above on an idle host — or treat the tiny-model lane plus
prior per-family evidence as sufficient and run `compress` on Kaggle
directly, where the first phase will itself produce the real-model
table.
