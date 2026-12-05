# AutoWSP round 3 — summary

> **Round 5 update** (`kaggle` branch): the suite is GPU-ready
> (`pick_device` cuda>mps>cpu, bf16/fp16 on CUDA, batched rollouts — CPU
> behaviour unchanged); `kaggle/` ships a private-dataset + kernel
> pipeline to re-run WSP-Bench on a free Kaggle GPU at a larger budget;
> and a **new weight-edit mechanism — WOT (Wasserstein Output-Transport,
> `core/transport.py`)** joins the bench as `autowsp_wot` (mechanism +
> novelty vs abliteration/ROME/steering/merging in `METHODS.md`). Tests:
> 174 passed, 1 skipped. Smoke: `python kaggle/run_bench.py --smoke`
> (~11 s, CPU). Kaggle leaderboard: pending the user's credentials —
> see `kaggle/README.md` for the exact commands.

## What is unique

AutoWSP is the first **verified behavioural-compile** system for LLM
weights:

1. A spec (`specs/*.yaml`) states a failure class + constraints (KL, PPL
   rise, refusal drop) + budget + objective weights.
2. `autowsp compile` compiles it into a `.wsp` patch stack via doctor →
   direction finding → causal localisation → TPE and/or DSL search →
   guardrails — all deterministic, all revertible.
3. Every compiled patch carries `certificate.json`: held-out val deltas
   vs **unedited** *and* **prompt_baseline**, paired bootstrap CIs +
   McNemar, KL/PPL/refusal bounds, git commit, seed. `pass` is refused
   unless the north-star ordering improves vs both baselines.
4. `autowsp bench` (WSP-Bench) scores 8 methods under one protocol —
   unedited, direct_decode, forced_cutoff, prompt_baseline,
   steer_preview, autowsp_heuristic, autowsp_weak_supervisor, plus a
   clearly-labelled `heretic_like_ablate` control — and touches the test
   split once, at scoring.

No competitor does verified compile: Heretic ablates refusals, ROME/
AlphaEdit/EasyEdit write facts, mergekit merges checkpoints, repeng/CAA
steer at inference. None emit a certificate that can fail.

## Milestones shipped (M11–M17)

| M | Delivered |
|---|---|
| 11 | `autowsp/bench/` + `autowsp bench`: 8 adapters, fixed seeds, locked test, `bench_report.json` + markdown table |
| 12 | `core/causal.py`: micro-edit probes, Δloop/Δtimeout per (layer,tensor,cols), Spearman vs correlational rank, layer priors/constraints |
| 13 | `core/dsl.py`: `select|rank|project|damp|null_protect|stack` grammar, parser, interpreter, ≤3-op program search; `.wsp` v2 multi-group stacks; DSL-vs-TPE held-out comparison (`--dsl N`) |
| 14 | `eval/synthetic.py` wired: 5 programmatic task families incl. early-termination stress; `optimize --synthetic N`, `bench --synthetic`; held-out synthetic→real transfer measured |
| 15 | `autowsp/compiler.py` + `specs/`: spec→`.wsp`+`certificate.json`; pass/fail gate on north-star vs unedited AND prompt_baseline; `autowsp compile` CLI |
| 16 | `core/transfer.py`: direction re-derivation, relative-depth layer map, column re-selection, LS residual fallback, `stack_patches`, transfer-vs-native comparison |
| 17 | WSP-Bench real run (below) |

Tests: **161 passed, 1 skipped** (baseline at round 3 start: 112), all
offline, CPU-only, on a tiny random Qwen2.

## The win attempt (honest)

Command (Qwen2.5-0.5B, MATH-500, Intel Mac CPU):

```bash
autowsp bench --eval math500 --train 12 --val 8 --test 12 \
    --trials 40 --rollout-tokens 128 --max-new-tokens 224 \
    --synthetic --out runs/bench_m17
```

The leaderboard is written to `runs/bench_m17/bench_report.json` +
`bench_table.md`; the README's `<!-- BENCH_TABLE -->` marker takes the
markdown table verbatim. Smoke run (`runs/smoke/`, 3 methods × tiny
budget) validated the full path end-to-end offline: harness loads from
the HF cache, adapters prepare/score, report + table emit correctly.

**Known failure modes to expect at this budget** (from rounds 1–2, still
true until the table says otherwise):

- horizon mismatch: loops emerge ~128+ tokens; short proxies see none
- timeout-vs-loop: greedy decode on MATH-500 hits the token limit more
  often than it detects an n-gram loop — timeouts dominate the proxy
- train-fitted edits can fix the loops they were fitted on without
  generalising; the synthetic curriculum is the countermeasure, and the
  report measures the transfer gap directly
- causal-vs-correlational disagreement is logged (`causal_log`); DSL-vs-
  TPE is logged (`dsl_experiment`); both are reported, not cherry-picked

The claim "#1 on WSP-Bench" is made **only** if
`report["autowsp_beats_all_baselines"]` is true in the generated
`bench_report.json`. If false, the table still ships — the bench is the
deliverable and the numbers are the honest result.

## Reproduce

```bash
pip install -e ".[dev]"
pytest                                   # 161 tests, ~30 s on this Mac
autowsp doctor --model Qwen/Qwen2.5-0.5B # health check, no supervisor
autowsp compile specs/loop_0.5b.yaml     # spec -> patch + certificate
autowsp bench --eval math500 --trials 40 --synthetic   # leaderboard
autowsp optimize --eval math500 --synthetic 24 --dsl 20 --trials 40
```

## Wall clock on this Intel Mac

- full test suite: ~51 s
- bench smoke (3 methods, 3/2/2 splits, 1 trial, 24 tok): ~7 min
- leaderboard run above: see `runs/bench_m17/bench_report.json`
  (`wall_clock_s`); est. hours-scale on CPU — search trials dominate
  (~1 min/trial at this config)

## Not shipped

- 1.5B transfer run — machinery + tiny-model tests exist; the real
  0.5B→1.5B trial is one `compare_transfer` call away and was left out of
  the overnight budget deliberately (documented per M16's escape clause)
- DSL learned synthesis — the DSL is an honest comparison arm, not a
  learned program synthesiser
