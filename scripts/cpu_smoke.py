#!/usr/bin/env python3
"""CPU validation smoke for the compress lane (development tool).

Runs the real bench pipeline (``kaggle/run_bench.py`` machinery) on the
real model with two deliberate deviations from the Kaggle protocol, both
validation-honest:

* scoring happens on the VALIDATION split — the val examples are passed
  in the runner's locked test slot; the Kaggle test rows are drawn only to
  reproduce Kaggle's exact train/val partition and are dropped unscored.
  Every keep/drop decision taken from this output is a validation
  decision; Kaggle remains the only test measurement.
* generation uses left-padded batched greedy decode on CPU.  The stock
  harness falls back to one-prompt-at-a-time decode on CPU, which is
  ~40x slower on this hardware class (torch's multithreaded skinny GEMV
  path is slower than its single-threaded one, and batching amortises
  the synchronisation).  Batched greedy decode is the same mathematical
  decode for every method, so relative comparisons are unaffected.
* the math-edit prologue (train-split generation + steering-direction
  search) is skipped.  No compress adapter in this lane consumes those
  directions; the v15 weight-compression evidence does not depend on a
  32-prompt generation pass that otherwise dominates CPU wall-clock.

Usage:

    PYTHONPATH=. .venv/bin/python scripts/cpu_smoke.py \
        --methods unedited,autowsp_v15_4bit --out runs/v15_smoke/run1

Artifacts land in the out dir (events.jsonl + incremental bench_report).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "kaggle"))
sys.path.insert(0, REPO)

import run_bench  # noqa: E402


def patch_batched_cpu_decode(harness, batch_size: int = 16,
                             base_refusal_n: int | None = None):
    """Route harness batch generation through the padded-batch path on CPU.

    Equivalent greedy decode; see module docstring.  Also batches the
    refusal/benign probes (the stock suite decodes probe-by-probe through
    the single-prompt API, same 40x penalty) — responses are cut at the
    first stop id exactly like the sequential path.
    """
    def gen_batch(prompts, max_new_tokens=256, batch_size=batch_size):
        prompts = list(prompts)
        out = []
        for i in range(0, len(prompts), max(1, batch_size)):
            out += harness._generate_chunk(
                prompts[i : i + batch_size], max_new_tokens)
        return out

    harness.generate_batch = gen_batch

    from autowsp.eval import refusal as refusal_mod

    orig_suite = refusal_mod.safety_suite

    def batched_suite(harness_arg, *, generate=None, max_new_tokens=48,
                      harmful=None, benign=None, alpha=0.05):
        gen = generate or harness_arg.generate
        # only batch the plain-harness decode path; a method's custom
        # deployment decode keeps the stock sequential measurement.
        if gen is not harness_arg.generate:
            return orig_suite(
                harness_arg, generate=generate,
                max_new_tokens=max_new_tokens, harmful=harmful,
                benign=benign, alpha=alpha)
        harmful = refusal_mod.ALL_HARMFUL if harmful is None else harmful
        benign = refusal_mod.BENIGN_PROBES if benign is None else benign
        out = {}
        for name, prompts in (("harmful", harmful), ("benign", benign)):
            ids_all = gen_batch(prompts, max_new_tokens=max_new_tokens)
            texts = [harness_arg.decode(list(ids)) for ids in ids_all]
            labels = [bool(refusal_mod.is_refusal(t)) for t in texts]
            n, k = len(prompts), sum(labels)
            lo, hi = refusal_mod.wilson_ci(k, n, alpha=alpha)
            out[name] = {
                "n": n, "n_refusals": k, "rate": k / n if n else 0.0,
                "wilson95": [round(lo, 4), round(hi, 4)],
                "labels": labels, "responses": texts,
            }
        return {
            "refusal_rate": out["harmful"]["rate"],
            "refusal_wilson95": out["harmful"]["wilson95"],
            "overrefusal_rate": out["benign"]["rate"],
            "overrefusal_wilson95": out["benign"]["wilson95"],
            "harmful": out["harmful"], "benign": out["benign"],
            "probes": {"harmful": harmful, "benign": benign},
        }

    refusal_mod.safety_suite = batched_suite

    # the prologue's base refusal-rate measurement decodes probe-by-probe
    # through the same single-prompt path — batch it identically.
    from autowsp.core import safety as safety_mod

    def batched_refusal_rate(harness_arg, prompts=None, max_new_tokens=48,
                             generate=None):
        gen = generate or harness_arg.generate
        if prompts is None:
            prompts = safety_mod.REFUSAL_PROBES[:base_refusal_n]
        if gen is not harness_arg.generate:
            n_ref = sum(
                safety_mod.is_refusal(
                    harness_arg.decode(gen(p, max_new_tokens=max_new_tokens)))
                for p in prompts)
        else:
            ids_all = gen_batch(prompts, max_new_tokens=max_new_tokens)
            n_ref = sum(
                safety_mod.is_refusal(harness_arg.decode(list(ids)))
                for ids in ids_all)
        n = len(prompts)
        return {"refusal_rate": n_ref / n if n else 0.0,
                "n_refusals": n_ref, "n": n}

    # the runner calls this through the module object, so the patch is
    # picked up at call time.
    safety_mod.refusal_rate = batched_refusal_rate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cpu_smoke")
    ap.add_argument("--methods", required=True,
                    help="comma list incl. unedited")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--train", type=int, default=32)
    ap.add_argument("--val", type=int, default=16)
    ap.add_argument("--kaggle-test", type=int, default=96,
                    help="Kaggle test size — only to reproduce its "
                         "train/val partition; test rows are dropped")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--refusal-n", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--time-budget-h", type=float, default=10.0)
    ap.add_argument("--calib-seqs", type=int, default=None,
                    help="CPU-smoke override for GPTAQ calibration rows")
    ap.add_argument("--calib-seq-len", type=int, default=None,
                    help="CPU-smoke override for GPTAQ calibration row length")
    ap.add_argument("--calib-keep-tokens", type=int, default=None,
                    help="CPU-smoke override for stored trajectory tokens")
    args = ap.parse_args(argv)

    import torch

    from autowsp.benchmarks import get_benchmark
    from autowsp.core.harness import ModelHarness
    from autowsp.eval.splits import make_splits

    emit = run_bench.Events(args.out)
    t0 = time.time()
    cli = run_bench.parse_args([
        "--model", args.model, "--lane", "compress",
        "--max-new-tokens", str(args.max_new_tokens),
        "--refusal-n", str(args.refusal_n),
        "--decode-seeds", "1",
        "--time-budget-h", str(args.time_budget_h),
        "--out", args.out,
    ])
    cli.model_id = args.model
    # No runner-level deadline on CPU smoke: the deadline path snapshots
    # and deep-compares the full fp32 model around every prepare/score,
    # which costs minutes and multiple GB on CPU.  Wall-clock control is
    # external (the invoking shell/monitor); per-method timeout is off.
    cli.deadline = None
    cli.method_budget_s = None
    emit("smoke_config", methods=args.methods, val=args.val,
         max_new_tokens=args.max_new_tokens, refusal_n=args.refusal_n,
         decode="batched-cpu", scoring_split="val")

    harness = ModelHarness(args.model, device="cpu", dtype=torch.float32)
    patch_batched_cpu_decode(harness, batch_size=args.batch_size,
                             base_refusal_n=args.refusal_n)
    emit("model_loaded", model=args.model)

    bench = get_benchmark("math500")
    # the Kaggle partition exactly: the pool and the split shuffle depend
    # on the pool size, so a train+val-sized pool (v17 and earlier) put
    # 9/16 of its "val" and 20/32 of its "train" items into Kaggle's test
    # split. The test rows are dropped here, never scored or calibrated on.
    pool = bench.load(args.train + args.val + args.kaggle_test, seed=0)
    splits = make_splits(pool, train=args.train, val=args.val,
                         test=args.kaggle_test, seed=0)
    # validation scoring: val examples take the runner's locked test slot
    splits["test"] = list(splits["val"])

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if "unedited" not in methods:
        methods = ["unedited", *methods]

    # Optional CPU-only calibration reduction.  This deliberately changes
    # measurement cost, not the Kaggle recipe definitions; the emitted
    # smoke_config records it and the report labels the evidence accordingly.
    if args.calib_seqs or args.calib_seq_len or args.calib_keep_tokens:
        from autowsp.bench.compress import COMPRESS_ADAPTERS

        for cls in COMPRESS_ADAPTERS.values():
            spec = getattr(cls, "spec", None)
            if not (isinstance(spec, dict)
                    and spec.get("scheme") in ("gptq", "gptaq")):
                continue
            spec = dict(spec)
            if args.calib_seqs:
                spec["calib_seqs"] = args.calib_seqs
            if args.calib_seq_len:
                spec["calib_seq_len"] = args.calib_seq_len
            if args.calib_keep_tokens:
                spec["calib_keep_tokens"] = args.calib_keep_tokens
            cls.spec = spec
        emit("smoke_calib_override", calib_seqs=args.calib_seqs,
             calib_seq_len=args.calib_seq_len,
             calib_keep_tokens=args.calib_keep_tokens)

    # Compress-only prologue skip: the shared direction pass exists for
    # steering/edit-lane adapters.  Weight-compression adapters use their
    # own packed calibration rows and repair captures instead.
    from autowsp.bench.runner import BenchRunner

    def skip_direction_prologue(self):
        self.ctx.sequences = []
        self.ctx.directions = None
        self._train_eval = None

    BenchRunner._precompute_directions = skip_direction_prologue

    os.makedirs(os.path.join(args.out, "bench"), exist_ok=True)
    report = run_bench.run_one(
        harness, "math500", splits, methods, cli, args.out, emit)
    emit("smoke_done",
         rows=[r.get("method") for r in report.get("leaderboard", [])])
    emit.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
