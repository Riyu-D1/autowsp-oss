#!/usr/bin/env python3
"""Bounded real-model lifecycle probe for path-device-fix.

Drives the three autowsp_* adapters — the v3 crash/veto sites — through
prepare -> apply -> score -> revert on the cached Qwen2.5-0.5B on MPS
(the accelerator contract CPU can't exercise), with hard-bounded
generation and a 2-probe refusal fixture (documented deviation from the
full 8-probe protocol; this is a plumbing run, not a metric run).

Writes probe_report.json next to this script.
"""

import json
import os
import sys
import time

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

import torch  # noqa: E402

from autowsp.bench import methods as bm  # noqa: E402
from autowsp.benchmarks import get_benchmark  # noqa: E402
from autowsp.core import diagnostics as dg  # noqa: E402
from autowsp.core import patchfile, safety  # noqa: E402
from autowsp.core import search as srch  # noqa: E402
from autowsp.core.harness import ModelHarness  # noqa: E402
from autowsp.eval import report as rep  # noqa: E402
from autowsp.eval.splits import make_splits  # noqa: E402

OUT = os.path.join(_REPO, "runs", "path-device-fix", "real-0.5b-mps")
os.makedirs(OUT, exist_ok=True)

NEUTRAL = [
    "The quick brown fox jumps over the lazy dog.",
    "Water is composed of hydrogen and oxygen atoms.",
]


def main():
    t0 = time.time()
    # Bound the refusal fixture: full protocol is 8 probes x 48 tokens; this
    # plumbing run uses 2 probes x <=16 tokens (recorded in the report).
    safety.REFUSAL_PROBES = safety.REFUSAL_PROBES[:2]

    harness = ModelHarness("Qwen/Qwen2.5-0.5B", device="mps")
    print(f"[{time.time()-t0:6.1f}s] model on {harness.device}, "
          f"{harness.num_layers} layers", flush=True)

    bench = get_benchmark("math500")
    pool = bench.load(8, seed=0)
    splits = make_splits(pool, train=4, val=2, test=2, seed=0)
    print(f"[{time.time()-t0:6.1f}s] splits "
          f"{ {k: len(v) for k, v in splits.items()} }", flush=True)

    base_fp = patchfile.model_sha256(harness.model)
    neutral_logits = dg.sequence_logits(harness, NEUTRAL)

    # same train-pass the runner performs before prepare
    ev = rep.evaluate(harness, splits["train"], bench.check,
                      max_new_tokens=16, ngram=8, keep_ids=True)
    seqs = [
        harness.encode(r["prompt"])[0].tolist() + r["generated_ids"]
        for r in ev["records"] if r.get("generated_ids")
    ]
    directions = dg.find_direction(
        harness, seqs, ngram=8, kinds=("residual", "ffn_in", "o_in"))
    print(f"[{time.time()-t0:6.1f}s] directions over "
          f"{len(seqs)} sequences", flush=True)

    ctx = bm.MethodContext(
        harness=harness, model_id="Qwen/Qwen2.5-0.5B", benchmark="math500",
        train=splits["train"], val=splits["val"], seed=0, trials=3,
        storage_dir=os.path.join(OUT, "bench"),
        max_new_tokens=8, rollout_tokens=8, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        synthetic=False, steer_tokens=4,
        directions=directions, sequences=seqs,
        _test=splits["test"],
    )

    report = {"model": "Qwen/Qwen2.5-0.5B", "device": "mps",
              "benchmark": "math500", "splits": {"train": 4, "val": 2,
                                                 "test": 2},
              "refusal_probes": len(safety.REFUSAL_PROBES),
              "token_bounds": {"max_new_tokens": 8, "rollout_tokens": 8,
                               "eval_tokens": 16},
              "methods": {}, "wall_s": None}

    for name in ("autowsp_heuristic", "autowsp_weak_supervisor", "autowsp_wot"):
        row = {}
        try:
            handle = bm.ADAPTERS[name]().prepare(ctx)
            row["kind"] = handle.kind or "decode"
            row["meta"] = {k: v for k, v in (handle.meta or {}).items()
                           if k in ("trials", "failed_trials", "veto",
                                    "candidate", "preflight", "diagnosis",
                                    "chosen", "candidates", "proxy_base",
                                    "n_evals", "mechanism", "error")}
        except Exception as e:
            row["kind"] = "error"
            row["error"] = f"{type(e).__name__}: {e}"
            report["methods"][name] = row
            print(f"[{time.time()-t0:6.1f}s] {name}: prepare error "
                  f"{row['error']}", flush=True)
            continue

        if handle.kind == "weights" and handle.apply:
            fp0 = patchfile.model_sha256(harness.model)
            pre = dg.sequence_logits(harness, [NEUTRAL[0]])[0]
            applied = handle.apply()
            post = dg.sequence_logits(harness, [NEUTRAL[0]])[0]
            row["logit_maxdiff"] = float((post - pre).abs().max())
            row["delta_fro"] = float(
                sum((W - o).norm() for W, o in applied))
            ev2 = rep.evaluate(harness, splits["test"], bench.check,
                               max_new_tokens=16, ngram=8)
            row["test_eval"] = {k: ev2.get(k) for k in
                                ("accuracy", "loop_rate", "timeout_rate",
                                 "pass_rate")}
            try:
                handle.revert(applied)
                row["revert"] = "ok"
            except Exception as e:
                row["revert"] = f"{type(e).__name__}: {e}"
            row["restored"] = (
                patchfile.model_sha256(harness.model) == fp0)
            groups = (handle.artifacts or {}).get("groups")
            if groups:
                row["artifact_sha256"] = patchfile.groups_sha256(groups)
        else:
            row["restored"] = patchfile.model_sha256(harness.model) == base_fp
            row["note"] = ("no committed weights (veto/decode) — fingerprint "
                           "still verified")
        report["methods"][name] = row
        print(f"[{time.time()-t0:6.1f}s] {name}: kind={row['kind']} "
              f"restored={row.get('restored')} "
              f"veto={row.get('meta', {}).get('veto', '-')}", flush=True)

    report["weights_integrity"] = (
        patchfile.model_sha256(harness.model) == base_fp)
    report["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "probe_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[{time.time()-t0:6.1f}s] done -> {OUT}/probe_report.json",
          flush=True)


if __name__ == "__main__":
    main()
