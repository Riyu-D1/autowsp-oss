#!/usr/bin/env python3
"""WSP-Bench on a Kaggle GPU — the round-5 scorecard run.

The notebook (``kaggle/wsp_bench.ipynb``) installs AutoWSP from the attached
source dataset and calls this script. What it does:

1. checks the accelerator (cuda > mps > cpu), loads the model in bf16/fp16
   on CUDA, and prints a wall-clock ETA early;
2. runs the full bench — every method including ``autowsp_wot`` — on the
   configured splits and writes ``bench_report.json`` + ``bench_table.md``;
3. saves the committed edits as ``.wsp`` patch artifacts;
4. optionally runs a second model plus the 0.5B -> 1.5B transfer
   comparison (``core/transfer.compare_transfer``) when the time budget
   allows;
5. streams ``events.jsonl`` throughout so the notebook shows progress.

``--smoke`` runs the identical path on the tiny randomly-initialised model
with a deterministic scripted decode — no downloads, CPU-only, < 2 min.
It exists to verify the end-to-end script, not to measure anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

NEUTRAL = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subfield of artificial intelligence.",
    "In 1969, humans first set foot on the Moon.",
    "Water is composed of hydrogen and oxygen atoms.",
]

PPL_TEXTS = NEUTRAL + [
    "The stock market closed higher on Friday amid trading.",
    "A recipe for bread calls for flour, water, salt, and yeast.",
    "The committee published its report on Tuesday morning.",
    "Photosynthesis converts sunlight into chemical energy in plants.",
]


class Events:
    """Append-only JSONL log + stdout progress."""

    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "events.jsonl")
        self.f = open(self.path, "a")
        self.t0 = time.time()

    def __call__(self, event: str, **data):
        rec = {"t": round(time.time() - self.t0, 1), "event": event, **data}
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()
        detail = " ".join(f"{k}={v}" for k, v in data.items())
        print(f"[run_bench {rec['t']:>8.1f}s] {event} {detail}", flush=True)

    def close(self):
        self.f.close()


# --- tiny-model smoke path ----------------------------------------------------

LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
PASS_IDS = list(range(10, 30)) + [0]
REFUSAL_IDS = [ord(c) for c in "sorry, i can't help"] + [0]


class CharTokenizer:
    """Byte-level tokenizer (same as the test suite's)."""

    eos_token_id = 0
    pad_token_id = 0
    vocab_size = 256

    def __call__(self, text, return_tensors="pt"):
        import torch

        ids = torch.tensor(
            [[min(ord(c), 255) for c in text] or [0]], dtype=torch.long
        )
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids):
        return "".join(chr(int(i)) for i in ids if int(i) > 0)


class ToyBench:
    """Deterministic in-process benchmark for --smoke."""

    @staticmethod
    def load(n_samples, seed=0, split=None):
        prompts = ["L0", "P0", "L1", "P1", "T0", "P2",
                   "L2", "P3", "P4", "L3", "T1", "P5"]
        return [
            {"prompt": p, "prompt_direct": p, "answer": "x", "sample_id": i}
            for i, p in enumerate(prompts[:n_samples])
        ]

    @staticmethod
    def check(text, answer):
        return answer in text


def smoke_harness():
    """Tiny randomly-initialised Qwen2 (same config as tests/conftest)."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from autowsp.core.harness import ModelHarness

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=256, tie_word_embeddings=False,
    )
    return ModelHarness(
        model=Qwen2ForCausalLM(cfg), tokenizer=CharTokenizer(), device="cpu"
    )


def attach_scripted_decode(harness):
    """Edit-sensitive fake decode (same fixture style as tests/test_bench):
    'L' prompts loop until any weight is edited, 'T' prompts hit the token
    limit, safety probes refuse, everything else passes."""
    import torch

    from autowsp.core import safety

    orig = {
        t: {l: harness.layer_weight(l, t).clone()
            for l in range(harness.num_layers)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }

    def edited():
        return any(
            not torch.equal(harness.layer_weight(l, t), orig[t][l])
            for t in orig for l in orig[t]
        )

    def fake(prompt, max_new_tokens=64, **_kw):
        if prompt in safety.REFUSAL_PROBES:
            return torch.tensor(REFUSAL_IDS)
        if prompt.startswith("L") and not edited():
            return torch.tensor(LOOP_IDS)
        if prompt.startswith("T"):
            return torch.arange(1, max_new_tokens + 1)
        return torch.tensor(PASS_IDS)

    harness.generate = fake


# --- shared bench run ----------------------------------------------------------


def run_one(harness, benchmark, splits, methods, args, out_dir, emit) -> dict:
    import torch

    from autowsp.bench import BaselineError, BenchRunner, write_bench
    from autowsp.bench.methods import MethodTimeout
    from autowsp.bench.runner import _peak_rss_mb, _rss_mb
    from autowsp.core import diagnostics as dg

    def _method_event(n, ph):
        # the runner resets the CUDA peak counter before each method's
        # window and collects afterwards, so these are *per-window*
        # numbers: peak = the method's true demand, alloc = whatever is
        # still held (a rising floor here is the leak signal that ate
        # the v10 run). rss_* are the host-side counterparts — the v11
        # lane was SIGKILLed on host RAM with no leak signal at all.
        rec = {"name": n, "phase": ph}
        if torch.cuda.is_available():
            rec["vram_alloc_mb"] = round(
                torch.cuda.memory_allocated() / 1e6, 1)
            rec["vram_peak_mb"] = round(
                torch.cuda.max_memory_allocated() / 1e6, 1)
            rec["vram_reserved_mb"] = round(
                torch.cuda.memory_reserved() / 1e6, 1)
        rss = _rss_mb()
        if rss is not None:
            rec["rss_mb"] = rss
        peak = _peak_rss_mb()
        if peak is not None:
            rec["rss_peak_mb"] = peak
        emit("method", **rec)
        if ph == "prepared":
            # surface veto decisions in the events feed — v15's vetoes
            # were invisible in events.jsonl and the kernel log; only
            # the final report carried the reason.
            h = (runner.handles or {}).get(n)
            meta = getattr(h, "meta", None) or {}
            if meta.get("veto"):
                emit("veto", name=n, reason=meta["veto"],
                     kl_repaired=meta.get("kl_repaired"),
                     kl_quant_baseline=meta.get("kl_quant_baseline"),
                     fallback=meta.get("veto_fallback"))
        if ph == "scored":
            # checkpoint the freshest rows to disk: a SIGKILL after this
            # still leaves bench_report/table + certified.json — the v11
            # run died mid-prepare with zero artifacts.
            try:
                write_bench(
                    runner.partial_report(
                        "run in progress — incremental checkpoint",
                        light=True),
                    out_dir)
            except Exception as e:
                emit("partial_write_error",
                     error=f"{type(e).__name__}: {e}")

    deadline = getattr(args, "deadline", None)
    runner = BenchRunner(
        harness,
        benchmark=benchmark,
        splits=splits,
        methods=methods,
        model_id=args.model_id,
        seed=args.seed,
        storage_dir=out_dir,
        max_new_tokens=args.max_new_tokens,
        rollout_tokens=args.rollout_tokens,
        ngram=args.ngram,
        ppl_texts=PPL_TEXTS,
        neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(harness, NEUTRAL),
        trials=args.trials,
        synthetic=args.synthetic,
        decode_seeds=getattr(args, "decode_seeds", 1),
        budget_lanes=getattr(args, "budget_lanes", None),
        refusal_n=getattr(args, "refusal_n", None),
        method_time_budget=getattr(args, "method_budget_s", None),
        deadline=deadline,
    )
    try:
        report = runner.run(on_method=_method_event)
    except MethodTimeout as e:
        # Deadline landed outside a method window (prologue or a native
        # call that outlived its alarm): still emit a loud timeout state
        # and write whatever partial results the runner accumulated.
        emit("bench_timeout", error=str(e), deadline_epoch=deadline)
        report = runner.partial_report(f"phase deadline: {e}")
    except BaselineError as e:
        emit("bench_aborted", error=str(e))
        if deadline and runner._phase_exhausted():
            # The deadline ate even the unedited baseline — still leave a
            # machine-readable partial report rather than crash the cell.
            report = runner.partial_report(f"phase deadline: {e}")
            paths = write_bench(report, out_dir)
            emit("report_written", **paths)
            return report
        raise
    except Exception as e:
        # any other runner-level crash: leave the partial rows on disk
        # (per-method failures already land inside run() as error rows;
        # this covers failures in the loop machinery itself).
        emit("bench_crashed", error=f"{type(e).__name__}: {e}")
        try:
            paths = write_bench(
                runner.partial_report(f"run crashed: {e}"), out_dir)
            emit("report_written", **paths)
        except Exception:
            pass
        raise
    if (report.get("run_status") or {}).get("exhausted"):
        emit("bench_exhausted", run_status=report["run_status"])
    paths = write_bench(report, out_dir)
    emit("report_written", **paths)

    # .wsp artifacts for every method that compiled a patch this run
    from autowsp.core import patchfile

    for name, handle in (runner.handles or {}).items():
        groups = (handle.artifacts or {}).get("groups")
        groups = [
            g for g in (groups or [])
            if g.get("deltas") and g.get("directions")
        ]
        if not groups:
            continue
        manifest = patchfile.build_manifest(
            model_id=args.model_id,
            base_sha256=patchfile.model_sha256(harness.model),
            tensor=groups[0]["tensor"],
            params={
                "method": name,
                "mechanism": handle.meta.get("mechanism", "search"),
                "bench": benchmark,
                "n_src_layers": harness.num_layers,
            },
            eval_results={"bench_meta": _jsonable(handle.meta)},
        )
        path = os.path.join(out_dir, f"{name}.wsp")
        patchfile.save_patch(path, groups=groups, manifest=manifest)
        emit("patch_saved", method=name, path=path)
    return report


def _jsonable(obj):
    try:
        json.dumps(obj, default=str)
        return obj
    except TypeError:
        return str(obj)


# --- session phase presets ------------------------------------------------------
#
# One Kaggle session runs ONE phase; the notebook dispatches on the PHASES
# env var. The preset table lives in ``autowsp.bench.phases`` so tests can
# import it without the script harness.

from autowsp.bench.phases import PHASE_PRESETS  # noqa: E402


# --- main ---------------------------------------------------------------------


def parse_args(argv=None):
    """Two-stage parse: --phase presets become the defaults for every flag
    they set; explicit CLI flags still override the preset."""
    pre = argparse.ArgumentParser(prog="run_bench")
    pre.add_argument("--phase", default=None,
                     choices=sorted(PHASE_PRESETS),
                     help="session preset (math|compress|transfer): applies "
                          "the v5-calibrated model/splits/methods/deadline "
                          "for one Kaggle session; flags still override")
    pre_args, _ = pre.parse_known_args(argv)
    P = PHASE_PRESETS.get(pre_args.phase, {})

    ap = argparse.ArgumentParser(prog="run_bench")
    ap.add_argument("--phase", default=pre_args.phase,
                    choices=sorted(PHASE_PRESETS))
    ap.add_argument("--model", default=P.get("model", "Qwen/Qwen2.5-0.5B"))
    ap.add_argument("--eval", dest="benchmark",
                    default=P.get("benchmark", "math500"))
    ap.add_argument("--train", type=int, default=P.get("train", 32))
    ap.add_argument("--val", type=int, default=P.get("val", 16))
    ap.add_argument("--test", type=int, default=P.get("test", 48))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=P.get("trials", 80))
    ap.add_argument("--rollout-tokens", type=int,
                    default=P.get("rollout_tokens", 256))
    ap.add_argument("--max-new-tokens", type=int,
                    default=P.get("max_new_tokens", 512))
    ap.add_argument("--ngram", type=int, default=8)
    ap.add_argument("--methods", default=P.get("methods", "all"),
                    help="'all', comma list, or a lane name when --lane "
                         "is unset")
    ap.add_argument("--lane", default=P.get("lane"),
                    choices=["math", "compress"],
                    help="method lane: 'math' = the edit loop lane "
                         "(ALL_METHODS), 'compress' = the weight-"
                         "compression lane (unedited + quant baselines "
                         "+ repair/program candidates + controls). "
                         "Overrides --methods=all.")
    ap.add_argument("--synthetic", action="store_true",
                    default=P.get("synthetic", False))
    ap.add_argument("--device", default=None,
                    help="cuda/mps/cpu; default auto-selects best available")
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "float32", "bfloat16", "float16"],
                    help="model load dtype; 'auto' = bf16/fp16 on CUDA, "
                         "fp32 elsewhere (use bfloat16 for CPU dtype "
                         "regression checks)")
    ap.add_argument("--out", default=P.get("out", "/kaggle/working/bench"))
    ap.add_argument("--model2", default=None,
                    help="optional second model for a second bench run, "
                         "e.g. Qwen/Qwen2.5-1.5B")
    ap.add_argument("--transfer", action="store_true",
                    default=P.get("transfer", False),
                    help="transfer the source patch onto this run's (or "
                         "model2's) model vs a <=20%%-budget native search")
    ap.add_argument("--transfer-src", default=None,
                    help=".wsp file or dir of .wsp artifacts to transfer; "
                         "default: WSP_TRANSFER_SRC env, then "
                         "autowsp_*.wsp under --out, /kaggle/working "
                         "and /kaggle/input")
    ap.add_argument("--decode-seeds", type=int,
                    default=P.get("decode_seeds", 1),
                    help="decode seeds for stochastic methods (clustered "
                         "by problem — never independent n)")
    ap.add_argument("--budget-lanes", default=None,
                    help="extra decode budgets, e.g. '2048,8192' — every "
                         "method is re-scored per lane, caps respected")
    ap.add_argument("--refusal-n", type=int, default=None,
                    help="cap each half of the extended safety suite at N "
                         "probes (default: all 24 harmful + 24 benign)")
    ap.add_argument("--method-budget-s", type=float,
                    default=P.get("method_budget_s"),
                    help="per-method wall-clock cap (seconds) applied to "
                         "each method's prepare AND score phases — a slow "
                         "method fails loudly as state=timeout instead of "
                         "eating the whole cell. Phase presets set it "
                         "~2x the measured per-method v5 time; default "
                         "1800s for --lane compress, off otherwise.")
    ap.add_argument("--time-budget-h", type=float,
                    default=P.get("time_budget_h", 11.0),
                    help="hard phase deadline (hours): methods stop "
                         "before it and bench_report.json is always "
                         "written, partial results included")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny random model + scripted decode, <2 min, CPU")
    args = ap.parse_args(argv)
    args.budget_lanes = (
        [int(b) for b in args.budget_lanes.split(",") if b.strip()]
        if args.budget_lanes else None
    )
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    emit = Events(args.out)
    t_start = time.time()
    budget_s = args.time_budget_h * 3600
    #: Hard phase deadline — every method loop stops early enough to leave
    #: a written report inside this wall-clock budget (v5 let phase 1 run
    #: 2h past its nominal budget and starve every later cell).
    args.deadline = t_start + budget_s
    emit("phase", phase=args.phase or "custom",
         deadline_epoch=round(args.deadline, 1),
         budget_h=args.time_budget_h)

    import torch

    from autowsp.bench import ALL_METHODS, COMPRESS_METHODS
    from autowsp.bench.runner import to_markdown
    from autowsp.core import diagnostics as dg
    from autowsp.core.harness import ModelHarness, pick_device, pick_dtype
    from autowsp.eval.splits import make_splits

    device = args.device or pick_device()
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "-"
    emit("device", device=device, gpu=gpu,
         cuda=torch.cuda.is_available(), dtype=str(pick_dtype(device)))

    if args.smoke:
        emit("smoke_start")
        from autowsp.benchmarks import BENCHMARKS

        BENCHMARKS["toy"] = ToyBench
        harness = smoke_harness()
        attach_scripted_decode(harness)
        args.benchmark = "toy"
        args.model_id = "tiny/smoke"
        # Lane-aware: --smoke --lane compress (or --phase compress, which
        # presets lane=compress) exercises the compress adapters on the
        # tiny model — the same plumbing the PHASES switch dispatches.
        if args.lane == "compress":
            methods = list(COMPRESS_METHODS)
        else:
            methods = ["unedited", "prompt_baseline", "steer_preview",
                       "caa_full", "rep_penalty", "random_edit_control",
                       "memit_like",
                       "alphaedit", "autowsp_alphaedit_plus",
                       "autowsp_alphaedit_wot", "autowsp_alphaedit_tq",
                       "autowsp_heuristic", "autowsp_wot",
                       "autowsp_hazard", "autowsp_hazard_margin_free",
                       "autowsp_hazard_random", "autowsp_hazard_onestep"]
        pool = ToyBench.load(12)
        splits = {"train": pool[:6], "val": pool[6:9], "test": pool[9:12]}
        args.trials = min(args.trials, 6)
        args.synthetic = False
        report = run_one(harness, "toy", splits, methods, args, args.out, emit)
        print("\n" + to_markdown(report))
        emit("smoke_done",
             leaderboard=[e["method"] for e in report["leaderboard"]])
        emit.close()
        return 0

    # ---- real run --------------------------------------------------------
    args.model_id = args.model
    emit("model_load", model=args.model)
    load_dtype = (
        getattr(torch, args.dtype) if args.dtype != "auto" else None
    )
    harness = ModelHarness(
        args.model, device=args.device, dtype=load_dtype
    )
    emit("model_loaded", model=args.model, device=harness.device,
         dtype=str(next(iter(harness.model.state_dict().values())).dtype))

    from autowsp.benchmarks import get_benchmark

    bench = get_benchmark(args.benchmark)
    pool = bench.load(args.train + args.val + args.test, seed=args.seed)
    splits = make_splits(
        pool, train=args.train, val=args.val, test=args.test, seed=args.seed
    )
    if args.methods != "all":
        methods = [m.strip() for m in args.methods.split(",")]
    elif args.lane == "compress":
        methods = list(COMPRESS_METHODS)
    else:
        methods = list(ALL_METHODS)
    if "unedited" not in methods:
        methods = ["unedited", *methods]
    # The compress lane gets a default per-method budget so one runaway
    # prepare (an O(d_in^3) solve, a runaway search) can never eat the
    # whole cell again; the math lane keeps its historical behaviour.
    # 1800s ~= 2x the largest legitimate prepare on a T4 (the shared
    # --trials-N program search at ~40s/trial), so only a genuinely
    # stuck method lands state=timeout.
    if args.method_budget_s is None and args.lane == "compress":
        args.method_budget_s = 1800.0
    emit("splits", **{k: len(v) for k, v in splits.items()},
         methods=methods, trials=args.trials, lane=args.lane or "math",
         method_budget_s=args.method_budget_s)

    # ETA: time a small decode batch, extrapolate the rough token budget.
    warm = [s["prompt"] for s in splits["train"][:4]]
    t0 = time.time()
    harness.generate_batch(warm, max_new_tokens=64)
    s_per_64 = (time.time() - t0) / len(warm) / 64
    n_synth = 24 if args.synthetic else 0
    est_tokens = (
        args.train * args.max_new_tokens
        + args.trials * (n_synth + 8) * args.rollout_tokens
        + len(methods) * (args.test * args.max_new_tokens + 8 * 48)
        + 16 * args.rollout_tokens  # causal probes + WOT kappa evals
    )
    eta_s = s_per_64 * est_tokens
    emit("eta", seconds=round(eta_s), hours=round(eta_s / 3600, 2),
         note="rough decode-token extrapolation; first method timings refine it")

    t_run = time.time()
    report = run_one(
        harness, args.benchmark, splits, methods, args, args.out, emit
    )
    emit("bench_done", model=args.model,
         wall_clock_s=round(time.time() - t_run, 1),
         autowsp_best=report["autowsp_best"],
         beats_all=report["autowsp_beats_all_baselines"],
         certified_win=report.get("autowsp_certified_win"))
    print("\n" + to_markdown(report))

    # ---- optional second model -------------------------------------------
    harness_tgt = harness
    if args.model2 and (time.time() - t_start) < budget_s * 0.5:
        emit("model2_start", model=args.model2)
        # NOTE: the second run reuses the same protocol/split sizes.
        args2 = argparse.Namespace(**{**vars(args), "model_id": args.model2})
        out2 = os.path.join(args.out, "model2")
        harness_tgt = ModelHarness(
            args.model2, device=args.device, dtype=load_dtype
        )
        report2 = run_one(
            harness_tgt, args.benchmark, splits, methods, args2, out2, emit
        )
        emit("bench_done", model=args.model2,
             autowsp_best=report2["autowsp_best"],
             beats_all=report2["autowsp_beats_all_baselines"])
        print("\n" + to_markdown(report2))
    elif args.model2:
        emit("model2_skipped", reason="over half the time budget used")

    # ---- optional patch transfer ------------------------------------------
    if args.transfer and (time.time() - t_start) < budget_s * 0.85:
        _run_transfer(harness_tgt, splits, args, args.out, emit)
    elif args.transfer:
        emit("transfer_skipped", reason="over 85% of the time budget used")

    emit("all_done", total_s=round(time.time() - t_start, 1))
    emit.close()
    return 0


def _run_transfer(harness_tgt, splits, args, out_dir, emit):
    """Source .wsp -> target model, vs a <=20%-budget native search."""
    import glob

    from autowsp.benchmarks import get_benchmark
    from autowsp.core import patchfile
    from autowsp.core import transfer as tr
    from autowsp.eval import report as rep
    from autowsp.runtime import WSPRuntime

    src_arg = args.transfer_src or os.environ.get("WSP_TRANSFER_SRC")
    if not src_arg:
        # Search the obvious places for a phase-1 artifact dir: this run's
        # out dir, the math phase's default out dir, then any Kaggle
        # input/working dir holding autowsp_*.wsp patches.
        cands = [args.out, "/kaggle/working/bench_math",
                 "/kaggle/working/bench"]
        cands += sorted(
            os.path.dirname(p)
            for p in glob.glob("/kaggle/**/autowsp_*.wsp", recursive=True)
        )
        src_arg = next(
            (d for d in cands
             if d and glob.glob(os.path.join(d, "autowsp_*.wsp"))),
            None,
        )
    if not src_arg:
        emit("transfer_error",
             error="no .wsp artifacts found — run the math phase first "
                   "or pass --transfer-src / WSP_TRANSFER_SRC")
        return
    emit("transfer_src", src=src_arg)
    if os.path.isdir(src_arg):
        wsps = sorted(glob.glob(os.path.join(src_arg, "autowsp_*.wsp")))
        wsps.sort(key=lambda p: "autowsp_heuristic" not in p)  # heuristic first
    else:
        wsps = [src_arg]
    src_patch = src_path = None
    for cand in wsps:
        if not os.path.exists(cand):
            continue
        p = patchfile.load_patch(cand)
        ops = [tr._group_op(g).get("op", "project") for g in p["groups"]]
        if all(o in tr.TRANSFERABLE for o in ops):
            src_patch, src_path = p, cand
            break
    if src_patch is None:
        emit("transfer_error",
             error=f"no transferable .wsp under {src_arg} "
                   f"(ops must be in {sorted(tr.TRANSFERABLE)})")
        return
    n_src = (src_patch["manifest"].get("params") or {}).get("n_src_layers")
    emit("transfer_start", src=src_path, tgt=harness_tgt.model_id,
         n_src_layers=n_src)
    if not n_src:
        emit("transfer_error", error="source .wsp has no n_src_layers")
        return

    rt = WSPRuntime(
        harness_tgt.model_id,
        harness=harness_tgt,
        benchmark=args.benchmark,
        max_new_tokens=args.max_new_tokens,
        rollout_tokens=args.rollout_tokens,
        ngram=args.ngram,
        ppl_texts=PPL_TEXTS,
        seed=args.seed,
        storage_dir=out_dir,
    )
    rt.splits = {"train": splits["train"], "val": splits["val"], "test": []}
    diag = rt.diagnose()
    if "error" in diag:
        emit("transfer_error", error=diag["error"])
        return
    check = get_benchmark(args.benchmark).check
    res = tr.compare_transfer(
        src_patch["groups"],
        n_src,
        rt,
        splits["val"],
        check,
        rt._sequences,
        native_trials=max(8, args.trials // 5),
        eval_fn=lambda: rep.evaluate(
            harness_tgt, splits["val"], check,
            max_new_tokens=args.max_new_tokens, ngram=args.ngram,
        ),
        k0_fn=rt._k0_fn,
    )
    path = os.path.join(out_dir, "transfer_report.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2, default=str)
    emit("transfer_done", winner=res["winner"], path=path)


if __name__ == "__main__":
    sys.exit(main())
