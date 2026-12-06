"""autowsp command line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .benchmarks import BENCHMARKS

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B"


def _print(title: str, obj) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(obj, indent=2, default=str)[:4000])


def _optimize(args) -> int:
    from . import recipes as rcp
    from .agent_loop import make_client, run_optimisation
    from .runtime import WSPRuntime

    rt = WSPRuntime(
        args.model,
        benchmark=args.benchmark,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        max_ppl_degradation_pct=args.max_ppl_degradation_pct,
        seed=args.seed,
        rollout_tokens=args.rollout_tokens,
        storage_dir=args.runs_dir,
    )

    sizes = rt.load_splits(train=args.train, val=args.val, test=args.test)
    print(f"[autowsp] splits (seed {args.seed}): {sizes}")

    print(f"[autowsp] diagnosing {args.benchmark} on train...")
    diag = rt.diagnose()
    _print("diagnosis", diag)
    if "error" in diag:
        return 1

    score_fn = None
    objective_key = "loop_rate"
    if args.synthetic:
        score_fn = rt.enable_synthetic(args.synthetic, seed=args.seed)
        objective_key = "objective"
        print(f"[autowsp] synthetic curriculum: {args.synthetic} train tasks "
              "(+ small real slice; test untouched)")

    print(f"[autowsp] searching {args.trials} edit trials (runtime-owned TPE)...")
    out = rt.run_search(
        args.trials, score_fn=score_fn, objective_key=objective_key
    )
    print(f"[autowsp] {out['trials']} trials -> {len(out['pareto'])} Pareto candidates")
    print(f"[autowsp] proxy/full-eval correlation: {out['proxy_correlation']}")

    if args.supervisor in ("heuristic", "none"):
        client = None
        print("[autowsp] no supervisor: heuristic pick (min-KL improving candidate)")
    else:
        client = make_client(args.supervisor, base_url=args.base_url)
        print(f"[autowsp] supervisor {args.supervisor} gets the <=1 KB report")
    print(rt.candidates_report())

    result = run_optimisation(
        rt,
        client,
        n_trials=args.extra_trials,
        extra_rounds=args.extra_rounds,
        allow_refusal_drop=args.allow_refusal_drop,
        on_event=lambda ev, d: print(f"[autowsp] {ev}: {d}"),
    )
    _print("commit", result)

    if args.dsl:
        print(f"[autowsp] N1 experiment: {args.dsl} DSL programs vs TPE pick...")
        res = rt.run_dsl_search(n_programs=args.dsl)
        if "error" in res:
            print(f"[autowsp] DSL skipped: {res['error']}")
        else:
            d, t = res["dsl_best"], res["tpe_best"]
            print(f"[autowsp] dsl_best={d and d['source']!r} "
                  f"val_loop={(d or {}).get('val', {}).get('loop_rate')} "
                  f"vs tpe val_loop={(t or {}).get('val', {}).get('loop_rate')} "
                  f"-> {res['winner']}")

    if args.n2:
        print("[autowsp] N2 experiment: SPSA per-column alpha vs scalar TPE "
              f"({args.trials} evals each)...")
        n2 = rt.compare_alpha_backends(n_evals=args.trials)
        if "error" in n2:
            print(f"[autowsp] N2 skipped: {n2['error']}")
        else:
            print(f"[autowsp] N2 result: scalar {n2['scalar_alpha']['heldout_loop_rate']:.3f} "
                  f"vs spsa {n2['spsa']['heldout_loop_rate']:.3f} -> {n2['winner']}")

    print("[autowsp] final report on test split (touched once)...")
    report = rt.final_report(path=args.report)
    _print("report summary", {
        "baselines": {
            k: {kk: vv for kk, vv in v.items() if kk != "records"}
            for k, v in report["baselines"].items()
        },
        "edited": report["edited"]
        and {k: v for k, v in report["edited"].items() if k != "records"},
        "stats": report["paired_stats_vs_unedited"],
        "side": report["side_benchmarks"],
    })
    print(f"[autowsp] wrote {args.report}")

    if result.get("committed") and rt.chosen is not None:
        learned = rcp.append_recipe(
            {
                "model_family": args.model.split("/")[-1].lower(),
                "failure_types": ["loop"],
                "name": f"learned_{args.model.split('/')[-1].lower()}_loop.yaml",
                **rt.chosen["params"],
                "note": f"learned by autowsp search on {args.benchmark}",
            },
            directory=args.recipes_dir,
        )
        print(f"[autowsp] appended learned recipe -> {learned}")

    if result.get("committed") and args.patch:
        p = rt.save_patch(args.patch)
        print(f"[autowsp] saved .wsp patch -> {p}")
    if result.get("committed") and args.output:
        path = rt.export(args.output)
        print(f"[autowsp] saved patched weights -> {path}")
    return 0


def _load_model(args):
    from .core.harness import ModelHarness

    return ModelHarness(args.model, device=getattr(args, "device", None))


def _apply_cmd(args, sign: float) -> int:
    from .core import patchfile

    patch = patchfile.load_patch(args.patch)
    print(f"[autowsp] patch for {patch['manifest'].get('model_id')} "
          f"({patch['manifest'].get('tensor')})")
    harness = _load_model(args)
    check = patchfile.verify_patch(harness, patch, check_base_sha=not args.no_sha_check)
    if not check["ok"] and not args.no_sha_check:
        _print("verify", check)
        print("[autowsp] refusing to apply — use --no-sha-check to force")
        return 1
    edited = patchfile.apply_patch(harness, patch, sign=sign)
    print(f"[autowsp] {'reverted' if sign < 0 else 'applied'} {len(edited)} tensor edits")
    from .core.guardrails import Guardrail

    Guardrail(harness).export_safetensors(args.output)
    print(f"[autowsp] saved -> {args.output}")
    return 0


def _doctor(args) -> int:
    from .runtime import WSPRuntime

    rt = WSPRuntime(
        args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        rollout_tokens=args.rollout_tokens,
    )
    _print("doctor", rt.doctor())
    return 0


def _bench(args) -> int:
    if args.refusal_n is not None and args.refusal_n < 1:
        print("autowsp bench: error: --refusal-n must be a positive integer",
              file=sys.stderr)
        return 2

    from .bench import ALL_METHODS, BenchRunner, to_markdown, write_bench
    from .benchmarks import get_benchmark
    from .core import diagnostics as dg
    from .core.harness import ModelHarness
    from .eval.splits import make_splits

    if args.lane == "compress":
        from .bench.phases import PHASE_PRESETS

        preset = PHASE_PRESETS["compress"]
        train = args.train if args.train is not None else preset["train"]
        val = args.val if args.val is not None else preset["val"]
        test = args.test if args.test is not None else preset["test"]
        trials = args.trials if args.trials is not None else preset["trials"]
        max_new_tokens = (args.max_new_tokens if args.max_new_tokens is not None
                          else preset["max_new_tokens"])
        rollout_tokens = (args.rollout_tokens if args.rollout_tokens is not None
                          else preset["rollout_tokens"])
        synthetic = (args.synthetic if args.synthetic is not None
                     else preset["synthetic"])
        decode_seeds = (args.decode_seeds if args.decode_seeds is not None
                        else preset.get("decode_seeds", 1))
    else:
        train = args.train if args.train is not None else 24
        val = args.val if args.val is not None else 8
        test = args.test if args.test is not None else 16
        trials = args.trials if args.trials is not None else 40
        max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else 256
        rollout_tokens = args.rollout_tokens if args.rollout_tokens is not None else 128
        synthetic = bool(args.synthetic)
        decode_seeds = args.decode_seeds if args.decode_seeds is not None else 1
    bench = get_benchmark(args.benchmark)
    pool = bench.load(train + val + test, seed=args.seed)
    splits = make_splits(
        pool, train=train, val=val, test=test, seed=args.seed
    )
    harness = ModelHarness(args.model, device=args.device)
    if args.methods == "all":
        if args.lane == "compress":
            from .bench.phases import PHASE_PRESETS

            methods = [
                m.strip()
                for m in PHASE_PRESETS["compress"]["methods"].split(",")
                if m.strip()
            ]
        else:
            methods = ALL_METHODS
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if "unedited" not in methods:
        methods = ["unedited", *methods]
    neutral = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subfield of artificial intelligence.",
        "In 1969, humans first set foot on the Moon.",
        "Water is composed of hydrogen and oxygen atoms.",
    ]
    method_budget = args.method_budget_s
    if args.lane == "compress" and method_budget is None:
        method_budget = 1800.0
    time_budget_h = args.time_budget_h
    if args.lane == "compress" and time_budget_h is None:
        from .bench.phases import PHASE_PRESETS

        time_budget_h = PHASE_PRESETS["compress"]["time_budget_h"]
    deadline = None
    if time_budget_h:
        import time

        deadline = time.time() + time_budget_h * 3600
    runner = BenchRunner(
        harness,
        benchmark=args.benchmark,
        splits=splits,
        methods=methods,
        model_id=args.model,
        seed=args.seed,
        storage_dir=args.out,
        max_new_tokens=max_new_tokens,
        rollout_tokens=rollout_tokens,
        neutral_texts=neutral,
        base_logits=dg.sequence_logits(harness, neutral),
        trials=trials,
        synthetic=synthetic,
        steer_tokens=args.steer_tokens,
        decode_seeds=decode_seeds,
        refusal_n=args.refusal_n,
        method_time_budget=method_budget,
        deadline=deadline,
    )
    report = runner.run(
        on_method=lambda n, ph: print(f"[autowsp bench] {n}: {ph}")
    )
    paths = write_bench(report, args.out)
    print("\n" + to_markdown(report))
    print(f"\n[autowsp bench] leaderboard: "
          f"{[e['method'] for e in report['leaderboard']]}")
    print(f"[autowsp bench] autowsp_best={report['autowsp_best']} "
          f"beats_all_baselines={report['autowsp_beats_all_baselines']}")
    print(f"[autowsp bench] wrote {paths['report']} + {paths['table']}")
    return 0


def _compile(args) -> int:
    from .compiler import compile_spec, load_spec, write_certificate

    spec = load_spec(args.spec)
    if args.out:
        spec.out_dir = args.out
    print(f"[autowsp compile] {spec.failure_class} on {spec.model} "
          f"({spec.budget.trials} trials, seed {spec.seed})")
    cert = compile_spec(
        spec,
        on_event=lambda stage, d: print(f"[compile] {stage}: {d}"),
    )
    paths = write_certificate(cert, spec.out_dir)
    print(f"[autowsp compile] verdict={cert['verdict']}")
    for r in cert.get("reasons", []):
        print(f"[autowsp compile]   - {r}")
    print(f"[autowsp compile] wrote {paths['certificate']}")
    return 0 if cert["verdict"] == "pass" else 2


def _quantize(args) -> int:
    from .operations import quantize_model

    result = quantize_model(
        args.model,
        method=args.method,
        bits=args.bits,
        out=args.out,
        device=args.device,
        group_size=args.group_size,
        seed=args.seed,
        calibration_file=args.calibration_file,
        include_embed=args.include_embed,
    )
    _print("quantize", result)
    return 0


def _eval_cmd(args) -> int:
    from .operations import evaluate_model

    result = evaluate_model(
        args.model,
        benchmark=args.benchmark,
        split=args.split,
        n=args.n,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        out=args.out,
    )
    printable = {
        k: v for k, v in result.items()
        if k not in ("records", "output")
    }
    printable["n_records"] = len(result.get("records") or [])
    if result.get("output"):
        printable["output"] = result["output"]
    _print("eval", printable)
    return 0


def _show_results(args) -> int:
    from .results import load_result_summary, render_results_markdown

    summary = load_result_summary(args.bench_dir)
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(render_results_markdown(
            summary, args.label or os.path.basename(os.path.abspath(args.bench_dir))))
    return 0


def _methods(args) -> int:
    from .operations import list_registered_methods

    data = list_registered_methods()
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    print("Quantization methods (autowsp quantize):")
    for item in data["quantize_methods"]:
        print(f"  {item['name']:<12} {item['description']}")
    print("\nBenchmarks: " + ", ".join(data["benchmarks"]))
    print("\nRegistered benchmark methods:")
    lanes: dict[str, list[dict]] = {}
    for row in data["registry"]:
        lanes.setdefault(row["lane"], []).append(row)
    for lane in sorted(lanes):
        rows = lanes[lane]
        implemented = [r["name"] for r in rows if r["implemented"]]
        deferred = [r["name"] for r in rows if r["deferred"]]
        print(f"  {lane}: {len(implemented)} implemented"
              + (f", {len(deferred)} deferred" if deferred else ""))
        if implemented:
            print("    implemented: " + ", ".join(implemented))
        if deferred:
            print("    deferred: " + ", ".join(deferred))
    return 0


def _serve(args) -> int:
    try:
        import uvicorn
        from .api.app import create_app
    except ImportError as e:
        raise RuntimeError(
            "API dependencies are missing; install with "
            "`pip install \"autowsp[api] @ git+https://github.com/Riyu-D1/autowsp-oss\"` "
            "(or `pip install -e \".[api]\"` from a checkout)"
        ) from e

    app = create_app(results_dir=args.results_dir, work_dir=args.work_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _mcp(args) -> int:
    from . import mcp_server

    mcp_server.main(
        [
            "--model", args.model,
            "--benchmark", args.benchmark,
            "--max-new-tokens", str(args.max_new_tokens),
            *(["--device", args.device] if args.device else []),
        ]
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    from .operations import QUANTIZE_METHODS

    p = argparse.ArgumentParser(prog="autowsp")
    sub = p.add_subparsers(dest="cmd", required=True)

    qz = sub.add_parser("quantize", help="compress a HF model into a local output directory")
    qz.add_argument("model", help="HF model id or local checkpoint directory")
    qz.add_argument("--method", required=True, choices=sorted(QUANTIZE_METHODS),
                    help="quantization method")
    qz.add_argument("--bits", type=int, default=4)
    qz.add_argument("--out", required=True, help="empty output directory")
    qz.add_argument("--device", default=None, help="cpu, cuda, or mps (default: auto)")
    qz.add_argument("--group-size", type=int, default=128)
    qz.add_argument("--seed", type=int, default=0)
    qz.add_argument("--calibration-file", default=None,
                    help="one calibration prompt per line (gptq/gptaq; "
                         "default: small built-in neutral set)")
    qz.add_argument("--include-embed", action="store_true",
                    help="also quantize embeddings/lm_head (off by default)")

    ev = sub.add_parser("eval", help="evaluate a model on a benchmark split")
    ev.add_argument("model", help="HF model id or local checkpoint directory")
    ev.add_argument("--benchmark", default="math500", choices=sorted(BENCHMARKS))
    ev.add_argument("--split", default="test")
    ev.add_argument("--n", type=int, default=16)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--max-new-tokens", type=int, default=256)
    ev.add_argument("--device", default=None)
    ev.add_argument("--out", default=None, help="optional JSON output path")

    sr = sub.add_parser("show-results",
                        help="pretty-print a bench_compress results directory")
    sr.add_argument("bench_dir")
    sr.add_argument("--label", default=None)
    sr.add_argument("--json", action="store_true")

    me = sub.add_parser("methods", help="list registered quantization and benchmark methods")
    me.add_argument("--json", action="store_true")

    serve = sub.add_parser("serve", help="run the local HTTP API")
    serve.add_argument("--host", default=os.environ.get("AUTOWSP_HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=os.environ.get("AUTOWSP_PORT", "8765"))
    serve.add_argument("--results-dir",
                       default=os.environ.get("AUTOWSP_RESULTS_DIR", "runs/bench_compress"))
    serve.add_argument("--work-dir",
                       default=os.environ.get("AUTOWSP_WORK_DIR", "runs/autowsp-api"))
    serve.add_argument("--log-level", default="info")

    mcp = sub.add_parser("mcp", help="run the MCP server over stdio")
    mcp.add_argument("--model", default=DEFAULT_MODEL_ID)
    mcp.add_argument("--benchmark", default="math500", choices=sorted(BENCHMARKS))
    mcp.add_argument("--device", default=None)
    mcp.add_argument("--max-new-tokens", type=int, default=256)

    bn = sub.add_parser("bench", help="WSP-Bench: every method, one protocol, test once")
    bn.add_argument("--model", default=DEFAULT_MODEL_ID)
    bn.add_argument("--eval", dest="benchmark", default="math500", choices=sorted(BENCHMARKS))
    bn.add_argument("--lane", default="math", choices=["math", "compress"],
                    help="benchmark lane; compress uses the v18 compress method set")
    bn.add_argument("--train", type=int, default=None)
    bn.add_argument("--val", type=int, default=None)
    bn.add_argument("--test", type=int, default=None)
    bn.add_argument("--seed", type=int, default=0)
    bn.add_argument("--trials", type=int, default=None)
    bn.add_argument("--max-new-tokens", type=int, default=None)
    bn.add_argument("--rollout-tokens", type=int, default=None)
    bn.add_argument("--steer-tokens", type=int, default=32)
    bn.add_argument("--decode-seeds", type=int, default=None)
    bn.add_argument("--refusal-n", type=int, default=None,
                    help="cap harmful and benign safety probes per side "
                         "(default: full suite; intended for smoke runs)")
    bn.add_argument("--methods", default="all",
                    help="'all' or comma list, e.g. unedited,prompt_baseline,autowsp_heuristic")
    bn.add_argument("--synthetic", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="train autowsp methods on the synthetic verifier curriculum "
                         "(default: on for the compress preset, off otherwise)")
    bn.add_argument("--method-budget-s", type=float, default=None,
                    help="per-method wall-clock cap (default: 1800s for compress)")
    bn.add_argument("--time-budget-h", type=float, default=None,
                    help="whole-run deadline in hours")
    bn.add_argument("--device", default=None)
    bn.add_argument("--out", default="runs/bench")

    opt = sub.add_parser("optimize", help="diagnose, search, and patch a model")
    opt.add_argument("--model", default=DEFAULT_MODEL_ID)
    opt.add_argument("--eval", dest="benchmark", default="math500", choices=sorted(BENCHMARKS))
    opt.add_argument("--train", type=int, default=24)
    opt.add_argument("--val", type=int, default=8)
    opt.add_argument("--test", type=int, default=16)
    opt.add_argument("--seed", type=int, default=0)
    opt.add_argument("--max-new-tokens", type=int, default=256)
    opt.add_argument("--rollout-tokens", type=int, default=128)
    opt.add_argument("--trials", type=int, default=20, help="TPE trials per search round")
    opt.add_argument("--extra-trials", type=int, default=10, help="trials per search_more round")
    opt.add_argument("--extra-rounds", type=int, default=1, help="max search_more rounds")
    opt.add_argument(
        "--supervisor",
        default="heuristic",
        help="'heuristic'/'none' (runtime picks) or provider:model — "
        "openai:gpt-4o, anthropic:claude-..., ollama:qwen3:8b, vllm:<model>",
    )
    opt.add_argument("--base-url", default=None, help="override supervisor API base URL")
    opt.add_argument("--device", default=None)
    opt.add_argument("--max-ppl-degradation-pct", type=float, default=5.0)
    opt.add_argument(
        "--allow-refusal-drop",
        action="store_true",
        help="commit even if the refusal-rate side check drops sharply",
    )
    opt.add_argument("--runs-dir", default="runs")
    opt.add_argument("--recipes-dir", default="recipes")
    opt.add_argument(
        "--n2", action="store_true",
        help="experimental: compare SPSA per-column alpha vs scalar TPE "
             "(same eval budget, held-out loop rate)",
    )
    opt.add_argument(
        "--synthetic", type=int, default=0, metavar="N",
        help="train on N synthetic verifier tasks + a small real train "
             "slice (never test); measures transfer in the report",
    )
    opt.add_argument(
        "--dsl", type=int, default=0, metavar="N",
        help="experimental: run N random DSL programs vs the TPE pick "
             "(held-out comparison in the report)",
    )
    opt.add_argument("--report", default="report.json")
    opt.add_argument("--patch", default="patch.wsp", help=".wsp patch output (empty to skip)")
    opt.add_argument("--output", default="patched.safetensors")

    app = sub.add_parser("apply", help="apply a .wsp patch to a model")
    app.add_argument("patch")
    app.add_argument("--model", default=DEFAULT_MODEL_ID)
    app.add_argument("--output", required=True)
    app.add_argument("--device", default=None)
    app.add_argument("--no-sha-check", action="store_true",
                     help="skip the base-model sha256 verification")

    ver = sub.add_parser("verify", help="check a .wsp patch against a model")
    ver.add_argument("patch")
    ver.add_argument("--model", default=None,
                     help="model to check (omit for manifest-only check)")
    ver.add_argument("--device", default=None)

    rev = sub.add_parser("revert", help="revert a .wsp patch from a model")
    rev.add_argument("patch")
    rev.add_argument("--model", default=DEFAULT_MODEL_ID)
    rev.add_argument("--output", required=True)
    rev.add_argument("--device", default=None)
    rev.add_argument("--no-sha-check", action="store_true")

    doc = sub.add_parser("doctor", help="no-LLM health check + recipe suggestion")
    doc.add_argument("--model", default=DEFAULT_MODEL_ID)
    doc.add_argument("--device", default=None)
    doc.add_argument("--max-new-tokens", type=int, default=256)
    doc.add_argument("--rollout-tokens", type=int, default=128)

    cp = sub.add_parser(
        "compile", help="compile a behavioural spec into a certified .wsp patch")
    cp.add_argument("spec", help="path to a spec.yaml")
    cp.add_argument("--out", default=None,
                    help="output dir (default: spec's out_dir)")

    args = p.parse_args(argv)
    try:
        if args.cmd == "quantize":
            return _quantize(args)
        if args.cmd == "eval":
            return _eval_cmd(args)
        if args.cmd == "show-results":
            return _show_results(args)
        if args.cmd == "methods":
            return _methods(args)
        if args.cmd == "serve":
            return _serve(args)
        if args.cmd == "mcp":
            return _mcp(args)
        if args.cmd == "bench":
            return _bench(args)
        if args.cmd == "optimize":
            return _optimize(args)
        if args.cmd == "apply":
            return _apply_cmd(args, sign=1.0)
        if args.cmd == "revert":
            return _apply_cmd(args, sign=-1.0)
        if args.cmd == "verify":
            from .core import patchfile

            patch = patchfile.load_patch(args.patch)
            _print("manifest", patch["manifest"])
            if args.model:
                harness = _load_model(args)
                _print("verify", patchfile.verify_patch(harness, patch))
            return 0
        if args.cmd == "doctor":
            return _doctor(args)
        if args.cmd == "compile":
            return _compile(args)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as e:
        print(f"autowsp: error: {e}", file=sys.stderr)
        return 2
    raise ValueError(f"unknown command {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
