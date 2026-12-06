"""Command line interface for the codeforge MVP."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .agents import detect_agent
from .distill import distill, evaluate_specs
from .score import compare_before_after, pass1_table
from .specs import load_specs, split_specs, training_specs
from .student import HFStudent
from .taskpack import (
    edit_taskpack,
    evaluate_taskpack,
    report_taskpack,
    taskpack_run_status,
    validate_taskpack,
)


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def cmd_list_specs(_args):
    for s in load_specs():
        print(f"{s.id}\t{s.split}\t{s.kind}\t{s.name}")
    return 0


def cmd_collect_frontier(args):
    agent = detect_agent(args.agent, allow_frontier=args.allow_frontier,
                         max_calls=args.max_calls)
    n = hits = 0
    for spec in load_specs(args.split):
        try:
            agent.solve(spec); n += 1
        except Exception as e:
            print(f"{spec.id}: {e}")
    print(f"agent={agent.name} attempted={n} calls={getattr(agent,'calls',0)} cache_hits={getattr(agent,'cache_hits',0)}")
    return 0


def _student(args):
    return HFStudent(args.student, max_new_tokens=args.max_new_tokens)


def cmd_eval(args):
    specs = load_specs(args.split)
    student = _student(args)
    rows = evaluate_specs(student, specs, n=args.n, temperature=args.temperature)
    out = {"split": args.split, "student": args.student,
           "metrics": pass1_table(rows), "rows": rows}
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    _write_json(outdir / "eval.json", out)
    print(json.dumps(out["metrics"], indent=2))
    return 0


def cmd_run(args):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(args.out or f"runs/codeforge/{stamp}")
    outdir.mkdir(parents=True, exist_ok=True)
    train, val = training_specs()
    agent = detect_agent(args.agent, allow_frontier=args.allow_frontier,
                         max_calls=args.max_calls)
    student = _student(args)
    baseline_val_rows = evaluate_specs(student, val, n=1, seed=700)
    baseline_val = pass1_table(baseline_val_rows)
    test = load_specs("test")
    dres = distill(
        student, agent, train, val, rounds=args.rounds,
        samples_per_spec=args.samples, max_steps=args.max_steps,
        rank=args.rank, out_dir=outdir)
    distilled_val_rows = evaluate_specs(student, val, n=1, seed=900)
    distilled_val = pass1_table(distilled_val_rows)
    # The test split opens only after validation selection has closed.  The
    # base weights are frozen throughout (training touches only hook
    # factors), so removing those hooks restores the pristine student
    # exactly for the paired baseline measurement.
    editor = dres.pop("_editor")
    distilled_test_rows = evaluate_specs(student, test, n=1, seed=1100)
    editor.close()
    baseline_test_rows = evaluate_specs(student, test, n=1, seed=1100)
    result = {
        "student": args.student, "agent": agent.name,
        "agent_calls": getattr(agent, "calls", 0),
        "agent_cache_hits": getattr(agent, "cache_hits", 0),
        "baseline": {"val": baseline_val, "val_rows": baseline_val_rows,
                     "test": pass1_table(baseline_test_rows),
                     "test_rows": baseline_test_rows},
        "distilled": {"val": distilled_val, "val_rows": distilled_val_rows,
                      "test": pass1_table(distilled_test_rows),
                      "test_rows": distilled_test_rows},
        "paired_test": compare_before_after(
            [r["passed"] for r in baseline_test_rows],
            [r["passed"] for r in distilled_test_rows]),
        "distill": dres,
        "caveats": [
            "small held-out suite: confidence intervals are wide",
            "similarity-to-reference is secondary and not a success criterion",
            "this MVP does not make a small model frontier-class",
        ],
    }
    _write_json(outdir / "results.json", result)
    write_report(result, outdir / "report.md")
    print(f"wrote {outdir / 'results.json'} and {outdir / 'report.md'}")
    return 0


def write_report(result, path):
    def row(label, r):
        m = r["test"]
        return (f"| {label} | {m['pass@1']:.3f} | {m['passed']}/{m['n']} | "
                f"[{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] |")
    lines = [
        "# codeforge report", "",
        "| model | held-out pass@1 | passed | 95% CI |", "|---|---:|---:|---|",
        row("baseline", result["baseline"]),
        row("distilled", result["distilled"]), "",
        f"Paired test: gained {result['paired_test']['gained']}, lost {result['paired_test']['lost']}, McNemar p={result['paired_test']['mcnemar_p']:.3f}.",
        f"Agent: {result['agent']} (calls={result['agent_calls']}, cache hits={result['agent_cache_hits']}).",
        f"Edit manifest: `{json.dumps(result['distill']['edit_manifest'], sort_keys=True)}`",
        "", "## Caveats",
        *[f"- {x}" for x in result["caveats"]], ""]
    Path(path).write_text("\n".join(lines))


def cmd_report(args):
    result = json.loads((Path(args.run_dir) / "results.json").read_text())
    write_report(result, Path(args.run_dir) / "report.md")
    print((Path(args.run_dir) / "report.md").read_text())
    return 0


def cmd_taskpack_validate(args):
    print(json.dumps(validate_taskpack(args.path), indent=2, sort_keys=True))
    return 0


def cmd_taskpack_evaluate(args):
    out = evaluate_taskpack(
        args.path, args.model, split=args.split, samples=args.samples)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def cmd_taskpack_edit(args):
    out = edit_taskpack(
        args.path, args.model, rounds=args.rounds, samples=args.samples,
        max_steps=args.max_steps)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def cmd_taskpack_status(args):
    print(json.dumps(taskpack_run_status(args.run_id), indent=2, sort_keys=True))
    return 0


def cmd_taskpack_report(args):
    out = report_taskpack(args.run_id)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="autowsp.codeforge")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("list-specs"); p.set_defaults(fn=cmd_list_specs)
    for name, fn in (("collect-frontier", cmd_collect_frontier),):
        p = sub.add_parser(name); p.set_defaults(fn=fn)
        p.add_argument("--agent", default="auto")
        p.add_argument("--allow-frontier", action="store_true")
        p.add_argument("--max-calls", type=int, default=8)
        p.add_argument("--split", default="train")
    p = sub.add_parser("eval"); p.set_defaults(fn=cmd_eval)
    p.add_argument("--student", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--split", default="val")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--out", default="runs/codeforge/eval")
    p = sub.add_parser("run"); p.set_defaults(fn=cmd_run)
    p.add_argument("--student", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--agent", default="auto")
    p.add_argument("--allow-frontier", action="store_true")
    p.add_argument("--max-calls", type=int, default=8)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=24)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--out", default=None)
    p = sub.add_parser("report"); p.set_defaults(fn=cmd_report)
    p.add_argument("run_dir")
    p = sub.add_parser("taskpack-validate"); p.set_defaults(fn=cmd_taskpack_validate)
    p.add_argument("path")
    p = sub.add_parser("taskpack-evaluate"); p.set_defaults(fn=cmd_taskpack_evaluate)
    p.add_argument("path")
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--split", default="val")
    p.add_argument("--samples", type=int, default=1)
    p = sub.add_parser("taskpack-edit"); p.set_defaults(fn=cmd_taskpack_edit)
    p.add_argument("path")
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=24)
    p = sub.add_parser("taskpack-status"); p.set_defaults(fn=cmd_taskpack_status)
    p.add_argument("run_id")
    p = sub.add_parser("taskpack-report"); p.set_defaults(fn=cmd_taskpack_report)
    p.add_argument("run_id")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)
