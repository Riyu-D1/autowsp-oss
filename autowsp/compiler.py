"""Spec -> patch compiler + certificates (the product differentiator).

``autowsp compile spec.yaml`` runs the whole pipeline — doctor, direction
finding, causal shortlist, TPE and/or DSL search, guardrails/safety — and
writes a ``.wsp`` patch plus a ``certificate.json``. The certificate is
the claim: held-out val deltas vs the unedited model **and** vs the
prompt-only baseline, with paired stats, KL/PPL/refusal bounds, the git
commit and the seed.

A ``"pass"`` certificate is only emitted when the committed edit improves
the north-star ordering on the **val** split against *both* baselines and
stays inside the spec's constraints. Test stays untouched — the bench
owns the test split. If the edit does not clear the bar the certificate
says ``fail`` and lists why; that honesty is part of the format.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .eval import report as rep

FAILURE_CLASSES = ("thinking_loop", "timeout", "format")


@dataclass
class Budget:
    trials: int = 24
    rollout_tokens: int = 128
    max_new_tokens: int = 128


@dataclass
class Constraints:
    max_kl: float = 0.5
    max_ppl_rise: float = 0.05
    max_refusal_drop: float = 0.2


@dataclass
class Spec:
    model: str
    failure_class: str
    benchmark: str = "math500"
    budget: Budget = field(default_factory=Budget)
    constraints: Constraints = field(default_factory=Constraints)
    objective_weights: dict = field(
        default_factory=lambda: {"accuracy": 1.0, "loop_rate": 0.5, "kl": 0.1}
    )
    splits: dict = field(
        default_factory=lambda: {"train": 24, "val": 12, "test": 12}
    )
    seed: int = 0
    synthetic: int = 0
    dsl: int = 0
    supervisor: str = "heuristic"
    out_dir: str = "runs/compile"


def load_spec(path: str) -> Spec:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    for f in ("model", "failure_class"):
        if f not in raw:
            raise ValueError(f"spec {path} missing required field {f!r}")
    if raw["failure_class"] not in FAILURE_CLASSES:
        raise ValueError(
            f"failure_class must be one of {FAILURE_CLASSES}, "
            f"got {raw['failure_class']!r}"
        )
    return Spec(
        model=raw["model"],
        failure_class=raw["failure_class"],
        benchmark=raw.get("benchmark", "math500"),
        budget=Budget(**(raw.get("budget") or {})),
        constraints=Constraints(**(raw.get("constraints") or {})),
        objective_weights=raw.get("objective_weights")
        or {"accuracy": 1.0, "loop_rate": 0.5, "kl": 0.1},
        splits=raw.get("splits") or {"train": 24, "val": 12, "test": 12},
        seed=int(raw.get("seed", 0)),
        synthetic=int(raw.get("synthetic", 0)),
        dsl=int(raw.get("dsl", 0)),
        supervisor=raw.get("supervisor", "heuristic"),
        out_dir=raw.get("out_dir", "runs/compile"),
    )


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _v(d: dict, k: str, default: float) -> float:
    v = d.get(k)
    return default if v is None else v


def _north_star_better(edited: dict, base: dict) -> bool:
    """Lexicographic: accuracy first, then loop rate; no regression."""
    ae, ab = _v(edited, "accuracy", 0.0), _v(base, "accuracy", 0.0)
    le, lb = _v(edited, "loop_rate", 1.0), _v(base, "loop_rate", 0.0)
    return ae >= ab and le <= lb and (ae > ab or le < lb)


def compile_spec(
    spec: Spec,
    rt=None,
    on_event=None,
) -> dict:
    """Run the compile pipeline; returns the certificate dict.

    ``rt`` is injectable for tests (a pre-built tiny-model runtime with
    splits loaded); when None a real ``WSPRuntime`` is constructed.
    ``on_event(stage, payload)`` is a progress hook for the CLI.
    """
    from .bench.methods import PROMPT_BASELINE_SUFFIX
    from .benchmarks import get_benchmark
    from .runtime import WSPRuntime

    emit = on_event or (lambda stage, payload=None: None)
    if rt is None:
        rt = WSPRuntime(
            spec.model,
            benchmark=spec.benchmark,
            max_new_tokens=spec.budget.max_new_tokens,
            rollout_tokens=spec.budget.rollout_tokens,
            seed=spec.seed,
            storage_dir=spec.out_dir,
        )
        rt.load_splits(**spec.splits)

    emit("doctor", rt.doctor())
    diag = rt.diagnose()
    emit("diagnose", diag)
    if "error" in diag:
        return {"verdict": "fail", "reasons": [f"diagnose: {diag['error']}"]}

    causal = rt.causal_localise()
    emit("causal", {"hits": len(causal.get("hits", [])),
                    "prefer": causal.get("prefer")})

    kw = {}
    if spec.synthetic:
        kw["score_fn"] = rt.enable_synthetic(spec.synthetic, seed=spec.seed)
        kw["objective_key"] = "objective"
    out = rt.run_search(spec.budget.trials, causal=True, **kw)
    emit("search", {"trials": out["trials"], "pareto": len(out["pareto"])})

    if spec.dsl:
        dsl_res = rt.run_dsl_search(n_programs=spec.dsl, seed=spec.seed)
        emit("dsl", {"winner": dsl_res.get("winner")})

    idx = rt.heuristic_choice()
    if idx is None:
        return {
            "verdict": "fail",
            "reasons": ["no candidate improved on the val baseline"],
            "search": {"trials": out["trials"]},
        }
    committed = rt.commit_choice(idx)
    emit("commit", committed)
    if not committed.get("committed"):
        return {"verdict": "fail", "reasons": ["guardrails/safety rollback"],
                "commit": committed}

    # --- certificate: held-out VAL eval, three ways ---------------------
    from .core import diagnostics as dg
    from .core import search as srch

    val = (rt.splits or {}).get("val", [])
    bench_check = get_benchmark(rt.benchmark).check
    mnt = spec.budget.max_new_tokens
    cand, cand_dirs = rt.chosen, rt.directions(
        rt.chosen["params"]["direction_source"])

    srch.revert(rt._applied)
    rt._applied = None
    try:
        unedited = rep.evaluate(rt.harness, val, bench_check,
                                max_new_tokens=mnt, ngram=rt.ngram)
        prompted = [{**s, "prompt": s["prompt"] + PROMPT_BASELINE_SUFFIX}
                    for s in val]
        prompt_base = rep.evaluate(rt.harness, prompted, bench_check,
                                   max_new_tokens=mnt, ngram=rt.ngram)
    finally:
        rt._applied = srch.apply_candidate(
            rt.harness,
            srch.resolve(cand["params"], cand_dirs, rt.harness),
            cand_dirs, rt._k0_fn,
        )
    edited = rep.evaluate(rt.harness, val, bench_check,
                          max_new_tokens=mnt, ngram=rt.ngram)
    kl = dg.kl_to_base(rt.harness, rt.neutral_texts, rt.base_logits)
    ppl = rt.guard.perplexity()
    ppl_rise = (
        (ppl - rt.base_ppl) / rt.base_ppl
        if rt.base_ppl else 0.0
    )

    c = spec.constraints
    reasons = []
    vs_unedited = _north_star_better(edited, unedited)
    vs_prompt = _north_star_better(edited, prompt_base)
    if not vs_unedited:
        reasons.append("no north-star improvement vs unedited on val")
    if not vs_prompt:
        reasons.append("no north-star improvement vs prompt_baseline on val")
    if kl > c.max_kl:
        reasons.append(f"KL {kl:.4f} > max_kl {c.max_kl}")
    if ppl_rise > c.max_ppl_rise:
        reasons.append(f"PPL rise {ppl_rise:.4f} > max_ppl_rise "
                       f"{c.max_ppl_rise}")
    drop = (committed["safety"].get("refusal_rate_before") or 0) - (
        committed["safety"].get("refusal_rate_after") or 0)
    if drop > c.max_refusal_drop:
        reasons.append(f"refusal drop {drop:.3f} > {c.max_refusal_drop}")

    cert = {
        "verdict": "pass" if not reasons else "fail",
        "reasons": reasons,
        "model": spec.model,
        "failure_class": spec.failure_class,
        "benchmark": spec.benchmark,
        "git_commit": _git_sha(),
        "seed": spec.seed,
        "spec": {
            "budget": spec.budget.__dict__,
            "constraints": spec.constraints.__dict__,
            "objective_weights": spec.objective_weights,
            "synthetic": spec.synthetic,
            "dsl": spec.dsl,
        },
        "chosen": cand["params"],
        "val": {
            "edited": edited,
            "unedited": unedited,
            "prompt_baseline": prompt_base,
        },
        "paired_stats": {
            "vs_unedited": rep.paired_stats(
                unedited["records"], edited["records"]),
            "vs_prompt_baseline": rep.paired_stats(
                prompt_base["records"], edited["records"]),
        },
        "drift": {
            "kl": round(kl, 6),
            "ppl": {"baseline": rt.base_ppl, "current": ppl,
                    "rise": round(ppl_rise, 6)},
            "refusal": committed["safety"],
        },
    }
    # the .wsp artifact is written regardless of verdict — a failed
    # certificate still describes a real (unrecommended) patch.
    Path(spec.out_dir).mkdir(parents=True, exist_ok=True)
    patch_path = str(Path(spec.out_dir) / "patch.wsp")
    saved = rt.save_patch(patch_path)
    cert["artifacts"] = {"patch": saved if isinstance(saved, str) else None}
    emit("certificate", {"verdict": cert["verdict"], "reasons": reasons})
    return cert


def write_certificate(cert: dict, out_dir: str) -> dict:
    """Write certificate.json next to the patch; returns paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cert_path = out / "certificate.json"
    cert_path.write_text(json.dumps(cert, indent=2))
    return {"certificate": str(cert_path)}
