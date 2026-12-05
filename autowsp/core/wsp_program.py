"""Weight-Space Programs — composable quantize/repair/edit blocks.

The compress lane's real subject: an *ordered program* of closed-form,
reversible weight-space operations, interpreted step-by-step against the
live model. Each block leaves behind (a) its weight writes appended to
the program's transactional apply list — reverse-order snapshots restore
the base exactly — and (b) a step record with its cost (bytes at the
deployment footprint) and certificate (cheap drift measurements taken
*after* the step, so a bad step is attributable).

Program format (JSON/YAML-able)::

    {"steps": [
      {"op": "quantize", "scheme": "hqq", "bits": 4, "group_size": 64},
      {"op": "repair", "rank": 16, "trust_radius": 0.1, "mode": "side"},
      {"op": "direction_edit", "program": <dsl program dict>},
      {"op": "merge", "tensor": "mlp.down_proj", "src": 3, "dst": 2,
       "alpha": 0.5},
      {"op": "prune", "tensor": "mlp.down_proj", "layer": 1, "frac": 0.1},
      {"op": "requantize", "scheme": "turboquant", "bits_map": {...},
       "seed": 7},
      {"op": "hazard_edit", "max_sites": 4},
    ]}

Composition rules: ``quantize``/``requantize`` re-pack the model under
the given spec (rotation change = new ``seed``; per-layer bit allocation
= ``bits_map``); ``repair`` and ``direction_edit`` write on top of
whatever state precedes them; every step's certificate is measured while
applied, so guardrails carry through the chain. A program serialises to
``.wsp`` groups (edits) plus a ``program`` manifest section recording
the steps, packed payload and certificates — a single reversible patch
chain.
"""

from __future__ import annotations

import torch

from . import dsl, quant
from . import quant_repair as qr
from . import search as srch

BLOCK_OPS = (
    "quantize",
    "requantize",
    "repair",
    "direction_edit",
    "merge",
    "prune",
    "hazard_edit",
)

PROGRAM_VERSION = 1


def normalize_program(program) -> dict:
    """Accept a steps list or {"steps": [...]}; return canonical dict."""
    if isinstance(program, list):
        program = {"steps": program}
    steps = []
    for s in program.get("steps", []):
        op = s.get("op")
        if op not in BLOCK_OPS:
            raise ValueError(f"unknown program op {op!r}")
        steps.append(dict(s))
    return {"version": PROGRAM_VERSION, "steps": steps}


def program_source(program) -> str:
    """Compact canonical text form for reports/search keys."""
    parts = []
    for s in normalize_program(program)["steps"]:
        kv = ",".join(
            f"{k}={v}" for k, v in s.items() if k != "op"
        )
        parts.append(f"{s['op']}({kv})")
    return " -> ".join(parts)


def _fp16_bytes(delta: torch.Tensor) -> int:
    return delta.numel() * 2


def _apply_quantize(harness, step, ctx) -> dict:
    spec = {
        "scheme": step.get("scheme", "hqq"),
        "group_size": int(step.get("group_size", 64)),
        "seed": int(step.get("seed", 0)),
        "include_embed": bool(step.get("include_embed", False)),
    }
    if "bits_map" in step:
        spec["bits_map"] = step["bits_map"]
    spec["bits"] = step.get("bits", 4)
    applied, packed = quant.quantize_weights(harness, spec)
    if ctx.get("packed") is None:
        ctx["packed"] = {}
    ctx["packed"].update(packed)
    ctx["quant_spec"] = spec
    # First-seen snapshots only — a later requantize must not clobber the
    # fp reference repairs solve against.
    names = [n for n in packed if not n.startswith("_")]
    orig = ctx.setdefault("orig", {})
    for n, (W, o) in zip(names, applied):
        orig.setdefault(n, o.float().cpu())
    foot = quant.model_footprint(harness, ctx["packed"])
    return {
        "applied": applied,
        "cost_bytes": foot["packed_bytes"],
        "detail": {"spec": spec, "footprint": foot},
    }


def _apply_repair(harness, step, ctx) -> dict:
    if ctx.get("packed") is None:
        raise ValueError("repair step needs a preceding quantize step")
    tensors = step.get("tensors") or ("mlp.down_proj", "self_attn.o_proj")
    layers_by_tensor = {
        t: [l for l in range(harness.num_layers)
            if f"{l}.{t}" in ctx["packed"]]
        for t in tensors
    }
    X_by_tensor = ctx.setdefault("calib_inputs", {})
    for t in tensors:
        if t not in X_by_tensor:
            X_by_tensor[t] = qr.capture_module_inputs(
                harness, t,
                [l for l in range(harness.num_layers)
                 if f"{l}.{t}" in ctx["packed"]],
                ctx["calib_prompts"],
            )
    # reference weights: pre-quant snapshots taken by the caller
    repairs = qr.repair_sweep(
        harness, ctx["orig"], ctx["packed"], layers_by_tensor,
        X_by_tensor, rank=int(step.get("rank", 16)),
        trust_radius=step.get("trust_radius", 0.1),
        lam=float(step.get("lam", 1e-3)),
        precomp=ctx.get("repair_precomp"),
        device=ctx.get("repair_device"),
    )
    if not repairs:
        return {"applied": [], "cost_bytes": 0,
                "detail": {"veto": "no repairable tensors"}}
    applied = qr.apply_repairs(
        harness, repairs,
        mode=step.get("mode", "side"),
        quant_spec=ctx.get("quant_spec"),
    )
    # deployment cost is the low-rank factor store (U,S,Vh at fp16),
    # not the dense apply-time expansion
    cost = sum(
        qr.repair_factor_bytes(r) for per in repairs.values()
        for r in per.values()
    )
    ctx.setdefault("repairs", []).append(repairs)
    stats = {
        t: {
            "layers": len(per),
            "mean_resid": round(
                sum(r["residual_ratio"] for r in per.values())
                / len(per), 4,
            ),
        }
        for t, per in repairs.items()
    }
    return {
        "applied": applied,
        "cost_bytes": cost if step.get("mode", "side") == "side" else 0,
        "detail": {"repair_stats": stats,
                   "mode": step.get("mode", "side")},
    }


def _apply_direction_edit(harness, step, ctx) -> dict:
    prog = step["program"]
    groups = dsl.compile_program(
        harness, prog, ctx["directions_fn"], ctx.get("k0_fn")
    )
    applied = dsl.apply_groups(harness, groups)
    cost = sum(
        _fp16_bytes(g["deltas"][l])
        for g in groups for l in g["deltas"]
    )
    ctx.setdefault("edit_groups", []).extend(groups)
    return {
        "applied": applied,
        "cost_bytes": cost,
        "detail": {"n_groups": len(groups), "source": dsl.to_source(prog)},
    }


def _apply_merge(harness, step, ctx) -> dict:
    """W_dst = (1-a) W_dst + a W_src — a layer-merge step."""
    tensor, src, dst = step["tensor"], int(step["src"]), int(step["dst"])
    a = float(step.get("alpha", 0.5))
    Ws = harness.layer_weight(src, tensor)
    Wd = harness.layer_weight(dst, tensor)
    orig = Wd.detach().to("cpu", copy=True)
    with torch.no_grad():
        Wd.copy_(
            ((1 - a) * Wd.detach().float() + a * Ws.detach().float()
             ).to(Wd.dtype)
        )
    return {
        "applied": [(Wd, orig)],
        "cost_bytes": 0,
        "detail": {"tensor": tensor, "src": src, "dst": dst, "alpha": a},
    }


def _apply_prune(harness, step, ctx) -> dict:
    """Zero the smallest-|value| `frac` of one tensor's weights."""
    tensor, layer = step["tensor"], int(step["layer"])
    frac = float(step.get("frac", 0.1))
    W = harness.layer_weight(layer, tensor)
    orig = W.detach().to("cpu", copy=True)
    flat = W.detach().float().abs().reshape(-1)
    k = max(1, int(frac * flat.numel()))
    thresh = flat.kthvalue(k).values
    with torch.no_grad():
        W.copy_((W.detach().float() * (W.detach().float().abs() > thresh)
                 ).to(W.dtype))
    return {
        "applied": [(W, orig)],
        "cost_bytes": -int(k * 2),
        "detail": {"tensor": tensor, "layer": layer, "frac": frac,
                   "n_zeroed": k},
    }


def _apply_hazard(harness, step, ctx) -> dict:
    """Delegate to the real hazard pipeline with bounded effort.

    Reuses ``bench.hazard.AutowspHazard.prepare`` on a sub-context — no
    reimplementation. Needs train sequences; otherwise records a veto
    step (the program continues; the certificate marks it a no-op).
    """
    from ..bench import hazard as bh
    from ..bench import methods as bm

    sub = bm.MethodContext(
        harness=harness,
        model_id=ctx.get("model_id", ""),
        benchmark=ctx.get("benchmark", ""),
        train=ctx.get("train", []),
        val=ctx.get("val", []),
        seed=int(ctx.get("seed", 0)),
        trials=1,
        storage_dir=ctx.get("storage_dir", "runs"),
        max_new_tokens=int(ctx.get("max_new_tokens", 128)),
        rollout_tokens=int(ctx.get("rollout_tokens", 64)),
        ngram=int(ctx.get("ngram", 8)),
        ppl_texts=ctx.get("ppl_texts"),
        neutral_texts=ctx.get("neutral_texts", []),
        synthetic=False,
        steer_tokens=16,
        directions=ctx.get("directions"),
        sequences=ctx.get("sequences", []),
    )
    sub._phase = "prepare"
    adapter = bh.AutowspHazard(
        mus=tuple(step.get("mus", (1.0,))),
        scales=tuple(step.get("scales", (1.0,))),
        max_sites=int(step.get("max_sites", 4)),
        top_k=int(step.get("top_k", 4)),
        horizon=int(step.get("horizon", 8)),
        n_layers=int(step.get("n_layers", 2)),
        include_wot=bool(step.get("include_wot", False)),
    )
    handle = adapter.prepare(sub)
    if handle.kind == "error":
        raise ValueError(handle.meta.get("error", "hazard edit failed"))
    if handle.kind != "weights" or (handle.meta or {}).get("veto"):
        return {"applied": [], "cost_bytes": 0,
                "detail": {"veto": (handle.meta or {}).get(
                    "veto", "no hazard edit produced")}}
    applied = handle.apply()
    ctx.setdefault("edit_groups", []).extend(
        (handle.artifacts or {}).get("groups", [])
    )
    return {"applied": applied, "cost_bytes": 0,
            "detail": {"hazard_meta_keys": sorted(handle.meta)}}


_STEP_FN = {
    "quantize": _apply_quantize,
    "requantize": _apply_quantize,  # same op; params pick new spec
    "repair": _apply_repair,
    "direction_edit": _apply_direction_edit,
    "merge": _apply_merge,
    "prune": _apply_prune,
    "hazard_edit": _apply_hazard,
}


def apply_program(
    harness,
    program,
    ctx: dict,
    cert_fn=None,
) -> tuple[list, dict]:
    """Interpret a program; returns (applied, record).

    ``ctx`` keys: ``calib_prompts`` (repair calibration), ``orig``
    (pre-quant weight snapshots), ``directions_fn``/``k0_fn`` (edit ops),
    ``train``/``val``/``sequences``/``directions`` (hazard op),
    ``model_id``/``benchmark``/``seed``/``storage_dir``.

    ``cert_fn(harness) -> dict`` is called after every step (weights
    applied) to build that step's certificate — cheap forward-only
    metrics (KL/PPL) recommended. On any exception, everything already
    applied is rolled back before re-raising.
    """
    program = normalize_program(program)
    applied: list = []
    record = {
        "version": program["version"],
        "source": program_source(program),
        "steps": [],
        "total_cost_bytes": 0,
    }
    try:
        for i, s in enumerate(program["steps"]):
            res = _STEP_FN[s["op"]](harness, s, ctx)
            applied += res["applied"]
            cert = cert_fn(harness) if cert_fn else {}
            record["steps"].append({
                "i": i,
                "op": s["op"],
                "params": {k: v for k, v in s.items() if k != "op"},
                "cost_bytes": res["cost_bytes"],
                "certificate": cert,
                "detail": res["detail"],
            })
            record["total_cost_bytes"] += res["cost_bytes"]
    except Exception:
        srch.revert(applied)
        raise
    # Final deployment footprint: last packed model + side bytes added by
    # every non-(re)quantize step (fp16 side patches, edit payloads...).
    if ctx.get("packed"):
        side = sum(
            s["cost_bytes"] for s in record["steps"]
            if s["op"] not in ("quantize", "requantize")
        )
        record["footprint"] = quant.model_footprint(
            harness, ctx["packed"], extra_bytes=side
        )
    else:
        record["footprint"] = None
    return applied, record


# --- program search -----------------------------------------------------------

import random

PROGRAM_SPACE = {
    "schemes": ("hqq", "turboquant", "affine"),
    "bits": (2, 3, 4),
    "group_sizes": (64, 128),
    "rot_seeds": (0, 1, 2, 7),
    "repair_p": 0.8,
    "repair_ranks": (8, 16, 32),
    "repair_trusts": (0.05, 0.1, 0.25),
    "repair_modes": ("side", "requant"),
    "edit_p": 0.4,
    "merge_p": 0.15,
    "alloc_p": 0.3,
}


def sample_program(rng: random.Random, space: dict | None = None) -> dict:
    """One random weight-space program: quantize? + repair? + extras."""
    space = space or PROGRAM_SPACE
    steps = []
    # base quantization step (required for the compress lane)
    spec = {
        "op": "quantize",
        "scheme": rng.choice(space["schemes"]),
        "group_size": rng.choice(space["group_sizes"]),
        "seed": rng.choice(space["rot_seeds"]),
    }
    if rng.random() < space["alloc_p"]:
        spec["bits_map"] = {
            "attn": rng.choice(space["bits"]),
            "mlp": rng.choice(space["bits"]),
        }
    else:
        spec["bits"] = rng.choice(space["bits"])
    steps.append(spec)
    if rng.random() < space["repair_p"]:
        steps.append({
            "op": "repair",
            "rank": rng.choice(space["repair_ranks"]),
            "trust_radius": rng.choice(space["repair_trusts"]),
            "mode": rng.choice(space["repair_modes"]),
        })
    if rng.random() < space["edit_p"]:
        steps.append({
            "op": "direction_edit",
            "program": dsl.sample_program(rng),
        })
    if rng.random() < space["merge_p"]:
        steps.append({
            "op": "merge",
            "tensor": "mlp.down_proj",
            "src": rng.randint(0, 23),
            "dst": rng.randint(0, 23),
            "alpha": round(rng.uniform(0.2, 0.8), 2),
        })
    return {"steps": steps}


def search_programs(
    harness,
    ctx: dict,
    score_fn,
    n_programs: int,
    kl_fn=None,
    cert_fn=None,
    seed: int = 0,
    space: dict | None = None,
) -> dict:
    """Sample programs; score on the caller's objective; Pareto on
    (objective, kl) — the same convention ``dsl_search`` uses.

    ``score_fn(harness) -> {"objective": float, ...}`` is evaluated with
    the whole program applied; ``kl_fn`` measures drift to the fp base.
    Each trial records the program, its packed footprint (bits-per-weight
    at matched compression is the ranking dimension), and the per-step
    certificates.
    """
    rng = random.Random(seed)
    trials = []
    for i in range(n_programs):
        prog = sample_program(rng, space)
        # fresh quant-state per trial; fp reference snapshots + captured
        # calibration inputs (taken on the fp model by the caller) stay
        # shared and immutable across trials.
        trial_ctx = {**ctx, "packed": None}
        try:
            applied, record = apply_program(
                harness, prog, trial_ctx, cert_fn=cert_fn
            )
        except Exception as e:
            trials.append({
                "program": prog, "source": program_source(prog),
                "error": f"{type(e).__name__}: {e}",
            })
            continue
        try:
            score = score_fn(harness)
            kl = kl_fn(harness) if kl_fn else 0.0
            foot = record.get("footprint") or quant.model_footprint(
                harness, trial_ctx.get("packed") or {})
        finally:
            srch.revert(applied)
        obj = score.get("objective", score.get("fail_rate", 0.0))
        trials.append({
            "program": prog,
            "source": record["source"],
            "objective": float(obj),
            "kl": float(kl),
            "footprint": foot,
            "bits_per_weight": foot.get("bits_per_weight"),
            "steps": [
                {"op": s["op"], "params": s["params"],
                 "certificate": s["certificate"]}
                for s in record["steps"]
            ],
            "score": {
                k: v for k, v in score.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            },
        })
    valid = [t for t in trials if "objective" in t]
    pareto = sorted(
        [
            t for t in valid
            if not any(
                dsl._dominated(
                    (t["objective"], t["kl"]), (o["objective"], o["kl"])
                )
                for o in valid if o is not t
            )
        ],
        key=lambda t: (t["objective"], t["kl"]),
    )
    return {
        "trials": trials,
        "pareto": pareto,
        "best": pareto[0] if pareto else None,
        "n_valid": len(valid),
    }
