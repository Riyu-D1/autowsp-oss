"""Patch DSL + multi-op program search (research note N1).

A tiny grammar over the existing closed-form surgery, covering the WSP
edit family as points in one composable space::

    select(layers=<spec>, tensor=<name>)   choose target layers + weight
    rank(k)                                top-k columns by the rank score
    project(u=<source>, alpha=<a>)         W[:,j] -= a * u_hat u_hat^T W[:,j]
    damp(beta=<b>)                         W[:,j] *= b
    null_protect                           project edits onto the K0 null space
    stack(p1 ;; p2)                        compose independent pipelines

A pipeline is at most 3 ops (``select`` + up to 2 more); ``null_protect``
is a pipeline modifier — wherever it appears it protects every edit in
that pipeline. ``stack`` composes pipelines without counting their ops
toward the parent's length.

Programs interpret lazily into per-tensor *edit groups* (the same shape
``.wsp`` stores), so a program serialises into a multi-group patch stack.
Search samples short programs and scores them with the same proxy
objective as scalar TPE — alongside it, not instead of it.

Text form (``parse``/``to_source``)::

    select(layers=0.6/0.2, tensor=mlp.down_proj) | rank(k=32) | project(u=pca, alpha=1.2)
    stack(select(layers=8-10, tensor=mlp.down_proj) | damp(beta=0.8) ;;
          select(layers=2, tensor=self_attn.o_proj) | project(u=diff_of_means, alpha=1.0) | null_protect)
"""

from __future__ import annotations

import random
import re

import torch

from . import diagnostics as dg
from . import search as srch
from . import surgery
from .harness import TENSOR_INPUT_KIND

OPS = ("select", "rank", "project", "damp", "null_protect", "stack")
MAX_PIPELINE_OPS = 3

DSL_SPACE = {
    "tensors": list(TENSOR_INPUT_KIND),
    "sources": list(srch.DIRECTION_SOURCES),
    "k": (16, 256),
    "alpha": (0.5, 1.5),
    "beta": (0.5, 1.5),
    "layer_center": (0.0, 1.0),
    "layer_width": (0.05, 0.4),
    "stack_p": 0.25,
    "protect_p": 0.25,
}


# --- constructors ---------------------------------------------------------------


def select(layers, tensor: str) -> dict:
    return {"op": "select", "layers": layers, "tensor": tensor}


def rank(k: int) -> dict:
    return {"op": "rank", "k": int(k)}


def project(u: str = "diff_of_means", alpha: float = 1.0) -> dict:
    return {"op": "project", "u": u, "alpha": float(alpha)}


def damp(beta: float) -> dict:
    return {"op": "damp", "beta": float(beta)}


def null_protect() -> dict:
    return {"op": "null_protect"}


def stack(*programs: dict) -> dict:
    return {"op": "stack", "programs": list(programs)}


def program(*ops: dict) -> dict:
    return {"ops": list(ops)}


# --- text form -------------------------------------------------------------------


def _split_top(s: str, sep: str) -> list[str]:
    """Split on ``sep`` at depth 0 of () and []."""
    parts, cur, depth, i = [], "", 0, 0
    while i < len(s):
        if depth == 0 and s.startswith(sep, i):
            parts.append(cur)
            cur, i = "", i + len(sep)
            continue
        depth += s[i] in "(["
        depth -= s[i] in ")]"
        cur += s[i]
        i += 1
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def _parse_layers(v: str):
    v = v.strip()
    if v.startswith("[") and v.endswith("]"):
        return {"list": [int(x) for x in v[1:-1].split(",") if x.strip()]}
    if "/" in v:
        c, w = v.split("/", 1)
        return {"center": float(c), "width": float(w)}
    if "-" in v:
        lo, hi = v.split("-", 1)
        return {"range": [int(lo), int(hi)]}
    return {"list": [int(v)]}


def _layers_source(spec) -> str:
    if "list" in spec:
        return "[" + ",".join(str(x) for x in spec["list"]) + "]"
    if "range" in spec:
        return f"{spec['range'][0]}-{spec['range'][1]}"
    return f"{spec['center']}/{spec['width']}"


def _parse_op(text: str) -> dict:
    t = text.strip()
    if t == "null_protect":
        return null_protect()
    m = re.match(r"^(\w+)\((.*)\)$", t, re.DOTALL)
    if not m:
        raise ValueError(f"cannot parse op {t!r}")
    name, argstr = m.groups()
    kw = {}
    for part in _split_top(argstr, ","):
        k, _, v = part.partition("=")
        kw[k.strip()] = v.strip()
    if name == "select":
        return select(_parse_layers(kw["layers"]), kw["tensor"])
    if name == "rank":
        return rank(int(kw["k"]))
    if name == "project":
        return project(kw.get("u", "diff_of_means"), float(kw.get("alpha", 1.0)))
    if name == "damp":
        return damp(float(kw["beta"]))
    raise ValueError(f"unknown op {name!r}")


def parse(text: str) -> dict:
    """Parse the pipe syntax into a program dict."""
    t = text.strip()
    if t.startswith("stack(") and t.endswith(")"):
        inner = t[len("stack(") : -1]
        return stack(*[parse(p) for p in _split_top(inner, ";;")])
    return program(*[_parse_op(p) for p in _split_top(t, "|")])


def _op_source(op: dict) -> str:
    k = op["op"]
    if k == "select":
        return f"select(layers={_layers_source(op['layers'])}, tensor={op['tensor']})"
    if k == "rank":
        return f"rank(k={op['k']})"
    if k == "project":
        return f"project(u={op['u']}, alpha={op['alpha']})"
    if k == "damp":
        return f"damp(beta={op['beta']})"
    if k == "null_protect":
        return "null_protect"
    raise ValueError(f"unknown op {k!r}")


def to_source(prog: dict) -> str:
    """Serialise a program dict back to the pipe syntax."""
    if prog.get("op") == "stack":
        inner = " ;; ".join(to_source(p) for p in prog["programs"])
        return f"stack({inner})"
    return " | ".join(_op_source(o) for o in prog["ops"])


def program_length(prog: dict) -> int:
    """Op count of a pipeline (stack children count separately)."""
    if prog.get("op") == "stack":
        return 1
    return len(prog["ops"])


# --- interpretation ----------------------------------------------------------------


def _resolve_layers(spec, num_layers: int) -> list[int]:
    if "list" in spec:
        return [l for l in spec["list"] if 0 <= l < num_layers]
    if "range" in spec:
        lo, hi = spec["range"]
        return list(range(max(0, lo), min(hi, num_layers - 1) + 1))
    return srch.layers_for(
        {"layer_center": spec["center"], "layer_width": spec["width"]},
        num_layers,
    )


def _edit_group(harness, sel: dict, op: dict, dirs: dict, k0_fn, protect: bool) -> dict:
    """Materialise one edit op over the current selection -> a patch group."""
    tensor = sel["tensor"]
    layers = [l for l in sel["layers"] if l < harness.num_layers]
    if not tensor or not layers:
        raise ValueError("edit op with no selected layers")
    deltas, directions, alphas, columns = {}, {}, {}, {}
    for l in layers:
        W = harness.layer_weight(l, tensor)
        u = dirs["u"].get("residual", {}).get(l)
        if u is None:
            continue
        cols = sel["columns"].get(l) or list(range(W.shape[1]))
        idx = torch.as_tensor(cols, dtype=torch.long, device=W.device)
        # wide-precision delta (fp32 floor, fp64 preserved) — apply_groups
        # casts to W.dtype at the write boundary
        dt = surgery.math_dtype(W)
        delta = torch.zeros_like(W, dtype=dt)
        if op["op"] == "project":
            uf = surgery.align_operand(W, u, dt)
            u_hat = uf / (uf.norm() + 1e-12)
            delta[:, idx] = (
                -op["alpha"] * torch.outer(u_hat, u_hat @ W[:, idx].to(dt))
            )
        else:  # damp
            delta[:, idx] = (op["beta"] - 1.0) * W[:, idx].to(dt)
        if protect and k0_fn is not None:
            P = k0_fn(tensor, l)
            if P is not None:
                delta = delta @ surgery.align_operand(delta, P)
        deltas[l] = delta[:, idx].detach().cpu().T  # [K, d_out]
        directions[l] = u.to(dt).detach().cpu()
        alphas[l] = op.get("alpha", op.get("beta", 1.0))
        columns[l] = cols
    if not deltas:
        raise ValueError("edit op produced no layers")
    return {
        "op": op["op"],
        "tensor": tensor,
        "layers": sorted(deltas),
        "columns": columns,
        "deltas": deltas,
        "directions": directions,
        "alphas": alphas,
        "params": {"op": dict(op), "null_protect": protect},
    }


def compile_program(harness, prog: dict, directions_fn, k0_fn=None) -> list[dict]:
    """Program -> ordered list of patch groups (not applied).

    ``directions_fn(source)`` resolves direction sets lazily (the runtime's
    cached ``directions``); each edit op uses its own ``u`` source, and
    ``rank`` uses the pipeline's first ``project`` source (or
    ``diff_of_means``).
    """
    if prog.get("op") == "stack":
        groups = []
        for p in prog["programs"]:
            groups += compile_program(harness, p, directions_fn, k0_fn)
        return groups
    ops = prog.get("ops", [])
    if len(ops) > MAX_PIPELINE_OPS:
        raise ValueError(f"pipeline too long: {len(ops)} > {MAX_PIPELINE_OPS} ops")
    src = next(
        (o.get("u") for o in ops if o["op"] == "project"), "diff_of_means"
    )
    rank_dirs = directions_fn(src)
    protect = any(o["op"] == "null_protect" for o in ops)
    sel = {"tensor": None, "layers": [], "columns": {}}
    groups = []
    for op in ops:
        kind = op["op"]
        if kind == "select":
            sel = {
                "tensor": op["tensor"],
                "layers": _resolve_layers(op["layers"], harness.num_layers),
                "columns": {},
            }
        elif kind == "rank":
            if not sel["tensor"]:
                raise ValueError("rank before select")
            for l in sel["layers"]:
                cols = srch.columns_for(
                    harness, rank_dirs, sel["tensor"], l, "output_proj",
                    int(op["k"]),
                )
                if cols:
                    sel["columns"][l] = cols
        elif kind in ("project", "damp"):
            dirs = directions_fn(op.get("u", src))
            groups.append(
                _edit_group(harness, sel, op, dirs, k0_fn, protect)
            )
        elif kind == "null_protect":
            continue
        else:
            raise ValueError(f"unknown op {kind!r}")
    if not groups:
        raise ValueError("program produced no edits")
    return groups


def apply_groups(harness, groups: list[dict]) -> list:
    """Apply compiled groups in order; return (weight, orig) pairs.

    Revert by replaying the list *backwards* — stacked groups may touch
    the same weight, and only a reverse-order restore is then exact.
    Transactional: an exception mid-apply restores everything already
    written (reverse order) before propagating.
    """
    applied = []
    try:
        with torch.no_grad():
            for g in groups:
                for l in g["layers"]:
                    W = harness.layer_weight(l, g["tensor"])
                    # host-side snapshot: an applied pair held on the
                    # weight's device is VRAM until revert (v10 OOM class)
                    orig = W.detach().to("cpu", copy=True)
                    idx = torch.as_tensor(
                        g["columns"][l], dtype=torch.long, device=W.device
                    )
                    W[:, idx] += g["deltas"][l].T.to(W.device, W.dtype)
                    applied.append((W, orig))
    except Exception:
        srch._rollback(applied)
        raise
    return applied


def apply_program(harness, prog: dict, directions_fn, k0_fn=None):
    """compile + apply; returns (applied, groups)."""
    groups = compile_program(harness, prog, directions_fn, k0_fn)
    return apply_groups(harness, groups), groups


def revert(applied: list) -> None:
    """Exact restore for ``apply_groups`` output (reverse order)."""
    srch.revert(applied)


# --- program search ----------------------------------------------------------------


def _pipeline(rng: random.Random, space: dict, tensor: str | None = None) -> dict:
    ops = [
        select(
            {
                "center": rng.uniform(*space["layer_center"]),
                "width": rng.uniform(*space["layer_width"]),
            },
            tensor or rng.choice(space["tensors"]),
        )
    ]
    protect = rng.random() < space.get("protect_p", 0.25)
    use_rank = rng.random() < 0.6
    edit_op = (
        project(rng.choice(space["sources"]), rng.uniform(*space["alpha"]))
        if rng.random() < 0.7
        else damp(rng.uniform(*space["beta"]))
    )
    if use_rank and (not protect or rng.random() < 0.5):
        ops.append(rank(int(10 ** rng.uniform(1.2, 2.4))))
    ops.append(edit_op)
    if protect:
        ops.append(null_protect())
    while len(ops) > MAX_PIPELINE_OPS:  # drop the rank op first
        ops = [o for o in ops if o["op"] != "rank"]
        if len(ops) <= MAX_PIPELINE_OPS:
            break
        ops = ops[:MAX_PIPELINE_OPS]
    return program(*ops)


def sample_program(rng: random.Random, space: dict | None = None) -> dict:
    """One random program, <=3 ops per pipeline."""
    space = space or DSL_SPACE
    p = _pipeline(rng, space)
    if rng.random() < space.get("stack_p", 0.25):
        other = [t for t in space["tensors"] if t != p["ops"][0]["tensor"]]
        if other:
            return stack(p, _pipeline(rng, space, tensor=rng.choice(other)))
    return p


def _dominated(a: tuple, b: tuple) -> bool:
    """a is dominated by b iff b is <= on both and < on one."""
    return all(x <= y for x, y in zip(b, a)) and any(x < y for x, y in zip(b, a))


def dsl_search(
    harness,
    n_programs: int,
    directions_fn,
    score_fn,
    kl_fn=None,
    k0_fn=None,
    seed: int = 0,
    space: dict | None = None,
) -> dict:
    """Sample ``n_programs`` short programs; score on the shared proxy.

    ``score_fn(harness) -> dict`` is the same objective the TPE search
    uses (rollout loop / synthetic fail rate); ``kl_fn`` measures drift.
    Returns every trial plus the (objective, KL) Pareto front.
    """
    rng = random.Random(seed)
    trials = []
    for _ in range(n_programs):
        prog = sample_program(rng, space)
        try:
            applied, groups = apply_program(harness, prog, directions_fn, k0_fn)
        except ValueError as e:
            trials.append({"program": prog, "error": str(e)})
            continue
        try:
            score = score_fn(harness)
            kl = kl_fn(harness) if kl_fn else 0.0
        finally:
            revert(applied)
        obj = score.get("objective", score.get("loop_rate", 0.0))
        trials.append(
            {
                "program": prog,
                "source": to_source(prog),
                "objective": float(obj),
                "kl": float(kl),
                "n_groups": len(groups),
                "score": {
                    k: v for k, v in score.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                },
            }
        )
    valid = [t for t in trials if "objective" in t]
    pareto = sorted(
        [
            t
            for t in valid
            if not any(
                _dominated(
                    (t["objective"], t["kl"]), (o["objective"], o["kl"])
                )
                for o in valid
                if o is not t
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
