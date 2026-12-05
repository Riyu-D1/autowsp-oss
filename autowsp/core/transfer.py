"""Patch transfer across model sizes (research note N4).

A ``.wsp`` group is a *recipe*: tensor, layer band, column rule, op and
hyperparameters. Transferring it to a different-size model is a
re-derivation problem, not a weight copy:

- layers map by relative depth (``round(l * (L_t-1)/(L_s-1))``);
- the direction ``u`` is re-derived on the target with the same labelling
  rule (``rederive``), or mapped by a least-squares fit on shared-prompt
  residual activations when relabelling is not an option (``ls_map``);
- columns are re-selected by the same top-|u^T W[:,j]| rule on the
  target's own weights;
- the op's hyperparameters carry over verbatim.

Only ``project``/``output_proj`` and ``damp`` ops transfer — strategies
that need an input-space ``v`` (rank1, null_proj) are out of scope for
N4. ``compare_transfer`` then measures the transferred patch against a
short *native* search on the target (<=20% budget) and reports honestly.
"""

from __future__ import annotations

import torch

from . import diagnostics as dg
from . import dsl
from . import search as srch

TRANSFERABLE = {"project", "damp", "output_proj"}


def rederive(
    harness,
    sequences: list[list[int]],
    ngram: int = 8,
    kinds=("residual", "ffn_in", "o_in"),
) -> dict:
    """Re-run the labelling rule on the target: same sequences, new model."""
    return dg.find_direction(harness, sequences, ngram=ngram, kinds=kinds)


def map_layer(layer: int, n_src: int, n_tgt: int) -> int:
    """Relative-depth layer map between two depths."""
    if n_src <= 1:
        return 0
    return round(layer * (n_tgt - 1) / (n_src - 1))


def _group_op(group: dict) -> dict:
    """Normalise a group to a dsl-style op dict."""
    op = (group.get("params") or {}).get("op")
    if op:
        return dict(op)
    strat = group.get("op", "output_proj")
    alpha = next(iter(group.get("alphas", {0: 1.0}).values()), 1.0)
    if strat == "damp":
        return {"op": "damp", "beta": alpha}
    return {"op": "project", "u": "diff_of_means", "alpha": alpha}


def transfer_groups(
    groups: list[dict],
    n_src_layers: int,
    harness_t,
    dirs_t: dict,
    k0_fn=None,
) -> list[dict]:
    """Recompute each source group's deltas on the target model."""
    out = []
    for g in groups:
        op = _group_op(g)
        if op.get("op", "project") not in TRANSFERABLE:
            raise ValueError(
                f"op {op.get('op')!r} is not transferable "
                f"(needs input-space v; only {sorted(TRANSFERABLE)})"
            )
        protect = bool((g.get("params") or {}).get("null_protect"))
        layers_t = sorted(
            {map_layer(l, n_src_layers, harness_t.num_layers)
             for l in g["layers"]}
        )
        sel = {
            "tensor": g["tensor"],
            "layers": layers_t,
            "columns": {
                lt: srch.columns_for(
                    harness_t, dirs_t, g["tensor"], lt, "output_proj",
                    len(next(iter(g["columns"].values()))),
                )
                for lt in layers_t
            },
        }
        out.append(
            dsl._edit_group(harness_t, sel, op, dirs_t, k0_fn, protect)
        )
    return out


def ls_direction_map(
    harness_src,
    l_src: int,
    harness_tgt,
    l_tgt: int,
    prompts: list[str],
) -> torch.Tensor:
    """Least-squares residual map ``M``: ``u_tgt ~ u_src @ M``.

    Fits ``min ||A_src M - A_tgt||`` on shared-prompt residual-stream
    activations (mean over tokens per prompt — prompt lengths may differ,
    so token pairing is impossible across tokenisers). Cheap but
    approximate: prefer ``rederive`` whenever labels exist.
    """
    src, tgt = [], []
    for p in prompts:
        for h, l, buf in (
            (harness_src, l_src, src), (harness_tgt, l_tgt, tgt)
        ):
            acts = h.capture(h.encode(p), layer_range=range(l, l + 1))
            buf.append(acts[f"{l}.residual"].mean(dim=(0, 1)))
    A_s = torch.stack(src)  # [n, d_src]
    A_t = torch.stack(tgt)  # [n, d_tgt]
    return torch.linalg.lstsq(A_s, A_t).solution  # [d_src, d_tgt]


def stack_patches(patches: list[dict], manifest=None) -> dict:
    """Merge 2-3 patch dicts into one v2 stacked patch.

    Groups keep their order; layer bands/tensors stay as authored —
    orthogonality is the caller's responsibility (the joint certificate
    measures whether the stack actually composes).
    """
    groups = []
    for p in patches:
        groups += p["groups"]
    return {
        "manifest": manifest
        or {
            "format": "autowsp-wsp",
            "version": 2,
            "model_id": patches[0]["manifest"].get("model_id", ""),
            "base_sha256": "",
            "stacked": len(patches),
        },
        "groups": groups,
    }


def compare_transfer(
    source_groups: list[dict],
    n_src_layers: int,
    rt_target,
    val_samples: list[dict],
    check,
    sequences: list[list[int]],
    *,
    native_trials: int,
    eval_fn,
    k0_fn=None,
) -> dict:
    """Transferred patch vs a short native search on the target.

    ``eval_fn()`` evaluates the target model on ``val_samples`` (caller
    owns pairing). Returns both held-out rows and the honest winner.
    """
    dirs_t = rederive(
        rt_target.harness, sequences, ngram=rt_target.ngram,
    )
    groups = transfer_groups(
        source_groups, n_src_layers, rt_target.harness, dirs_t, k0_fn
    )
    applied = dsl.apply_groups(rt_target.harness, groups)
    try:
        transferred = eval_fn()
    finally:
        dsl.revert(applied)

    out = rt_target.run_search(native_trials)
    native = None
    if rt_target.pareto_rows:
        row = min(rt_target.pareto_rows, key=lambda r: r["loop_rate"])
        dirs = rt_target.directions(row["params"]["direction_source"])
        applied = srch.apply_candidate(
            rt_target.harness,
            srch.resolve(row["params"], dirs, rt_target.harness),
            dirs, rt_target._k0_fn,
        )
        try:
            native = eval_fn()
        finally:
            srch.revert(applied)

    def key(e):
        return (
            ((e or {}).get("loop_rate") or 1.0),
            -((e or {}).get("accuracy") or 0.0),
        )

    return {
        "transferred_groups": len(groups),
        "transferred": transferred,
        "native_trials": native_trials,
        "native": native,
        "winner": (
            "transfer" if key(transferred) < key(native)
            else "native" if key(native) < key(transferred) else "tie"
        ),
    }
