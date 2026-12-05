"""Causal column/layer localisation — intervention beats correlation.

``rank_columns`` scores columns by |uᵀ W[:, j]| × mean activation: a
*correlational* prior. This module instead runs micro-interventions: for a
shortlist of ``(tensor, layer, column-set)`` proposals, apply a small
closed-form edit, measure the proxy failure rate on a few train prompts,
and revert exactly. The measured deltas — not the correlational scores —
rank the proposals. Top causal hits become the search's hard layer
constraint and warm-start priors (``layer_allow``/``priors``); the logged
correlational-vs-causal rank correlation says how much the two disagree.
"""

from __future__ import annotations

from . import diagnostics as dg
from . import search as srch
from .harness import TENSOR_INPUT_KIND
from ..eval.stats import spearman


def propose(
    harness,
    directions: dict,
    *,
    tensors: list[str] | None = None,
    n_layers: int = 8,
    k_cols: int = 16,
) -> list[dict]:
    """Correlational shortlist of ``{tensor, layer, columns, corr_score}``.

    One proposal per (tensor, layer): the top ``k_cols`` columns of that
    weight by the usual rank score; the proposal's ``corr_score`` is the
    sum of their scores. Best-scoring ``n_layers`` proposals returned.
    """
    out = []
    for tensor in tensors or list(TENSOR_INPUT_KIND):
        kind = TENSOR_INPUT_KIND[tensor]
        u_res = directions["u"].get("residual", {})
        mean_pos = directions["mean_pos"].get(kind, {})
        for l, u in u_res.items():
            if l >= harness.num_layers:
                continue
            W = harness.layer_weight(l, tensor)
            cols = dg.rank_columns(W, u, mean_pos.get(l), k=k_cols)
            if cols:
                out.append(
                    {
                        "tensor": tensor,
                        "layer": l,
                        "columns": [c for c, _ in cols],
                        "corr_score": sum(s for _, s in cols),
                    }
                )
    out.sort(key=lambda p: p["corr_score"], reverse=True)
    return out[:n_layers] if n_layers else out


def probe(
    harness,
    proposal: dict,
    directions: dict,
    *,
    prompts: list[str],
    source: str = "diff_of_means",
    strategy: str = "output_proj",
    alpha: float = 1.0,
    rollout_tokens: int = 64,
    ngram: int = 8,
    base_fail: float | None = None,
) -> dict:
    """Micro-edit one proposal; measure the proxy failure delta; revert.

    ``d_fail`` is ``base_fail - edited_fail``: positive means the edit
    causally reduced the failure rate on the probe prompts.
    """
    if base_fail is None:
        base_fail = dg.rollout_status(
            harness, prompts, max_new_tokens=rollout_tokens, ngram=ngram
        )["fail_rate"]
    params = {
        "strategy": strategy,
        "alpha": alpha,
        "direction_source": source,
        "tensor": proposal["tensor"],
        "k": len(proposal["columns"]),
        "null_protect": False,
    }
    layer = proposal["layer"]
    cand = srch.CandidateEdit(
        params=params,
        tensor=proposal["tensor"],
        layers=[layer],
        columns={layer: proposal["columns"]},
    )
    applied = srch.apply_candidate(harness, cand, directions)
    try:
        st = dg.rollout_status(
            harness, prompts, max_new_tokens=rollout_tokens, ngram=ngram
        )
    finally:
        srch.revert(applied)
    return {
        **proposal,
        "base_fail_rate": base_fail,
        "fail_rate": st["fail_rate"],
        "loop_rate": st["loop_rate"],
        "timeout_rate": st["timeout_rate"],
        "d_fail": base_fail - st["fail_rate"],
        "strategy": strategy,
        "direction_source": source,
    }


def shortlist(
    harness,
    proposals: list[dict],
    directions: dict,
    *,
    prompts: list[str],
    top: int = 3,
    **probe_kw,
) -> dict:
    """Probe every proposal; rank causally; keep the improving hits.

    Returns the causal ranking (``trials``), the top hits with positive
    measured effect (``hits``), and the Spearman correlation between the
    correlational scores and the measured deltas — the honesty check on
    whether the correlational ranking would have picked the same layers.
    """
    trials = [
        probe(harness, p, directions, prompts=prompts, **probe_kw)
        for p in proposals
    ]
    corr = [t["corr_score"] for t in trials]
    caus = [t["d_fail"] for t in trials]
    ranked = sorted(trials, key=lambda t: t["d_fail"], reverse=True)
    hits = [t for t in ranked if t["d_fail"] > 0][:top]
    return {
        "hits": hits,
        "trials": ranked,
        "spearman_corr_vs_causal": (
            round(spearman(corr, caus), 4) if len(corr) > 1 else float("nan")
        ),
        "n_proposals": len(proposals),
        "prefer": "causal" if hits else "correlational",
    }


def layer_allow(hits: list[dict]) -> dict[str, list[int]]:
    """Causal hits -> the hard layer constraint for ``EditSearch``."""
    out: dict[str, list[int]] = {}
    for h in hits:
        out.setdefault(h["tensor"], []).append(h["layer"])
    return out


def priors(hits: list[dict], num_layers: int) -> list[dict]:
    """Causal hits -> enqueue-able TPE priors centred on each hit layer."""
    out = []
    for h in hits:
        out.append(
            {
                "tensor": h["tensor"],
                "layer_center": h["layer"] / max(num_layers - 1, 1),
                "layer_width": min(0.4, max(0.05, 1.5 / num_layers)),
                "k": len(h["columns"]),
                "alpha": 1.0,
                "strategy": h.get("strategy", "output_proj"),
                "direction_source": h.get("direction_source", "diff_of_means"),
                "null_protect": False,
            }
        )
    return out
