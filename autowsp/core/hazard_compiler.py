"""Hazard compiler — a matched counterfactual next-token escape-margin edit.

A different *supervision target* from every other editor in the toolbox.
WOT (``transport.py``) matches pooled activation moments on loop vs clean
positions; the searched edits remove a contrasted fault *direction*. This
compiler instead mines the exact prefix where a generation enters a repeat
(a "hazard site"), asks which alternative next-tokens the base model itself
could have emitted there *without* re-entering the loop (matched
counterfactual pairs at the IDENTICAL prefix), and solves for a weight
delta that raises the **escape-versus-repeat logit margin** at those sites
— while pinned neutral logits and a local KL curvature term keep the rest
of the distribution still. It is the same loop-boundary supervision family
as Antidoom/FTPO (Liquid AI), but compiled into static weights by a
measured linear-response ridge solve instead of LoRA preference training.
The method is training-free (a closed-form least squares over measured
finite-difference responses); the response measurement is empirical, so
the result is a *tangent-plane* surrogate of the true nonlinear generation
problem — never claimed to be the global solution.

Pipeline
--------
1. ``mine_sites`` — first repeat onset per train sequence = the first
   token of the first repeated n-gram (Antidoom's doom-loop boundary).
   Sites are labelled ``incomplete`` (task unsolved at the boundary),
   ``post_answer`` (solved already, then repeated anyway), or moved to
   ``benign`` — counterexamples where repetition is correct: a passing
   sequence that still contains an n-gram repeat gets *pinned*, not
   escaped.
2. ``verify_alternatives`` — the base model's own top-k tokens at each
   site prefix are continued greedily for a short horizon; candidates that
   do not re-enter an n-gram loop are ``verified`` escapes (``solved`` is
   recorded when a benchmark check passes). Provenance and rollout cost
   are kept: continuations are self-generated, never teacher-written.
3. ``build_basis`` — a small basis of unit-norm candidate tensor updates
   per selected layer: ``suppress`` (the usual u uᵀ column projection),
   ``escape`` (rank-1 write of the mean unembedding direction
   ``mean_c WU[c] − WU[rejected]`` against the hazard-position input
   profile), ``damp`` (plain column shrink), and optionally ``wot`` (the
   transport delta itself, so one solve can weight moment-matching
   against margin supervision on equal footing).
4. ``probe_responses`` — apply each basis element at a small relative
   step ``rho``, measure per-(site, chosen-token) margin changes ``M``,
   per-(site, layer) fault-direction output changes ``M2`` (the
   margin-free matched target), true-next-token logit changes on neutral
   text ``N``, and top-K logit vectors feeding the local PSD KL metric
   ``F``; revert exactly. This measured response IS the causal
   layer/component probe.
5. ``solve_theta`` — stable solve of
   ``(MᵀM + γNᵀN + λI + μF)θ = Mᵀr`` for basis coefficients; the composed
   column deltas serialise to the same ``.wsp`` group shape as every
   other patch. Deployed as plain weight deltas — no hook, no router.

``margin_free`` control: replace ``(M, r)`` with ``(M2, r2)`` where
``r2 = clean-mean − current u-projection`` per (site, layer) — identical
machinery, a token-margin-free matched target. ``random_theta``: same
basis, random coefficients at matched edit norm. ``onestep``: deploy the
escape basis alone at matched norm (a documented UltraEdit-style
one-step write). All controls reuse this module's probe, so any win
attributable to perturbation mass rather than margin supervision shows
up directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from . import diagnostics as dg
from . import search as srch
from .harness import TENSOR_INPUT_KIND, TENSOR_OUTPUT_KIND

#: Basis kinds built per selected layer.
BASIS_KINDS = ("suppress", "escape", "damp")


def in_vocab(harness, seq: list[int]) -> bool:
    """Whether every id can be replayed through the model's embedding.

    Generated ids are always in-vocab on a real decode, but scripted
    fixtures (and any future adapter writing synthetic sequences) can
    produce ids ≥ ``tokenizer.vocab_size``; replaying those through
    ``capture``/``seq_logits`` raises an embedding ``IndexError``. Such
    sequences are skipped from measurement rather than crashing.
    """
    vocab = getattr(getattr(harness, "tokenizer", None), "vocab_size", None)
    if vocab is None or not seq:
        return True
    return max(seq) < vocab


# --- site mining -------------------------------------------------------------


def first_repeat_onset(token_ids, ngram: int = 8) -> int | None:
    """Index of the first token whose n-gram already occurred (loop boundary)."""
    ids = [int(t) for t in token_ids]
    seen: set[tuple[int, ...]] = set()
    for i in range(len(ids) - ngram + 1):
        key = tuple(ids[i : i + ngram])
        if key in seen:
            return i
        seen.add(key)
    return None


def match_samples(
    harness, sequences: list[list[int]], samples: list[dict]
) -> list[dict | None]:
    """Recover each sequence's train sample by prompt-token prefix.

    ``ctx.sequences`` are ``prompt_ids + generated_ids`` with no link back to
    the sample; matching the encoded prompt prefix restores the answer (for
    solved/post-answer labels) and the prompt length (for gen-side decode).
    """
    enc = [
        (i, harness.encode(s["prompt"])[0].tolist()) for i, s in enumerate(samples)
    ]
    out = []
    for seq in sequences:
        hit = None
        for i, pids in enc:
            if seq[: len(pids)] == pids:
                hit = {"sample": samples[i], "prompt_len": len(pids), "train_idx": i}
                break
        out.append(hit)
    return out


@dataclass
class HazardSite:
    """One loop-boundary position: the prefix where the repeat token won."""

    seq_idx: int
    onset: int  # index of first repeated-ngram token
    pos: int  # predicting position = onset - 1
    prefix: list[int]  # ids[:onset] — the IDENTICAL prefix for the matched pair
    repeat_token: int
    kind: str  # "incomplete" | "post_answer" | "benign"
    sample: dict | None = None
    prompt_len: int = 0
    chosen: list[dict] = field(default_factory=list)  # {"token","verified","solved"}
    margin0: float | None = None
    provenance: str = ""


def mine_sites(
    harness,
    sequences: list[list[int]],
    *,
    ngram: int = 8,
    matches: list[dict | None] | None = None,
    check=None,
    decode=None,
) -> dict:
    """Find hazard + benign sites per train sequence.

    A sequence that *passes* its check despite containing a repeated n-gram
    is the required counterexample: repetition can be correct, so its
    positions become ``benign`` pin rows rather than escape targets. A
    sequence whose pre-onset generation already satisfies the check is
    ``post_answer`` — needless completed-answer repetition, a different
    failure from incomplete-reasoning loops and labelled as such.
    """
    decode = decode or harness.decode
    sites, benign = [], []
    stats = {"n_sequences": len(sequences), "n_with_repeat": 0, "by_kind": {}}
    for si, seq in enumerate(sequences):
        i = first_repeat_onset(seq, ngram)
        if i is None or i < 1:
            continue
        stats["n_with_repeat"] += 1
        m = (matches or [None] * len(sequences))[si]
        sample = (m or {}).get("sample")
        plen = (m or {}).get("prompt_len", 0)
        kind = "incomplete"
        if sample is not None and check is not None:
            if check(decode(seq[plen:i]), sample["answer"]):
                kind = "post_answer"  # solved, then repeated needlessly
            elif check(decode(seq[plen:]), sample["answer"]):
                kind = "benign"  # passed; the repeat was part of what worked
        site = HazardSite(
            seq_idx=si, onset=i, pos=i - 1, prefix=list(seq[:i]),
            repeat_token=int(seq[i]), kind=kind, sample=sample,
            prompt_len=plen,
        )
        (benign if kind == "benign" else sites).append(site)
        stats["by_kind"][kind] = stats["by_kind"].get(kind, 0) + 1
    return {"sites": sites, "benign": benign, "stats": stats}


# --- matched counterfactual alternatives --------------------------------------


def _alnum_token(harness, tok: int) -> bool:
    return any(ch.isalnum() for ch in harness.decode([tok]))


def _trim_stops(ids: list[int], stops: set[int]) -> list[int]:
    for i, t in enumerate(ids):
        if t in stops:
            return ids[:i]
    return ids


@torch.no_grad()
def verify_alternatives(
    harness,
    sites: list[HazardSite],
    *,
    top_k: int = 8,
    horizon: int = 24,
    ngram: int = 8,
    min_repeats: int = 2,
    check=None,
    token_filter: str | None = "alnum",
    max_sites: int | None = None,
) -> dict:
    """Self-generated, verified escape candidates at each site prefix.

    One batched greedy continuation per site: rows are ``prefix + c`` for the
    base model's own top-k alternatives (the repeat token excluded, optional
    alnum filter). A candidate is ``verified`` when its continuation survives
    ``horizon`` tokens without an n-gram repeat relative to the recent prefix
    — the matched counterfactual: same prefix, different next token,
    progress confirmed by the model's own rollout. ``solved`` additionally
    requires the benchmark check on the gen-side text. Sites with no
    verified candidate keep their best unverified one and are labelled
    ``self_topk_unverified`` — provenance is never hidden.
    """
    gc_eos = getattr(
        getattr(harness.model, "generation_config", None), "eos_token_id", None
    )
    eos_set = {getattr(harness.tokenizer, "eos_token_id", None)}
    if isinstance(gc_eos, (list, tuple)):
        eos_set.update(gc_eos)
    else:
        eos_set.add(gc_eos)
    stops = {int(e) for e in eos_set if e is not None}
    eos = getattr(harness.tokenizer, "eos_token_id", None)
    cost = {"forwards": 0, "rollouts": 0, "rollout_tokens": 0}
    for site in sites[: max_sites or len(sites)]:
        ids = torch.as_tensor([site.prefix], dtype=torch.long, device=harness.device)
        z = harness.model(ids).logits[0, -1].float()
        cost["forwards"] += 1
        cands = []
        for tok in z.topk(min(top_k * 3, z.numel())).indices.tolist():
            if tok == site.repeat_token:
                continue
            if token_filter == "alnum" and not _alnum_token(harness, tok):
                continue
            cands.append(int(tok))
            if len(cands) >= top_k:
                break
        if not cands:
            continue
        rows = torch.as_tensor(
            [site.prefix + [c] for c in cands], dtype=torch.long,
            device=harness.device,
        )
        out = harness.model.generate(
            input_ids=rows,
            attention_mask=torch.ones_like(rows),
            max_new_tokens=horizon,
            do_sample=False,
            pad_token_id=eos,
        )
        cost["rollouts"] += len(cands)
        cost["rollout_tokens"] += horizon * len(cands)
        for j, c in enumerate(cands):
            tail = _trim_stops(out[j, len(site.prefix) + 1 :].tolist(), stops)
            window = site.prefix[-2 * ngram :] + [c] + tail
            loops = dg.ngram_loop_detected(
                window, ngram=ngram, min_repeats=min_repeats
            )
            solved = None
            if not loops and check is not None and site.sample is not None:
                gen_text = harness.decode(site.prefix[site.prompt_len :] + [c] + tail)
                solved = bool(check(gen_text, site.sample["answer"]))
            site.chosen.append({"token": c, "verified": not loops, "solved": solved})
        site.provenance = (
            "self_topk_verified"
            if any(c["verified"] for c in site.chosen)
            else "self_topk_unverified"
        )
    return {"sites": sites, "cost": cost}


def escape_tokens(site: HazardSite) -> list[int]:
    """Chosen token ids: verified escapes, else the best unverified fallback."""
    toks = [c["token"] for c in site.chosen if c["verified"]]
    if not toks and site.chosen:
        toks = [site.chosen[0]["token"]]
    return toks


# --- measurement helpers -------------------------------------------------------


@torch.no_grad()
def seq_logits(harness, seq: list[int]) -> torch.Tensor:
    """Full-sequence logits [t, vocab]; position ``p`` depends only on ≤p."""
    ids = torch.as_tensor([seq], dtype=torch.long, device=harness.device)
    return harness.model(ids).logits[0].float().cpu()


_seq_logits = seq_logits  # internal alias


def site_margins(z_seqs: dict[int, torch.Tensor], sites: list[HazardSite]) -> dict:
    """Per-site margin dict from full-sequence logit rows {seq_idx: [t,V]}."""
    out = {}
    for i, s in enumerate(sites):
        z = z_seqs[s.seq_idx][s.pos]
        pairs = {int(c): float(z[c] - z[s.repeat_token]) for c in escape_tokens(s)}
        out[i] = {
            "pairs": pairs,
            "mean": sum(pairs.values()) / len(pairs) if pairs else None,
        }
    return out


@torch.no_grad()
def neutral_capture(harness, texts: list[str], *, topk: int = 512) -> list[dict]:
    """Per-position neutral base data for N (true-token pinning) and F.

    For each position keeps the base top-``topk`` probability tokens plus the
    true next token: enough for the declared top-K-restricted local KL
    surrogate ``θᵀFθ`` and the true-token logit rows of ``N`` without storing
    full-vocab deltas per basis.
    """
    out = []
    for text in texts:
        ids = harness.encode(text)[0]
        z = _seq_logits(harness, ids.tolist())
        probs = z.softmax(-1)
        poss = []
        for i in range(ids.numel() - 1):
            k = min(topk, z.shape[1])
            idx = probs[i].topk(k).indices
            true_tok = int(ids[i + 1])
            if true_tok not in idx.tolist():
                idx = torch.cat([idx, torch.as_tensor([true_tok])])
            poss.append(
                {
                    "pos": i,
                    "idx": idx,
                    "p": probs[i, idx],
                    "true": true_tok,
                    "z_base": z[i, idx],
                    "true_base": float(z[i, true_tok]),
                }
            )
        out.append({"ids": ids.tolist(), "positions": poss})
    return out


@torch.no_grad()
def site_output_stats(
    harness,
    sequences: list[list[int]],
    sites: list[HazardSite],
    tensor: str,
    layers: list[int],
    *,
    ngram: int = 8,
    u_by_layer: dict[int, torch.Tensor] | None = None,
) -> dict[int, dict]:
    """Input/clean-output stats for basis construction and the M2 target.

    Per layer: mean tensor-input at hazard positions vs all other positions
    (column ranking + escape write), and — when ``u_by_layer`` is given — the
    mean u-projection of the tensor's *output* on clean (non-repeated)
    positions: the margin-free matched target level ``r2`` regresses toward.
    """
    kind_in = TENSOR_INPUT_KIND[tensor]
    kind_out = TENSOR_OUTPUT_KIND[tensor]
    lo, hi = min(layers), max(layers)
    site_pos: dict[int, list[int]] = {}
    for s in sites:
        site_pos.setdefault(s.seq_idx, []).append(s.pos)
    acc = {l: {} for l in layers}
    for si, seq in enumerate(sequences):
        if len(seq) < ngram + 1 or not in_vocab(harness, seq):
            continue
        ids = torch.as_tensor(seq, dtype=torch.long)
        mask = torch.as_tensor(dg.repeated_ngram_positions(seq, ngram=ngram))
        haz = torch.zeros(len(seq), dtype=torch.bool)
        for p in site_pos.get(si, []):
            haz[p] = True
        other = ~haz
        cap = harness.capture(
            ids[None, :].to(harness.device), layer_range=range(lo, hi + 1)
        )
        for l in layers:
            x = cap[f"{l}.{kind_in}"][0].float()
            y = cap[f"{l}.{kind_out}"][0].float()
            a = acc[l]
            if haz.any():
                a["x_haz"] = a.get("x_haz", 0) + x[haz].sum(0).double()
                a["n_haz"] = a.get("n_haz", 0) + int(haz.sum())
            a["x_oth"] = a.get("x_oth", 0) + x[other].sum(0).double()
            a["n_oth"] = a.get("n_oth", 0) + int(other.sum())
            if u_by_layer is not None and l in u_by_layer and (~mask).any():
                u = u_by_layer[l].float().cpu()
                u = u / u.norm().clamp_min(1e-12)
                a["u_clean"] = a.get("u_clean", 0.0) + float((y[~mask] @ u).sum())
                a["n_uclean"] = a.get("n_uclean", 0) + int((~mask).sum())
    for l, a in acc.items():
        if a.get("n_haz"):
            a["mean_haz"] = (a["x_haz"] / a["n_haz"]).float()
        if a.get("n_oth"):
            a["mean_oth"] = (a["x_oth"] / a["n_oth"]).float()
        if a.get("n_uclean"):
            a["u_clean_mean"] = a["u_clean"] / a["n_uclean"]
    return acc


# --- basis --------------------------------------------------------------------


def select_layers(
    directions: dict | None, n_layers: int, num_layers: int
) -> list[int]:
    """Top-``n_layers`` by residual fault-direction norm (WOT's rule)."""
    u_res = (directions or {}).get("u", {}).get("residual", {})
    if u_res:
        ranked = sorted(u_res, key=lambda l: u_res[l].norm(), reverse=True)
        return sorted(ranked[:n_layers])
    return list(range(max(0, num_layers - n_layers), num_layers))


def _rank_cols(stats: dict, k: int) -> list[int]:
    diff = (stats["mean_haz"] - stats["mean_oth"]).abs()
    top = torch.topk(diff, min(k, diff.numel()))
    return sorted(int(i) for i in top.indices)


@torch.no_grad()
def build_basis(
    harness,
    sequences: list[list[int]],
    sites: list[HazardSite],
    tensor: str,
    layers: list[int],
    *,
    directions: dict | None = None,
    ngram: int = 8,
    k: int = 256,
    kinds: tuple = BASIS_KINDS,
    wot_deltas: dict[int, torch.Tensor] | None = None,
) -> tuple[list[dict], dict]:
    """Unit-norm candidate tensor updates per layer, with column stats.

    Returns ``(basis, stats)``. Each element: ``{"name","layer","tensor",
    "columns","delta" [K,d_out] (Frobenius 1), "meta"}``. ``wot_deltas``
    maps layer -> precomputed transport delta (``transport.wot_groups``
    output), included as a ``wot`` element so the solve can weigh
    moment-matching against margin supervision directly.
    """
    u_res = (directions or {}).get("u", {}).get("residual", {})
    stats = site_output_stats(
        harness, sequences, sites, tensor, layers, ngram=ngram,
        u_by_layer=u_res,
    )
    wu = harness.unembedding.float().cpu()
    basis = []
    for l in layers:
        a = stats.get(l, {})
        if "mean_haz" not in a or "mean_oth" not in a:
            continue
        cols = _rank_cols(a, k)
        W = harness.layer_weight(l, tensor).float().cpu()
        idx = torch.as_tensor(cols, dtype=torch.long)
        Wc = W[:, idx]

        def _elem(name, delta, meta, elem_cols=None):
            delta = delta.float()  # [K, d_out]; row j edits column elem_cols[j]
            n = delta.norm()
            if not torch.isfinite(n) or n == 0:
                return None
            return {
                "name": name, "layer": l, "tensor": tensor,
                "columns": cols if elem_cols is None else elem_cols,
                "delta": delta / n, "meta": meta,
            }

        if "suppress" in kinds and l in u_res:
            u = u_res[l].float().cpu()
            u = u / u.norm().clamp_min(1e-12)
            e = _elem(
                "suppress", -torch.outer(u @ Wc, u),
                {"u_norm": float(u_res[l].norm())},
            )
            if e:
                basis.append(e)
        if "escape" in kinds:
            v = torch.zeros(wu.shape[1])
            n_tok = 0
            for s in sites:
                for c in escape_tokens(s):
                    v += wu[c] - wu[s.repeat_token]
                    n_tok += 1
            if n_tok:
                v = v / n_tok
                w_in = a["mean_haz"][idx]
                w_in = w_in / w_in.norm().clamp_min(1e-12)
                e = _elem(
                    "escape", torch.outer(w_in, v), {"n_escape_toks": n_tok}
                )
                if e:
                    basis.append(e)
        if "damp" in kinds:
            e = _elem("damp", -Wc.T, {})
            if e:
                basis.append(e)
        if wot_deltas is not None and l in wot_deltas:
            w_cols = wot_deltas[l].get("columns", cols)
            e = _elem(
                "wot", wot_deltas[l]["delta"], {}, elem_cols=w_cols
            )
            if e:
                basis.append(e)
    return basis, stats


# --- finite-difference response probe ------------------------------------------


def _apply_delta(harness, elem: dict, scale: float):
    W = harness.layer_weight(elem["layer"], elem["tensor"])
    orig = W.detach().clone()
    idx = torch.as_tensor(elem["columns"], dtype=torch.long, device=W.device)
    with torch.no_grad():
        W[:, idx] += (scale * elem["delta"].T).to(W.device, W.dtype)
    return [(W, orig)]


@torch.no_grad()
def probe_responses(
    harness,
    seq_map: dict[int, list[int]],
    sites: list[HazardSite],
    benign: list[HazardSite],
    neutral: list[dict],
    basis: list[dict],
    *,
    u_by_layer: dict[int, torch.Tensor] | None = None,
    eps_rel: float = 0.05,
    check_linearity: bool = False,
) -> dict:
    """Measured linear response of each basis element.

    ``seq_map`` maps ``seq_idx`` -> the full id list each site lives in.
    Per element ``j``: apply ``rho_j·B_j`` (``rho_j = eps_rel·||W[:,cols]||_F``,
    small relative to the edited columns), forward the site sequences +
    neutral texts, revert exactly. Rows of ``M`` are (site, chosen-token)
    margin pairs; rows of ``M2`` are (site, layer) fault-direction output
    projections (the margin-free matched target); rows of ``N`` are
    true-next-token logits on neutral text plus benign-site emitted-token
    logits (repetition that is correct stays put); ``A_pos`` keeps the
    top-K logit deltas feeding ``build_F`` — the top-K softmax-curvature
    Gram ``Σ_i A_iᵀ(diag p − ppᵀ)A_i``, a PSD local-KL metric in
    coefficient space. All matrices are raw measured deltas divided by
    ``rho`` — the tangent-plane response at the operating point,
    explicitly not a global model.
    """
    layers = sorted({e["layer"] for e in basis})
    tensor = basis[0]["tensor"]
    kind_out = TENSOR_OUTPUT_KIND[tensor]
    pairs = [(i, c) for i, s in enumerate(sites) for c in escape_tokens(s)]
    m2_layers = [l for l in layers if l in (u_by_layer or {})]
    m2_rows = [(i, l) for i in range(len(sites)) for l in m2_layers]
    neu_idx = [
        (ti, pi)
        for ti, t in enumerate(neutral)
        for pi in range(len(t["positions"]))
    ]

    def _measure(with_caps: bool):
        z = {si: _seq_logits(harness, seq) for si, seq in seq_map.items()}
        caps = None
        if with_caps:
            lo, hi = min(layers), max(layers)
            caps = {
                si: harness.capture(
                    torch.as_tensor([seq], dtype=torch.long, device=harness.device),
                    layer_range=range(lo, hi + 1),
                )
                for si, seq in seq_map.items()
            }
        z_neu = [_seq_logits(harness, t["ids"]) for t in neutral]
        return caps, z, z_neu

    want_m2 = bool(m2_layers)
    u_hat = {
        l: (u_by_layer[l].float().cpu() / u_by_layer[l].float().cpu().norm().clamp_min(1e-12))
        for l in m2_layers
    } if want_m2 else {}

    def _margins(z):
        return [
            float(z[s.seq_idx][s.pos, c] - z[s.seq_idx][s.pos, s.repeat_token])
            for s, c in ((sites[i], c) for i, c in pairs)
        ]

    def _u_outs(caps):
        return [
            float(
                caps[sites[i].seq_idx][f"{l}.{kind_out}"][0, sites[i].pos]
                .float().cpu() @ u_hat[l]
            )
            for i, l in m2_rows
        ]

    caps0, z0, z_neu0 = _measure(want_m2)
    base_m = _margins(z0)
    base_m2 = _u_outs(caps0) if want_m2 else []
    base_benign = [
        float(z0[s.seq_idx][s.pos, s.repeat_token]) for s in benign
    ]

    m = len(basis)
    M = torch.zeros(len(pairs), m, dtype=torch.float64)
    M2 = torch.zeros(len(m2_rows), m, dtype=torch.float64)
    N = torch.zeros(len(neu_idx) + len(benign), m, dtype=torch.float64)
    A_pos = [
        torch.zeros(
            len(neutral[ti]["positions"][pi]["idx"]), m, dtype=torch.float64
        )
        for ti, pi in neu_idx
    ]
    rhos = []
    forwards = len(seq_map) + len(neutral) + (len(seq_map) if want_m2 else 0)

    for j, elem in enumerate(basis):
        W = harness.layer_weight(elem["layer"], elem["tensor"])
        rho = eps_rel * float(W[:, elem["columns"]].norm())
        rhos.append(rho)
        applied = _apply_delta(harness, elem, rho)
        try:
            caps, z, z_neu = _measure(want_m2)
            forwards += len(seq_map) + len(neutral) + (len(seq_map) if want_m2 else 0)
            dm = [a - b for a, b in zip(_margins(z), base_m)]
            M[:, j] = torch.as_tensor(dm, dtype=torch.float64) / rho
            if want_m2:
                d2 = [a - b for a, b in zip(_u_outs(caps), base_m2)]
                M2[:, j] = torch.as_tensor(d2, dtype=torch.float64) / rho
            r = 0
            for ti, pi in neu_idx:
                p = neutral[ti]["positions"][pi]
                dz = z_neu[ti][p["pos"], p["idx"]] - p["z_base"]
                A_pos[r][:, j] = dz.double() / rho
                N[r, j] = float(z_neu[ti][p["pos"], p["true"]] - p["true_base"]) / rho
                r += 1
            for bi, s in enumerate(benign):
                N[r + bi, j] = (
                    float(z[s.seq_idx][s.pos, s.repeat_token]) - base_benign[bi]
                ) / rho
        finally:
            srch.revert(applied)

    out = {
        "M": M, "M2": M2, "N": N, "A_pos": A_pos, "pairs": pairs,
        "m2_rows": m2_rows, "base_margins": base_m, "base_m2": base_m2,
        "rhos": rhos, "n_forwards": forwards,
    }
    if check_linearity and basis:
        # one extra probe of the first basis at 2*rho: response should ~double
        elem = basis[0]
        applied = _apply_delta(harness, elem, 2 * rhos[0])
        try:
            _c, z2, _zn = _measure(False)
            dm2 = [a - b for a, b in zip(_margins(z2), base_m)]
        finally:
            srch.revert(applied)
        forwards += len(seq_map)
        est = 2.0 * M[:, 0] * rhos[0]  # 2x the rho-step response
        got = torch.as_tensor(dm2, dtype=torch.float64)
        denom = est.norm().clamp_min(1e-12)
        out["linearity_dev"] = float((got - est).norm() / denom)
        out["n_forwards"] = forwards
    return out


def build_F(neutral: list[dict], A_pos: list[torch.Tensor]) -> torch.Tensor:
    """Local PSD KL metric: Σ_i A_iᵀ (diag p − ppᵀ) A_i over neutral positions.

    ``p`` is renormalised over the kept top-K mass — the declared
    top-K-restricted approximation, so ``θᵀFθ`` ≈ Σ_i of the second-order
    KL expansion inside the kept support.
    """
    m = A_pos[0].shape[1] if A_pos else 0
    F = torch.zeros(m, m, dtype=torch.float64)
    r = 0
    for t in neutral:
        for p in t["positions"]:
            A = A_pos[r]
            w = p["p"].double()
            w = w / w.sum().clamp_min(1e-12)
            F += (A * w[:, None]).T @ A
            mu = w @ A
            F -= torch.outer(mu, mu)
            r += 1
    return F


# --- the solve ------------------------------------------------------------------


def target_margins(
    base_pair_margins: list[float], *, margin_target: float = 1.0,
    r_max: float = 8.0,
) -> torch.Tensor:
    """Desired margin gains r per pair: deficit to ``margin_target``, capped."""
    r = [min(max(margin_target - m0, 0.0), r_max) for m0 in base_pair_margins]
    return torch.as_tensor(r, dtype=torch.float64)


def target_u_clean(
    base_m2: list[float], m2_rows: list, u_clean_mean: dict[int, float]
) -> torch.Tensor:
    """Margin-free matched target: drive each (site, layer) u-projection to
    its clean-position mean — the token-free analogue of ``r``."""
    return torch.as_tensor(
        [u_clean_mean.get(l, 0.0) - v for (i, l), v in zip(m2_rows, base_m2)],
        dtype=torch.float64,
    )


def solve_theta(
    M: torch.Tensor,
    r: torch.Tensor,
    N: torch.Tensor | None = None,
    F: torch.Tensor | None = None,
    *,
    gamma: float = 1.0,
    lam_rel: float = 1e-2,
    mu: float = 0.0,
) -> dict:
    """Stable solve of ``(MᵀM + γNᵀN + λI + μF)θ = Mᵀr``.

    λ is relative to the mean system diagonal (dimension-free, like
    ``transport.solve_delta``). Rejects nonfinite inputs and singular
    systems; returns theta plus honest fit diagnostics.
    """
    M, r = M.double(), r.double()
    mats = [M] + ([N.double()] if N is not None and N.numel() else [])
    if F is not None and F.numel():
        mats.append(F.double())
    if M.ndim != 2 or r.ndim != 1 or M.shape[0] != r.shape[0]:
        return {"error": "bad shapes for solve"}
    if any(not torch.isfinite(x).all() for x in mats + [r]):
        return {"error": "nonfinite response matrix or target"}
    m = M.shape[1]
    G = M.T @ M
    b = M.T @ r
    if N is not None and N.numel():
        G = G + gamma * (N.double().T @ N.double())
    if F is not None and F.numel() and mu:
        G = G + mu * F.double()
    lam = lam_rel * torch.diagonal(G).mean().clamp_min(1e-12)
    G = G + lam * torch.eye(m, dtype=G.dtype)
    try:
        ev = torch.linalg.eigvalsh(G)
        cond = float(ev.max() / ev.min().clamp_min(1e-18))
    except Exception:
        cond = float("nan")
    try:
        theta = torch.linalg.solve(G, b)
    except torch.linalg.LinAlgError:
        theta = torch.linalg.lstsq(G, b[:, None]).solution[:, 0]
    if not torch.isfinite(theta).all():
        return {"error": "solve failed (nonfinite theta)", "cond": cond}
    resid = (M @ theta - r).norm() / r.norm().clamp_min(1e-12)
    return {
        "theta": theta, "cond": cond, "resid_rel": float(resid),
        "lam": float(lam),
    }


# --- compose / serialise ---------------------------------------------------------


def compose_deltas(basis: list[dict], theta: torch.Tensor) -> dict[int, dict]:
    """θ-weighted basis sum merged per layer -> {l: {"columns","delta"[K,d_out]}}."""
    per: dict[int, dict[int, torch.Tensor]] = {}
    for e, t in zip(basis, theta.tolist()):
        lay = per.setdefault(e["layer"], {})
        for row, c in enumerate(e["columns"]):
            d = t * e["delta"][row]
            lay[c] = lay[c] + d if c in lay else d
    out = {}
    for l, cols in per.items():
        keys = sorted(cols)
        out[l] = {
            "columns": keys,
            "delta": torch.stack([cols[c] for c in keys]).float(),
        }
    return out


def hazard_group(
    basis: list[dict],
    theta: torch.Tensor,
    *,
    tensor: str,
    scale: float = 1.0,
    directions_map: dict[int, torch.Tensor] | None = None,
    params: dict | None = None,
) -> dict:
    """``(basis, θ, scale)`` -> a ``.wsp``-shaped edit group."""
    comp = compose_deltas(basis, theta * scale)
    layers = sorted(comp)
    u_res = directions_map or {}
    d_model = next(iter(comp.values()))["delta"].shape[1] if comp else 1
    return {
        "op": "hazard",
        "tensor": tensor,
        "layers": layers,
        "columns": {l: comp[l]["columns"] for l in layers},
        "deltas": {l: comp[l]["delta"] for l in layers},
        "directions": {
            l: (
                u_res[l].float().cpu()
                if l in u_res
                else torch.zeros(d_model)
            )
            for l in layers
        },
        "alphas": {l: float(scale) for l in layers},
        "params": params or {"op": {"op": "hazard"}},
        "stats": {
            l: {
                "n_cols": len(comp[l]["columns"]),
                "delta_fro": round(float(comp[l]["delta"].norm()), 4),
            }
            for l in layers
        },
    }


def group_norm(group: dict) -> float:
    """Frobenius norm of the composed edit across all layers/columns."""
    tot = sum(float(d.pow(2).sum()) for d in group["deltas"].values())
    return tot ** 0.5


def apply_group(harness, group: dict):
    """Apply a hazard group in place; returns (weight, orig) pairs.

    Same contract as ``search.apply_candidate``: deltas are stored fp32
    and cast to the weight's device/dtype only at the indexed write, and
    the apply is transactional — an exception mid-apply restores every
    layer already written before propagating.
    """
    applied = []
    try:
        with torch.no_grad():
            for l in group["layers"]:
                W = harness.layer_weight(l, group["tensor"])
                orig = W.detach().clone()
                idx = torch.as_tensor(
                    group["columns"][l], dtype=torch.long, device=W.device
                )
                W[:, idx] += group["deltas"][l].T.to(W.device, W.dtype)
                applied.append((W, orig))
    except Exception:
        srch._rollback(applied)
        raise
    return applied


# --- controls --------------------------------------------------------------------


def random_theta(theta: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Random coefficients — equal-norm random-update control."""
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(theta.shape, generator=g).to(theta.dtype)
    return t * (theta.norm() / t.norm().clamp_min(1e-12))
