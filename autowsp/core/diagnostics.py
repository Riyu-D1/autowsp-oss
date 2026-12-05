"""Diagnostics: loop detection, fault directions, SVD, unembedding projection.

Everything here compresses model internals into small JSON-friendly dicts —
raw weights and activations never leave the runtime.
"""

from __future__ import annotations

import json
import math

import torch

# Sample labels
PASS = "pass"
LOOP = "loop"
TIMEOUT = "timeout"


# --- loop / timeout detection -------------------------------------------


def ngram_loop_detected(
    token_ids,
    ngram: int = 8,
    min_repeats: int = 3,
) -> bool:
    """True when any n-gram of length ``ngram`` occurs >= ``min_repeats`` times."""
    ids = [int(t) for t in token_ids]
    if len(ids) < ngram * min_repeats:
        return False
    counts: dict[tuple[int, ...], int] = {}
    for i in range(len(ids) - ngram + 1):
        key = tuple(ids[i : i + ngram])
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= min_repeats:
            return True
    return False


def classify_generation(
    new_ids,
    eos_token_id: int | None,
    max_new_tokens: int,
    ngram: int = 8,
    min_repeats: int = 3,
) -> str:
    """Label a generated continuation as 'loop', 'timeout', or 'pass'.

    Loops are checked first: a repetitive continuation also exhausts the
    token budget, but it is the loop we want to diagnose.
    """
    ids = [int(t) for t in new_ids]
    if ngram_loop_detected(ids, ngram=ngram, min_repeats=min_repeats):
        return LOOP
    hit_limit = len(ids) >= max_new_tokens
    has_eos = eos_token_id is not None and eos_token_id in ids
    if hit_limit and not has_eos:
        return TIMEOUT
    return PASS


# --- fault direction ------------------------------------------------------


def repeated_ngram_positions(token_ids, ngram: int = 8) -> list[bool]:
    """Mask: True for tokens inside an n-gram that repeats an earlier one.

    Auto-labels positions for contrastive direction finding — a token is
    "repeated" iff any n-gram spanning it already occurred earlier in the
    same sequence (hedwigai-style repeated-16-gram labelling).
    """
    ids = [int(t) for t in token_ids]
    mask = [False] * len(ids)
    seen: set[tuple[int, ...]] = set()
    for i in range(len(ids) - ngram + 1):
        key = tuple(ids[i : i + ngram])
        if key in seen:
            for t in range(i, i + ngram):
                mask[t] = True
        else:
            seen.add(key)
    return mask


def contrast_direction(
    pos_acts: torch.Tensor, neg_acts: torch.Tensor, method: str = "diff_of_means"
) -> torch.Tensor:
    """Fault direction from labelled activations [n, d].

    ``diff_of_means``: mean(pos) - mean(neg). ``pca``: top principal
    component of the positive activations, sign-aligned with diff-of-means.
    """
    if pos_acts.ndim != 2 or neg_acts.ndim != 2:
        raise ValueError("pos_acts and neg_acts must be [n, d]")
    diff = pos_acts.mean(0) - neg_acts.mean(0)
    if method == "diff_of_means":
        return diff
    if method == "pca":
        centered = pos_acts - pos_acts.mean(0, keepdim=True)
        _u, _s, vh = torch.linalg.svd(centered.float(), full_matrices=False)
        u = vh[0]
        return u if torch.dot(u, diff) >= 0 else -u
    raise ValueError(f"unknown direction method {method!r}")


@torch.no_grad()
def find_direction(
    harness,
    sequences: list[list[int]],
    ngram: int = 8,
    kinds: tuple[str, ...] = ("residual", "ffn_in"),
    method: str = "diff_of_means",
    layer_range: range | None = None,
) -> dict:
    """Per-layer fault direction from auto-labelled sequence positions.

    ``sequences`` are full token-id lists (prompt + generation). One forward
    pass each; positions inside repeated n-grams are positive, all others
    negative. Returns per-layer directions per hook ``kind``, adjacent-layer
    cosine similarities, and the mean positive activation per layer (used
    for column ranking).
    """
    rng = layer_range or range(harness.num_layers)
    pos: dict[str, dict[int, list[torch.Tensor]]] = {k: {} for k in kinds}
    neg: dict[str, dict[int, list[torch.Tensor]]] = {k: {} for k in kinds}
    n_pos = n_neg = 0
    for seq in sequences:
        ids = torch.as_tensor(
            [int(t) for t in seq], dtype=torch.long, device="cpu")
        if ids.numel() < ngram + 1:
            continue
        mask = torch.as_tensor(
            repeated_ngram_positions(ids.tolist(), ngram=ngram),
            device="cpu")
        if not mask.any() or mask.all():
            continue  # need both classes
        cap = harness.capture(ids.unsqueeze(0).to(harness.device), layer_range=rng)
        n_pos += int(mask.sum())
        n_neg += int((~mask).sum())
        for key, acts in cap.items():
            layer_s, kind = key.split(".", 1)
            if kind not in kinds:
                continue
            layer = int(layer_s)
            a = acts[0].float()  # [t, d]
            pos[kind].setdefault(layer, []).append(a[mask])
            neg[kind].setdefault(layer, []).append(a[~mask])

    layers = sorted(pos[kinds[0]]) if pos[kinds[0]] else []
    u_by: dict[str, dict[int, torch.Tensor]] = {}
    mean_pos: dict[str, dict[int, torch.Tensor]] = {}
    cosines: dict[str, list[float]] = {}
    for kind in kinds:
        u_by[kind], mean_pos[kind] = {}, {}
        for layer in layers:
            if layer not in pos[kind]:
                continue
            p = torch.cat(pos[kind][layer])
            n = torch.cat(neg[kind][layer])
            u_by[kind][layer] = contrast_direction(p, n, method=method)
            mean_pos[kind][layer] = p.mean(0)
        cosines[kind] = [
            round(
                float(
                    torch.nn.functional.cosine_similarity(
                        u_by[kind][a], u_by[kind][b], dim=0
                    )
                ),
                4,
            )
            for a, b in zip(layers, layers[1:])
            if a in u_by[kind] and b in u_by[kind]
        ]
    return {
        "u": u_by,
        "mean_pos": mean_pos,
        "cosine_adjacent": cosines,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "layers": layers,
    }


def rank_columns(
    W: torch.Tensor,
    u: torch.Tensor,
    mean_act: torch.Tensor | None = None,
    k: int = 64,
) -> list[tuple[int, float]]:
    """Rank W's input columns by |ûᵀ W[:, j]| * mean activation.

    ``u`` lives in W's output space (residual stream for ``down_proj``);
    ``mean_act`` is the mean positive-position activation per column (the
    ffn_in activity the column gates). Returns ``(column, score)`` pairs,
    best first.
    """
    u_hat = (u.float() / (u.float().norm() + 1e-12)).cpu()
    Wf = W.float().cpu()
    scores = (u_hat @ Wf).abs()
    if mean_act is not None:
        scores = scores * mean_act.float().cpu().abs()
    top = torch.topk(scores, min(k, Wf.shape[1]))
    return [(int(i), float(s)) for s, i in zip(top.values, top.indices)]


@torch.no_grad()
def loop_propensity(
    harness,
    sequences: list[list[int]],
    u: torch.Tensor,
    layer: int,
    kind: str = "residual",
    ngram: int = 8,
) -> dict:
    """Mean projection on u at repeated vs new token positions (teacher-forced).

    A positive ``separation`` means the direction lights up exactly where the
    model repeats itself — evidence the direction is causally relevant.
    """
    u_hat = u.float() / (u.norm() + 1e-12)
    pos_proj, neg_proj = [], []
    for seq in sequences:
        ids = torch.as_tensor(
            [int(t) for t in seq], dtype=torch.long, device="cpu")
        if ids.numel() < ngram + 1:
            continue
        mask = torch.as_tensor(
            repeated_ngram_positions(ids.tolist(), ngram=ngram),
            device="cpu")
        if not mask.any() or mask.all():
            continue
        cap = harness.capture(
            ids.unsqueeze(0).to(harness.device), layer_range=range(layer, layer + 1)
        )
        acts = cap[f"{layer}.{kind}"][0].float()
        proj = acts @ u_hat
        pos_proj.append(proj[mask])
        neg_proj.append(proj[~mask])
    if not pos_proj:
        return {"mean_pos": 0.0, "mean_neg": 0.0, "separation": 0.0, "n_pos": 0}
    p = torch.cat(pos_proj).mean().item()
    n = torch.cat(neg_proj).mean().item()
    return {
        "mean_pos": round(p, 5),
        "mean_neg": round(n, 5),
        "separation": round(p - n, 5),
        "n_pos": int(sum(t.numel() for t in pos_proj)),
    }


@torch.no_grad()
def compute_input_covariance(
    harness, texts: list[str], kind: str = "ffn_in", layers: list[int] | None = None
) -> dict[int, torch.Tensor]:
    """K0 covariance of a hook kind's activations on neutral texts.

    Returns ``{layer: K0}`` where ``K0 = mean_t x_t x_tᵀ`` over all token
    positions — the preserved-knowledge key covariance an AlphaEdit-style
    null projector is built from.
    """
    layers = sorted(layers if layers is not None else range(harness.num_layers))
    rng = range(layers[0], layers[-1] + 1)
    sums: dict[int, torch.Tensor] = {}
    n_tok = 0
    for t in texts:
        ids = harness.encode(t)
        cap = harness.capture(ids.to(harness.device), layer_range=rng)
        n_tok += ids.shape[1]
        for l in layers:
            X = cap[f"{l}.{kind}"][0].float()  # [t, d]
            sums[l] = sums.get(l, 0) + X.T @ X
    return {l: sums[l] / max(n_tok, 1) for l in layers}


def rollout_status(
    harness,
    prompts: list[str],
    max_new_tokens: int = 128,
    ngram: int = 8,
    min_repeats: int = 3,
) -> dict:
    """Short greedy rollouts; pass/loop/timeout rates over ``prompts``.

    ``fail_rate`` is the fraction that did not terminate cleanly (loop or
    timeout) — the proxy objective the timeout-heavy workloads need, since
    ``loop_rate`` alone misses pure overruns.
    """
    eos = getattr(harness.tokenizer, "eos_token_id", None)
    gen_batch = getattr(harness, "generate_batch", None)
    new_ids_all = (
        gen_batch(prompts, max_new_tokens=max_new_tokens)
        if gen_batch
        else [harness.generate(p, max_new_tokens=max_new_tokens) for p in prompts]
    )
    statuses = [
        classify_generation(
            ids, eos, max_new_tokens, ngram=ngram, min_repeats=min_repeats
        )
        for ids in new_ids_all
    ]
    n = len(statuses)
    counts = {s: statuses.count(s) for s in (LOOP, TIMEOUT, PASS)}
    return {
        "loop_rate": counts[LOOP] / n if n else 0.0,
        "timeout_rate": counts[TIMEOUT] / n if n else 0.0,
        "pass_rate": counts[PASS] / n if n else 0.0,
        "fail_rate": (counts[LOOP] + counts[TIMEOUT]) / n if n else 0.0,
        "n_loop": counts[LOOP],
        "n_timeout": counts[TIMEOUT],
        "n_pass": counts[PASS],
        "n": n,
        "statuses": statuses,
    }


def rollout_loop_rate(
    harness,
    prompts: list[str],
    max_new_tokens: int = 128,
    ngram: int = 8,
    min_repeats: int = 3,
) -> dict:
    """Short greedy rollouts; fraction containing a repeated n-gram."""
    st = rollout_status(
        harness, prompts,
        max_new_tokens=max_new_tokens, ngram=ngram, min_repeats=min_repeats,
    )
    return {"loop_rate": st["loop_rate"], "n_loop": st["n_loop"], "n": st["n"]}


def _pooled(acts: torch.Tensor) -> torch.Tensor:
    """[b, t, d] -> [d] mean over positions (and batch)."""
    return acts.reshape(-1, acts.shape[-1]).mean(dim=0)


def fault_vectors_by_layer(
    captures: list[dict[str, torch.Tensor]],
    labels: list[str],
    kind: str = "residual",
) -> dict[int, torch.Tensor]:
    """Difference-in-means fault vector per layer.

    ``captures`` is a list of activation dicts from
    :meth:`ModelHarness.capture`; ``labels`` the matching
    pass/loop/timeout labels. The fault vector for layer ``i`` is
    ``mean(looping activations) - mean(passing activations)`` on the
    ``"<i>.<kind>"`` activations, pooled over positions and samples.
    """
    sums: dict[int, dict[str, list[torch.Tensor]]] = {}
    for cap, lab in zip(captures, labels):
        if lab not in (LOOP, PASS):
            continue
        for key, acts in cap.items():
            layer_s, k = key.split(".", 1)
            if k != kind:
                continue
            layer = int(layer_s)
            bucket = sums.setdefault(layer, {LOOP: [], PASS: []})
            bucket[lab].append(_pooled(acts))
    out: dict[int, torch.Tensor] = {}
    for layer, bucket in sums.items():
        if bucket[LOOP] and bucket[PASS]:
            out[layer] = torch.stack(bucket[LOOP]).mean(0) - torch.stack(bucket[PASS]).mean(0)
    return out


# --- logits / KL ------------------------------------------------------------


@torch.no_grad()
def sequence_logits(harness, texts: list[str]) -> list[torch.Tensor]:
    """Full-sequence logits [t, vocab] per text (CPU, float32)."""
    out = []
    for t in texts:
        ids = harness.encode(t)
        logits = harness.model(ids.to(harness.device)).logits
        out.append(logits[0].detach().to("cpu", torch.float32))
    return out


def kl_divergence_per_text(
    base_logits: list[torch.Tensor], other_logits: list[torch.Tensor]
) -> float:
    """Mean token-level KL(base || other) over aligned sequences."""
    total, n = 0.0, 0
    for lb, lo in zip(base_logits, other_logits):
        t = min(lb.shape[0], lo.shape[0])
        if t == 0:
            continue
        log_b = torch.log_softmax(lb[:t], dim=-1)
        log_o = torch.log_softmax(lo[:t], dim=-1)
        kl = (log_b.exp() * (log_b - log_o)).sum(-1)
        total += kl.sum().item()
        n += t
    return total / max(n, 1)


def kl_to_base(harness, texts: list[str], base_logits: list[torch.Tensor]) -> float:
    """KL between current weights and pre-captured base logits on ``texts``."""
    return kl_divergence_per_text(base_logits, sequence_logits(harness, texts))


@torch.no_grad()
def _completion_logprobs(harness, prompt_ids, gen_ids) -> torch.Tensor:
    """Log-probs [len(gen), vocab] predicting each completion token."""
    p = prompt_ids.reshape(-1).cpu()
    g = gen_ids.reshape(-1).cpu()
    ids = torch.cat([p, g]).unsqueeze(0).to(harness.device)
    logits = harness.model(ids).logits[0, p.numel() - 1: -1]
    return torch.log_softmax(logits.float(), dim=-1)


def _completion_nll(lp, gen_ids) -> float:
    return -float(lp.gather(-1, gen_ids.reshape(-1, 1).to(lp.device)).sum())


def _fidelity(rows, eos_rows, kl_fn, logprobs) -> dict:
    """Mean KL / ppl / EOS NLL over teacher-forced completion rows."""
    kl_sum, nll_sum, n, eos = 0.0, 0.0, 0, []
    for r, (_p, g) in enumerate(rows):
        if g.numel() == 0:
            continue
        lp = logprobs(r)
        kl_sum += kl_fn(r, lp)
        nll_sum += _completion_nll(lp, g)
        n += g.numel()
        if r in eos_rows:
            eos.append(-float(lp[-1, int(g[-1])]))
    n = max(n, 1)
    return {"kl": kl_sum / n, "ppl": math.exp(nll_sum / n),
            "eos_nll": sum(eos) / len(eos) if eos else None}


def teacher_topk(harness, rows, k: int = 64, eos_rows=()) -> dict:
    """Current-weights teacher on ``(prompt_ids, completion_ids)`` rows.

    ``topk`` holds the top-``k`` next-token log-probs per completion
    position — a 16 x 512-token teacher stays a few MB instead of the
    ~5 GB of full-vocab logits. ``fp`` is the teacher's own probe
    reading (KL 0 by definition).
    """
    topk = []

    def logprobs(r):
        lp = _completion_logprobs(harness, *rows[r])
        v, i = lp.topk(min(int(k), lp.shape[-1]), dim=-1)
        topk.append((v.cpu(), i.cpu()))
        return lp

    fp = _fidelity(rows, eos_rows, lambda r, lp: 0.0, logprobs)
    return {"topk": topk, "fp": fp}


def completion_probe(harness, rows, teacher, eos_rows=()) -> dict:
    """KL(teacher || current), perplexity and EOS NLL on teacher-forced
    completions.

    The KL is exact on the coarse-graining of both distributions into the
    teacher's top-k tokens plus one tail bucket — a lower bound on the
    full-vocab KL (data processing) that is tight when the teacher's
    mass sits in its top-k. ``ppl`` is exp of the mean NLL the current
    weights assign to the completion tokens. ``eos_nll`` is the mean NLL
    of the final token over ``eos_rows`` — the rows whose teacher answer
    ended with a natural EOS — so an artifact that stops ending its
    answers shows up even though EOS is a handful of the probe's tokens
    (None without such rows).
    """
    def kl(r, lp):
        tv, ti = teacher[r]
        qv = lp.gather(-1, ti.to(lp.device)).cpu()
        pb = tv.exp()
        tb = (1 - pb.sum(-1)).clamp_min(1e-12)
        tq = (1 - qv.exp().sum(-1)).clamp_min(1e-12)
        per = (pb * (tv - qv)).sum(-1) + tb * (tb.log() - tq.log())
        return float(per.clamp_min(0).sum())

    return _fidelity(
        rows, eos_rows, kl,
        lambda r: _completion_logprobs(harness, *rows[r]))


# --- dimensionality reduction ---------------------------------------------


def svd_top(W: torch.Tensor, k: int = 8):
    """Top-k singular values and right singular vectors of a 2-D weight."""
    _U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    return S[:k], Vh[:k]


def unembedding_projection(
    v: torch.Tensor,
    unembedding_W: torch.Tensor,
    tokenizer,
    k: int = 8,
) -> list[dict]:
    """Which tokens does direction ``v`` [d_model] amplify?

    Scores every vocab row of the unembedding matrix against ``v`` and
    returns the top-k amplified tokens.
    """
    scores = unembedding_W.float() @ v.float().to(unembedding_W.device)
    top = torch.topk(scores, min(k, scores.numel()))
    return [
        {"id": int(i), "token": tokenizer.decode([int(i)]), "score": round(float(s), 4)}
        for s, i in zip(top.values, top.indices)
    ]


# --- compact summaries ----------------------------------------------------


def inspect_weight(W: torch.Tensor, k: int = 8) -> dict:
    """Compact SVD summary of a weight tensor."""
    s, _vh = svd_top(W, k=k)
    total = torch.linalg.svdvals(W.float())
    energy = (s**2).sum() / (total**2).sum()
    return {
        "shape": list(W.shape),
        "top_singular_values": [round(float(x), 4) for x in s],
        "top_k_energy_fraction": round(float(energy), 4),
    }


def summarize_fault(v: torch.Tensor, layer: int, unembedding_W, tokenizer, k: int = 8) -> dict:
    """Compact description of one fault vector."""
    return {
        "layer": layer,
        "norm": round(float(v.norm()), 4),
        "top_amplified_tokens": unembedding_projection(v, unembedding_W, tokenizer, k=k),
    }


def compact_json(obj) -> str:
    """Deterministic, token-cheap JSON."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
