"""Calibration-aware mixed-precision bit allocation.

A small validation/calibration pass estimates each input channel's second
moment; a greedy marginal-benefit allocator then spends a fixed average
payload-bit budget where the activation-weighted quantization error is
largest.  The procedure is validation-only, deterministic, and changes
only bit widths — never the benchmark protocol.
"""

from __future__ import annotations

import torch

from . import quant
from .gptq import POSITIONS, _backbone, _encode_prompt

POS_BY_TENSOR = {
    t: pos for pos, _hook, members in POSITIONS for t in members
}


@torch.no_grad()
def capture_channel_moments(
    harness,
    prompts,
    *,
    positions=POSITIONS,
    batch_seqs: int = 8,
) -> dict:
    """Streaming ``E[x_j^2]`` per shared input position.

    Returns ``{position: {layer: diag[d_in]}}``.  Unlike the full capture
    store this retains only one vector per module, so the allocation probe
    costs one calibration forward but no lane-lifetime activation memory.
    """
    layers = list(range(harness.num_layers))
    store = {}
    hooks = []

    def mk(pos, layer):
        def hook(_mod, inp):
            x = inp[0] if isinstance(inp, (tuple, list)) else inp
            x = x.detach()
            lens = getattr(mk, "lens", None)
            if x.dim() >= 3 and lens is not None and x.shape[0] == len(lens) > 1:
                xs = [x[b, :n].reshape(-1, x.shape[-1])
                      for b, n in enumerate(lens)]
                x = torch.cat(xs, dim=0)
            else:
                x = x.reshape(-1, x.shape[-1])
            x = x.to("cpu", torch.float32)
            ss, n = store[pos][layer]
            store[pos][layer] = (ss + (x * x).sum(0), n + x.shape[0])
        return hook

    fwd = harness.model
    fwd_layers = getattr(getattr(fwd, "model", fwd), "layers", harness.layers)
    for pos, hook_mod, _members in positions:
        for layer in layers:
            obj = fwd_layers[layer]
            for a in hook_mod.split("."):
                obj = getattr(obj, a)
            store.setdefault(pos, {})[layer] = (
                torch.zeros(
                    obj.weight.shape[1], dtype=torch.float32, device="cpu"), 0)
            hooks.append(obj.register_forward_pre_hook(mk(pos, layer)))
    try:
        seqs = [_encode_prompt(harness, p) for p in prompts]
        dev = torch.device(harness.device)
        width = max(1, int(batch_seqs or len(seqs) or 1))
        pad = int(getattr(harness.tokenizer, "pad_token_id", 0) or 0)
        try:
            for i0 in range(0, len(seqs), width):
                chunk = seqs[i0:i0 + width]
                lens = [int(e.shape[-1]) for e in chunk]
                mk.lens = lens
                ids = torch.full(
                    (len(chunk), max(lens)), pad, dtype=torch.long,
                    device=dev)
                mask = torch.zeros_like(ids)
                for b, e in enumerate(chunk):
                    ids[b, :e.shape[-1]] = e[0].to(dev)
                    mask[b, :e.shape[-1]] = 1
                _backbone(fwd)(ids, attention_mask=mask)
        except (RuntimeError, TypeError, ValueError, AttributeError):
            # Minimal/test models often accept only input_ids.  Drop any
            # partial batched accumulation and run the same prompts one at
            # a time; TimeoutError must propagate to the bench budget.
            for pos, per in store.items():
                for layer, (ss, _n) in per.items():
                    store[pos][layer] = (torch.zeros_like(ss), 0)
            mk.lens = [1]
            for e in seqs:
                _backbone(fwd)(e)
    finally:
        for h in hooks:
            h.remove()
    return {
        pos: {l: ss / max(1, n) for l, (ss, n) in per.items()}
        for pos, per in store.items()
    }


def error_masses(
    W: torch.Tensor,
    diag: torch.Tensor,
    bits: tuple[int, ...] = (2, 3, 4, 5, 8),
    *,
    group_size: int = 128,
    max_cols: int = 512,
) -> dict[int, float]:
    """Activation-weighted affine-quantization error per bit width.

    Columns are deterministically stride-subsampled when wider than
    ``max_cols``; the estimator is the diagonal-Gram approximation
    ``sum_j E[x_j^2] ||E[:,j]||^2`` (cross-channel covariance is the term
    GPTQ itself accounts for — this probe only ranks tensors).
    """
    d = W.shape[1]
    if d > max_cols:
        idx = torch.linspace(
            0, d - 1, max_cols, device="cpu").round().long()
    else:
        idx = torch.arange(d, device="cpu")
    Ws = W.detach().to("cpu", torch.float32)[:, idx]
    dg = diag.detach().to("cpu", torch.float32)[idx]
    out = {}
    for b in bits:
        _q, dq = quant.quantize_tensor(
            Ws, int(b), scheme="affine", group_size=group_size)
        E = (Ws - dq.float())
        out[int(b)] = float(((E * E).sum(0) * dg).sum())
    return out


def greedy_bit_allocation(
    masses: dict[str, dict[int, float]],
    sizes: dict[str, int],
    target_bits: float,
    *,
    min_bits: int = 2,
    allowed: tuple[int, ...] = (2, 3, 4, 5, 8),
) -> dict:
    """Greedy marginal benefit-per-bit allocation under a mean-bit budget."""
    allowed = tuple(sorted(int(b) for b in allowed))
    cur = {n: min_bits for n in masses}
    total_params = sum(int(sizes[n]) for n in masses)
    budget = float(target_bits) * total_params
    used = sum(min_bits * int(sizes[n]) for n in masses)
    upgrades = 0
    while True:
        best = None
        for n, cur_b in cur.items():
            nxt = next((b for b in allowed if b > cur_b), None)
            if nxt is None:
                continue
            cost = (nxt - cur_b) * int(sizes[n])
            if used + cost > budget + 1e-9:
                continue
            benefit = masses[n].get(cur_b, 0.0) - masses[n].get(nxt, 0.0)
            ratio = benefit / max(1, cost)
            cand = (ratio, benefit, -cost, n, nxt, cost)
            if best is None or cand > best:
                best = cand
        if best is None or best[1] <= 0.0:
            break
        _ratio, _benefit, _negcost, n, nxt, cost = best
        cur[n] = nxt
        used += cost
        upgrades += 1
    return {
        "bits_map": cur,
        "mean_bits": used / max(1, total_params),
        "target_bits": float(target_bits),
        "budget_bits": budget,
        "n_upgrades": upgrades,
    }


def activation_aware_bits_map(
    harness,
    prompts,
    target_bits: float,
    *,
    bits: tuple[int, ...] = (2, 3, 4, 5, 8),
    group_size: int = 128,
    batch_seqs: int = 8,
    max_cols: int = 512,
) -> dict:
    """Capture moments and allocate tensor-specific bit widths."""
    moments = capture_channel_moments(
        harness, prompts, batch_seqs=batch_seqs)
    masses, sizes = {}, {}
    for name, W in quant.iter_quantizable(harness):
        t = name.split(".", 1)[1]
        layer = int(name.split(".", 1)[0])
        pos = POS_BY_TENSOR.get(t)
        diag = (moments.get(pos) or {}).get(layer)
        if diag is None:
            continue
        masses[name] = error_masses(
            W, diag, bits, group_size=group_size, max_cols=max_cols)
        sizes[name] = W.numel()
    out = greedy_bit_allocation(
        masses, sizes, target_bits, min_bits=min(bits), allowed=bits)
    out["masses"] = masses
    out["sizes"] = sizes
    return out


def capture_fisher(harness, prompts, *, batch_seqs: int = 4) -> dict:
    """Diagonal empirical Fisher ``E[(∂ℓ/∂W)²]`` of the model's own
    next-token loss on the calibration rows, per quantizable weight.

    ``½·Σ F ⊙ ΔW²`` is the second-order loss increase a weight error
    ``ΔW`` causes — unlike the activation-diagonal probe it sees how an
    error propagates to the output (the SqueezeLLM sensitivity).
    """
    model = harness.model
    named = list(quant.iter_quantizable(harness))
    params = [W for _n, W in named]
    flags = [W.requires_grad for W in params]
    fisher = [torch.zeros_like(W, dtype=torch.float32) for W in params]
    dev = torch.device(harness.device)
    seqs = [_encode_prompt(harness, p) for p in prompts]
    try:
        for W in params:
            W.requires_grad_(True)
        for i0 in range(0, len(seqs), max(1, int(batch_seqs))):
            chunk = seqs[i0:i0 + batch_seqs]
            n = min(int(e.shape[-1]) for e in chunk)
            ids = torch.cat([e[:, :n] for e in chunk]).to(dev)
            loss = model(ids, labels=ids).loss * len(chunk)
            grads = torch.autograd.grad(loss, params)
            for f, g in zip(fisher, grads):
                f.add_(g.float().pow(2))
    finally:
        for W, fl in zip(params, flags):
            W.requires_grad_(fl)
    return {n: f for (n, _W), f in zip(named, fisher)}


@torch.no_grad()
def fisher_masses(W, F, bits, *, group_size: int, rot_kind=None,
                  rot_seed: int = 0) -> dict[int, float]:
    """``Σ F ⊙ (W − Q_b(W))²`` per bit width, with the deployed
    (optionally rotated) group-affine round-to-nearest error."""
    dt = torch.float32
    Wf = W.detach().to(dt)
    R = (quant.rotation_matrix(W.shape[1], seed=rot_seed, device=W.device,
                               kind=rot_kind).to(dt)
         if rot_kind else None)
    Wr = Wf @ R if R is not None else Wf
    out = {}
    for b in bits:
        _q, dq = quant.quantize_tensor(
            Wr, int(b), scheme="affine", group_size=group_size)
        dq = dq.to(dt)
        E = Wf - (dq @ R.T if R is not None else dq)
        out[int(b)] = float((F.to(W.device) * E * E).sum())
    return out


def fisher_bits_map(harness, prompts, target_bits: float, *,
                    bits=(3, 4), group_size: int = 128, rot_kind=None,
                    rot_seed: int = 0, batch_seqs: int = 2) -> dict:
    """Fisher-sensitivity bit allocation under a mean-bit budget."""
    fisher = capture_fisher(harness, prompts, batch_seqs=batch_seqs)
    masses, sizes = {}, {}
    for name, W in quant.iter_quantizable(harness):
        masses[name] = fisher_masses(
            W, fisher.pop(name), bits, group_size=group_size,
            rot_kind=rot_kind, rot_seed=rot_seed)
        sizes[name] = W.numel()
    out = greedy_bit_allocation(
        masses, sizes, target_bits, min_bits=min(bits), allowed=bits)
    out["masses"] = masses
    out["sizes"] = sizes
    return out
