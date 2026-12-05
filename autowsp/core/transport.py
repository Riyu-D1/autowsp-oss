"""Wasserstein Output-Transport (WOT) edit — a closed-form activation-law
transplant.

A different mechanism from everything else in the toolbox: instead of
removing a fault *direction* (output_proj/rank1/null_proj), damping
columns, or storing a key->value pair, WOT *transports the output law* of
a weight tensor. Positions inside repeated n-grams are "loop" states, all
others "clean" states. For one tensor we measure the tensor's *output*
activations ``y = W x`` on both populations and fit the closed-form
Gaussian Wasserstein-2 transport map ``T(y) = y A + b`` that carries the
loop output law onto the clean output law. The weight edit is then the
ridge-regression solution of::

    min_D  || X_l (W+D)^T - T(X_l W^T) ||^2  +  g || X_c (W+D)^T - X_c W^T ||^2  +  l ||D||^2

i.e. a linear solve over two input Gram matrices — no gradients, no
sampling. The gamma term pins clean-state outputs in place; the ridge
lambda bounds the drift, so the edit cannot explode to satisfy the
transport. Edits land on the top-k input columns ranked by
|mean(x_loop) - mean(x_clean)|, so the result serialises into the same
``.wsp`` group shape as every other patch.
"""

from __future__ import annotations

import torch

from . import diagnostics as dg
from .harness import TENSOR_INPUT_KIND, TENSOR_OUTPUT_KIND


def _mask_for(ids: torch.Tensor, ngram: int) -> torch.Tensor | None:
    """Repeated-n-gram loop mask; None when the sequence has one class."""
    mask = torch.as_tensor(dg.repeated_ngram_positions(ids.tolist(), ngram=ngram))
    if not mask.any() or mask.all():
        return None
    return mask


def _moments_update(acc: dict, x: torch.Tensor, key: str) -> None:
    """Streaming first/second moments of row vectors ``x`` [n, d]."""
    acc[f"sum_{key}"] = acc.get(f"sum_{key}", 0) + x.sum(0).double()
    acc[f"sq_{key}"] = acc.get(f"sq_{key}", 0) + (x.T @ x).double()
    acc[f"n_{key}"] = acc.get(f"n_{key}", 0) + x.shape[0]


def _mean_cov(acc: dict, key: str, d: int):
    """(mean, covariance) from accumulated moments."""
    n = max(acc.get(f"n_{key}", 0), 1)
    mean = acc[f"sum_{key}"] / n
    cov = acc[f"sq_{key}"] / n - torch.outer(mean, mean)
    return mean, cov + 1e-8 * torch.eye(d, dtype=cov.dtype)


@torch.no_grad()
def collect_moments(
    harness,
    sequences: list[list[int]],
    tensor: str,
    layers: list[int],
    ngram: int = 8,
) -> dict[int, dict]:
    """Loop/clean input and output moments for ``tensor`` at ``layers``.

    One teacher-forced pass per sequence. Returns per layer the streaming
    moments of the tensor's input (``x_l``, ``x_c``) and output
    (``y_l``, ``y_c``) activations at repeated-ngram vs clean positions.
    """
    kind_in = TENSOR_INPUT_KIND[tensor]
    kind_out = TENSOR_OUTPUT_KIND[tensor]
    lo, hi = min(layers), max(layers)
    acc: dict[int, dict] = {l: {} for l in layers}
    for seq in sequences:
        ids = torch.as_tensor([int(t) for t in seq], dtype=torch.long)
        if ids.numel() < ngram + 1:
            continue
        mask = _mask_for(ids, ngram)
        if mask is None:
            continue
        cap = harness.capture(
            ids.unsqueeze(0).to(harness.device), layer_range=range(lo, hi + 1)
        )
        for l in layers:
            x = cap[f"{l}.{kind_in}"][0].float()
            y = cap[f"{l}.{kind_out}"][0].float()
            _moments_update(acc[l], x[mask], "x_l")
            _moments_update(acc[l], x[~mask], "x_c")
            _moments_update(acc[l], y[mask], "y_l")
            _moments_update(acc[l], y[~mask], "y_c")
    return {l: a for l, a in acc.items() if a.get("n_x_l") and a.get("n_x_c")}


def _sqrtm(S: torch.Tensor, eps: float) -> torch.Tensor:
    w, v = torch.linalg.eigh(S)
    w = w.clamp_min(eps)
    return (v * w.sqrt()) @ v.T


def _inv_sqrtm(S: torch.Tensor, eps: float) -> torch.Tensor:
    w, v = torch.linalg.eigh(S)
    w = w.clamp_min(eps)
    return (v * w.rsqrt()) @ v.T


def gauss_transport(acc: dict, rel_tol: float = 1e-3, eps: float = 1e-10):
    """Closed-form W2 map ``T(y) = y A + b``, loop output law -> clean law.

    ``A`` is the symmetric Bures map
    ``S_l^{-1/2} (S_l^{1/2} S_c S_l^{1/2})^{1/2} S_l^{-1/2}`` computed **only
    on the measured subspace**: eigvecs of ``S_l`` with eigenvalue above
    ``rel_tol * eig_max``. On the unmeasured complement the map is the
    identity — the edit never transports what it never saw. ``b`` shifts
    the mean. ``fit_err`` is the relative Frobenius mismatch
    ``||A S_l A - S_c|| / ||S_c||`` inside the measured subspace — a sanity
    check on the Gaussian assumption (reported, never hidden).
    """
    mu_l, s_l = _mean_cov(acc, "y_l", acc["y_l_dim"])
    mu_c, s_c = _mean_cov(acc, "y_c", acc["y_c_dim"])
    # float64 eigensolves are CPU-only on every backend — normalise here so
    # a device-resident moment accumulator cannot reach eigh unprepared.
    mu_l, mu_c = mu_l.double().cpu(), mu_c.double().cpu()
    s_l, s_c = s_l.double().cpu(), s_c.double().cpu()
    w, V = torch.linalg.eigh(s_l)
    keep = w > rel_tol * w.max().clamp_min(eps)
    Vk = V[:, keep]
    sk_l = Vk.T @ s_l @ Vk          # loop cov, measured subspace only
    sk_c = Vk.T @ s_c @ Vk          # clean cov, same basis
    l_half = _sqrtm(sk_l, eps)
    l_inv = _inv_sqrtm(sk_l, eps)
    mid = _sqrtm(l_half @ sk_c @ l_half, eps)
    A_k = l_inv @ mid @ l_inv        # Bures map in the subspace
    d = s_l.shape[0]
    P = Vk @ Vk.T
    A64 = Vk @ A_k @ Vk.T + (torch.eye(d, dtype=torch.float64) - P)
    resid = (A_k @ sk_l @ A_k - sk_c).norm() / sk_c.norm().clamp_min(1e-12)
    A = A64.float()
    b = (mu_c - mu_l @ A64).float()
    return A, b, float(resid), mu_l.float(), mu_c.float()


@torch.no_grad()
def collect_cross(
    harness,
    sequences: list[list[int]],
    tensor: str,
    layers: list[int],
    transport: dict[int, tuple],
    ngram: int = 8,
) -> dict[int, dict]:
    """Second pass: input Grams and the transport-residual cross term.

    For each layer accumulates ``G_l = X_l^T X_l``, ``G_c = X_c^T X_c``
    and ``B = X_l^T (T(Y_l) - Y_l)`` — everything ``solve_delta`` needs,
    without storing the activations themselves.
    """
    kind_in = TENSOR_INPUT_KIND[tensor]
    kind_out = TENSOR_OUTPUT_KIND[tensor]
    lo, hi = min(layers), max(layers)
    acc: dict[int, dict] = {l: {} for l in layers}
    for seq in sequences:
        ids = torch.as_tensor([int(t) for t in seq], dtype=torch.long)
        if ids.numel() < ngram + 1:
            continue
        mask = _mask_for(ids, ngram)
        if mask is None:
            continue
        cap = harness.capture(
            ids.unsqueeze(0).to(harness.device), layer_range=range(lo, hi + 1)
        )
        for l in layers:
            if l not in transport:
                continue
            x = cap[f"{l}.{kind_in}"][0].float()
            y = cap[f"{l}.{kind_out}"][0].float()
            A, b = transport[l][0], transport[l][1]
            r = (y[mask] @ A + b) - y[mask]  # T(y) - y on loop states
            xl, xc = x[mask], x[~mask]
            _moments_update(acc[l], xl, "g_l")
            _moments_update(acc[l], xc, "g_c")
            acc[l]["b"] = acc[l].get("b", 0) + (xl.T @ r).double()
    return {l: a for l, a in acc.items() if "b" in a}


def solve_delta(
    acc: dict,
    lam_rel: float = 1e-2,
    gamma: float = 1.0,
    cols: list[int] | None = None,
) -> torch.Tensor:
    """Ridge solve for the column delta ``[K, d_out]`` (patch format).

    ``D^T = (G_l + g G_c + l I)^{-1} X_l^T R`` restricted to ``cols``;
    ``lam`` is relative to the mean Gram diagonal so it is dimension- and
    scale-free. Returns deltas in the ``.wsp`` per-column layout.
    """
    g_l = acc["sq_g_l"].cpu().double()
    g_c = acc["sq_g_c"].cpu().double()
    B = acc["b"].cpu().double()
    d = g_l.shape[0]
    idx = (
        torch.as_tensor(cols, dtype=torch.long)
        if cols is not None
        else torch.arange(d)
    )
    G = g_l[idx][:, idx] + gamma * g_c[idx][:, idx]
    lam = lam_rel * torch.diagonal(G).mean().clamp_min(1e-12)
    sol = torch.linalg.solve(G + lam * torch.eye(len(idx), dtype=G.dtype), B[idx])
    return sol.float()  # [K, d_out] — row j is column cols[j]'s delta


def transport_columns(acc: dict, k: int) -> list[int]:
    """Top-k input columns by |mean(x_loop) - mean(x_clean)|."""
    d = acc["sq_x_l"].shape[0]
    mu_l = acc["sum_x_l"] / max(acc["n_x_l"], 1)
    mu_c = acc["sum_x_c"] / max(acc["n_x_c"], 1)
    diff = (mu_l - mu_c).abs()
    top = torch.topk(diff, min(k, d))
    return sorted(int(i) for i in top.indices)


def wot_surface(
    harness,
    sequences: list[list[int]],
    tensor: str,
    layers: list[int],
    *,
    ngram: int = 8,
) -> dict:
    """The model-expensive part of a WOT fit — collected once.

    Two streaming passes over ``sequences`` (loop/clean moments, then the
    transport-residual cross term). The result is ridge-strength
    independent: sweeping ``lam_rel`` afterwards is a per-layer linear
    solve, not another pair of forward passes — callers tuning kappa must
    hold the surface and call :func:`wot_group` per candidate.
    """
    moms = collect_moments(harness, sequences, tensor, layers, ngram=ngram)
    if not moms:
        return {"error": "no loop/clean contrast in the provided sequences"}
    for l, a in moms.items():
        a["y_l_dim"] = a["sq_y_l"].shape[0]
        a["y_c_dim"] = a["sq_y_c"].shape[0]
    transport = {l: gauss_transport(a) for l, a in moms.items()}
    cross = collect_cross(
        harness, sequences, tensor, list(transport), transport, ngram=ngram
    )
    if not cross:
        return {"error": "no loop/clean contrast in the provided sequences"}
    return {"moms": moms, "transport": transport, "cross": cross}


def wot_group(
    surf: dict,
    tensor: str,
    *,
    k: int = 256,
    lam_rel: float = 1e-2,
    gamma: float = 1.0,
    directions: dict | None = None,
) -> dict:
    """Assemble a ``.wsp``-shaped WOT group from a collected surface."""
    moms, transport, cross = surf["moms"], surf["transport"], surf["cross"]
    d_in = next(iter(moms.values()))["sq_x_l"].shape[0]
    layers_out = sorted(cross)
    columns, deltas, dirs, alphas, stats = {}, {}, {}, {}, {}
    for l in layers_out:
        cols = transport_columns(moms[l], min(k, d_in))
        delta = solve_delta(cross[l], lam_rel=lam_rel, gamma=gamma, cols=cols)
        columns[l] = cols
        deltas[l] = delta
        u_res = (directions or {}).get("u", {}).get("residual", {})
        dirs[l] = (
            u_res[l].float().cpu()
            if l in u_res
            else transport[l][3]  # fall back to the loop-output mean
        )
        alphas[l] = float(lam_rel)
        stats[l] = {
            "n_loop": int(moms[l]["n_x_l"]),
            "n_clean": int(moms[l]["n_x_c"]),
            "transport_fit_err": round(transport[l][2], 4),
            "delta_fro": round(float(deltas[l].norm()), 4),
        }
    return {
        "op": "wot",
        "tensor": tensor,
        "layers": layers_out,
        "columns": columns,
        "deltas": deltas,
        "directions": dirs,
        "alphas": alphas,
        "params": {
            "op": {"op": "wot", "lam_rel": lam_rel, "gamma": gamma, "k": k},
            "mechanism": "wasserstein_output_transport",
        },
        "stats": stats,
    }


def wot_groups(
    harness,
    sequences: list[list[int]],
    tensor: str,
    layers: list[int],
    *,
    ngram: int = 8,
    k: int = 256,
    lam_rel: float = 1e-2,
    gamma: float = 1.0,
    directions: dict | None = None,
) -> dict:
    """Build a ``.wsp``-shaped edit group: the WOT delta per layer.

    Two streaming passes over ``sequences`` (same labelling rule as
    ``find_direction``); returns a group dict compatible with
    ``dsl.apply_groups`` / ``patchfile.save_patch`` plus fit stats.
    """
    surf = wot_surface(harness, sequences, tensor, layers, ngram=ngram)
    if "error" in surf:
        return surf
    return wot_group(surf, tensor, k=k, lam_rel=lam_rel, gamma=gamma,
                     directions=directions)


def apply_wot(harness, group: dict):
    """Apply a WOT group in place; returns (weight, orig) pairs.

    Transactional: an exception mid-apply restores every layer already
    written (reverse order) before propagating.
    """
    from . import search as srch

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
