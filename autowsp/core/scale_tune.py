"""Activation-weighted scale/zero correction for affine quantized weights.

GPTQ-style rounding chooses integer codes with error feedback, but the
fp scale/zero metadata is still a least-squares object: once the codes
are fixed, the deployed dequantized value in each group is affine in
those metadata, ``w_q = s c + b`` with ``b = -s z``.  This module solves
the resulting two-parameter ridge problem per (row, group) against the
calibration Gram — a closed-form, one-shot analogue of the scale tuning
stage in OmniQuant/EfficientQAT, with no gradient steps and no extra
stored bytes.
"""

from __future__ import annotations

import torch


def _as_float64(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(device="cpu", dtype=torch.float64)


def tune_affine_scales(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    H: torch.Tensor,
    W_ref: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    ridge: float = 1e-8,
    clamp_zero: bool = True,
) -> dict:
    """Closed-form activation-weighted tune of one tensor's scale/zero grid.

    ``codes``/``scales``/``zeros`` are in the same coordinate system as
    ``W_ref`` and ``H`` (for a rotated GPTAQ artifact: rotated weight
    space, original column order).  ``H`` is the calibration input Gram
    ``E[x x^T]`` in that coordinate system; only its group-diagonal
    blocks enter the independent per-group solves.  Returns updated
    fp32 metadata plus the weighted-error reduction measured on the
    calibration objective itself.
    """
    if codes.shape != W_ref.shape:
        raise ValueError(
            f"codes shape {tuple(codes.shape)} != W_ref {tuple(W_ref.shape)}")
    if H.shape[0] != H.shape[1] or H.shape[0] != codes.shape[1]:
        raise ValueError("H must be square with side equal to input width")
    rows, d_in = codes.shape
    ng = scales.shape[-1]
    if zeros.shape != scales.shape or ng != (d_in + group_size - 1) // group_size:
        raise ValueError("scale/zero grid does not match group_size")

    C0 = _as_float64(codes)
    W = _as_float64(W_ref)
    Hd = _as_float64(H)
    Hd = 0.5 * (Hd + Hd.T)
    S = _as_float64(scales).clone()
    Z = _as_float64(zeros).clone()
    qmax = float((1 << int(bits)) - 1)
    before = after = 0.0
    changed = skipped = 0

    for gi in range(ng):
        j0, j1 = gi * group_size, min(d_in, (gi + 1) * group_size)
        width = j1 - j0
        C = C0[:, j0:j1]
        Wr = W[:, j0:j1]
        G = Hd[j0:j1, j0:j1].contiguous()
        q0 = (C - Z[:, gi].unsqueeze(1)) * S[:, gi].unsqueeze(1)
        D0 = Wr - q0
        before += float((D0 @ G * D0).sum())

        CG = C @ G
        WG = Wr @ G
        cc = (CG * C).sum(1)
        c1 = CG.sum(1)
        cw = (CG * Wr).sum(1)
        one1 = float(G.sum())
        ow = WG.sum(1)
        A = torch.empty(rows, 2, 2, dtype=torch.float64, device="cpu")
        A[:, 0, 0] = cc
        A[:, 0, 1] = c1
        A[:, 1, 0] = c1
        A[:, 1, 1] = one1
        rhs = torch.stack((cw, ow), dim=1)
        floor = ridge * torch.diagonal(A, dim1=1, dim2=2).mean(dim=1).clamp_min(1e-12)
        A[:, 0, 0] += floor
        A[:, 1, 1] += floor
        try:
            sol = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)
        except torch.linalg.LinAlgError:
            sol = torch.full(
                (rows, 2), float("nan"), dtype=torch.float64, device="cpu")

        a_new, z_new = S[:, gi].clone(), Z[:, gi].clone()
        for r in range(rows):
            a, b = float(sol[r, 0]), float(sol[r, 1])
            if not (torch.isfinite(sol[r]).all().item()) or a <= 1e-12:
                skipped += 1
                continue
            z = -b / a
            if clamp_zero and not 0.0 <= z <= qmax:
                z = min(max(z, 0.0), qmax)
                v = C[r] - z
                den = float((v @ G * v).sum())
                num = float((v @ G * Wr[r]).sum())
                if den <= 1e-14:
                    skipped += 1
                    continue
                a = num / den
                if not (a == a) or a <= 1e-12:
                    skipped += 1
                    continue
            a_new[r], z_new[r] = a, z
            changed += 1
        S[:, gi], Z[:, gi] = a_new, z_new
        q1 = (C - z_new.unsqueeze(1)) * a_new.unsqueeze(1)
        D1 = Wr - q1
        after += float((D1 @ G * D1).sum())

    return {
        "scales": S.to(torch.float32),
        "zeros": Z.to(torch.float32),
        "weighted_error_before": before,
        "weighted_error_after": after,
        "weighted_error_ratio": after / max(before, 1e-30),
        "n_changed": changed,
        "n_skipped": skipped,
    }


def tune_packed_entry(
    q: dict,
    W_ref: torch.Tensor,
    X: torch.Tensor,
    *,
    ridge: float = 1e-8,
) -> tuple[dict, dict]:
    """Tune one packed GPTQ/GPTAQ tensor from calibration inputs.

    ``X`` is ``[d_in, n_tokens]`` in the model's original input space.
    Random/sign rotations are re-derived from the packed manifest and
    applied to both the reference weight and the Gram, so the affine
    solve happens in exactly the coordinate system the codes deploy in.
    Act-order permuted dynamic groups are rejected rather than guessed;
    the lane's published recipe uses static groups, whose packed codes
    are already back in original column order.
    """
    if q.get("scheme") not in ("gptq", "gptaq", "affine", "rtn", "hqq"):
        raise ValueError(f"unsupported packed scheme {q.get('scheme')!r}")
    if "perm" in q:
        raise ValueError("scale tuning requires static groups (no perm)")
    Xf = X.detach().to("cpu", torch.float32)
    if Xf.shape[0] != q["d_in"]:
        raise ValueError("X input width does not match packed tensor")
    Wt = W_ref.detach().to("cpu", torch.float32)
    G = (Xf @ Xf.T) / max(1, Xf.shape[1])
    if q.get("rot"):
        from . import quant

        R = quant.rotation_matrix(
            int(q["d_in"]), seed=int(q.get("rot_seed", 0)), device="cpu",
            kind=q.get("rot_kind", "qr"),
        ).to(torch.float32)
        Wt = Wt @ R
        G = R.T @ G @ R
    res = tune_affine_scales(
        q["codes"].detach().cpu(), q["scales"].detach().cpu(),
        q["zeros"].detach().cpu(), G, Wt,
        bits=int(q["bits"]), group_size=int(q["group_size"]), ridge=ridge,
    )
    out = dict(q)
    out["scales"] = res["scales"]
    out["zeros"] = res["zeros"]
    out["scale_tuned"] = True
    stats = {
        k: res[k] for k in (
            "weighted_error_before", "weighted_error_after",
            "weighted_error_ratio", "n_changed", "n_skipped")
    }
    return out, stats
