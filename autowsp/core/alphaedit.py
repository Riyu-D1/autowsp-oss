"""AlphaEdit — null-space constrained key->value weight editing.

Clean-room reimplementation of the AlphaEdit update rule (Fang et al.,
"AlphaEdit: Null-Space Constrained Knowledge Editing for Language
Models", ICLR 2025 Outstanding Paper, arXiv:2410.02355; reference
implementation ``jianghoucheng/AlphaEdit``, MIT licence). Upstream is a
multi-model editing framework built for an A40-48GB pipeline; the
portable artifact is the update equation itself, reproduced here on the
bench's shared loop/clean Gram surface:

    upd = (P (K Kᵀ + C_e) + L2·I)⁻¹ (P K Rᵀ)

with ``K`` the edit keys, ``R`` the target residuals, ``C_e`` the
covariance of previously-inserted keys (0 for the one-shot edit this
lane performs), ``L2`` a small ridge, and ``P`` the projector onto the
orthogonal complement of the preserved-key subspace. Because every
update direction is first projected through ``P``, the edit provably
leaves preserved-key outputs untouched: ``ΔW·k_p = 0`` — the published
explanation for AlphaEdit's lower side-effect profile.

Adaptation to this lane (documented in SOTA_PLAN.md): preserved keys =
clean-state inputs ``X_c`` (non-loop positions), edit keys = loop-state
inputs ``X_l`` (repeated n-grams), residuals = the same per-position
targets ``memit_like``/WOT use, all restricted to the edited-column
subspace — the identical data surface, so the only difference vs
``memit_like`` is the null-space constraint.
"""

from __future__ import annotations

import torch


def preserved_projector(
    g_c: torch.Tensor, rel_tol: float = 1e-3
) -> torch.Tensor:
    """Projector onto the complement of the preserved-key subspace.

    ``g_c`` = preserved (clean-state) input Gram restricted to the
    edited columns, ``[K, K]``. The preserved subspace is the span of
    ``g_c``'s top eigvecs (eigenvalue above ``rel_tol * max`` — the same
    measured-subspace convention the WOT transport uses); ``P = I - B Bᵀ``
    projects onto its orthogonal complement.
    """
    g = g_c.cpu().double()
    d = g.shape[0]
    w, V = torch.linalg.eigh(g)
    keep = w > rel_tol * w.max().clamp_min(1e-12)
    B = V[:, keep]
    P = torch.eye(d, dtype=torch.float64, device=g.device) - B @ B.T
    return P


def alphaedit_delta(
    acc: dict,
    cols: list[int] | None = None,
    lam_rel: float = 1e-2,
    rel_tol: float = 1e-3,
) -> torch.Tensor:
    """The AlphaEdit solve on the shared Gram surface -> deltas [K, d_out].

    ``acc`` is one layer's ``collect_cross`` accumulator: ``sq_g_l`` the
    loop-key Gram ``K Kᵀ``, ``sq_g_c`` the preserved-key Gram, ``b`` the
    key-residual cross term ``K Rᵀ``. Restricted to ``cols``, and with
    ``C_e = 0`` (single-round edit), the published update is exactly

        A = P · G_l + L2·I,   deltas = A⁻¹ (P · B)

    in the ``.wsp`` per-column layout — row ``j`` is the delta for input
    column ``cols[j]``.
    """
    g_l = acc["sq_g_l"].cpu().double()
    g_c = acc["sq_g_c"].cpu().double()
    B = acc["b"].cpu().double()
    d = g_l.shape[0]
    idx = (
        torch.as_tensor(cols, dtype=torch.long, device="cpu")
        if cols is not None
        else torch.arange(d, device="cpu")
    )
    G = g_l[idx][:, idx]
    P = preserved_projector(g_c[idx][:, idx], rel_tol=rel_tol)
    lam = lam_rel * torch.diagonal(G).mean().clamp_min(1e-12)
    A = P @ G + lam * torch.eye(len(idx), dtype=torch.float64,
                                device=G.device)
    sol = torch.linalg.solve(A, P @ B[idx])
    return sol.float()


def tq_patch(deltas: torch.Tensor, bits: int = 4, seed: int = 0) -> dict:
    """TurboQuant-compress an edit patch -> honest deployment bytes.

    The ``.wsp`` column deltas ``[K, d_out]`` are the artifact a
    deployment ships; storing them fp16 costs ``2·K·d_out`` bytes.
    TurboQuant (seeded rotation + Lloyd-Max codebook, per row) stores
    codes+scales at ``bits``/coord — ~4x smaller at 4-bit. Returns the
    packed patch, the decompressed deltas to actually apply, and the
    byte accounting.
    """
    from . import quant

    q, dq = quant.quantize_tensor(
        deltas, bits, scheme="turboquant", seed=seed)
    return {
        "packed": q,
        "deltas": dq.to(deltas.dtype),
        "patch_bytes": quant.quantized_dict_bytes(q),
        "fp16_bytes": deltas.numel() * 2,
    }
