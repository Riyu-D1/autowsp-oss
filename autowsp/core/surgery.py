"""Closed-form weight-space edits.

All operations act on a 2-D weight ``W`` of shape ``[d_out, d_in]`` and a fault
vector ``v`` of shape ``[d_in]`` living in W's input (column) space. Edits are
applied in place and return a :class:`PatchReport` describing what changed.

Strategies
----------
- ``rank_one_subtraction``: ``W -= alpha * (W v_hat) v_hat^T`` where
  ``v_hat = v / ||v||``. With ``alpha=1`` the direction is fully neutralised
  (``W_new v_hat == 0``). If ``columns`` is given, ``v`` is first masked to
  those input coordinates, so only that subset of W's columns is touched.
- ``null_space_projection``: ``W = W (I - v_hat v_hat^T)`` — removes the
  component of every row along ``v``.
- ``damp_columns``: ``W[:, cols] *= factor`` — scales chosen columns, e.g. the
  per-neuron output columns of ``mlp.down_proj``.
- ``output_projection``: ``W[:, j] -= alpha * u_hat (u_hat^T W[:, j])`` for
  ``j`` in ``columns`` — the WSP edit: removes the component of selected
  columns along an *output-space* fault direction ``u``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PatchReport:
    """Outcome of a single surgical edit."""

    strategy: str
    fraction_changed: float
    columns_touched: int
    alpha: float | None = None
    residual_norm: float = 0.0


def align_operand(
    ref: torch.Tensor,
    t: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """The toolbox's device contract: operands matmul on ``ref``'s device.

    Direction vectors, column deltas and protection matrices are produced
    on CPU (``harness.capture`` returns CPU tensors, ``.wsp`` files load to
    CPU) while model weights may live on an accelerator. Every operand that
    enters a matmul or an indexed write against ``ref`` must go through
    here first — indexing a CPU tensor with a device index or ``mm``-ing
    CPU with device tensors raises a cross-device error.

    ``dtype`` defaults to ``ref.dtype`` (surgery's in-place math); pass
    ``math_dtype(ref)`` for wide-precision delta computation (search/dsl),
    cast back to the weight dtype at write time.
    """
    return t.to(device=ref.device, dtype=dtype or ref.dtype)


def math_dtype(W: torch.Tensor) -> torch.dtype:
    """Precision the edit algebra runs in: at least float32.

    bf16/fp16 weights get fp32 math — low-precision matmuls both lose
    accuracy and are unsupported in some torch kernels — with a single
    cast back to ``W.dtype`` at the write boundary. fp32 and fp64 weights
    keep their own precision so analytic identities (``W v_hat == 0``)
    hold to machine epsilon.
    """
    if W.dtype in (torch.float32, torch.float64):
        return W.dtype
    return torch.float32


def _check(W: torch.Tensor, v: torch.Tensor) -> None:
    if W.ndim != 2:
        raise ValueError(f"W must be 2-D [d_out, d_in], got shape {tuple(W.shape)}")
    if v.ndim != 1 or v.shape[0] != W.shape[1]:
        raise ValueError(
            f"v must be 1-D of length d_in={W.shape[1]}, got shape {tuple(v.shape)}"
        )


def _masked_hat(v: torch.Tensor, columns: list[int] | None) -> torch.Tensor:
    """Return v/||v||, optionally restricted to the given input coordinates."""
    if columns is not None:
        masked = torch.zeros_like(v)
        idx = torch.as_tensor(list(columns), dtype=torch.long, device=v.device)
        masked[idx] = v[idx]
        v = masked
    n = v.norm()
    if n == 0:
        raise ValueError("fault vector has zero norm on the selected columns")
    return v / n


def rank_one_subtraction(
    W: torch.Tensor,
    v: torch.Tensor,
    alpha: float = 1.0,
    columns: list[int] | None = None,
) -> PatchReport:
    """W -= alpha * (W v_hat) v_hat^T, applied in place."""
    dt = math_dtype(W)
    v = align_operand(W, v, dt)
    _check(W, v)
    v_hat = _masked_hat(v, columns)
    with torch.no_grad():
        # in-place sub casts the wide-precision outer product once at the write
        W -= alpha * torch.outer(W.to(dt) @ v_hat, v_hat)
        residual = (W.to(dt) @ v_hat).norm().item()
    d_out, d_in = W.shape
    n_cols = d_in if columns is None else len(columns)
    return PatchReport(
        strategy="rank_subtraction",
        fraction_changed=(d_out * n_cols) / W.numel(),
        columns_touched=n_cols,
        alpha=alpha,
        residual_norm=residual,
    )


def null_space_projection(
    W: torch.Tensor,
    v: torch.Tensor,
    columns: list[int] | None = None,
) -> PatchReport:
    """W = W (I - v_hat v_hat^T), applied in place."""
    dt = math_dtype(W)
    v = align_operand(W, v, dt)
    _check(W, v)
    v_hat = _masked_hat(v, columns)
    with torch.no_grad():
        W -= torch.outer(W.to(dt) @ v_hat, v_hat)
        residual = (W.to(dt) @ v_hat).norm().item()
    d_out, d_in = W.shape
    n_cols = d_in if columns is None else len(columns)
    return PatchReport(
        strategy="null_projection",
        fraction_changed=(d_out * n_cols) / W.numel(),
        columns_touched=n_cols,
        residual_norm=residual,
    )


def output_projection(
    W: torch.Tensor,
    u: torch.Tensor,
    columns: list[int],
    alpha: float = 1.0,
) -> PatchReport:
    """W[:, j] -= alpha * u_hat (u_hat^T W[:, j]) for j in columns, in place.

    ``u`` lives in W's *output* space (e.g. the residual stream for
    ``mlp.down_proj``). With ``alpha=1`` the selected columns write nothing
    along ``u``.
    """
    if W.ndim != 2:
        raise ValueError(f"W must be 2-D [d_out, d_in], got shape {tuple(W.shape)}")
    dt = math_dtype(W)
    u = align_operand(W, u, dt)
    if u.ndim != 1 or u.shape[0] != W.shape[0]:
        raise ValueError(
            f"u must be 1-D of length d_out={W.shape[0]}, got shape {tuple(u.shape)}"
        )
    if not columns:
        raise ValueError("columns must be a non-empty list")
    n = u.norm()
    if n == 0:
        raise ValueError("direction vector has zero norm")
    u_hat = u / n
    idx = torch.as_tensor(list(columns), dtype=torch.long, device=W.device)
    with torch.no_grad():
        W[:, idx] -= alpha * torch.outer(u_hat, u_hat @ W[:, idx].to(dt))
        residual = (u_hat @ W[:, idx].to(dt)).norm().item()
    return PatchReport(
        strategy="output_projection",
        fraction_changed=(W.shape[0] * len(idx)) / W.numel(),
        columns_touched=len(idx),
        alpha=alpha,
        residual_norm=residual,
    )


def null_projector_from_cov(K0: torch.Tensor, rel_threshold: float = 1e-2) -> torch.Tensor:
    """AlphaEdit-style projector onto the near-null space of K0.

    ``P = U Uᵀ`` over eigenvectors whose eigenvalue is at most
    ``rel_threshold`` times the largest — directions the preserved
    activations never take. An update ``delta @ P`` is then invisible on
    those inputs.
    """
    eigvals, eigvecs = torch.linalg.eigh(K0.float())
    keep = eigvals <= rel_threshold * eigvals.max()
    U = eigvecs[:, keep]
    return (U @ U.T).to(K0.dtype)


def damp_columns(
    W: torch.Tensor,
    columns: list[int],
    factor: float,
) -> PatchReport:
    """W[:, columns] *= factor, applied in place."""
    if W.ndim != 2:
        raise ValueError(f"W must be 2-D, got shape {tuple(W.shape)}")
    if not columns:
        raise ValueError("columns must be a non-empty list")
    idx = torch.as_tensor(list(columns), dtype=torch.long, device=W.device)
    with torch.no_grad():
        W[:, idx] *= factor
    return PatchReport(
        strategy="damp_columns",
        fraction_changed=(W.shape[0] * len(idx)) / W.numel(),
        columns_touched=len(idx),
        alpha=factor,
    )
