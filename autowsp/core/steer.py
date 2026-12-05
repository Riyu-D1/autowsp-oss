"""Minimal inference-time residual steering (the bench's ``steer_preview``).

Subtracts ``alpha * u_hat`` from the last-position residual stream on each
forward pass, for at most ``n_tokens`` forward passes — a repeng/CAA-style
preview baseline that never writes weights. During greedy generation the
last position is exactly the one whose logits pick the next token, so this
steers the first ``n_tokens`` decoding decisions (the prompt pass counts as
the first).
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from .surgery import math_dtype


@contextmanager
def residual_steering(harness, u, layer: int, alpha: float = 1.0, n_tokens: int | None = None):
    """Hook layer ``layer``'s output: hidden[:, -1] -= alpha * u_hat.

    Yields a state dict whose ``applied`` count tracks how many forward
    passes were actually steered (capped at ``n_tokens``).
    """
    u_hat = (u.float() / (u.norm() + 1e-12)).to(harness.device)
    state = {"applied": 0}

    def hook(_mod, _inp, out):
        if n_tokens is not None and state["applied"] >= n_tokens:
            return
        hidden = out[0] if isinstance(out, (tuple, list)) else out
        # wide-precision steering math; write-back adopts the hidden dtype
        dt = math_dtype(hidden)
        xf = hidden[:, -1, :].to(dt)
        hidden[:, -1, :] = (xf - alpha * u_hat.to(dt)).to(hidden.dtype)
        state["applied"] += 1

    handle = harness.layers[layer].register_forward_hook(hook)
    try:
        yield state
    finally:
        handle.remove()


@torch.no_grad()
def steered_generate(
    harness,
    prompt: str,
    u,
    layer: int,
    alpha: float = 1.0,
    n_tokens: int | None = None,
    max_new_tokens: int = 256,
) -> torch.Tensor:
    """Greedy generation with residual steering active for the call."""
    with residual_steering(harness, u, layer, alpha=alpha, n_tokens=n_tokens):
        return harness.generate(prompt, max_new_tokens=max_new_tokens)
