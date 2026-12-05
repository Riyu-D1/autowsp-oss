"""GPTQ / GPTAQ — Hessian-calibrated one-shot weight quantization.

Clean-room reimplementation of GPTAQ (Li et al., "GPTAQ: Efficient
Finetuning-Free Quantization via Asymmetric Calibration", ICML 2025,
arXiv:2504.02692) — GPTQ's per-column rounding with error feedback plus
a residual correction for the *asymmetric* calibration objective

    min_DeltaW  || (W + DeltaW) X_q - W X_fp ||_F^2

where ``X_q`` is the module input measured on the partially-quantized
model and ``X_fp`` on the fp teacher — unlike GPTQ's symmetric
``||Q(W) X - W X||`` the loss is evaluated at two different inputs, and
the mismatch shows up as a second, residual correction term.

The upstream repository ships **no LICENSE file** (GitHub API reports
``"license": null``), so nothing here is vendored: the implementation is
written from the paper's equations (§3.2, Algorithm 1) and the public
source was consulted only to double-check conventions — Cholesky
orientation, ``percdamp`` damping, dead-column handling, and the
placement of the residual term inside the blocked loop.

Reference algorithm (verified against ``fake_quant/gptaq_utils.py``):

- Hessian accumulation per shared input position:
  ``H = (2/n) Σ X Xᵀ``, ``dXXT = (2/n) Σ (X_fp - X_q) X_qᵀ``
  (GPTQ: ``dXXT = 0``).
- Dead columns (``diag(H) == 0``): ``H[d,d] = 1``, ``W[:,d] = 0``,
  ``dXXT[:,d] = 0``.
- Damped inverse square root: ``U = chol(chol_inv(chol(H + τI)))``
  upper, ``τ = percdamp·mean(diag(H))``.
- Residual matrix (GPTAQ only):
  ``P = α · triu(dXXT @ Uᵀ, diag=1) @ U``.
- Blocked column loop (``blocksize``, default 128): within block
  ``W1[:,i:] -= err_i ⊗ U[i,i:] - w_i ⊗ P[i,i:]``; after each block
  ``W[:,i2:] -= Err @ U[i1:i2,i2:] - W1 @ P[i1:i2,i2:]`` where ``W1`` is
  the mutated (not quantized) block — exactly the reference's structure.
- Group-wise asymmetric minmax grid re-fit at each group boundary on the
  *outer* (cross-block-updated) weights — the same read the reference
  makes, including for groups interior to an in-progress block.

Sequential driver (matches the reference's layer-by-layer capture):
fp inputs are captured once on the unquantized model at the four shared
input positions (``attn_in`` -> q/k/v, ``o_in`` -> o_proj, ``mlp_in`` ->
gate/up, ``ffn_in`` -> down_proj); then, per layer and per position, the
quantized-trajectory inputs are captured on the partially-quantized
model and every member tensor is rounded with the accumulated
``H``/``dXXT`` — q/k/v and gate/up share their input Gram exactly like
the reference shares the first hooked module's.

Packed output uses the lane's standard schema
``{codes, scales, zeros, bits, group_size, d_in, scheme}`` plus
``perm`` when ``actorder`` is on and ``rot``/``rot_seed`` when the
TurboQuant rotation wraps the quantizer, so ``dequantize_packed``
returns the exact deployed weight. Device contract: all capture/dequant
math lives on the weight's device; hooks materialise to CPU across the
sanctioned boundary only.
"""

from __future__ import annotations

import contextlib
import copy
import concurrent.futures
import os

import torch

from . import quant, surgery


@contextlib.contextmanager
def _single_threaded():
    """Run the region with intra-op threading off, then restore.

    The GPTQ column loop and the scale-grid search are long chains of
    small vector ops: below a few hundred kilobytes per op the threading
    synchronisation inside torch's CPU kernels costs far more than the
    parallel width buys — on x86 hosts measured 8x slower at 6 threads
    than at 1 for one ``obc_quantize`` call.  Accelerator kernels are
    unaffected either way.  The big Gram/rotation GEMMs stay outside
    these regions and keep their threads.
    """
    n = torch.get_num_threads()
    if n <= 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


#: Shared input positions inside a decoder block, in execution order —
#: (position name, module whose input is captured, member tensors that
#: share that input Gram). Same grouping the reference uses.
POSITIONS = (
    ("attn_in", "self_attn.q_proj",
     ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("o_in", "self_attn.o_proj",
     ("self_attn.o_proj",)),
    ("mlp_in", "mlp.up_proj",
     ("mlp.gate_proj", "mlp.up_proj")),
    ("ffn_in", "mlp.down_proj",
     ("mlp.down_proj",)),
)

#: position name -> member tensor, for stashing captured inputs for reuse
POSITION_TENSOR = {p: (m[0] if len(m) else None) for p, _, m in POSITIONS}


def _layer_list(model):
    """The decoder-layer ModuleList of an HF causal LM (harness rules)."""
    for path in (("model", "layers"), ("transformer", "h")):
        obj = model
        try:
            for a in path:
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    return None


def _backbone(model):
    """The no-lm_head trunk: model.model / model.transformer when present."""
    for attr in ("model", "transformer"):
        obj = getattr(model, attr, None)
        if obj is None or not callable(obj):
            continue
        # a bare nn.Module container (synthetic harnesses) has no real
        # forward — keep the top-level model instead
        if type(obj).forward is torch.nn.Module.forward:
            continue
        return obj
    return model


def _stack_parent(model):
    """(parent, attr) holding the decoder-layer ModuleList, or None."""
    for path in (("model", "layers"), ("transformer", "h")):
        obj = model
        try:
            for a in path[:-1]:
                obj = getattr(obj, a)
            getattr(obj, path[-1])
            return obj, path[-1]
        except AttributeError:
            continue
    return None


@contextlib.contextmanager
def _swap_stack(model, pick):
    """Temporarily replace the decoder stack by ``pick(full_stack)``."""
    found = _stack_parent(model)
    if _layer_list(model) is None or found is None:
        yield
        return
    parent, attr = found
    full = getattr(parent, attr)
    try:
        setattr(parent, attr, pick(full))
        yield
    finally:
        setattr(parent, attr, full)


@contextlib.contextmanager
def _truncate_layers(model, n: int | None):
    """Temporarily run only the first ``n`` decoder layers.

    The sequential driver captures position inputs of layer ``l``; the
    activations up to that point are all the forward needs — slicing the
    suffix off halves the capture cost at calibration scale.
    """
    layers = _layer_list(model)
    if n is None or layers is None or n >= len(layers):
        yield
        return
    with _swap_stack(model, lambda full: full[:n]):
        yield


class LayerTape:
    """The residual stream entering decoder layer ``layer``, per chunk.

    The sequential driver captures layer ``l``'s module inputs given the
    quantized layers ``< l``. Recomputing that prefix on every capture
    costs ``O(L²)`` layer forwards per run; a tape keeps the stream that
    enters layer ``l`` (``inputs``, one ``[B, T, d]`` tensor per capture
    chunk) so a capture runs layer ``l`` alone and tapes its output
    (``outputs``) — the next layer's input once the driver advances.
    Replay is exact: the same layer ops see the same tensors.
    """

    def __init__(self):
        self.layer = 0
        self.inputs: list | None = None
        self.outputs: list = []
        self.tuple_out = False

    def advance(self):
        self.inputs, self.outputs = self.outputs, []
        self.layer += 1


class _TapeReplay(torch.nn.Module):
    """Stand-in for decoder layers ``[0, l)``: emits the taped stream."""

    def __init__(self, tape, layer):
        super().__init__()
        self.tape = tape
        self.i = 0
        # HF >= 4.5x reads the per-layer mask kind off each layer
        if hasattr(layer, "attention_type"):
            self.attention_type = layer.attention_type

    def forward(self, *args, **kwargs):
        h = self.tape.inputs[self.i]
        self.i += 1
        return (h,) if self.tape.tuple_out else h


@contextlib.contextmanager
def _taped_layer(model, tape):
    """Run only decoder layer ``tape.layer``, fed from (or, at layer 0,
    recording into) the tape, and tape that layer's output."""
    layers = _layer_list(model)
    layer = layers[tape.layer]
    tape.outputs = []

    def post(_m, _args, out):
        tape.tuple_out = isinstance(out, tuple)
        tape.outputs.append((out[0] if tape.tuple_out else out).detach())

    handle = layer.register_forward_hook(post)
    try:
        if tape.inputs is None:
            # first layer: the real embedding pass produces its input
            with _truncate_layers(model, tape.layer + 1):
                yield
        else:
            replay = _TapeReplay(tape, layer)
            with _swap_stack(model, lambda full: torch.nn.ModuleList(
                    [replay, full[tape.layer]])):
                yield
    finally:
        handle.remove()


def _module_at(harness, layer: int, attr: str):
    obj = harness.layers[layer]
    for a in attr.split("."):
        obj = getattr(obj, a)
    return obj


def _encode_prompt(harness, p) -> torch.Tensor:
    """str | LongTensor prompt -> ids [1, T] on the harness device."""
    if isinstance(p, torch.Tensor):
        ids = p
        return ids.reshape(1, -1).to(harness.device, torch.long)
    return harness.encode(p)


@torch.no_grad()
def capture_position_inputs(
    harness,
    positions: tuple = POSITIONS,
    layers: range | list | None = None,
    prompts: list | None = None,
    only: tuple[int, str] | None = None,
    model=None,
    truncate_at: int | None = None,
    batch_seqs: int | None = None,
    tape: LayerTape | None = None,
) -> dict:
    """Module inputs at the shared positions: {pos: {layer: [X_p]}}.

    One chunked, right-padded batch-forward over the prompts; a
    forward-pre-hook on each position's hook module stores the flattened
    ``[tokens, d_in]`` input (CPU fp32) — the same layout
    ``quant_repair.capture_module_inputs`` returns. ``only=(layer,
    pos)`` captures a single position (the sequential driver's
    per-position pass); otherwise every position × layer is hooked at
    once (the fp-teacher pass).

    ``prompts`` items may be strings or pre-encoded LongTensor id rows
    (the calibration pipeline packs token sequences directly).
    ``model`` overrides the forward target (the GPTAQ driver captures
    on a second fp copy); ``truncate_at`` slices the decoder stack to
    that many layers for the capture; ``batch_seqs`` caps the chunk
    width so a 151k-vocab lm_head batch can't OOM a T4. The capture
    forward prefers the backbone (``model.model``) so no logit tensor
    is ever materialised. ``tape`` (a :class:`LayerTape`) runs decoder
    layer ``tape.layer`` alone on the taped stream instead of the whole
    prefix, and tapes its output; ``truncate_at`` is then ignored.
    """
    fwd_model = model if model is not None else harness.model
    fwd_layers = _layer_list(fwd_model)
    if fwd_layers is None:
        fwd_layers = harness.layers
    hook_layers = (
        layers if layers is not None else range(len(fwd_layers))
    )
    layers = list(hook_layers)
    prompts = list(prompts or [])
    seqs = [_encode_prompt(harness, p) for p in prompts]
    store: dict = {}
    hooks = []

    def mk(pos, l):
        def hook(_m, inp):
            x = inp[0] if isinstance(inp, (tuple, list)) else inp
            x = x.detach()
            # one chunked forward delivers [B, T, d] — slice the real
            # tokens per prompt (chunk lens ride on the closure cell)
            lens = mk.lens
            if x.dim() >= 3 and x.shape[0] == len(lens) > 1:
                for b, n in enumerate(lens):
                    store[pos][l].append(
                        x[b, :n].reshape(-1, x.shape[-1])
                        .to("cpu", torch.float32)
                    )
            else:
                store[pos][l].append(
                    x.reshape(-1, x.shape[-1]).to("cpu", torch.float32)
                )
        return hook

    for pos, hook_mod, _members in positions:
        for l in layers:
            if only is not None and (l, pos) != only:
                continue
            if l >= len(fwd_layers):
                continue
            obj = fwd_layers[l]
            for a in hook_mod.split("."):
                obj = getattr(obj, a)
            if obj is None:
                continue
            store.setdefault(pos, {}).setdefault(l, [])
            hooks.append(obj.register_forward_pre_hook(mk(pos, l)))
    try:
        pre = {
            pos: {l: len(v) for l, v in d.items()}
            for pos, d in store.items()
        }
        try:
            pad = int(getattr(harness.tokenizer, "pad_token_id", 0) or 0)
            dev = torch.device(harness.device)
            width = max(1, int(batch_seqs or len(seqs) or 1))
            stack, kw = (
                (_taped_layer(fwd_model, tape), {"use_cache": False})
                if tape is not None
                else (_truncate_layers(fwd_model, truncate_at), {}))
            with stack:
                for i0 in range(0, len(seqs), width):
                    chunk = seqs[i0:i0 + width]
                    lens = [int(e.shape[-1]) for e in chunk]
                    mk.lens = lens
                    L = max(lens)
                    ids = torch.full(
                        (len(chunk), L), pad, dtype=torch.long, device=dev)
                    mask = torch.zeros(
                        (len(chunk), L), dtype=torch.long, device=dev)
                    for b, e in enumerate(chunk):
                        ids[b, : e.shape[-1]] = e[0].to(dev)
                        mask[b, : e.shape[-1]] = 1
                    _backbone(fwd_model)(ids, attention_mask=mask, **kw)
        except (RuntimeError, TypeError, ValueError, AttributeError):
            # batch path unsupported (tokenizer/model/forward shape) —
            # drop any partial captures and run the sequential passes
            # (a model that cannot batch never does, so a tape stays on
            # one-prompt chunks throughout). TimeoutError (bench
            # MethodTimeout) must propagate.
            for pos, d in store.items():
                for l, v in d.items():
                    del v[pre.get(pos, {}).get(l, 0):]
            mk.lens = [1]  # single-sequence pass: hook takes the else branch
            with (_taped_layer(fwd_model, tape) if tape is not None
                  else _truncate_layers(fwd_model, truncate_at)):
                for e in seqs:
                    _backbone(fwd_model)(e)
    finally:
        for h in hooks:
            h.remove()
    return store


def _gram_stats(
    Xq: list[torch.Tensor],
    Xf: list[torch.Tensor] | None,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Accumulate H = (2/n)Σ X_q X_qᵀ and dXXT = (2/n)Σ (X_fp-X_q) X_qᵀ.

    The reference scales each batch by ``sqrt(2/nsamples)``; accumulating
    the raw Grams and rescaling by the total token count is identical.
    """
    n_tok = sum(x.shape[0] for x in Xq)
    H = None
    D = None if Xf is None else True
    for i, x in enumerate(Xq):
        X = x.to(dev).T  # [d_in, n]
        H = X @ X.T if H is None else H + X @ X.T
        if D is not None:
            Xfp = Xf[i].to(dev).T
            dX = Xfp - X
            D = dX @ X.T if D is True else D + dX @ X.T
    if H is None:
        return None, None, 0
    scale = 2.0 / max(1, n_tok)
    return H * scale, (D * scale if D is not None else None), n_tok


def _invsqrt_factor(
    H_d: torch.Tensor,
    damp: float,
    dev: torch.device,
    dt: torch.dtype,
) -> torch.Tensor:
    """Damped inverse-square-root ``U`` of ``H_d`` — computed on the host
    in float64, returned on ``dev`` in ``dt``.

    The reference chain is ``U = chol(chol_inv(chol(H + τI)))`` — three
    dense factorisations on a Gram whose condition number routinely
    exceeds fp32 range on outlier channels. Device linalg is also the
    one step that can differ silently between CPU LAPACK and the CUDA
    potrf/potri path (a failed cuSOLVER factorisation is allowed to
    return garbage with no error on some stacks — exactly the failure
    mode a CPU-vs-GPU KL gap suggests). LAPACK dpotrf on the host is
    deterministic across machines, fp64 headroom covers the ill-
    conditioning, and the ~1s cost per tensor is negligible next to the
    capture forwards. Falls back to escalating damping, then raises.
    """
    if H_d.is_meta:
        L = torch.linalg.cholesky(H_d)
        Hinv = torch.cholesky_inverse(L)
        return torch.linalg.cholesky(Hinv, upper=True)

    Hd = H_d.detach().to("cpu", torch.float64)
    idx = torch.arange(Hd.shape[0], device=Hd.device)
    # a Gram is symmetric by construction; GEMM accumulation leaves a
    # few-ulp asymmetric residue that poisons the symmetry check inside
    # potrf — fold it away before factoring.
    Hd = 0.5 * (Hd + Hd.T)
    for attempt in range(4):  # retry damping if a borderline Gram fails
        try:
            L = torch.linalg.cholesky(Hd)
            Hinv = torch.cholesky_inverse(L)
            U = torch.linalg.cholesky(Hinv, upper=True)
            if not torch.isfinite(U).all():
                raise torch.linalg.LinAlgError("non-finite factor")
            return U.to(dev, dt)
        # numeric failures only: a MethodTimeout (bench budget) or any
        # other Exception must propagate — a caught one-shot SIGALRM
        # never re-arms and the prepare would run unbounded
        except (torch.linalg.LinAlgError, RuntimeError):
            if attempt == 3:
                raise
            Hd[idx, idx] += damp * (10 ** (attempt + 1))
    raise torch.linalg.LinAlgError("unreachable")


def _grid_params(
    seg: torch.Tensor,
    bits: int,
    mse: bool = False,
    norm: float = 2.4,
    grid: int = 100,
    maxshrink: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(scale, zero) per row of ``seg`` [rows, g] — the reference
    ``WeightQuantizer.find_params``: zero-clamped minmax bracket, then
    the published MSE shrink search (``grid``/``maxshrink``/``norm``)
    when ``mse`` is on. ``zero`` is in code units."""
    dt = seg.dtype
    qmax = (1 << bits) - 1
    # reference clamps the bracket to include 0 (xmin<=0, xmax>=0)
    lo = seg.min(dim=1).values.clamp(max=0.0)
    hi = seg.max(dim=1).values.clamp(min=0.0)
    s = ((hi - lo) / qmax).clamp_min(torch.finfo(dt).tiny)
    z = torch.round(-lo / s).clamp(0, qmax)
    if mse:
        best = torch.full(
            (seg.shape[0],), float("inf"), dtype=dt, device=seg.device)
        bs, bz = s.clone(), z.clone()
        n_it = int(maxshrink * grid)
        # The candidates are independent across the shrink dimension, so
        # evaluate them in chunked batches instead of one python-loop
        # iteration each: identical arithmetic per candidate (the grid
        # loop is the dominant cost of the whole solve — tiny per-op
        # tensors whose kernel/dispatch overhead dwarfs the fp work),
        # same strict-< first-wins tie semantics (torch.min returns the
        # first minimal index).
        pchunk = 20
        hiP, loP = hi.unsqueeze(1), lo.unsqueeze(1)
        for c0 in range(0, n_it, pchunk):
            idx = torch.arange(
                c0, min(c0 + pchunk, n_it), dtype=dt, device=seg.device)
            p = 1 - idx / grid  # [P]
            s1 = ((p.unsqueeze(0) * hiP - p.unsqueeze(0) * loP)
                  / qmax).clamp_min(torch.finfo(dt).tiny)  # [rows,P]
            z1 = torch.round(
                -p.unsqueeze(0) * loP / s1).clamp(0, qmax)  # [rows,P]
            q = (torch.round(seg.unsqueeze(1) / s1.unsqueeze(2)
                             + z1.unsqueeze(2)).clamp(0, qmax)
                 - z1.unsqueeze(2)) * s1.unsqueeze(2)  # [rows,P,g]
            err = (q - seg.unsqueeze(1)).abs().pow(norm).sum(2)  # [rows,P]
            cmin, cidx = err.min(dim=1)
            upd = cmin < best
            best = torch.where(upd, cmin, best)
            gs = s1.gather(1, cidx.unsqueeze(1)).squeeze(1)
            gz = z1.gather(1, cidx.unsqueeze(1)).squeeze(1)
            bs = torch.where(upd, gs, bs)
            bz = torch.where(upd, gz, bz)
        s, z = bs, bz
    return s, z


def _rotate_grams(H, dXXT, R, dev, dt):
    """``(RᵀHR, RᵀdXXTR)`` — the Grams of the rotated input ``XR``."""
    H = R.T @ H.to(dev, dt) @ R
    return H, (R.T @ dXXT.to(dev, dt) @ R) if dXXT is not None else None


def obc_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    dXXT: torch.Tensor | None = None,
    *,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.25,
    percdamp: float = 0.01,
    blocksize: int = 128,
    actorder: bool = False,
    static_groups: bool = False,
    mse: bool = False,
    norm: float = 2.4,
    grid: int = 100,
    maxshrink: float = 0.8,
    rot_seed: int | None = None,
    rot_kind: str = "qr",
    grams_rotated: bool = False,
) -> tuple[dict, torch.Tensor]:
    """GPTQ/GPTAQ optimal-brain rounding -> (packed dict, dequantized W).

    ``W`` [d_out, d_in]; ``H`` the accumulated input Gram on W's device;
    ``dXXT`` the asymmetric residual Gram (``None`` -> exact GPTQ).
    ``rot_seed`` applies the TurboQuant rotation: quantize ``W·R`` with
    Grams rotated to ``Rᵀ·R`` — incoherence processing, the published
    GPTAQ+QuaRot combination — and un-rotate the fake-quant result.
    Returns the lane's packed schema plus the fp ``dq`` for fake-quant
    writes. ``grams_rotated`` says ``H``/``dXXT`` already carry the
    rotation (the driver rotates each shared position's Grams once).

    Grid options follow the reference ``WeightQuantizer``: asymmetric
    per-(row,group) minmax with a zero-clamped bracket, optionally
    refined by the published MSE shrink search (``mse``); groups refit
    on the *outer* cross-block-updated weights at each boundary
    (dynamic) or are computed once on the original weight
    (``static_groups`` — the published pairing for ``actorder``; the
    packed dict then stores codes/scales in original column order, no
    ``perm`` needed).
    """
    dev = W.device
    dt = surgery.math_dtype(W)
    n_out, n_in = W.shape
    perm = None
    if rot_seed is not None:
        R = quant.rotation_matrix(
            n_in, seed=rot_seed, device=dev, kind=rot_kind).to(dt)
        Wq = W.detach().to(dt) @ R
        H, dXXT = (
            (H.to(dev, dt), dXXT.to(dev, dt) if dXXT is not None else None)
            if grams_rotated else _rotate_grams(H, dXXT, R, dev, dt))
    else:
        Wq = W.detach().to(dt).clone()
        H = H.to(dev, dt)
        dXXT = dXXT.to(dev, dt) if dXXT is not None else None

    # --- dead columns ----------------------------------------------------
    dead = torch.diagonal(H) == 0
    H = H.clone()
    H[dead, dead] = 1.0
    Wq[:, dead] = 0.0
    if dXXT is not None:
        dXXT[:, dead] = 0.0

    qmax = (1 << bits) - 1
    gs = group_size if group_size and group_size > 0 else n_in
    ng = (n_in + gs - 1) // gs

    # --- static groups: per-(row,group) params on the ORIGINAL weights ----
    # (before actorder permutation — the reference computes them on the
    # unpermuted tensor and indexes through perm)
    sgroups = None
    scales = torch.zeros(n_out, ng, dtype=dt, device=dev)
    zeros = torch.zeros(n_out, ng, dtype=dt, device=dev)
    if static_groups:
        sgroups = []
        with _single_threaded():
            for g0 in range(0, n_in, gs):
                seg = Wq[:, g0:min(g0 + gs, n_in)]
                s, z = _grid_params(
                    seg, bits, mse=mse, norm=norm, grid=grid,
                    maxshrink=maxshrink)
                sgroups.append((s, z))
                scales[:, g0 // gs] = s
                zeros[:, g0 // gs] = z

    if actorder:
        perm = torch.argsort(torch.diagonal(H), descending=True)
        Wq = Wq[:, perm].contiguous()
        H = H[perm][:, perm].contiguous()
        if dXXT is not None:
            dXXT = dXXT[perm][:, perm].contiguous()

    # --- damped inverse-square-root factor + residual matrix --------------
    damp = percdamp * torch.diagonal(H).mean().clamp_min(
        torch.finfo(dt).tiny)
    idx = torch.arange(n_in, device=dev)
    H_d = H.clone()
    H_d[idx, idx] += damp
    # the factor is computed host-side in fp64 (see _invsqrt_factor):
    # identical on CPU and accelerator runs, and immune to the silent
    # bad-factorisation mode device linalg can hit on ill-conditioned
    # Grams.
    U = _invsqrt_factor(H_d, float(damp), dev, dt)
    P = (
        alpha * ((dXXT @ U.T).triu(diagonal=1)) @ U
        if dXXT is not None else None
    )

    # --- blocked column loop ----------------------------------------------
    codes = torch.zeros(n_out, n_in, dtype=torch.uint8, device=dev)
    Q = torch.zeros_like(Wq)
    cur_s = torch.ones(n_out, 1, dtype=dt, device=dev)
    cur_z = torch.zeros(n_out, 1, dtype=dt, device=dev)
    bs = max(1, int(blocksize))
    with _single_threaded():
        for i1 in range(0, n_in, bs):
            i2 = min(i1 + bs, n_in)
            count = i2 - i1
            W1 = Wq[:, i1:i2].clone()
            H1 = U[i1:i2, i1:i2]
            P1 = P[i1:i2, i1:i2] if P is not None else None
            Q1 = torch.zeros_like(W1)
            E1 = torch.zeros_like(W1)
            for i in range(count):
                col = i1 + i
                if static_groups:
                    g = (int(perm[col]) // gs) if actorder else col // gs
                    cur_s = sgroups[g][0].unsqueeze(1)
                    cur_z = sgroups[g][1].unsqueeze(1)
                elif col % gs == 0:  # refit group params on the *outer* Wq
                    g = col // gs
                    seg = Wq[:, col:min(col + gs, n_in)]
                    s_g, z_g = _grid_params(
                        seg, bits, mse=mse, norm=norm, grid=grid,
                        maxshrink=maxshrink)
                    cur_s = s_g.unsqueeze(1)
                    cur_z = z_g.unsqueeze(1)
                    scales[:, g] = s_g
                    zeros[:, g] = z_g
                w = W1[:, i]
                d = H1[i, i]
                c = torch.round(w / cur_s.squeeze(1)
                                + cur_z.squeeze(1)).clamp(0, qmax)
                codes[:, col] = c.to(torch.uint8)
                q = (c - cur_z.squeeze(1)) * cur_s.squeeze(1)
                Q1[:, i] = q
                err = (w - q) / d
                upd = err.unsqueeze(1) @ H1[i, i:].unsqueeze(0)
                if P1 is not None:
                    upd = upd - w.unsqueeze(1) @ P1[i, i:].unsqueeze(0)
                W1[:, i:] -= upd
                E1[:, i] = err
            Q[:, i1:i2] = Q1
            tail = E1 @ U[i1:i2, i2:]
            if P is not None:
                tail = tail - W1 @ P[i1:i2, i2:]
            Wq[:, i2:] -= tail

    invperm = None
    if actorder:
        invperm = torch.argsort(perm)
        Q = Q[:, invperm]
    if static_groups and actorder:
        # codes/scales are already in original order — nothing to permute
        codes = codes[:, invperm].contiguous()
        perm = None
    packed = {
        "codes": codes, "scales": scales, "zeros": zeros,
        "bits": int(bits), "group_size": int(gs), "d_in": int(n_in),
        "scheme": "gptaq" if dXXT is not None else "gptq",
    }
    if static_groups:
        packed["static"] = True
    if perm is not None:
        packed["perm"] = perm.to(torch.int32)
    if rot_seed is not None:
        packed["rot"] = True
        packed["rot_seed"] = int(rot_seed)
        if rot_kind != "qr":
            packed["rot_kind"] = rot_kind
        Q = Q @ R.T
    return packed, Q.to(W.dtype)


def gptq_dequantize(q: dict, dtype: torch.dtype) -> torch.Tensor:
    """Inverse of :func:`obc_quantize` — the exact deployed weight."""
    dq = quant.affine_dequantize(q, dtype)
    if "perm" in q:
        invperm = torch.argsort(q["perm"].to(dq.device).long())
        dq = dq[:, invperm]
    if q.get("rot"):
        R = quant.rotation_matrix(
            q["d_in"], seed=q["rot_seed"], device=dq.device,
            kind=q.get("rot_kind", "qr")).to(dq.dtype)
        dq = dq @ R.T
    return dq


def _subsample_rows(X: torch.Tensor, keep: int) -> torch.Tensor:
    """Deterministic strided token subsample of [d_in, n] -> [d_in, <=keep].

    The repair solve runs in token space, so the captured calibration
    store is capped while the Gram keeps the full token count.
    """
    n = X.shape[1]
    if keep <= 0 or n <= keep:
        return X
    idx = torch.linspace(0, n - 1, keep, device="cpu").round().long()
    return X[:, idx].contiguous()


@torch.no_grad()
def gptaq_quantize_model(
    harness,
    spec: dict,
    fp_inputs: dict | None = None,
    fp_model=None,
) -> tuple[list, dict, dict]:
    """Sequential GPTQ/GPTAQ driver -> (applied, packed, captures).

    ``spec``: ``scheme`` ("gptq"|"gptaq"), ``bits``/``bits_map``,
    ``group_size``, ``alpha``, ``percdamp``, ``blocksize``, ``actorder``,
    ``static_groups``, ``mse``/``norm``/``grid``/``maxshrink``,
    ``rot``/``rot_seed``, ``calib_prompts`` (strs or LongTensor id
    rows), ``calib_keep_tokens`` (per-position cap on the stored repair
    calibration), ``calib_batch`` (capture chunk width), ``tensors``.

    ``fp_inputs`` may carry the pre-captured fp-teacher position inputs;
    otherwise GPTAQ captures them per position on ``fp_model`` — a
    second, never-quantized copy of the model (deepcopied here when not
    supplied) — so the asymmetric residual ``dXXT = Σ(X_fp−X_q)X_qᵀ``
    sees the exact fp activation at every position of the trajectory.
    ``captures`` returns the *quantized-trajectory* inputs per
    (position, layer) as ``{pos: {layer: X [d_in, n]}}`` (subsampled to
    ``calib_keep_tokens``, stored bf16 — the repair solve upcasts to
    fp32 at use time) — the calibration the repair path reuses.
    """
    scheme = spec.get("scheme", "gptaq")
    asymmetric = scheme == "gptaq"
    prompts = list(spec.get("calib_prompts") or [])
    tensors = spec.get("tensors") or quant.QUANT_TENSORS
    keep = int(spec.get("calib_keep_tokens", 8192))
    batch_seqs = int(spec.get("calib_batch", 16))
    dev = torch.device(harness.device)
    L = harness.num_layers

    # ``calib_dtype``: run the capture/quantization pass on an fp32
    # shadow of the model — the deployed weights stay untouched (the
    # packed codes replay onto any dtype), but the trajectory activations
    # and Grams are computed without low-precision rounding noise.
    # ``nn.Module.to`` swaps Parameter.data in place, so the applied
    # (weight, orig) pairs stay live and ``search.revert`` restores the
    # original weights exactly (bf16 -> fp32 -> bf16 is lossless).
    calib_dtype = spec.get("calib_dtype")
    if isinstance(calib_dtype, str):
        calib_dtype = {
            "fp32": torch.float32, "float32": torch.float32,
            "f32": torch.float32,
            "fp16": torch.float16, "float16": torch.float16,
            "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
            "fp64": torch.float64, "float64": torch.float64,
        }.get(calib_dtype)
    model = harness.model
    orig_dtype = next(model.parameters()).dtype
    casted = calib_dtype is not None and calib_dtype != orig_dtype
    if casted:
        model.to(calib_dtype)

    own_fp = None
    if asymmetric and fp_inputs is None and fp_model is None:
        # a second fp copy: the per-position fp inputs are then captured
        # on the same bounded schedule as X_q instead of one giant
        # pre-pass dict (raw fp inputs for every layer×position would
        # not fit in RAM at published calibration sizes)
        own_fp = fp_model = copy.deepcopy(harness.model)
        fp_model.eval()

    applied, packed, captures = [], {}, {}
    total_params, packed_bytes = 0, 0
    rot_seed = int(spec.get("rot_seed", spec.get("seed", 0)))
    bits_map = spec.get("bits_map") or {}
    # O(L) captures: each trajectory's residual stream is taped layer by
    # layer instead of re-running the quantized prefix for every layer
    taped = _layer_list(harness.model) is not None
    tape_q = LayerTape() if taped else None
    tape_f = (LayerTape() if taped and asymmetric and fp_inputs is None
              else None)
    try:
        for l in range(L):
            # fp-teacher inputs for the whole layer in ONE forward: the
            # fp model never changes inside the layer, so every position
            # sees the same fp block — identical inputs to 4 separate
            # passes at 1/4 the cost.
            Xf_all = None
            if asymmetric and fp_inputs is None:
                Xf_all = capture_position_inputs(
                    harness, POSITIONS, [l], prompts,
                    model=fp_model, truncate_at=l + 1,
                    batch_seqs=batch_seqs, tape=tape_f)
                if tape_f is not None:
                    tape_f.advance()
            # all four quantized-trajectory positions in ONE forward:
            # they are distinct inputs to modules inside the same block,
            # so separate per-position passes replay identical attention/
            # MLP compute four times.  Hooks capture them in execution
            # order before any member tensor of this layer is quantized.
            Xq_all = capture_position_inputs(
                harness, POSITIONS, [l], prompts,
                truncate_at=l + 1, batch_seqs=batch_seqs, tape=tape_q)
            jobs = []
            for pos, hook_mod, members in POSITIONS:
                members = [m for m in members if m in tensors]
                if not members:
                    continue
                try:
                    _module_at(harness, l, hook_mod)
                except AttributeError:
                    continue
                # quantized-trajectory input at (l, pos): the model holds
                # every earlier position/layer quantized; layers after l
                # are irrelevant to this input and sliced off.
                Xq = (Xq_all.get(pos) or {}).get(l)
                if not Xq:
                    continue
                captures.setdefault(pos, {})[l] = _subsample_rows(
                    torch.cat(Xq, 0).T.contiguous(), keep
                ).to(torch.bfloat16)  # bf16 host store — fp32 rows
                # are ~2x RAM for the same repair-solve input and the
                # lane holds captures across positions/layers
                Xf = None
                if asymmetric:
                    if fp_inputs is not None:
                        Xf = (fp_inputs.get(pos) or {}).get(l)
                    else:
                        Xf = (Xf_all.get(pos) or {}).get(l)
                H, D, n_tok = _gram_stats(Xq, Xf, dev)
                if H is None:
                    continue
                if spec.get("rot"):
                    # once per shared position, with every thread — not
                    # once per member tensor inside the 1-thread pool
                    R = quant.rotation_matrix(
                        H.shape[0], seed=rot_seed, device=dev,
                        kind=spec.get("rot_kind", "qr"))
                    H, D = _rotate_grams(H, D, R.to(H.dtype), dev, H.dtype)
                for t in members:
                    try:
                        W = harness.layer_weight(l, t)
                    except AttributeError:
                        continue
                    b = quant.bits_for(f"{l}.{t}", spec.get("bits", 4),
                                       bits_map)
                    if b >= 16:
                        continue
                    # host-side snapshot + packed codes: the run cache
                    # keeps every packed dict for the whole lane, so
                    # device-resident storage pins ~1.5 GiB of VRAM per
                    # spec — the v10 T4 OOM (see quantize_weights). The
                    # snapshot is stored in the *deployment* dtype, not
                    # the calibration dtype — on an fp32-calib run the
                    # fp32 values are the bf16 originals upcast exactly,
                    # so this halves the transient without losing a bit.
                    # ``copy=True`` is load-bearing: ``.to`` aliases the
                    # live weight when device+dtype already match, which
                    # would make ``revert`` a silent no-op.
                    orig = W.detach().to(
                        device="cpu", dtype=orig_dtype, copy=True)
                    jobs.append((f"{l}.{t}", W, orig, H, D, b))

            def one(job):
                name, W, _orig, Hj, Dj, b = job
                q, dq = obc_quantize(
                    W, Hj, Dj,
                    bits=b,
                    group_size=int(spec.get("group_size", 128)),
                    alpha=float(spec.get("alpha", 0.25)),
                    percdamp=float(spec.get("percdamp", 0.01)),
                    blocksize=int(spec.get("blocksize", 128)),
                    actorder=bool(spec.get("actorder", False)),
                    static_groups=bool(spec.get("static_groups", False)),
                    mse=bool(spec.get("mse", False)),
                    norm=float(spec.get("norm", 2.4)),
                    grid=int(spec.get("grid", 100)),
                    maxshrink=float(spec.get("maxshrink", 0.8)),
                    rot_seed=rot_seed if spec.get("rot") else None,
                    rot_kind=spec.get("rot_kind", "qr"),
                    grams_rotated=True,
                )
                return name, q, dq

            def commit(name, job, q, dq):
                nonlocal total_params, packed_bytes
                _name, W, orig, _H, _D, _b = job
                W.copy_(dq)
                applied.append((W, orig))
                packed[name] = quant._packed_cpu(q)
                total_params += W.numel()
                packed_bytes += quant.quantized_dict_bytes(q)

            # The captures for this layer are fixed before quantization
            # starts, so its member solves are independent.  Each solve is
            # deliberately single-threaded (skinny-op CPU kernels thread
            # badly); running q/k/v, o, gate/up and down concurrently uses
            # the physical cores without changing any numerical result.
            # A wide-input solve (down_proj, d_in 4864) is dominated by
            # its O(d_in³) factor/residual/rotation GEMMs and would run
            # alone on one thread long after the pool drained, so it runs
            # after the pool with every intra-op thread instead.
            pooled, serial = [], jobs
            if dev.type == "cpu":
                pooled = [j for j in jobs if j[1].shape[1] <= 2048]
                serial = [j for j in jobs if j[1].shape[1] > 2048]
            if len(pooled) > 1:
                old_threads = torch.get_num_threads()
                torch.set_num_threads(1)
                try:
                    workers = min(
                        len(pooled), (os.cpu_count() or 2) // 2 or 1)
                    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
                        futs = {
                            ex.submit(one, job): job for job in pooled
                        }
                        for fut in concurrent.futures.as_completed(futs):
                            name, q, dq = fut.result()
                            commit(name, futs[fut], q, dq)
                finally:
                    torch.set_num_threads(old_threads)
            else:
                serial = pooled + serial
            for job in serial:
                name, q, dq = one(job)
                commit(name, job, q, dq)
            if tape_q is not None and l + 1 < L:
                # layer l is now quantized: tape its output as the
                # trajectory input of layer l + 1
                capture_position_inputs(
                    harness, (), [l], prompts, batch_seqs=batch_seqs,
                    tape=tape_q)
                tape_q.advance()
    finally:
        del own_fp, fp_model, tape_q, tape_f
        if casted:
            model.to(orig_dtype)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    impls = {
        q.get("impl", scheme)
        for n, q in packed.items() if not n.startswith("_")
    }
    packed["_accounting"] = {
        "quantized_params": total_params,
        "packed_bytes": packed_bytes,
        "scheme": scheme,
        "group_size": int(spec.get("group_size", 128)),
        "impl": "/".join(sorted(impls)) or scheme,
    }
    return applied, packed, captures


@torch.no_grad()
def apply_packed(harness, packed: dict) -> list:
    """Replay a packed quantization: write dequantized weights in place.

    Deterministic and cheap — the adapter's prepare pays the calibration
    once, ``apply()`` at score time just rewrites the dequantized codes.
    Packed dicts are stored host-side; each tensor's payload is lifted to
    the weight's device for the dequantize, one at a time.
    """
    applied = []
    for name, q in packed.items():
        if name.startswith("_"):
            continue
        l_s, t = name.split(".", 1)
        W = harness.layer_weight(int(l_s), t)
        orig = W.detach().to("cpu", copy=True)  # host-side snapshot
        dq = gptq_dequantize(quant.packed_to(q, W.device), W.dtype)
        W.copy_(dq.to(W.device))
        applied.append((W, orig))
    return applied
