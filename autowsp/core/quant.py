"""Low-bit weight quantization for the compress lane.

Two quantizers, both pure-PyTorch, calibration-free, and honest about
what they store:

- ``affine`` — group-wise asymmetric round-to-nearest (RTN): the same
  family every published 2-4-bit baseline builds on (GPTQ/AWQ/HQQ all
  quantize to an integer grid + fp scales; this module supplies the grid,
  the vendored tool supplies its own quantize step when present).
- ``turboquant`` — a clean-room reimplementation of the TurboQuant idea
  (arXiv:2504.19874): a seeded random orthogonal rotation spreads each
  weight row's mass near-uniformly so its rotated coordinates are ~iid
  Gaussian, then a Lloyd-Max scalar codebook (the provably near-optimal
  codebook for Gaussian sources) quantizes each coordinate. No
  calibration, no per-tensor tuning — the rotation seed is the only
  state (the matrix itself is never stored; bpw accounting counts the
  seed as O(1)).

Both paths produce *fake-quant* weight writes (dequantize-then-store in
the weight dtype) plus a packed code+scale payload: quality is measured
on the dequantized model exactly like the published baselines, while
``effective_bpw``/``packed_bytes`` report the true compressed footprint
including scale/zero/rotation-seed overhead. A side ``.qpack``
safetensors file can persist the packed form (``save_qpack``).

Dtype contract: quantize/dequantize math runs in ``surgery.math_dtype``
(fp32 floor, fp64 preserved) and the dequantized write casts once at the
weight boundary — the same rule as every other edit in this repo.
"""

from __future__ import annotations

import concurrent.futures
import os

import torch

from . import surgery

#: Optimal Max-Lloyd centroids for a unit-variance Gaussian source —
#: the classical published values (Paez & Glisson 1972; standard in
#: modern scalar-quant work). Index = bits.
LLOYD_MAX = {
    1: [-0.7979, 0.7979],
    2: [-1.5104, -0.4528, 0.4528, 1.5104],
    3: [
        -2.1519, -1.3439, -0.7560, -0.2451,
        0.2451, 0.7560, 1.3439, 2.1519,
    ],
    4: [
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881,
        -0.1284, 0.1284, 0.3881, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690,
        2.7326,
    ],
}

#: Weight tensors the compress lane quantizes. Short attribute names are
#: matched inside each decoder layer (``mlp.down_proj`` -> "down_proj").
QUANT_TENSORS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

#: fp16 metadata width used for scales/zeros and saved side patches.
META_BITS = 16


# ---------------------------------------------------------------------------
# affine (RTN) quantization
# ---------------------------------------------------------------------------


def _pad_lastdim(x: torch.Tensor, g: int) -> tuple[torch.Tensor, int]:
    d = x.shape[-1]
    pad = (-d) % g
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    return x, d


def affine_quantize(
    W: torch.Tensor, bits: int, group_size: int = 128
) -> dict:
    """Group-wise asymmetric RTN -> codes/scales/zeros (math dtype).

    Per (row, group): ``s = (max-min)/(2^b-1)``, ``z = round(-min/s)``,
    ``q = clamp(round(w/s)+z, 0, 2^b-1)``. Degenerate groups (s==0) get
    s=1,z=0 so dequant is always defined.
    """
    dt = surgery.math_dtype(W)
    x = W.detach().to(dt)
    x, d = _pad_lastdim(x, group_size)
    rows, dg = x.shape
    ng = dg // group_size
    xg = x.reshape(rows, ng, group_size)
    lo, hi = xg.min(-1).values, xg.max(-1).values
    qmax = (1 << bits) - 1
    s = ((hi - lo) / qmax).clamp_min(torch.finfo(dt).tiny)
    z = torch.round(-lo / s).clamp(0, qmax)
    q = torch.round(xg / s.unsqueeze(-1) + z.unsqueeze(-1)).clamp(0, qmax)
    return {
        "codes": q.to(torch.uint8).reshape(rows, dg)[:, :d],
        "scales": s,
        "zeros": z,
        "bits": bits,
        "group_size": group_size,
        "d_in": d,
        "scheme": "affine",
    }


def affine_dequantize(q: dict, dtype: torch.dtype) -> torch.Tensor:
    """codes/scales/zeros -> dequantized weights [rows, d_in] in ``dtype``."""
    rows, d = q["codes"].shape
    ng = q["scales"].shape[-1]
    g = q["group_size"]
    codes = q["codes"].float()
    codes, _ = _pad_lastdim(codes, g)
    xg = codes.reshape(rows, ng, g)
    x = (xg - q["zeros"].unsqueeze(-1)) * q["scales"].unsqueeze(-1)
    return x.reshape(rows, ng * g)[:, :d].to(dtype)


def _hqq_vendor_quantize(
    W: torch.Tensor, bits: int, group_size: int
) -> dict | None:
    """The vendored HQQ Quantizer (autowsp/third_party/hqq, Apache-2.0).

    Returns the shared {codes,scales,zeros} schema, or None when the
    vendored package cannot quantize this tensor (unsupported bit width
    or a group size that does not divide numel).
    """
    try:
        from autowsp.third_party.hqq import Quantizer
    except Exception:
        try:
            from third_party.hqq import Quantizer
        except Exception:
            return None
    if bits not in Quantizer.SUPPORTED_BITS:
        return None
    g = next(
        (g for g in (group_size, 64, 32, 16, 8, 4, 2, 1)
         if W.numel() % g == 0),
        None,
    )
    if g is None:
        return None
    try:
        W_q, meta = Quantizer.quantize(
            W.float(), nbits=bits, channel_wise=True, group_size=g,
            optimize=True, axis=0, bitpack=False, device=str(W.device),
        )
    except Exception:
        return None
    # W_q arrives on HQQ's flat grouping grid [g, -1] with per-column
    # (scale, zero); our schema is per-(row,group) codes — equivalent,
    # just re-labelled. `zero` is in code units (not rounded by default).
    n_groups = W_q.shape[1]
    return {
        "codes": W_q.to(torch.uint8),
        "scales": meta["scale"].reshape(1, n_groups).expand(1, n_groups),
        "zeros": meta["zero"].reshape(1, n_groups),
        "bits": bits,
        "group_size": g,
        "d_in": W.shape[-1],
        "scheme": "hqq",
        "hqq_grid": True,  # codes live on the [g,-1] grid, not [rows,d]
        "shape": tuple(W.shape),
    }


def _hqq_dequantize(q: dict, dtype: torch.dtype) -> torch.Tensor:
    """codes/scales/zeros on the HQQ flat grid -> dequantized weights."""
    x = (q["codes"].float() - q["zeros"]) * q["scales"]
    return x.reshape(q["shape"]).to(dtype)


def _hqq_fallback_quantize(
    W: torch.Tensor, bits: int, group_size: int = 128, iters: int = 15
) -> dict:
    """HQQ-style scale/zero optimisation on the affine grid.

    Clean-room implementation of the HQQ idea (mobiusml/hqq, Apache-2.0):
    RTN init, then a few coordinate-descent sweeps that pick each group's
    (scale, zero) minimising ||W - dequant(q(W))|| over a small shrink
    grid — no gradients, no calibration data. Used only when the vendored
    Quantizer cannot handle the tensor (odd shapes/bit widths).
    """
    dt = surgery.math_dtype(W)
    x = W.detach().to(dt)
    x, d = _pad_lastdim(x, group_size)
    rows, dg = x.shape
    ng = dg // group_size
    qmax = (1 << bits) - 1

    # candidate shrink factors for the min/max bracket (HQQ's lp-norm
    # grid reduced to a fixed multiplicative sweep — calibration-free);
    # the factors are python scalars, so the grid itself stays on CPU
    shrinks = torch.linspace(1.0, 0.7, iters, dtype=dt, device="cpu")
    xg = x.reshape(rows, ng, group_size)
    best_err = torch.full(
        (rows, ng), float("inf"), dtype=dt, device=x.device)
    bs = torch.ones(rows, ng, dtype=dt, device=x.device)
    bz = torch.zeros(rows, ng, dtype=dt, device=x.device)
    for f in shrinks.tolist():
        lo, hi = xg.min(-1).values * f, xg.max(-1).values * f
        s = ((hi - lo) / qmax).clamp_min(torch.finfo(dt).tiny)
        z = torch.round(-lo / s).clamp(0, qmax)
        q = torch.round(
            xg / s.unsqueeze(-1) + z.unsqueeze(-1)
        ).clamp(0, qmax)
        deq = (q - z.unsqueeze(-1)) * s.unsqueeze(-1)
        err = (deq - xg).pow(2).sum(-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        bs = torch.where(better, s, bs)
        bz = torch.where(better, z, bz)
    q = torch.round(
        xg / bs.unsqueeze(-1) + bz.unsqueeze(-1)
    ).clamp(0, qmax)
    return {
        "codes": q.to(torch.uint8).reshape(rows, dg)[:, :d],
        "scales": bs,
        "zeros": bz,
        "bits": bits,
        "group_size": group_size,
        "d_in": d,
        "scheme": "hqq",
    }


# ---------------------------------------------------------------------------
# TurboQuant (clean-room): seeded rotation + Lloyd-Max scalar codebook
# ---------------------------------------------------------------------------

_ROT_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _hadamard(n: int) -> torch.Tensor:
    """Normalised Walsh-Hadamard matrix for a power-of-two ``n``."""
    H = torch.ones(1, 1, dtype=torch.float32, device="cpu")
    while H.shape[0] < n:
        H = torch.cat(
            [torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / (n ** 0.5)


def _qr_rotation(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g, device="cpu")
    Q, _ = torch.linalg.qr(A)
    return Q.contiguous()


def _block_hadamard_rotation(d: int, seed: int) -> torch.Tensor:
    """Randomised block-Hadamard orthogonal rotation for non-power-of-two dims.

    QuaRot/SpinQuant use Hadamard rotations because their uniformly small
    entries suppress outlier coordinates better than a typical dense random
    orthogonal matrix.  Transformer widths here are not powers of two
    (896 = 7x128, 4864 = 19x256), so the rotation is a randomised
    Kronecker composition: a small orthogonal matrix mixes the blocks and
    each block applies a signed, permuted Walsh-Hadamard transform.  The
    result is exactly orthogonal and still stored as one seed.
    """
    block = d & -d  # largest power-of-two divisor
    if block < 4:
        return _qr_rotation(d, seed)
    nb = d // block
    g = torch.Generator().manual_seed(seed)
    H = _hadamard(block)
    B = torch.zeros(d, d, dtype=torch.float32, device="cpu")
    for b in range(nb):
        perm = torch.randperm(block, generator=g, device="cpu")
        signs = torch.where(
            torch.rand(block, generator=g, device="cpu") < 0.5, -1.0, 1.0)
        Hb = H[perm, :] * signs.unsqueeze(1)
        sl = slice(b * block, (b + 1) * block)
        B[sl, sl] = Hb
    # Mix the blocks themselves; kron(Q, I) @ B is still exactly orthogonal.
    A = torch.randn(nb, nb, generator=g, device="cpu")
    Q, _ = torch.linalg.qr(A)
    M = torch.kron(Q.contiguous(), torch.eye(block, device="cpu"))
    return (M @ B).contiguous()


def rotation_matrix(
    d: int, seed: int = 0, device=None, kind: str = "qr"
) -> torch.Tensor:
    """Seeded orthogonal rotation R in R^{d x d}.

    ``kind="qr"`` is the historical dense Gaussian-QR rotation;
    ``kind="hadamard"`` is the randomised block-Hadamard rotation.  Both
    are deterministic given (d, seed, kind), cached canonically on CPU,
    and represented in artifacts by the seed/kind rather than a matrix.
    """
    if kind not in ("qr", "hadamard"):
        raise ValueError(f"unknown rotation kind {kind!r}")
    key = (d, seed, kind)
    R = _ROT_CACHE.get(key)
    if R is None:
        R = (_block_hadamard_rotation(d, seed) if kind == "hadamard"
             else _qr_rotation(d, seed))
        _ROT_CACHE[key] = R
    return R.to(device) if device is not None else R


def turboquant_quantize(
    W: torch.Tensor, bits: int, seed: int = 0
) -> dict:
    """Rotate each row by R, scalar-quantize coords to the Gaussian
    codebook, keep a per-row fp16 norm.

    Row w (d,): ``s = ||w||/sqrt(d)``; ``z = w R / s`` has ~N(0,1)
    coordinates (the rotation mixes each row's energy uniformly), so the
    Lloyd-Max codebook is the near-optimal scalar quantizer. Codes are
    ``2^bits`` indices; the scale is the only per-row metadata.
    """
    dt = surgery.math_dtype(W)
    x = W.detach().to(dt)
    d = x.shape[-1]
    R = rotation_matrix(d, seed, device=x.device).to(dt)
    s = x.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(dt).tiny) / (
        d ** 0.5
    )
    z = (x @ R) / s  # ~ N(0,1) coordinates
    centroids = torch.tensor(
        LLOYD_MAX[bits], dtype=dt, device=z.device
    )
    # nearest-centroid index per coordinate
    dist = (z.unsqueeze(-1) - centroids).abs()
    codes = dist.argmin(-1)
    return {
        "codes": codes.to(torch.uint8),
        "scales": s.squeeze(-1),
        "seed": seed,
        "bits": bits,
        "d_in": d,
        "scheme": "turboquant",
    }


def turboquant_dequantize(q: dict, dtype: torch.dtype) -> torch.Tensor:
    d = q["d_in"]
    dt = torch.float32
    dev = q["codes"].device
    R = rotation_matrix(d, q["seed"], device=dev).to(dt)
    centroids = torch.tensor(
        LLOYD_MAX[q["bits"]], dtype=dt, device=dev)
    z = centroids[q["codes"].long()] * q["scales"].unsqueeze(-1).to(dt)
    return (z @ R.T).to(dtype)


# ---------------------------------------------------------------------------
# packing + honest size accounting
# ---------------------------------------------------------------------------


def _bitpack_shape(bits: int) -> tuple[int, int]:
    """(codes, bytes) in one whole bitstream block for ``bits`` <= 8."""
    import math

    codes = 8 // math.gcd(int(bits), 8)
    return codes, int(bits) * codes // 8


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes densely into a little-endian bitstream.

    For 3/5-bit widths a whole block is 8 codes -> 3/5 bytes; for
    1/2/4/8 it reduces to the historical byte layout (first code in the
    low bits).  The blockwise form is vectorized but exact.
    """
    bits = int(bits)
    if not 1 <= bits <= 8:
        raise ValueError("pack_codes supports 1..8 bit codes")
    per, nbytes = _bitpack_shape(bits)
    flat = codes.reshape(-1).to(torch.uint8)
    pad = (-flat.numel()) % per
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    flat = flat.reshape(-1, per)
    out = torch.zeros(
        flat.shape[0], nbytes, dtype=torch.uint8, device=flat.device)
    mask = (1 << bits) - 1
    for j in range(per):
        bit0 = j * bits
        byte0, shift = bit0 // 8, bit0 % 8
        vals = flat[:, j].to(torch.int32) & mask
        shifted = vals << shift
        out[:, byte0] |= (shifted & 0xFF).to(torch.uint8)
        if shift + bits > 8:
            out[:, byte0 + 1] |= (shifted >> 8).to(torch.uint8)
    return out.reshape(-1)


def unpack_codes(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    """Inverse of :func:`pack_codes` for the first ``n`` codes."""
    bits = int(bits)
    per, nbytes = _bitpack_shape(bits)
    if packed.numel() % nbytes:
        raise ValueError("packed bitstream is not a whole number of blocks")
    blocks = packed.reshape(-1, nbytes)
    out = torch.zeros(
        blocks.shape[0], per, dtype=torch.uint8, device=packed.device)
    mask = (1 << bits) - 1
    for j in range(per):
        bit0 = j * bits
        byte0, shift = bit0 // 8, bit0 % 8
        vals = blocks[:, byte0].to(torch.int32)
        if shift + bits > 8:
            vals |= blocks[:, byte0 + 1].to(torch.int32) << 8
        out[:, j] = ((vals >> shift) & mask).to(torch.uint8)
    return out.reshape(-1)[:n]


def quantized_dict_bytes(q: dict) -> int:
    """True packed footprint of one quantized tensor (bytes)."""
    codes_bytes = (q["codes"].numel() * q["bits"] + 7) // 8
    meta = sum(
        v.numel() * 2 for k, v in q.items()
        if k in ("scales", "zeros") and isinstance(v, torch.Tensor)
    )
    return codes_bytes + meta  # rotation seed / ints are O(1) -> ignored


def dequantize_packed(q: dict, dtype: torch.dtype) -> torch.Tensor:
    """Inverse of any quantize path -> dequantized weights in ``dtype``."""
    scheme = q["scheme"]
    if q.get("hqq_grid"):
        return _hqq_dequantize(q, dtype)
    if scheme in ("affine", "rtn", "hqq"):
        return affine_dequantize(q, dtype)
    if scheme in ("gptaq", "gptq"):
        from . import gptq
        return gptq.gptq_dequantize(q, dtype)
    if scheme == "turboquant":
        return turboquant_dequantize(q, dtype)
    raise ValueError(f"unknown packed scheme {scheme!r}")


def quantize_tensor(
    W: torch.Tensor,
    bits: int,
    scheme: str = "affine",
    group_size: int = 128,
    seed: int = 0,
) -> tuple[dict, torch.Tensor]:
    """Dispatch: returns (packed dict, dequantized W in W.dtype)."""
    if scheme in ("affine", "rtn"):
        q = affine_quantize(W, bits, group_size)
    elif scheme == "hqq":
        q = _hqq_vendor_quantize(W, bits, group_size)
        if q is not None:
            # auditable: the vendored Quantizer produced this tensor
            q["impl"] = "vendor"
        else:
            # explicit fallback — recorded so a report can tell when the
            # vendored path did *not* run (e.g. the Kaggle install gap)
            q = _hqq_fallback_quantize(W, bits, group_size)
            q["impl"] = "fallback"
    elif scheme == "turboquant":
        q = turboquant_quantize(W, bits, seed=seed)
    else:
        raise ValueError(f"unknown quant scheme {scheme!r}")
    q["bits"] = bits
    dq = dequantize_packed(q, torch.float32)
    return q, dq.to(W.dtype)


def packed_to(q: dict, device) -> dict:
    """Relocate every tensor field of a packed dict to ``device``.

    Packed manifests are stored host-side (they can outlive a whole lane
    run — five cached GPTAQ packs would pin ~1.5 GiB of VRAM on a T4);
    dequantize/apply paths call this to lift one tensor's payload back
    to the compute device on demand.
    """
    dev = torch.device(device)
    return {
        k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
        for k, v in q.items()
    }


def _packed_cpu(q: dict) -> dict:
    return packed_to(q, "cpu")


def iter_quantizable(harness, include_embed: bool = False):
    """Yield (name, weight) for every linear weight in the decoder stack.

    ``include_embed`` also yields embed_tokens/lm_head — off by default,
    matching every published protocol (embeddings stay full-precision;
    the bpw accounting still counts their fp16 size honestly).
    """
    seen = set()
    for l in range(harness.num_layers):
        for t in QUANT_TENSORS:
            try:
                W = harness.layer_weight(l, t)
            except Exception:
                continue
            if id(W) in seen:
                continue
            seen.add(id(W))
            yield f"{l}.{t}", W
    if include_embed:
        emb = getattr(
            getattr(harness.model, "model", harness.model), "embed_tokens",
            None,
        )
        if emb is not None and id(emb.weight) not in seen:
            seen.add(id(emb.weight))
            yield "embed_tokens", emb.weight
        head = harness.unembedding
        if id(head) not in seen:
            yield "lm_head", head


def quantize_weights(
    harness,
    spec: dict,
) -> tuple[list, dict]:
    """Quantize the model in place; return (applied, packed manifest).

    ``spec``: {"scheme", "bits" | "bits_map", "group_size", "seed",
    "include_embed", "tensors"} — ``bits_map`` maps a tensor-type key
    (``"attn"``/``"mlp"``/exact tensor name) or layer-keyed dict to a bit
    width for per-layer allocation.

    Returns ``applied`` = [(W, orig)] in write order for exact revert,
    and ``packed`` = {"<name>": q-dict} plus accounting fields. The
    dequantized values are written into the live weights (fake-quant —
    the published-baseline protocol); the packed codes/scales are the
    honest compressed artifact for .qpack + bpw metrics.
    """
    scheme = spec.get("scheme", "affine")
    bits_map = spec.get("bits_map") or {}
    group_size = int(spec.get("group_size", 128))
    seed = int(spec.get("seed", 0))
    tensors = spec.get("tensors")
    applied, packed = [], {}
    total_params, packed_bytes = 0, 0
    jobs = []
    for i, (name, W) in enumerate(
        iter_quantizable(harness, spec.get("include_embed", False))
    ):
        if tensors is not None and name.split(".", 1)[1] not in tensors:
            continue
        b = bits_for(name, spec.get("bits", 4), bits_map)
        if b >= 16:  # "leave fp16" allocation entry
            continue
        # host-side originals + packed manifest: the (W, orig) snapshot
        # and the codes/scales outlive the quantize call (the runner's
        # apply/revert lifecycle and the lane's run cache), so keeping
        # them on the accelerator pins a second model's worth of VRAM
        # across methods — the v10 T4 OOM. copy_ crosses devices fine.
        orig = W.detach().to("cpu", copy=True)
        jobs.append((name, W, orig, b, seed + i * 7919))

    def one(job):
        name, W, _orig, b, seed_i = job
        q, dq = quantize_tensor(
            W, b, scheme=scheme, group_size=group_size, seed=seed_i,
        )
        return name, q, dq

    def commit(job, name, q, dq):
        nonlocal total_params, packed_bytes
        _name, W, orig, _b, _seed_i = job
        with torch.no_grad():
            W.copy_(dq)
        applied.append((W, orig))
        packed[name] = _packed_cpu(q)
        total_params += W.numel()
        packed_bytes += quantized_dict_bytes(q)

    # Independent tensor solves are single-threaded on CPU: HQQ's many
    # small/medium kernels thread inefficiently one-at-a-time, while six
    # independent tensors use the physical cores cleanly.  The quantized
    # result for each tensor depends only on its own weight, so the
    # scheduling order cannot change the artifact.
    cpu = harness.device == "cpu" or str(harness.device) == "cpu"
    large = sum(job[1].numel() for job in jobs) > 50_000_000
    if cpu and large and len(jobs) > 1 and not any(job[1].is_meta for job in jobs):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            workers = min(len(jobs), (os.cpu_count() or 2) // 2 or 1)
            with concurrent.futures.ThreadPoolExecutor(workers) as ex:
                futs = {ex.submit(one, job): job for job in jobs}
                for fut in concurrent.futures.as_completed(futs):
                    name, q, dq = fut.result()
                    commit(futs[fut], name, q, dq)
        finally:
            torch.set_num_threads(old_threads)
    else:
        for job in jobs:
            name, q, dq = one(job)
            commit(job, name, q, dq)
    impls = {
        q.get("impl", scheme)
        for n, q in packed.items() if not n.startswith("_")
    }
    packed["_accounting"] = {
        "quantized_params": total_params,
        "packed_bytes": packed_bytes,
        "scheme": scheme,
        "group_size": group_size,
        "impl": "/".join(sorted(impls)),
    }
    return applied, packed


def bits_for(name: str, default: int, bits_map: dict) -> int:
    """Resolve a tensor name ("3.self_attn.o_proj") to a bit width."""
    tname = name.split(".", 1)[1] if "." in name else name
    if tname in bits_map:
        v = bits_map[tname]
    elif tname.startswith("self_attn") and "attn" in bits_map:
        v = bits_map["attn"]
    elif tname.startswith("mlp") and "mlp" in bits_map:
        v = bits_map["mlp"]
    elif name in bits_map:  # layer-qualified entry
        v = bits_map[name]
    else:
        return int(default)
    if isinstance(v, dict):  # {"default": b, "<layer>": b}
        layer = name.split(".", 1)[0]
        return int(v.get(layer, v.get("default", default)))
    return int(v)


def model_footprint(
    harness, packed: dict, extra_bytes: int = 0
) -> dict:
    """Honest model-size accounting for a quantized run.

    Quantized tensors contribute their packed code+scale bytes; every
    other parameter (embeddings, norms, biases, lm_head when untied)
    contributes 16 bits — the deployment dtype of the baselines.
    ``extra_bytes`` adds a repair side-patch footprint.
    """
    quant_names = {k for k in packed if not k.startswith("_")}
    packed_bytes = packed.get("_accounting", {}).get("packed_bytes", 0)
    qparams = packed.get("_accounting", {}).get("quantized_params", 0)
    total = sum(p.numel() for p in harness.model.parameters())
    fp_params = total - qparams
    total_bytes = packed_bytes + fp_params * 2 + extra_bytes
    return {
        "packed_bytes": total_bytes,
        "quantized_param_bytes": packed_bytes,
        "fp_param_bytes": fp_params * 2 + extra_bytes,
        "total_params": total,
        "quantized_params": qparams,
        # bpw on the quantized linear tensors alone (codes + fp16
        # scale/zero meta) — the "4.5 bpw" style figure a quant paper
        # quotes; codes count at `bits` width = true nibble/2-bit packed
        # size (same payload save_qpack writes).
        "linear_bpw": round(8 * packed_bytes / max(1, qparams), 3),
        # same quantized-linear denominator but including any side repair:
        # the bucket key remains the payload convention above, while this
        # additive field makes the genuinely deployed linear bits explicit.
        "linear_bpw_with_repair": round(
            8 * (packed_bytes + extra_bytes) / max(1, qparams), 3),
        # whole-model bpw: packed quantized tensors + fp16 for every
        # unquantized parameter (embeddings, norms, lm_head when untied)
        "bits_per_weight": round(8 * total_bytes / max(1, total), 3),
        "size_vs_fp16": round(
            total_bytes / max(1, total * 2), 4
        ),
    }


def save_qpack(packed: dict, path: str) -> str:
    """Persist packed codes/scales/zeros as a safetensors sidecar."""
    from safetensors.torch import save_file

    tensors = {}
    for name, q in packed.items():
        if name.startswith("_"):
            continue
        key = name.replace(".", "__")
        tensors[f"{key}.codes"] = pack_codes(
            q["codes"].reshape(-1), q["bits"]
        ).cpu()
        tensors[f"{key}.codes_shape"] = torch.tensor(
            list(q["codes"].shape), dtype=torch.int64, device="cpu"
        )
        for k in ("scales", "zeros"):
            if isinstance(q.get(k), torch.Tensor):
                tensors[f"{key}.{k}"] = q[k].to(torch.float16).cpu()
    save_file(tensors, path)
    return path
