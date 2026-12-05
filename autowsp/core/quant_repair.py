"""Closed-form low-rank repair for quantized weights (STEP 3).

After a quantization pass writes ``Q(W)`` in place of ``W``, the model's
activation drift on calibration inputs ``X`` is ``(W - Q)X``. This module
solves, per edited tensor, the ridge least-squares repair

    min_Delta  ||(Q + Delta) X - W X||_F^2  s.t.  rank(Delta) <= r,
                                             ||Delta||_F <= tau * ||W||_F

whose unconstrained solution is the closed form

    Delta* = (E X) X^T (X X^T + lam I)^-1,   E = W - Q

then rank-r truncation and trust-radius projection — no gradients,
no data beyond the calibration forwards already captured.

The solve is done in *token space*: by the push-through identity
``(X X^T + lam I)^-1 X = X (X^T X + lam I)^-1`` the ridge solve becomes
an ``n x n`` system, so ``Delta* = (E X) Q`` with ``Q = (X^T X + lam'
I)^-1 X^T`` — an ``[d_out, n] @ [n, d_in]`` product of rank <= n that
the calibration token count (``n ~= 52``) keeps tiny. A thin QR on
``A = E X`` plus a skinny SVD of ``B = Ra Q`` recovers the exact top-r
truncation of ``Delta*`` — the identical singular spectrum and factors
a dense SVD would return (up to float32 roundoff), without ever forming
or factoring a ``d_in x d_in`` system or the ``d_out x d_in`` product.
``Q`` depends only on the calibration inputs, so ``build_precomp``
caches it per (tensor, layer) and every repair call / program-search
trial reuses it — the earlier per-tensor ``O(d_in^3)`` solve + full SVD
(~50s per tensor on a loaded CPU, ~12,600s per method) collapses to a
few skinny matmuls. Two apply modes:

- ``side``  — Delta is added to the (dequantized) weights as a fp16
  low-rank patch; costs ``16*r*(d_out+d_in)`` extra bits, honestly
  counted in the footprint. This is the default: re-quantizing after
  repair would re-quantize the repair away at 2-4 bits.
- ``requant`` — Delta is folded into the weights and the tensor is
  re-quantized at the same spec; zero extra footprint, partial repair.

``capture_module_inputs`` hooks each target linear's *input* on
calibration prompts — generic over all seven linear tensors, not just
the two the edit lane's TENSOR_INPUT_KIND covers.
"""

from __future__ import annotations

import torch

from . import surgery


def capture_module_inputs(
    harness,
    tensor: str,
    layers: list[int],
    prompts: list[str],
) -> dict[int, torch.Tensor]:
    """Input activations per (tensor, layer): {layer: X [d_in, n_tokens]}.

    One forward per prompt; inputs concat over batch×token positions and
    return on CPU fp32 — the repair solve's calibration matrix.
    """
    store: dict[int, list] = {l: [] for l in layers}

    def mk(l):
        def hook(_mod, inp):
            x = inp[0] if isinstance(inp, (tuple, list)) else inp
            store[l].append(
                x.detach().reshape(-1, x.shape[-1]).to("cpu", torch.float32)
            )
        return hook

    handles = []
    for l in layers:
        obj = harness.layers[l]
        for attr in tensor.split("."):
            obj = getattr(obj, attr)
        handles.append(obj.register_forward_pre_hook(mk(l)))
    try:
        for p in prompts:
            harness.model(harness.encode(p))
    finally:
        for h in handles:
            h.remove()
    return {
        l: torch.cat(store[l], dim=0).T.contiguous()  # [d_in, n]
        for l in layers if store[l]
    }


def solve_device(explicit=None) -> torch.device:
    """Where the repair solve runs: CUDA when present, else CPU."""
    if explicit is not None:
        return torch.device(explicit)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_precomp(
    X: torch.Tensor,
    lam: float = 1e-3,
    device: torch.device | str | None = None,
    eigen_rank: int | None = None,
    both: bool = False,
) -> dict:
    """X-dependent solve state, computed once per (tensor, layer).

    With ``M = X X^T + lam' I`` (d_in x d_in) the repair needs
    ``P = M^-1 X``. The push-through identity
    ``(X X^T + lam' I)^-1 X = X (X^T X + lam' I)^-1`` moves the solve to
    an n x n system ``K = X^T X + lam' I`` — exact, no approximation —
    so the cost drops from O(d_in^3) to O(d_in n^2). Stored:

    - ``Q = K^-1 X^T``      [n, d_in]  (== P^T, since K is symmetric)

    The caller gets ``Delta* = (E X) Q`` — an [d_out, n] x [n, d_in]
    product of rank <= n — so the truncation never touches a d_in-scale
    system again.

    ``eigen_rank`` switches to the activation-eigenspace solve
    (EoRA-style): eigendecompose ``XX^T`` once, keep the top-k
    eigenvectors ``Q_k`` and ``P = X^T Q_k`` — since
    ``Q_k^T X X^T Q_k = diag(lambda_k)`` the projected ridge solve is
    diagonal, and the resulting rank-k patch approximates Delta* under
    the activation-weighted norm ||(Delta - Delta*)X|| (what the model
    actually feels), not the plain Frobenius norm an SVD truncation of
    Delta* minimises. The token-space ``Q`` is then skipped entirely.

    The returned factors are stored host-side: a run's precomp cache
    accumulates one factor per (tensor, layer) and keeping it on the
    accelerator pins ~1 GiB+ per calibration spec on a T4 —
    the v10 OOM. ``solve_repair`` re-lifts them to the solve device
    per call (a skinny transfer).
    """
    dev = solve_device(device)
    Xf = X.detach().to(dev, torch.float32)
    # Same ridge strength the dense path used: lam' = lam*mean(diag(XX^T))
    # and mean(diag(XX^T)) = ||X||_F^2 / d_in — identical lambda, so both
    # solve variants use the same regularisation.
    scale = (Xf.norm() ** 2 / Xf.shape[0]
             + torch.finfo(torch.float32).eps).clamp_min(1e-8)
    if eigen_rank:
        d_in = Xf.shape[0]
        k = int(max(1, min(int(eigen_rank), d_in, Xf.shape[1])))
        if d_in <= 2048 or k * 4 >= d_in:
            # full eigendecomposition of XX^T — exact and cheap at
            # attention dims (896); ascending order from eigh.
            Gin = Xf @ Xf.T
            Gin = 0.5 * (Gin + Gin.T)
            lam_e, Qe = torch.linalg.eigh(Gin)
            Qk = Qe[:, -k:].contiguous()
            lk = lam_e[-k:].contiguous()
            P = Xf.T @ Qk
            del Gin, lam_e, Qe
        else:
            # large d_in (down_proj 4864): the top-k eigendirections of
            # XX^T are the left singular vectors of X — a randomized
            # low-rank SVD gets them in O(d_in n k) vs the O(d_in^3)
            # full eig (the only term that made this path slow enough
            # to matter on CPU). niter=4 keeps the decayed tail honest;
            # lam_k = sigma_k^2 and P = X^T Q_k = V sigma_k are free.
            # forked RNG: the rangefinder stays deterministic and never
            # perturbs the bench's global stream.
            devices = [] if dev.type == "cpu" else [dev]
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(0)
                Uk, Sk, Vk = torch.svd_lowrank(Xf, q=k, niter=4)
            Qk, lk, P = Uk, Sk * Sk, Vk * Sk.unsqueeze(0)
            del Uk, Sk, Vk
        eig = {
            "Qk": Qk.to("cpu"),
            "lam": lk.to("cpu"),
            "P": P.to("cpu"),             # X^T Q_k, [n, k]
            "scale": float(scale),
            "k": k,
        }
        if not both:
            del Xf
            return {"eig": eig, "lam": float(lam)}
    G = Xf.T @ Xf  # [n, n]
    K = G + lam * scale * torch.eye(G.shape[0], dtype=torch.float32, device=dev)
    try:
        L = torch.linalg.cholesky(K)
        Q = torch.cholesky_solve(Xf.T.unsqueeze(0), L.unsqueeze(0))[0]
    # numeric failures only — a bench MethodTimeout must propagate (the
    # one-shot SIGALRM cannot fire twice if the first is swallowed)
    except (torch.linalg.LinAlgError, RuntimeError):
        Q = torch.linalg.solve(K, Xf.T)
    # x_key ties this precomp to the exact calibration tensor it was
    # built on — repair_sweep callers share one cache across different
    # calibration sources (fp-teacher inputs vs a GPTAQ driver's
    # quantized-trajectory inputs); the lane keeps those dicts alive
    # for the whole run, so id() is a stable identity here. "X" aliases
    # the caller's own calibration store rather than duplicating it —
    # it is only ever read through solve_repair's device/dtype lift.
    out = {"X": X.detach().cpu(), "Q": Q.cpu(), "lam": float(lam),
           "n": Xf.shape[1],
           "x_key": (id(X), tuple(X.shape))}
    if eigen_rank:
        out["eig"] = eig
    return out


def _solve_core(
    E: torch.Tensor,
    pc: dict,
    rank: int,
    trust_radius: float | None,
    W_norm: float,
) -> dict:
    """Top-r truncation of Delta* = A Q via thin QR + skinny SVD.

    ``A = E X`` is [d_out, n]; thin QR gives ``A = Qa Ra`` with Qa
    orthonormal, so ``Delta* = Qa (Ra Q)`` and the n x d_in matrix
    ``B = Ra Q`` carries the *same* nonzero singular values and right
    singular vectors as Delta* — its SVD is the exact truncation, just
    computed on an n-rows matrix instead of the d_out x d_in product.
    ``U_r = Qa Ub_r`` maps the left factors back into weight space.
    Cost: O((d_out + d_in) n^2) — no O(d_in^3) solve, no full SVD.
    """
    Xf, Q = pc["X"], pc["Q"]
    A = E @ Xf                      # [d_out, n]
    Qa, Ra = torch.linalg.qr(A)     # thin: Qa [d_out,k], Ra [k,n]
    B = Ra @ Q                      # [k, d_in] — same spectrum as Delta*
    Ub, S, Vh = torch.linalg.svd(B, full_matrices=False)
    r = int(min(rank, S.numel()))
    U_r = Qa @ Ub[:, :r]            # [d_out, r]
    S_r, Vh_r = S[:r], Vh[:r]
    delta = (U_r * S_r) @ Vh_r
    # trust radius: ||Delta|| <= tau * ||W||
    dn = float(delta.norm())
    truncated = False
    if trust_radius is not None and dn > trust_radius * W_norm and dn > 0:
        s_factor = trust_radius * W_norm / dn
        S_r = S_r * s_factor
        delta = delta * s_factor
        truncated = True
        dn = trust_radius * W_norm
    pred = delta @ Xf
    resid = (A - pred).norm() / A.norm().clamp_min(
        torch.finfo(torch.float32).eps)
    return {
        "U": U_r, "S": S_r, "Vh": Vh_r,  # Delta = (U*S) @ Vh
        "delta": delta,
        "rank": r,
        "residual_ratio": float(resid),
        "delta_fro": dn,
        "trust_radius": trust_radius,
        "truncated": truncated,
        "err_fro": float(E.norm()),
    }


def solve_repair(
    W_ref: torch.Tensor,
    W_q: torch.Tensor,
    X: torch.Tensor,
    rank: int,
    trust_radius: float | None = 0.1,
    lam: float = 1e-3,
    precomp: dict | None = None,
    device=None,
) -> dict:
    """Closed-form low-rank Delta minimising output drift on X.

    ``W_ref`` the full-precision weight, ``W_q`` the dequantized weight,
    ``X`` calibration inputs [d_in, n] (fp32). ``precomp`` may carry the
    output of :func:`build_precomp` for this X — callers sweeping many
    quantizations over the same calibration build it once. Returns the
    delta factors and diagnostics; the caller applies/stores them.
    """
    dev = solve_device(device)
    pc = precomp if precomp is not None else build_precomp(X, lam, dev)
    eig = pc.get("eig")
    W = W_ref.detach().to(dev, torch.float32)
    E = W - W_q.detach().to(dev, torch.float32)
    W_norm = float(W.norm())
    res_eig = None
    if eig is not None:
        # eigenspace solve: Delta = B Q_k^T with
        # B = (E X) (X^T Q_k) diag(lam_k + mu)^-1 — closed form since
        # Q_k^T X X^T Q_k is diagonal; mu matches the token-space ridge.
        Qk = eig["Qk"].to(dev, torch.float32)      # [d_in, k]
        lk = eig["lam"].to(dev, torch.float32)     # [k]
        P = eig["P"].to(dev, torch.float32)        # X^T Q_k, [n, k]
        Xf = X.detach().to(dev, torch.float32)
        A = E @ Xf                                 # [d_out, n]
        mu = lam * eig["scale"]
        B = (A @ P) / (lk + mu).clamp_min(
            torch.finfo(torch.float32).tiny).unsqueeze(0)
        delta = B @ Qk.T
        k = int(Qk.shape[1])
        dn = float(delta.norm())
        truncated = False
        if (trust_radius is not None
                and dn > trust_radius * W_norm and dn > 0):
            s_factor = trust_radius * W_norm / dn
            B = B * s_factor
            delta = delta * s_factor
            truncated = True
            dn = trust_radius * W_norm
        resid = (A - B @ P.T).norm() / A.norm().clamp_min(
            torch.finfo(torch.float32).eps)
        res_eig = {
            "U": B, "S": torch.ones(k, dtype=torch.float32, device=dev),
            "Vh": Qk.T,                            # Delta = B @ Qk^T
            "delta": delta,
            "rank": k,
            "residual_ratio": float(resid),
            "delta_fro": dn,
            "trust_radius": trust_radius,
            "truncated": truncated,
            "err_fro": float(E.norm()),
            "eigen_solve": True,
            "calib_rows": int(X.shape[1]),
        }
        if "Q" not in pc:
            return res_eig
    # shared caches store precomp host-side (possibly half-precision):
    # lift it onto the solve device in fp32 per call — a no-op when the
    # precomp already lives there.
    pc = {"X": pc["X"].to(dev, torch.float32),
          "Q": pc["Q"].to(dev, torch.float32),
          "lam": pc.get("lam"), "n": pc.get("n")}
    # rank=None = unconstrained solve (up to the calibration token rank)
    r = int(rank) if rank is not None else 10 ** 9
    res = _solve_core(E, pc, r, trust_radius, W_norm)
    if res_eig is not None:
        # dual precomp: the eigenspace solve wins where the activation
        # spectrum is sharp; the SVD truncation wins on flat spectra —
        # keep whichever carries less residual calibration error.
        res["svd_resid"] = res["residual_ratio"]
        res["eig_resid"] = res_eig["residual_ratio"]
        if res_eig["residual_ratio"] < res["residual_ratio"]:
            res_eig["svd_resid"] = res["svd_resid"]
            res_eig["eig_resid"] = res_eig["residual_ratio"]
            return res_eig
        res["solve_pick"] = "svd"
    return res


def repair_factor_bytes(res: dict) -> int:
    """Storage bytes for a solved repair's low-rank factors.

    A ``side`` patch deploys as ``(U, S, Vh)`` at 16 bits — never the
    dense ``delta`` expansion the apply path materialises — unless
    :func:`quantize_repair_factors` packed it, in which case the packed
    byte count is returned. This is what the footprint must count:
    ``16*r*(d_out + d_in + 1)`` bits vs the dense ``16*d_out*d_in``
    that put the v8 repair ~4 bpw over its base.
    """
    if res.get("factor_bytes") is not None:
        return int(res["factor_bytes"])
    return 2 * int(
        res["U"].numel() + res["S"].numel() + res["Vh"].numel()
    )


def quantize_repair_factors(
    res: dict,
    bits: int = 8,
    group_size: int = 64,
) -> int:
    """Quantize a solved repair's low-rank factors -> packed bytes.

    The deployed side patch stores ``A = (U*S)ᵀ`` [r, d_out] and
    ``B = Vh`` [r, d_in] as group-affine codes; at 8 bits/gs64 the patch
    costs ~1.06 bytes/param instead of 2 — the fidelity loss is far
    below the repair's own residual (8-bit relative error ~1e-3 vs a
    solved residual ~1e-1). ``res['delta']`` is rewritten to the
    *dequantized* factor product so preflight and apply see the exact
    deployed patch. ``bits >= 16`` keeps the fp16 factors. Returns the
    deployment byte count.
    """
    from . import quant  # local import — quant imports this module's users

    if bits >= 16:
        res["factor_bytes"] = repair_factor_bytes(res)
        return res["factor_bytes"]
    A = (res["U"].to(torch.float32)
         * res["S"].to(torch.float32).unsqueeze(0)).T.contiguous()
    B = res["Vh"].to(torch.float32).contiguous()
    qa = quant.affine_quantize(A, int(bits), int(group_size))
    qb = quant.affine_quantize(B, int(bits), int(group_size))
    Aq = quant.affine_dequantize(qa, torch.float32)
    Bq = quant.affine_dequantize(qb, torch.float32)
    res["delta"] = (Aq.T @ Bq).to(res["delta"].device, res["delta"].dtype)
    res["qA"], res["qB"] = qa, qb
    res["factor_bits"] = int(bits)
    res["factor_bytes"] = int(
        quant.quantized_dict_bytes(qa) + quant.quantized_dict_bytes(qb))
    return res["factor_bytes"]


def repair_sweep(
    harness,
    orig: dict[str, torch.Tensor],
    packed: dict,
    layers_by_tensor: dict[str, list[int]],
    X_by_tensor: dict[str, dict[int, torch.Tensor]],
    rank,
    trust_radius: float | None,
    lam: float = 1e-3,
    precomp: dict | None = None,
    device=None,
    eigen: bool = False,
) -> dict[str, dict]:
    """Solve one repair per (tensor, layer) covered by ``packed``.

    ``orig`` maps tensor name -> the pre-quantization weight snapshot
    (fp32); ``packed`` the quantize_weights output; ``X_by_tensor`` the
    captured inputs. ``rank`` is an int cap, ``None`` (unconstrained,
    up to the calibration token rank), or a per-layer map
    ``{tensor: {layer: r}}`` for adaptive budgets. ``precomp`` is an
    optional shared cache dict keyed ``(tensor, layer, id(X))`` ->
    :func:`build_precomp` output — the program search passes one dict
    across every trial so the X-dependent solve state is built once
    per lane run. ``eigen`` selects the activation-eigenspace solve
    (EoRA-style) — effective at honest low ranks where plain SVD
    truncation of Delta* loses ~90% of the repair. Returns
    ``{name: {layer: solve_result}}``.
    """
    dev = solve_device(device)
    out = {}
    for tensor, layers in layers_by_tensor.items():
        per_layer = {}
        for l in layers:
            name = f"{l}.{tensor}"
            Xl = (X_by_tensor.get(tensor) or {}).get(l)
            if name not in packed or Xl is None:
                continue
            if isinstance(rank, dict):
                # Adaptive rank maps use absence/zero to mean "do not repair
                # this layer".  Missing must not fall through to the
                # unconstrained rank=None solve — byte-capped allocators
                # depend on dropped entries staying dropped.
                per_rank = (rank.get(tensor) or {}).get(l)
                if per_rank is None or int(per_rank) <= 0:
                    continue
                rk = int(per_rank)
            else:
                rk = rank
                if rk is not None and int(rk) <= 0:
                    continue
            eig_rank = int(rk) if (eigen and rk is not None) else None
            pc = None
            if precomp is not None:
                # keyed on the calibration tensor's identity: reusing
                # solve state built on a different X (e.g. fp inputs vs
                # quantized-trajectory inputs sharing the same shape)
                # would solve the repair against the wrong calibration
                # silently; eig_key pins the eigen solve to its rank.
                key = (tensor, l, id(Xl))
                pc = precomp.get(key)
                if pc is None or pc.get("lam") != float(lam) or (
                        pc.get("x_key") != (id(Xl), tuple(Xl.shape))
                        if "eig" not in pc else
                        pc["eig"].get("k") != eig_rank):
                    pc = build_precomp(
                        Xl, lam, dev, eigen_rank=eig_rank, both=True)
                    precomp[key] = pc
            elif eig_rank:
                pc = build_precomp(
                    Xl, lam, dev, eigen_rank=eig_rank, both=True)
            if eig_rank is None and isinstance(pc, dict) and "eig" in pc:
                # non-eigen caller reusing a dual precomp — strip the
                # eigenspace candidate so the token solve stands alone
                pc = {k: v for k, v in pc.items() if k != "eig"}
            W_ref = orig[name]
            W_q = harness.layer_weight(l, tensor).detach()
            res = solve_repair(
                W_ref, W_q, Xl,
                rank=rk, trust_radius=trust_radius, lam=lam,
                precomp=pc, device=dev,
            )
            # solved factors live in apply/closures and the lane cache
            # across methods — store them host-side so a full sweep
            # (~1.5 GiB on a T4) pins host RAM, not VRAM
            per_layer[l] = {
                k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in res.items()
            }
        if per_layer:
            out[tensor] = per_layer
    return out


def apply_repairs(
    harness,
    repairs: dict[str, dict],
    mode: str = "side",
    quant_spec: dict | None = None,
) -> list:
    """Write solved repairs into the live weights -> [(W, orig)] pairs.

    ``side`` adds ``Delta`` to the dequantized weight (fp16 side patch —
    the extra bits are accounted in the caller's footprint). ``requant``
    folds Delta in and re-quantizes the tensor at ``quant_spec`` (no
    extra footprint).
    """
    from . import quant

    applied = []
    for tensor, per_layer in repairs.items():
        for l, res in per_layer.items():
            W = harness.layer_weight(l, tensor)
            orig = W.detach().to("cpu", copy=True)  # host-side snapshot
            delta = res.get("delta")
            if delta is None:
                # slimmed store: rebuild the deployed delta from its
                # factor form — packed ``qA``/``qB`` (8-bit factors) or
                # the fp ``U*S @ Vh`` triple — the same product the
                # preflight measured, expanded at apply time.
                if res.get("qA") is not None:
                    Aq = quant.affine_dequantize(res["qA"], torch.float32)
                    Bq = quant.affine_dequantize(res["qB"], torch.float32)
                    delta = Aq.T @ Bq
                else:
                    delta = (
                        res["U"].to(torch.float32)
                        * res["S"].to(torch.float32).unsqueeze(0)) @ \
                        res["Vh"].to(torch.float32)
            with torch.no_grad():
                if mode == "requant" and quant_spec is not None:
                    q, dq = quant.quantize_tensor(
                        (W.float() + delta.to(W.device)).to(W.dtype),
                        bits=quant_spec.get("bits", 4),
                        scheme=quant_spec.get("scheme", "hqq"),
                        group_size=quant_spec.get("group_size", 128),
                        seed=quant_spec.get("seed", 0),
                    )
                    W.copy_(dq)
                else:
                    W += delta.to(W.device, W.dtype)
            applied.append((W, orig))
    return applied


def repair_patch_groups(
    harness,
    repairs: dict[str, dict],
    tensor_meta: dict | None = None,
) -> list[dict]:
    """Serialise solved repairs as .wsp groups (fp16 low-rank side patch).

    Each group's ``deltas[l]`` stores the dense [K, d_out] form (the
    existing patch schema); ``params`` records the factorisation so a
    deployment path could store U/Vh instead.
    """
    groups = []
    for tensor, per_layer in repairs.items():
        g = {
            "op": "quant_repair",
            "tensor": tensor,
            "layers": sorted(per_layer),
            "columns": {},
            "deltas": {},
            "directions": {},
            "alphas": {},
            "params": dict(tensor_meta or {}),
        }
        for l, res in sorted(per_layer.items()):
            W = harness.layer_weight(l, tensor)
            g["columns"][l] = list(range(W.shape[1]))
            g["deltas"][l] = res["delta"].cpu()
            g["directions"][l] = res["Vh"][0].cpu() if res["rank"] else torch.zeros(
                W.shape[1], device="cpu")  # serialized .wsp payloads are host-side
            g["alphas"][l] = 1.0
        groups.append(g)
    return groups
