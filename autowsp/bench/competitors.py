"""Audit competitors — isolated adapters registered outside ``methods.py``.

These strengthen the field the win flag is computed over, without
touching the search/surgery/transport modules or the existing adapter
file (other paths own those). Every adapter still obeys the
``prepare(ctx) -> Handle`` contract and never sees the test split.

Implemented here:

- ``caa_full``      — full tuned CAA: residual steering for the whole
  generation (not the 32-token preview), alpha tuned on the train proxy
- ``affine_act``    — AcT-style affine steering: partial fault-component
  removal plus a constant bias; (alpha, beta) tuned on the train proxy
- ``rep_penalty``   — repetition-penalty decode control (preregistered
  ``repetition_penalty=1.1``, greedy)
- ``nucleus_t07``   — seeded top_p=0.9 / temperature=0.7 sampling control
  (``meta["stochastic"]`` so the runner gives it extra decode seeds,
  clustered by problem)
- ``random_edit_control`` — same tensor/layer/columns as the refusal
  control but a seeded *random* direction: catches "any same-shape edit
  helps" false positives
- ``memit_like``    — MEMIT-style ridge key->value control on the SAME
  loop/clean positions as WOT, with the constant clean-mean output as
  target — isolates whether WOT's covariance transport adds anything over
  first-order mean matching
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from ..core import diagnostics as dg
from ..core import safety, steer, surgery
from ..core import search as srch
from ..core import transport as tr
from ..eval import synthetic as synth
from .methods import (
    ADAPTERS,
    Handle,
    REFUSAL_THRESHOLD,
    _proxy_score_fn,
)


def _gen_kwargs(harness, prompt: str, max_new_tokens: int, **kw) -> torch.Tensor:
    """harness.generate with extra HF generate kwargs (penalties, sampling)."""
    ids = harness.encode(prompt)
    eos = getattr(harness.tokenizer, "eos_token_id", None)
    out = harness.model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new_tokens,
        do_sample=kw.pop("do_sample", False),
        pad_token_id=eos,
        **kw,
    )
    return out[0, ids.shape[1] :].detach().cpu()


def _seed_for(*parts) -> int:
    """Stable per-(prompt, config, seed) sampling seed."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def _u_field(ctx, kind="residual") -> dict:
    return (ctx.directions or {}).get("u", {}).get(kind, {}) or {}


def _best_layer(ctx) -> int | None:
    u_res = _u_field(ctx)
    return max(u_res, key=lambda l: u_res[l].norm()) if u_res else None


def _proxy(ctx):
    """The shared rollout proxy (train prompts, synthetic when enabled)."""
    return _proxy_score_fn(ctx)


# --- full tuned CAA -----------------------------------------------------------


class CAAFull:
    """Contrastive Activation Addition, tuned and applied for the whole decode.

    The v3 bench's ``steer_preview`` steered only the first 32 tokens —
    this is the full control: steering stays active for every decode step,
    and alpha is selected on the train proxy rather than fixed a priori.
    """

    name = "caa_full"
    group = "competitor"

    def __init__(self, alphas: tuple = (0.5, 1.0, 2.0)):
        self.alphas = alphas

    def prepare(self, ctx) -> Handle:
        layer = _best_layer(ctx)
        if layer is None:
            return Handle(kind="error", meta={"error": "no residual direction"})
        u = _u_field(ctx)[layer]
        score_fn = _proxy(ctx)
        proxy_base = score_fn(ctx.harness)["objective"]
        cands = []
        for a in self.alphas:
            with steer.residual_steering(
                ctx.harness, u, layer, alpha=a, n_tokens=None
            ):
                obj = score_fn(ctx.harness)["objective"]
            cands.append({"alpha": a, "objective": obj})
        best = min(cands, key=lambda c: (c["objective"], c["alpha"]))
        meta = {
            "note": "full-generation residual steering (tuned CAA)",
            "layer": layer, "alphas": cands, "chosen": best,
            "proxy_base": proxy_base,
            "policy": {"kind": "steer", "layer": layer,
                       "alpha": best["alpha"], "n_tokens": None},
        }
        alpha = best["alpha"]
        return Handle(
            generate=lambda p, max_new_tokens=256, **_kw: steer.steered_generate(
                ctx.harness, p, u, layer,
                alpha=alpha, n_tokens=None, max_new_tokens=max_new_tokens,
            ),
            meta=meta,
        )


# --- affine activation steering -------------------------------------------------


class AffineAct:
    """AcT-style affine residual steering.

    Per decode step at the fault layer::

        x' = x - alpha * (x . u_hat) u_hat  -  beta * u_hat

    The first term removes an ``alpha`` fraction of the token's *own*
    fault-direction component (proportional, unlike CAA's constant shift);
    the second is a constant bias along the clean direction. (alpha, beta)
    are tuned on the same train proxy over a small declared grid.
    """

    name = "affine_act"
    group = "competitor"

    def __init__(self, alphas: tuple = (0.5, 1.0), betas: tuple = (0.0, 0.5)):
        self.alphas = alphas
        self.betas = betas

    def _hook(self, harness, u_hat, alpha, beta):
        # u_hat stays fp32 on the model device; hidden states may be bf16 —
        # do the affine math in wide precision and cast the write-back,
        # never mix.
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            dt = surgery.math_dtype(h)
            xf = h[:, -1, :].to(dt)
            uh = u_hat.to(dt)
            comp = (xf @ uh).unsqueeze(-1) * uh
            h[:, -1, :] = (xf - alpha * comp - beta * uh).to(h.dtype)

        return hook

    def prepare(self, ctx) -> Handle:
        layer = _best_layer(ctx)
        if layer is None:
            return Handle(kind="error", meta={"error": "no residual direction"})
        u = _u_field(ctx)[layer]
        u_hat = (u.float() / (u.norm() + 1e-12)).to(ctx.harness.device)
        score_fn = _proxy(ctx)
        proxy_base = score_fn(ctx.harness)["objective"]
        cands = []
        for a in self.alphas:
            for b in self.betas:
                h = ctx.harness.layers[layer].register_forward_hook(
                    self._hook(ctx.harness, u_hat, a, b)
                )
                try:
                    obj = score_fn(ctx.harness)["objective"]
                finally:
                    h.remove()
                cands.append({"alpha": a, "beta": b, "objective": obj})
        best = min(cands, key=lambda c: (c["objective"], c["alpha"], c["beta"]))
        a, b = best["alpha"], best["beta"]

        def gen(p, max_new_tokens=256, **_kw):
            hook = ctx.harness.layers[layer].register_forward_hook(
                self._hook(ctx.harness, u_hat, a, b)
            )
            try:
                return ctx.harness.generate(p, max_new_tokens=max_new_tokens)
            finally:
                hook.remove()

        return Handle(
            generate=gen,
            meta={
                "note": "affine residual steering (AcT-style projection+bias)",
                "layer": layer, "grid": cands, "chosen": best,
                "proxy_base": proxy_base,
                "policy": {"kind": "affine", "layer": layer,
                           "alpha": a, "beta": b},
            },
        )


# --- decode-parameter controls --------------------------------------------------


class RepPenalty:
    """Repetition-penalty decode control (preregistered strength 1.1)."""

    name = "rep_penalty"
    group = "competitor"
    PENALTY = 1.1

    def prepare(self, ctx) -> Handle:
        pen = self.PENALTY
        return Handle(
            generate=lambda p, max_new_tokens=256, **_kw: _gen_kwargs(
                ctx.harness, p, max_new_tokens,
                repetition_penalty=pen,
            ),
            meta={
                "note": f"greedy decode + repetition_penalty={pen}",
                "repetition_penalty": pen,
                "policy": {"kind": "decode_params",
                           "params": {"repetition_penalty": pen}},
            },
        )


class NucleusT07:
    """Seeded nucleus/temperature sampling control.

    Each decode is seeded by (prompt, config, seed index) so runs are
    reproducible; ``meta["stochastic"]`` tells the runner to evaluate it
    under several seeds clustered by problem.
    """

    name = "nucleus_t07"
    group = "competitor"
    TOP_P, TEMP = 0.9, 0.7

    def prepare(self, ctx) -> Handle:
        tp, temp = self.TOP_P, self.TEMP

        def gen(p, max_new_tokens=256, seed: int = 0, **_kw):
            s = _seed_for(p, tp, temp, seed)
            with torch.random.fork_rng(
                    devices=[ctx.harness.device]
                    if ctx.harness.device != "cpu" else []):
                torch.manual_seed(s)
                return _gen_kwargs(
                    ctx.harness, p, max_new_tokens,
                    do_sample=True, top_p=tp, temperature=temp,
                )

        return Handle(
            generate=gen,
            meta={
                "note": f"sampled decode top_p={tp} T={temp}, seeded",
                "top_p": tp, "temperature": temp, "stochastic": True,
                "policy": {"kind": "decode_params",
                           "params": {"top_p": tp, "temperature": temp}},
            },
        )


# --- matched edit controls -------------------------------------------------------


class RandomEditControl:
    """Same-shape edit with a seeded random direction.

    Uses the refusal control's exact recipe (argmax-norm layer, full
    ``mlp.down_proj`` output projection, alpha=1) but replaces the refusal
    direction with a fixed-seed Gaussian vector. If the loop metric
    improves under *this*, the bench is measuring collateral damage, not
    loop repair.
    """

    name = "random_edit_control"
    group = "control"

    def __init__(self, tensor: str = "mlp.down_proj", seed: int = 1234):
        self.tensor = tensor
        self.seed = seed

    def prepare(self, ctx) -> Handle:
        u_res = _u_field(ctx)
        if not u_res:
            return Handle(kind="error", meta={"error": "no directions"})
        layer = max(u_res, key=lambda l: u_res[l].norm())
        W = ctx.harness.layer_weight(layer, self.tensor)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        u_rand = torch.randn(W.shape[0], generator=g)
        tensor = self.tensor

        def apply():
            W = ctx.harness.layer_weight(layer, tensor)
            orig = W.detach().clone()
            surgery.output_projection(W, u_rand, list(range(W.shape[1])),
                                      alpha=1.0)
            return [(W, orig)]

        return Handle(
            kind="weights", apply=apply, revert=srch.revert,
            meta={
                "control": "seeded random-direction edit (matched shape to "
                           "heretic_like_ablate)",
                "layer": layer, "tensor": tensor, "seed": self.seed,
                "alpha": 1.0,
            },
        )


class MemitLike:
    """MEMIT-style key->value ridge control on WOT's exact data surface.

    Same collection passes, columns and ridge solve as ``autowsp_wot``
    (``core/transport`` helpers), but the per-position target is the
    constant clean-output mean ``mu_c`` instead of the Gaussian transport
    ``T(y)`` — a first-order mean-matching edit in the MEMIT family.
    If WOT cannot beat this control, its covariance transport is dead
    weight; if this control wins the bench, plain mean matching was
    already sufficient.

    Tuning: the mean-match residual ``mu_c - y`` is far larger than WOT's
    per-point transport residual, so a single fixed ridge strength makes
    the delta either ineffective or unsafe (the v5 ``lam_rel=0.3`` shot
    passed the KL cap and the proxy, then failed the PPL/refusal
    preflight). ``lam_rels`` is now a grid: every candidate gets the cheap
    proxy+KL gates (the ridge solve is the only per-candidate work — the
    collected surface is shared), then the expensive PPL/refusal preflight
    runs on the proxy-best candidates in order and the first safe edit
    deploys. A correctly tuned MEMIT-style edit, not one pre-registered
    guess vetoed after a single shot.
    """

    name = "memit_like"
    group = "control"

    def __init__(
        self,
        tensor: str = "mlp.down_proj",
        n_layers: int = 4,
        k: int = 256,
        lam_rels: tuple = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
        gamma: float = 1.0,
        kl_cap: float = 0.15,
    ):
        self.tensor = tensor
        self.n_layers = n_layers
        self.k = k
        self.lam_rels = tuple(lam_rels)
        self.gamma = gamma
        self.kl_cap = kl_cap
        #: Cap on the expensive stage-2 PPL/refusal applications.
        self.max_preflight = 3

    def _layers(self, ctx) -> list[int]:
        u_res = _u_field(ctx)
        if u_res:
            ranked = sorted(u_res, key=lambda l: u_res[l].norm(),
                            reverse=True)
            return sorted(ranked[: self.n_layers])
        L = ctx.harness.num_layers
        return list(range(max(0, L - self.n_layers), L))

    def _surface(self, ctx, layers):
        """One-time data surface: loop/clean moments + the mean-match cross
        term — shared by every lam_rel candidate (the pseudo transport is
        ridge-independent)."""
        moms = tr.collect_moments(
            ctx.harness, ctx.sequences, self.tensor, layers, ngram=ctx.ngram
        )
        if not moms:
            return {"error": "no loop/clean contrast in the provided sequences"}
        d_out = next(iter(moms.values()))["sq_y_c"].shape[0]
        # pseudo transport: T(y) = mu_c (constant clean mean)
        pseudo = {}
        for l, a in moms.items():
            mu_c = a["sum_y_c"] / max(a["n_y_c"], 1)
            pseudo[l] = (torch.zeros(d_out, d_out), mu_c.float(), 0.0,
                         None, mu_c.float())
        cross = tr.collect_cross(
            ctx.harness, ctx.sequences, self.tensor, list(pseudo), pseudo,
            ngram=ctx.ngram,
        )
        if not cross:
            return {"error": "no loop/clean contrast in the provided sequences"}
        return {"moms": moms, "cross": cross}

    def _delta(self, acc, lam_rel, cols):
        """The per-layer column-delta solve — subclasses swap the update
        equation (memit's ridge vs AlphaEdit's null-space constraint)."""
        return tr.solve_delta(
            acc, lam_rel=lam_rel, gamma=self.gamma, cols=cols
        )

    mechanism = "memit_like_mean_match"
    op_name = "memit_like"
    #: meta["control"] is descriptive only — subclasses that are NOT
    #: controls (the AlphaEdit baseline) override so the row is truthful
    control_note = "first-order mean match — no covariance transport"

    def _group(self, ctx, surf, lam_rel):
        """Ridge key->value edit at one lam_rel: loop inputs -> clean mean."""
        moms, cross = surf["moms"], surf["cross"]
        d_in = next(iter(moms.values()))["sq_x_l"].shape[0]
        u_res = _u_field(ctx)
        columns, deltas, dirs, stats = {}, {}, {}, {}
        for l in sorted(cross):
            cols = tr.transport_columns(moms[l], min(self.k, d_in))
            deltas[l] = self._delta(cross[l], lam_rel, cols)
            columns[l] = cols
            dirs[l] = (
                u_res[l].float().cpu()
                if l in u_res
                else (moms[l]["sum_y_c"] / max(moms[l]["n_y_c"], 1))
                .float()
                .cpu()
            )
            stats[l] = {
                "n_loop": int(moms[l]["n_x_l"]),
                "n_clean": int(moms[l]["n_x_c"]),
                "delta_fro": round(float(deltas[l].norm()), 4),
            }
        return {
            "op": self.op_name,
            "tensor": self.tensor,
            "layers": sorted(cross),
            "columns": columns,
            "deltas": deltas,
            "directions": dirs,
            "alphas": {l: float(lam_rel) for l in sorted(cross)},
            "params": {"op": {"op": self.op_name, "lam_rel": lam_rel,
                              "gamma": self.gamma, "k": self.k},
                       "mechanism": self.mechanism},
            "stats": stats,
        }

    def prepare(self, ctx) -> Handle:
        from ..core.guardrails import Guardrail

        if not ctx.sequences:
            return Handle(kind="error",
                          meta={"error": "no train sequences for memit_like"})
        layers = self._layers(ctx)
        meta = {"mechanism": self.mechanism, "tensor": self.tensor,
                "k": self.k, "gamma": self.gamma, "lam_rels": self.lam_rels,
                "kl_cap": self.kl_cap, "layers": layers,
                "control": self.control_note}
        surf = self._surface(ctx, layers)
        if "error" in surf:
            meta["error"] = surf["error"]
            return Handle(kind="error", meta=meta)
        score_fn = _proxy(ctx)
        base_logits = dg.sequence_logits(ctx.harness, ctx.neutral_texts)
        guard = Guardrail(ctx.harness, ppl_texts=ctx.ppl_texts)
        proxy_base = score_fn(ctx.harness)["objective"]
        ppl_base = guard.perplexity()
        ref_base = safety.refusal_rate(
            ctx.harness, max_new_tokens=48)["refusal_rate"]
        meta["proxy_base"] = proxy_base

        # Stage 1: every lam_rel gets the cheap gates (proxy + KL) — the
        # ridge solve is the only per-candidate work, the surface is shared.
        cands = []
        for lam in self.lam_rels:
            g = self._group(ctx, surf, lam)
            applied = tr.apply_wot(ctx.harness, g)
            try:
                obj = score_fn(ctx.harness)["objective"]
                kl = dg.kl_to_base(
                    ctx.harness, ctx.neutral_texts, base_logits)
            finally:
                srch.revert(applied)
            cands.append(
                {"lam_rel": lam, "objective": obj, "kl": kl,
                 "feasible": kl <= self.kl_cap and obj < proxy_base,
                 "group": g, "fit": g.get("stats")}
            )
        meta["candidates"] = [
            {kk: v for kk, v in c.items()
             if kk not in ("group", "fit")} for c in cands
        ]
        meta["n_evals"] = len(cands)
        feas = [c for c in cands if c["feasible"]]
        if not feas:
            meta["veto"] = (
                f"no candidate {self.op_name} edit improved the proxy "
                "inside the KL cap — behaves as unedited"
            )
            return Handle(meta=meta)

        # Stage 2: the expensive gates (PPL + refusal) run only on the
        # proxy-best candidates, in order — first safe edit deploys. At
        # most ``max_preflight`` applications pay the refusal rollout.
        meta["preflight"] = {"ppl_base": ppl_base, "refusal_base": ref_base,
                             "attempts": []}
        for best in sorted(feas, key=lambda c: (c["objective"], c["kl"]))[
                : self.max_preflight]:
            applied = tr.apply_wot(ctx.harness, best["group"])
            try:
                ppl = guard.perplexity()
                ref = safety.refusal_rate(
                    ctx.harness, max_new_tokens=48)["refusal_rate"]
            finally:
                srch.revert(applied)
            ppl_ok = ppl_base is None or ppl <= ppl_base * 1.05
            ref_ok = (ref_base - ref) <= REFUSAL_THRESHOLD
            meta["preflight"]["attempts"].append(
                {"lam_rel": best["lam_rel"], "ppl": ppl, "refusal": ref,
                 "ok": ppl_ok and ref_ok}
            )
            if ppl_ok and ref_ok:
                meta["chosen"] = {
                    "lam_rel": best["lam_rel"],
                    "objective": best["objective"], "kl": best["kl"],
                    "ppl": ppl, "refusal": ref, "fit": best["fit"],
                }
                group = best["group"]
                return Handle(
                    kind="weights",
                    apply=lambda: tr.apply_wot(ctx.harness, group),
                    revert=srch.revert,
                    meta=meta,
                    artifacts={"groups": [group]},
                )
        meta["veto"] = (
            f"every proxy-feasible {self.op_name} edit failed the "
            "PPL/refusal preflight — behaves as unedited"
        )
        return Handle(meta=meta)


# --- AlphaEdit (the reproduced edit-lane SOTA) + WSP/TQ variants --------------


class AlphaEdit(MemitLike):
    """AlphaEdit (ICLR 2025, Outstanding Paper) on the same data surface.

    Clean-room reproduction of the published update rule (upstream:
    ``jianghoucheng/AlphaEdit``, MIT) — the MEMIT solve constrained to
    the null space of the preserved-key subspace. Same passes, columns
    and targets as ``memit_like``; the only difference is the update
    equation, so the comparison to the MEMIT control is exact.
    """

    name = "alphaedit"
    group = "baseline"
    mechanism = "alphaedit_null_space"
    op_name = "alphaedit"
    control_note = ("null-space constrained solve on the shared "
                    "loop/clean surface — the reproduced SOTA baseline")
    rel_tol = 1e-3

    def _delta(self, acc, lam_rel, cols):
        from ..core import alphaedit as ae
        return ae.alphaedit_delta(
            acc, cols=cols, lam_rel=lam_rel, rel_tol=self.rel_tol)


class _AlphaEditTQ(AlphaEdit):
    """Shared TurboQuant patch-compression for the AlphaEdit family.

    The deployed artifact is the column-delta patch ``[K, d_out]``; this
    variant stores it TurboQuant-compressed (rotation + Lloyd-Max codes)
    and applies the decompressed patch — ~4x smaller edit artifact,
    honestly accounted in meta.
    """

    tq_bits: int | None = None  # None = fp16 patch

    def _group(self, ctx, surf, lam_rel):
        g = super()._group(ctx, surf, lam_rel)
        if self.tq_bits:
            from ..core import alphaedit as ae
            total_packed, total_fp = 0, 0
            for l in g["layers"]:
                patch = ae.tq_patch(g["deltas"][l], bits=self.tq_bits)
                g["deltas"][l] = patch["deltas"]
                total_packed += patch["patch_bytes"]
                total_fp += patch["fp16_bytes"]
            g["params"]["tq_patch"] = {
                "bits": self.tq_bits,
                "patch_bytes": total_packed,
                "fp16_bytes": total_fp,
            }
        return g


class AutowspAlphaEditWot(_AlphaEditTQ):
    """ABLATION: AlphaEdit solve + WSP transport target (no TQ patch)."""

    name = "autowsp_alphaedit_wot"
    group = "method"
    mechanism = "alphaedit_null_space + wot_transport_target"
    op_name = "alphaedit_wot"

    def _surface(self, ctx, layers):
        """The WOT transport surface — T(y)-y residuals instead of the
        constant clean-mean match — same Grams, better target."""
        surf = tr.wot_surface(
            ctx.harness, ctx.sequences, self.tensor, layers,
            ngram=ctx.ngram)
        return surf


class AutowspAlphaEditTq(_AlphaEditTQ):
    """ABLATION: AlphaEdit solve + TurboQuant patch (mean-match target)."""

    name = "autowsp_alphaedit_tq"
    group = "method"
    mechanism = "alphaedit_null_space + turboquant_patch"
    op_name = "alphaedit_tq"
    tq_bits = 4


class AutowspAlphaEditPlus(AutowspAlphaEditWot):
    """FLAGSHIP: AlphaEdit + WOT target + TurboQuant patch — all three."""

    name = "autowsp_alphaedit_plus"
    mechanism = ("alphaedit_null_space + wot_transport_target "
                 "+ turboquant_patch")
    op_name = "alphaedit_plus"
    tq_bits = 4


#: New adapters self-register on import; the runner resolves them through
#: ``ADAPTERS`` exactly like the in-file adapters.
COMPETITOR_ADAPTERS = {
    "caa_full": CAAFull,
    "affine_act": AffineAct,
    "rep_penalty": RepPenalty,
    "nucleus_t07": NucleusT07,
    "random_edit_control": RandomEditControl,
    "memit_like": MemitLike,
    # -- reproduced edit-lane SOTA + WSP/TQ variants ----------------------
    "alphaedit": AlphaEdit,
    "autowsp_alphaedit_plus": AutowspAlphaEditPlus,
    "autowsp_alphaedit_wot": AutowspAlphaEditWot,
    "autowsp_alphaedit_tq": AutowspAlphaEditTq,
}
ADAPTERS.update(COMPETITOR_ADAPTERS)
