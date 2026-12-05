"""Compress-lane adapters — quantization baselines + AutoWSP repair.

Every method in this lane is a ``weights`` handle: ``apply()`` writes the
(de)quantized weights (plus any repair/program deltas) transactionally,
``revert`` restores exactly — the runner's ``weights_integrity`` sha256
covers all of it. Per-row compress metrics ride on
``handle.meta["compress"]`` (``effective_bpw``, ``packed_bytes``,
footprint breakdown, scheme/spec); the runner lifts it into the row and
``_assemble`` builds the lane's matched-bits leaderboard + verdict.

Baselines: ``quant_hqq_4bit``/``quant_hqq_2bit`` (vendored HQQ,
Apache-2.0) and ``quant_turboquant_4bit``/``quant_turboquant_2bit``
(clean-room TurboQuant: seeded rotation + Lloyd-Max codebook).
Candidate: ``autowsp_quant_repair`` (quant base + closed-form low-rank
repair, trust-radius + guardrail veto) and ``autowsp_wsp_program``
(searched weight-space program). Controls: repair with no trust radius,
a same-size random low-rank patch, the best single-block program, a
random program of the same length, and the fixed quantize->repair order.
"""

from __future__ import annotations

import os
import random

import torch

from ..core import diagnostics as dg
from ..core import dsl, quant
from ..core import gptq as gptq_core
from ..core import quant_repair as qr
from ..core import bitalloc as bitalloc_core
from ..core.scale_tune import tune_packed_entry
from ..core import search as srch
from ..core import wsp_program as wsp
from ..eval import report as rep
from ..benchmarks import get_benchmark
from . import methods as bm

#: Tensors the closed-form repair solves on (input activations are
#: captured per module — the repo's editable surface plus attn/mlp
#: projections is supported, default keeps to the two the edit lane uses).
REPAIR_TENSORS = ("mlp.down_proj", "self_attn.o_proj")

DEFAULT_SPEC = {"scheme": "hqq", "bits": 4, "group_size": 64, "seed": 0}


# --- shared preparation helpers ---------------------------------------------


def _fp_cache(ctx) -> dict:
    """Lane-run cache living on the shared MethodContext.

    fp snapshots and captured calibration inputs are identical for
    every compress adapter — the fp teacher is reverted exactly after
    each method — so they are captured once per run and reused. Also
    carries the shared program-search result pool (the controls draw
    from the same deterministic search, not a fresh one).

    Lifetime is explicit — the v11 host-RSS OOM was this cache holding
    every method's state for the whole lane: ``_capture_fp_state``
    bounds it to ONE fp_orig snapshot and ONE fp_calib capture, repair
    precomputation (``precomp``) is per-prepare instead of per-lane,
    and each ``_gptaq_run`` entry keeps its trajectory captures only
    while an unprepared ``_GPTAQRepair`` still needs them; the whole
    entry drops once the last adapter on its spec has scored.
    """
    cache = getattr(ctx, "_fp_state_cache", None)
    if cache is None:
        cache = ctx._fp_state_cache = {
            "solve_device": qr.solve_device(),
        }
    if getattr(ctx, "_lane_release", None) is None:
        ctx._lane_release = _make_lane_release(ctx)
    return cache


def _make_lane_release(ctx):
    """Score-time release hook for spec-keyed lane state.

    The packed ``_gptaq_run`` entry is replayed at score time by every
    adapter sharing its spec — after the last one scores, nothing can
    read it again (~0.4 GiB of packed codes + any leftover captures
    per spec otherwise held for the whole lane). Called by the runner
    once per scored method; conservative: an absent methods list or a
    later same-spec method keeps the entry.
    """
    def release(name):
        methods = list(getattr(ctx, "methods", None) or [])
        cls = bm.ADAPTERS.get(name)
        spec = getattr(cls, "spec", None)
        if not (isinstance(spec, dict) and methods):
            return
        key = ("gptaq_run", _gptaq_spec_key(dict(spec)))
        try:
            rest = methods[methods.index(name) + 1:]
        except ValueError:
            rest = []
        for m in rest:
            s2 = getattr(bm.ADAPTERS.get(m), "spec", None)
            if (isinstance(s2, dict)
                    and ("gptaq_run",
                         _gptaq_spec_key(dict(s2))) == key):
                return
        cache = getattr(ctx, "_fp_state_cache", None) or {}
        cache.pop(key, None)
    return release


def _capture_module_inputs_batched(
    harness, tensors, layers, prompts, batch_seqs: int = 8,
    keep_tokens: int = 8192,
) -> dict:
    """{tensor: {layer: X [d_in, <=keep_tokens]}} — the repair-solve
    calibration.

    Same layout ``qr.capture_module_inputs`` returns, but one chunked
    padded forward instead of one per prompt, via the gptq capture
    helper (a tensor name doubles as the hook position). Captures are
    strided-subsampled to ``keep_tokens`` — the token-space solve is
    O(n³) in the token count. Stored bf16 on the host: the run cache
    keeps several of these dicts for the whole lane and fp32 [d_in,
    8k] captures per layer would pin tens of GB of RAM (and previously
    also of VRAM); the ridge solve upcasts to fp32 at use time.
    """
    positions = tuple((t, t, ()) for t in tensors)
    store = gptq_core.capture_position_inputs(
        harness, positions, layers, prompts, batch_seqs=batch_seqs)
    out = {}
    for t in tensors:
        d = store.get(t) or {}
        out[t] = {
            l: gptq_core._subsample_rows(
                torch.cat(v, 0).T.contiguous(), keep_tokens
            ).to(torch.bfloat16)
            for l, v in d.items() if v
        }
    return out


def _capture_fp_state(ctx, tensors=REPAIR_TENSORS, calib=None,
                      need_calib=True):
    """fp weight snapshots + calibration inputs on the UNQUANTIZED model.

    Repair solves (E = W_fp - W_q) and the calibration matrix X must come
    from the teacher model — capture happens before any quantize step.
    Cached on ``ctx`` so all compress adapters share one capture — ONE
    of each: a second ``tensors``/``calib`` combination recomputes and
    evicts the previous entry rather than pinning another ~0.5 GiB of
    snapshots + ~1 GiB of activations for the rest of the lane (the
    v11 lane held every variant at once). ``calib`` overrides the
    default repair-calibration source (prompt strings or packed id
    rows — see ``_calib_ids``). ``need_calib=False`` skips the
    activation capture entirely for adapters whose repair calibrates
    elsewhere (the GPTAQ driver reuses its own trajectory captures —
    an unused fp pass still paid ~1 GiB of RAM).
    """
    cache = _fp_cache(ctx)
    okey = ("fp_orig", tuple(tensors))
    if okey not in cache:
        # .clone() is load-bearing: detach().cpu() is a no-op on an
        # fp32-CPU weight, leaving `orig` ALIASING the live parameter —
        # quantization then overwrote the "reference" and E = W_fp - W_q
        # solved to exactly 0 (v8's no-op repair). dtype stays the
        # weight's own: bf16 values are stored exactly at half the RAM
        # of the old fp32 upcast (the solve upcasts at use anyway); on
        # an fp32 model the snapshot stays fp32 and exact either way.
        cache[okey] = {
            f"{l}.{t}": ctx.harness.layer_weight(
                l, t).detach().cpu().clone()
            for t in tensors for l in range(ctx.harness.num_layers)
        }
        for k in [k for k in cache
                  if isinstance(k, tuple) and k[0] == "fp_orig"
                  and k != okey]:
            del cache[k]
    orig = cache[okey]
    if not need_calib:
        return orig, {}, None
    calib_sig = (
        (len(calib), sum(
            int(s.shape[-1]) for s in calib
            if hasattr(s, "shape")))
        if calib is not None else None
    )
    ckey = ("fp_calib", tuple(tensors), calib_sig)
    if ckey not in cache:
        if calib is not None:
            prompts = calib
        else:
            prompts = _calib_prompts(ctx)
        cal = _capture_module_inputs_batched(
            ctx.harness, tensors,
            list(range(ctx.harness.num_layers)), prompts)
        cache[ckey] = (cal, prompts)
        for k in [k for k in cache
                  if isinstance(k, tuple) and k[0] == "fp_calib"
                  and k != ckey]:
            del cache[k]
    cal, prompts = cache[ckey]
    return orig, cal, prompts


def _apply_quant(ctx, spec):
    """quantize_weights + footprint side-effects for handle.meta."""
    applied, packed = quant.quantize_weights(ctx.harness, spec)
    return applied, packed


def _compress_meta(spec, packed, extra_bytes=0, harness=None, **kw):
    foot = (
        quant.model_footprint(harness, packed, extra_bytes=extra_bytes)
        if harness is not None else {}
    )
    return {
        "scheme": spec.get("scheme"),
        # auditable: which implementation produced the packed tensors —
        # "vendor" = third_party Quantizer, "fallback" = clean-room path
        # (the mix that ran on Kaggle when third_party failed to import)
        "impl": packed.get("_accounting", {}).get("impl"),
        "bits": spec.get("bits"),
        "bits_map": spec.get("bits_map"),
        "group_size": spec.get("group_size"),
        "seed": spec.get("seed"),
        **foot,
        **kw,
    }


def _val_score_fn(ctx, kl_cap_fn=None):
    """Validation-prompt accuracy as the program-search objective.

    ``score_fn(harness) -> {"objective": 1 - acc, ...}``; kl measured
    separately by the search loop against fp base logits.
    """
    check = get_benchmark(ctx.benchmark).check
    prompts = [s for s in (ctx.val or ctx.train[:8])]

    def score(harness):
        ev = rep.evaluate(
            harness, prompts, check,
            max_new_tokens=ctx.rollout_tokens, ngram=ctx.ngram,
        )
        acc = ev.get("accuracy") or 0.0
        return {"objective": 1.0 - acc, "accuracy": acc,
                "n": ev.get("n")}

    return score


def _kl_fn(ctx, teacher):
    def kl(harness):
        return _val_probe(harness, teacher)["kl"]
    return kl


def _val_probe(harness, teacher) -> dict:
    """The current weights measured against the fp val teacher."""
    return dg.completion_probe(
        harness, teacher["rows"], teacher["topk"], teacher["eos_rows"])


def _guard(ctx, teacher, kl_cap=0.5, ppl_cap_pct=15.0):
    """Cheap preflight: KL, perplexity and EOS drift vs the fp val teacher."""
    probe = _val_probe(ctx.harness, teacher)
    fp_ppl = teacher["fp"]["ppl"]
    ok = (probe["kl"] <= kl_cap
          and probe["ppl"] <= fp_ppl * (1 + ppl_cap_pct / 100))
    return {"ok": ok, **probe, "ppl_ref": fp_ppl}


def _val_teacher(ctx):
    """The prepare-time probe: fp greedy val completions, one set per run.

    Every prepare-time decision (repair beat check, degrade guard, alpha
    or program selection) is measured here — teacher-forced on the fp
    model's own validation answers, EOS token included when the fp model
    ends its answer. Never on the row-level reported probes
    (``neutral_texts`` KL, ``ppl_texts`` ppl) or the calibration rows:
    v16 selected and certified on the very neutral sentences its
    quantizer calibrated on. Tiny ad-hoc contexts without val fall back
    to ``train[:8]``, like ``_val_score_fn``.
    """
    cache = _fp_cache(ctx)
    if "val_teacher" not in cache:
        h = ctx.harness
        prompts = [s["prompt"] for s in (ctx.val or ctx.train[:8])]
        gens = h.generate_batch(prompts, max_new_tokens=ctx.max_new_tokens)
        rows = [(h.encode(p).reshape(-1).cpu(), g.reshape(-1).cpu())
                for p, g in zip(prompts, gens)]
        stops = h._stop_ids()
        eos_rows = {i for i, (_p, g) in enumerate(rows)
                    if g.numel() and int(g[-1]) in stops}
        cache["val_teacher"] = {
            "rows": rows, "eos_rows": eos_rows,
            **dg.teacher_topk(h, rows, eos_rows=eos_rows)}
    return cache["val_teacher"]


# --- quantization baselines ----------------------------------------------------


class _QuantBaseline:
    """Shared prepare: quantize in place; report packed footprint."""

    name = "quant_base"
    group = "baseline"
    lane = "compress"
    spec: dict = DEFAULT_SPEC

    def prepare(self, ctx) -> bm.Handle:
        spec = dict(self.spec)
        # probe pass: quantize -> footprint + .qpack artifact -> revert.
        # (apply() replays the same spec deterministically at score time)
        probe_applied, packed = _apply_quant(ctx, spec)
        try:
            qpath = quant.save_qpack(
                packed,
                os.path.join(ctx.storage_dir, f"{self.name}.qpack"),
            )
        except Exception:
            qpath = None
        srch.revert(probe_applied)
        meta = {
            "compress": _compress_meta(spec, packed, harness=ctx.harness),
            "note": f"{spec['scheme']} {spec.get('bits', spec.get('bits_map'))}"
                    f"bit fake-quant baseline (packed codes+scales reported)",
            "spec": spec,
            "qpack": qpath,
        }

        def apply():
            applied, _pk = _apply_quant(ctx, spec)
            return applied

        return bm.Handle(
            kind="weights", apply=apply, revert=srch.revert, meta=meta,
        )


class QuantHQQ4(_QuantBaseline):
    name = "quant_hqq_4bit"
    spec = {"scheme": "hqq", "bits": 4, "group_size": 64, "seed": 0}


class QuantHQQ2(_QuantBaseline):
    name = "quant_hqq_2bit"
    spec = {"scheme": "hqq", "bits": 2, "group_size": 64, "seed": 0}


class QuantHQQ3(_QuantBaseline):
    """Cheap 3-bit external control inside the low-bit bucket."""
    name = "quant_hqq_3bit"
    spec = {"scheme": "hqq", "bits": 3, "group_size": 256, "seed": 0}


class QuantTurbo4(_QuantBaseline):
    name = "quant_turboquant_4bit"
    spec = {"scheme": "turboquant", "bits": 4, "seed": 0}


class QuantTurbo2(_QuantBaseline):
    name = "quant_turboquant_2bit"
    spec = {"scheme": "turboquant", "bits": 2, "seed": 0}


# --- autowsp_quant_repair -------------------------------------------------------


def _seed_search(ctx, spec, orig, calib, tries=3):
    """Pick the TurboQuant rotation seed minimising activation drift.

    Closed-form criterion: ||(Q-W)X||/||WX|| over the repair tensors —
    no forwards, just the captured calibration matrix. This is the
    "rotation search" from the task, kept cheap enough to run inside
    prepare.
    """
    if spec.get("scheme") != "turboquant":
        return spec
    best, best_drift = spec, float("inf")
    for seed in range(int(spec.get("seed_tries", tries))):
        cand = {**spec, "seed": seed}
        drift = 0.0
        n = 0
        for name, W_ref in orig.items():
            W = ctx.harness.layer_weight(
                int(name.split(".")[0]), name.split(".", 1)[1])
            q, dq = quant.quantize_tensor(
                W_ref.to(W.dtype), cand["bits"], scheme="turboquant",
                seed=seed,
            )
            X = (calib.get(name.split(".", 1)[1]) or {}).get(
                int(name.split(".")[0]))
            if X is None:
                continue
            drift += float(
                ((dq.float().cpu() - W_ref) @ X.float()).norm())
            n += 1
        if n and drift < best_drift:
            best, best_drift = cand, drift
    return best


def _slim_repairs(repairs, harness, mode="side"):
    """Handle-resident repair store: keep the scalars + the deploy delta.

    ``repair_sweep`` returns a dense fp32 ``delta`` plus the fp32
    ``U``/``S``/``Vh`` factors and (for factor_bits<16) the packed
    ``qA``/``qB`` codes — apply writes only ``delta``. The factors are
    needed earlier (``quantize_repair_factors`` re-expands the packed
    deployment form into ``delta`` and ``repair_factor_bytes`` charges
    it); by the time the handle is built they are dead weight —
    ~0.5 GiB+ per repair adapter pinned for the whole lane (the v11
    OOM). For ``side`` patches ``delta`` is stored in the deployment
    weight's dtype so ``apply``'s ``W += delta.to(W.dtype)`` is
    bit-identical to the preflight write the guardrail measured; a
    ``requant`` apply adds it in fp32 instead, so it stays fp32.
    """
    for t, per in repairs.items():
        for l, r in per.items():
            keep = {
                k: v for k, v in r.items()
                if not isinstance(v, torch.Tensor)
            }
            if mode == "side" and r.get("qA") is not None:
                # the deployed patch IS its packed 8-bit factors — keep
                # them and drop the dense delta; apply re-expands the
                # identical CPU fp32 product the preflight wrote, so the
                # deployed weights are bit-identical at ~1/4 the bytes.
                keep["qA"], keep["qB"] = r["qA"], r["qB"]
            elif mode == "side":
                d = r.get("delta")
                if isinstance(d, torch.Tensor):
                    keep["delta"] = d.to(harness.layer_weight(l, t).dtype)
            else:
                d = r.get("delta")
                if isinstance(d, torch.Tensor):
                    keep["delta"] = d
            per[l] = keep
    return repairs


def _repair_bytes_per_rank(shape, factor_bits: int = 8, group_size: int = 64) -> int:
    """Exact packed-byte cost of one rank for one repaired tensor."""
    d_out, d_in = shape
    codes = (d_out + d_in) * int(factor_bits) // 8
    meta = 4 * (
        (d_out + group_size - 1) // group_size
        + (d_in + group_size - 1) // group_size
    )
    return int(codes + meta)


def _cap_ranks_to_byte_budget(
    ranks: dict,
    errs: dict,
    shapes: dict,
    byte_budget: int | None,
    *,
    factor_bits: int,
    rank_min: int,
) -> dict:
    """Trim a proportional rank map to an exact packed-side-byte budget.

    Entries whose scaled allocation falls below ``rank_min`` are dropped rather
    than every tensor receiving a floor allocation the budget cannot pay for.
    The estimator is the same packed group-affine factor format
    ``quantize_repair_factors`` writes, so the cap is an accounting constraint,
    not a heuristic target.
    """
    if byte_budget is None:
        return ranks
    flat = {}
    for t, per in ranks.items():
        for l, r in per.items():
            if int(r) > 0:
                flat[(t, l)] = int(r)
    costs = {
        key: _repair_bytes_per_rank(shapes[key], factor_bits)
        for key in flat
    }

    def total():
        return sum(r * costs[key] for key, r in flat.items())

    if total() <= byte_budget:
        return ranks
    scale = float(byte_budget) / max(1, total())
    flat = {
        key: int(r * scale) for key, r in flat.items()
    }
    flat = {key: r for key, r in flat.items() if r >= rank_min}
    while flat and total() > byte_budget:
        key = min(flat, key=lambda k: (errs.get(k, 0.0) / costs[k], k))
        if flat[key] > rank_min:
            flat[key] -= 1
        else:
            del flat[key]
    out = {}
    for (t, l), r in flat.items():
        out.setdefault(t, {})[l] = r
    return out


class _QuantRepair:
    """quantize -> closed-form low-rank repair (trust radius + veto)."""

    name = "autowsp_quant_repair"
    group = "method"
    lane = "compress"
    role = "autowsp"

    spec = {"scheme": "hqq", "bits": 4, "group_size": 64, "seed": 0}
    rank: int | None = 16  # None = unconstrained (calibration-token rank)
    # adaptive-budget alternative to a flat rank: total ranks across the
    # repaired (tensor,layer) set, allocated ∝ activation drift
    # ||E X||_F per layer (EoRA/LQER-style error-aware allocation)
    rank_budget: int | None = None
    rank_min: int = 4
    rank_max: int = 128
    # hard packed-byte ceiling for the deployed low-rank factors; when
    # set, adaptive ranks are trimmed to it before any solve starts
    side_byte_budget: int | None = None
    # hard repair-inclusive linear-bpw ceiling (e.g. 4.5 for the 4-bit
    # tier): the side-factor byte budget is derived from the actual
    # packed artifact at prepare time — 8*(packed+side)/qparams <= cap —
    # so the deployed artifact cannot overflow its bucket whatever the
    # rank allocation wants. Tighter than side_byte_budget when both
    # are set; enforced again post-solve (an over-budget repair vetoes).
    bpw_cap: float | None = None
    # deploy bits for the low-rank side factors — 8-bit group-affine
    # halves patch bytes vs fp16 at ~1e-3 relative noise (far below the
    # repair residual); 16 keeps the exact fp16 factors
    factor_bits: int = 16
    trust_radius: float | None = 0.1
    mode: str = "side"  # "side" fp16 patch | "requant" absorb+requantize
    control: str | None = None  # "random" low-rank patch control
    # the repair must strictly beat its own quantize-only baseline on
    # val KL to fp16 to be applied — a repair that can't beat the
    # quantization it sits on is deployed as a veto, not a +bpw no-op
    improve_margin: float = 1e-4
    repair_tensors = REPAIR_TENSORS
    # when set, the fp repair calibration captures on packed id
    # sequences from ``_calib_ids`` at this spec instead of train[:8] —
    # a bigger X for the solve at the same schema
    repair_calib_spec: dict | None = None
    # EoRA-style eigenspace solve: Delta = B Q_k^T on the top-k
    # eigendirections of the activation Gram — the right objective for
    # a low-rank patch (v13: plain SVD truncation of Delta* kept ~10%
    # of the repair at rank<=64; the eigen solve at the same rank
    # approximates under ||(Delta-Delta*)X|| instead of ||Delta-Delta*||)
    eigen: bool = False
    # post-solve interpolation between the quantize-only weights (0) and
    # the fully repaired weights (1): the deployed patch is alpha*Delta,
    # charged the same packed-factor bytes. v15 evidence: the full repair
    # maximises KL correction but costs accuracy — a val-selected alpha
    # < 1 can hold the KL lead while returning accuracy toward the
    # quantize-only baseline. Selection is validation-only, either offline
    # (a frozen recipe constant) or inside prepare on ctx.val — never test.
    repair_alpha: float = 1.0

    def _spec(self, ctx):
        """Deployment spec, with any validation-derived allocation expanded."""
        return _expand_bitalloc_spec(ctx, dict(self.spec))

    def _quantize(self, ctx, spec):
        """The quantization step — overridable for sequential schemes."""
        return _apply_quant(ctx, spec)

    def _fp_state(self, ctx):
        """fp snapshots + the calibration inputs this repair solves on."""
        return _capture_fp_state(
            ctx, self.repair_tensors,
            calib=(_calib_ids(ctx, self.repair_calib_spec)
                   if self.repair_calib_spec else None))

    def _repair_calib(self, ctx, calib):
        """Calibration inputs for the repair solve — fp by default."""
        return calib

    def _effective_byte_budget(self, packed) -> int | None:
        """The hard repair-byte ceiling: min of the explicit byte budget
        and the bpw_cap-derived one (8*(packed+side)/qparams <= bpw_cap).
        The derivation uses the actual packed artifact, so the cap holds
        whatever payload bpw the quantizer landed at."""
        budgets = []
        if self.side_byte_budget is not None:
            budgets.append(int(self.side_byte_budget))
        if self.bpw_cap is not None:
            acc = packed.get("_accounting", {})
            qp = int(acc.get("quantized_params", 0))
            lin = int(acc.get("packed_bytes", 0))
            if qp:
                budgets.append(
                    max(0, int(float(self.bpw_cap) * qp // 8) - lin))
        return min(budgets) if budgets else None

    def _adaptive_ranks(self, ctx, orig, packed, repair_calib,
                        byte_budget=None):
        """{tensor: {layer: rank}} ∝ per-layer activation drift ||E X||_F.

        The budget is split across the repaired (tensor,layer) set in
        proportion to the quantization-error mass each carries on the
        calibration — error-aware rank allocation, the EoRA/LQER/QERA
        idea of spending capacity where the damage is. Falls back to an
        unweighted ||E||_F when a layer has no captured X.
        """
        errs = {}
        for name, W_ref in orig.items():
            l_s, t = name.split(".", 1)
            l = int(l_s)
            if t not in self.repair_tensors or name not in packed:
                continue
            W_q = ctx.harness.layer_weight(l, t).detach()
            E = (W_ref - W_q.to(W_ref.device).float()).float()
            X = (repair_calib.get(t) or {}).get(l)
            w = (
                float((E @ X.to(E.device, torch.float32)).norm())
                if X is not None else float(E.norm())
            )
            errs[(t, l)] = max(w, 1e-12)
        total = sum(errs.values()) or 1.0
        ranks: dict = {}
        for (t, l), w in errs.items():
            r = int(round(
                float(self.rank_budget) * (w / total)))
            if byte_budget is None:
                r = max(self.rank_min, min(self.rank_max, r))
            else:
                r = min(self.rank_max, r)
                if r < self.rank_min:
                    r = 0
            if r:
                ranks.setdefault(t, {})[l] = int(r)
        if byte_budget is not None:
            shapes = {}
            for name, W_ref in orig.items():
                l_s, t = name.split(".", 1)
                key = (t, int(l_s))
                if key in errs:
                    shapes[key] = tuple(W_ref.shape)
            ranks = _cap_ranks_to_byte_budget(
                ranks, errs, shapes, int(byte_budget),
                factor_bits=int(self.factor_bits), rank_min=int(self.rank_min))
        return ranks

    def prepare(self, ctx) -> bm.Handle:
        teacher = _val_teacher(ctx)
        orig, calib, calib_prompts = self._fp_state(ctx)
        spec = _seed_search(ctx, self._spec(ctx), orig, calib)
        meta: dict = {
            "mechanism": "quantize + closed-form low-rank repair",
            "rank": self.rank, "rank_budget": self.rank_budget,
            "side_byte_budget": self.side_byte_budget,
            "factor_bits": self.factor_bits,
            "trust_radius": self.trust_radius,
            "repair_alpha": self.repair_alpha,
            "mode": self.mode, "control": self.control,
            "spec": spec,
        }
        # -- prepare-time evaluation: quantize -> repair -> drift/KL preflight
        applied_q, packed = self._quantize(ctx, spec)
        byte_budget = self._effective_byte_budget(packed)
        meta["byte_budget"] = byte_budget
        # The quantized model this row starts from IS the deployment
        # reference — the guardrail is relative to it, not to fp16: an
        # absolute fp16 cap is unreachable for a badly-degraded base
        # (GPTAQ-2bit lands KL ~11; v8 made the identical fix for WSP
        # programs). The deploy rule is stricter than "don't degrade":
        # the repair must *beat* the baseline. Absolute fp16 metrics are
        # still measured on both models and reported for audit.
        qg = _guard(ctx, teacher, kl_cap=float("inf"),
                    ppl_cap_pct=float("inf"))
        kl_quant, ppl_quant = qg["kl"], qg["ppl"]
        if self.control == "random":
            repairs = self._random_repairs(orig, calib)
        else:
            layers_by = {
                t: [l for l in range(ctx.harness.num_layers)
                    if f"{l}.{t}" in packed]
                for t in self.repair_tensors
            }
            repair_calib = self._repair_calib(ctx, calib)
            rank = (
                self._adaptive_ranks(ctx, orig, packed, repair_calib,
                                     byte_budget=byte_budget)
                if self.rank_budget else self.rank
            )
            # per-solve precomp (not the v11 lane-lifetime dict): each
            # (tensor, layer) pair is visited exactly once per prepare,
            # so a shared dict only ever pinned ~GB-scale Q factors for
            # the rest of the lane.
            repairs = qr.repair_sweep(
                ctx.harness, orig, packed, layers_by,
                repair_calib,
                rank=rank, trust_radius=self.trust_radius,
                device=_fp_cache(ctx)["solve_device"],
                eigen=self.eigen,
            )
            if self.repair_alpha != 1.0:
                # interpolate toward the quantize-only weights: scale the
                # patch before factor quantization so the packed factors
                # and the preflight delta are the identical alpha*Delta
                for per in repairs.values():
                    for r in per.values():
                        r["U"] = r["U"] * self.repair_alpha
                        r["delta"] = r["delta"] * self.repair_alpha
            if self.factor_bits < 16:
                for per in repairs.values():
                    for r in per.values():
                        qr.quantize_repair_factors(
                            r, bits=self.factor_bits)
        applied_r = qr.apply_repairs(
            ctx.harness, repairs, mode=self.mode, quant_spec=spec,
        )
        pre = _guard(ctx, teacher, kl_cap=float("inf"),
                     ppl_cap_pct=float("inf"))
        side_bytes = sum(
            qr.repair_factor_bytes(r)
            for per in repairs.values() for r in per.values()
        ) if self.mode == "side" else 0
        # revert pops from the end — pairs must be in apply order
        srch.revert(applied_q + applied_r)
        meta["preflight"] = pre
        meta["quantized_baseline"] = {
            "kl": kl_quant, "ppl": ppl_quant, "eos_nll": qg.get("eos_nll")}
        stats = {
            t: {
                "mean_resid": round(
                    sum(r["residual_ratio"] for r in per.values())
                    / max(1, len(per)), 4),
                "n_truncated": sum(
                    bool(r.get("truncated")) for r in per.values()),
                "mean_rank": round(
                    sum(r["rank"] for r in per.values())
                    / max(1, len(per)), 1),
            }
            for t, per in repairs.items()
        }
        meta["repair_stats"] = stats
        if getattr(self, "_scale_tune_stats", None):
            st = self._scale_tune_stats
            vals = [v.get("weighted_error_ratio") for v in st.values()
                    if v.get("weighted_error_ratio") is not None]
            meta["scale_tune"] = {
                "n_tensors": len(vals),
                "mean_weighted_error_ratio": (
                    round(sum(vals) / len(vals), 4) if vals else None),
                "per_tensor": st,
            }
        meta["kl_quant_baseline"] = kl_quant
        meta["kl_repaired"] = pre["kl"]
        meta["side_bytes"] = side_bytes
        veto = None
        # hard byte cap first: an over-budget repair can never ship,
        # whatever its quality — the pre-solve trimming makes this a
        # backstop (flat-rank/unconstrained solves bypass it), not the
        # enforcement path.
        if (byte_budget is not None and self.mode == "side"
                and side_bytes > byte_budget):
            veto = (
                f"repair side factors cost {side_bytes} packed bytes, "
                f"over the hard budget {byte_budget} "
                f"(bpw_cap={self.bpw_cap}, "
                f"side_byte_budget={self.side_byte_budget}) — deploying "
                "the quantize-only baseline rather than overflowing the "
                "repair-inclusive bpw cap")
        # relative guardrail — the repaired model may not degrade the
        # quantized model it starts from (same margins the WSP program
        # guardrail uses); the beat check below is the stricter gate
        worse = []
        kl_margin = max(0.05, 0.10 * kl_quant)
        if pre["kl"] > kl_quant + kl_margin:
            worse.append(
                f"kl={pre['kl']:.4f} exceeds quantized baseline "
                f"{kl_quant:.4f}+{kl_margin:.3f}")
        if (ppl_quant is not None and pre["ppl"] is not None
                and pre["ppl"] > ppl_quant * 1.15):
            worse.append(
                f"ppl={pre['ppl']:.3f} exceeds quantized baseline "
                f"{ppl_quant:.3f}+15%")
        eos_quant = qg.get("eos_nll")
        if eos_quant is not None and pre.get("eos_nll") is not None:
            # same margin rule as KL: a repair that makes the val answers
            # less likely to end is a degrade even when the token-mean KL
            # (where EOS is a handful of positions) improves
            eos_margin = max(0.05, 0.10 * eos_quant)
            if pre["eos_nll"] > eos_quant + eos_margin:
                worse.append(
                    f"val eos_nll={pre['eos_nll']:.3f} exceeds quantized "
                    f"baseline {eos_quant:.3f}+{eos_margin:.3f}")
        if veto is None and not side_bytes and self.mode == "side":
            veto = ("repair emitted no side factors (no-op) — deploying "
                    "the quantize-only baseline")
        if veto is None and worse:
            veto = ("repair degrades its quantized baseline: "
                    + "; ".join(worse)
                    + " — deploying the quantize-only baseline")
        elif veto is None and pre["kl"] > kl_quant - self.improve_margin:
            veto = (
                "repair does not beat its quantize-only baseline: "
                f"kl={pre['kl']:.4f} vs quant-only kl={kl_quant:.4f} "
                f"(need < {kl_quant - self.improve_margin:.4f}) — "
                "deploying the baseline is strictly better")
        if veto is not None:
            # Deploy the quantize-only baseline the veto message already
            # recommends: the row is scored on the artifact this method
            # would actually ship (quantization without the repair),
            # honestly labelled by the veto — never the unedited fp16
            # weights, which made v15's vetoed rows worthless as evidence.
            # The deployed footprint is the baseline's own: no repair
            # bytes ship, so none are charged (``side_bytes`` stays in
            # meta as the audit of what the repair would have cost).
            meta["compress"] = _compress_meta(
                spec, packed, extra_bytes=0, harness=ctx.harness)

            def apply_baseline():
                aq, _pk = self._quantize(ctx, spec)
                return aq

            return bm.Handle(
                kind="weights", apply=apply_baseline, revert=srch.revert,
                meta={**meta, "veto": veto,
                      "veto_fallback": "quantize_only_baseline"},
            )
        meta["compress"] = _compress_meta(
            spec, packed, extra_bytes=side_bytes, harness=ctx.harness)

        # the apply closure keeps only what deployment needs — the
        # solve-time fp32 factors are charged and folded into `delta`
        # already; a lane of handles otherwise pins ~0.5 GiB each
        repairs = _slim_repairs(repairs, ctx.harness, mode=self.mode)

        def apply():
            aq, _ = self._quantize(ctx, spec)
            ar = qr.apply_repairs(
                ctx.harness, repairs, mode=self.mode, quant_spec=spec,
            )
            return aq + ar

        return bm.Handle(
            kind="weights", apply=apply, revert=srch.revert, meta=meta,
            artifacts={"quant_spec": spec, "repairs_meta": stats},
        )

    def _random_repairs(self, orig, calib):
        """CONTROL: random low-rank patch at the solved patch's shape."""
        g = torch.Generator().manual_seed(0)
        out = {}
        for name, W_ref in orig.items():
            l_s, t = name.split(".", 1)
            if t not in self.repair_tensors:
                continue
            r = self.rank
            # deltas live in the reference snapshot's space (CPU) and are
            # moved to the weight's device at apply time
            U = torch.randn(
                W_ref.shape[0], r, generator=g, device=W_ref.device)
            Vh = torch.randn(
                r, W_ref.shape[1], generator=g, device=W_ref.device)
            A = U / U.norm(dim=0, keepdim=True).clamp_min(1e-8)
            B = Vh / r ** 0.5
            delta = A @ B
            # same Frobenius mass a trusted repair would carry
            target = (self.trust_radius or 0.1) * float(W_ref.norm())
            delta *= target / max(float(delta.norm()), 1e-12)
            # faithful rank-r factors so the patch is charged the same
            # deployment bytes a solved repair of this rank pays
            scale = float(delta.norm()) / max(float((A @ B).norm()), 1e-12)
            out.setdefault(t, {})[int(l_s)] = {
                "delta": delta, "rank": r, "residual_ratio": 1.0,
                "delta_fro": float(delta.norm()),
                "U": A,
                "S": torch.full((r,), scale, device=W_ref.device),
                "Vh": B,
            }
        return out


class QuantRepairFree(_QuantRepair):
    """CONTROL: the repair solve with NO constraints — no trust radius
    and no rank cap (up to the calibration token rank) on the hqq4
    base. v13 shipped this row byte-identical to the candidate (the
    radius never bound on hqq4 either); v14 keeps it as a named anchor
    — the v13 tier's strongest recipe — while the candidate moved to
    the rotated GPTAQ-4 base, so the pair is no longer a matched
    ablation and can never silently coincide again."""

    name = "autowsp_quant_repair_free"
    group = "control"
    role = "control"
    rank = None
    trust_radius = None


class QuantRepairRandom(_QuantRepair):
    """CONTROL: same quantization + a random low-rank patch, same size."""

    name = "autowsp_quant_repair_random"
    group = "control"
    role = "control"
    control = "random"


class QuantRepairMed(_QuantRepair):
    """Medium repair: adaptive rank budget + 8-bit side factors.

    Between the rank-16 fp16 patch and the unconstrained repair:
    ``rank_budget`` total ranks across the repaired set, allocated ∝
    per-layer activation drift ||E X||_F (EoRA/LQER/QERA-style
    error-aware allocation), deployed as 8-bit group-affine factors
    (~1.06 B/param — ~+0.25 linear bpw at the default budget vs +0.14
    for the fp16 r16 patch), honestly counted. Same beat-the-baseline
    veto.
    """

    name = "autowsp_quant_repair_med"
    rank = None
    rank_budget = 4096
    rank_min = 8
    rank_max = 192
    factor_bits = 8
    repair_calib_spec = {
        "calib_seqs": 16, "calib_seq_len": 256, "calib_gen_tokens": 0}


# --- autowsp_wsp_program --------------------------------------------------------


class _WSPProgram:
    """Search over weight-space programs; apply the winner."""

    name = "autowsp_wsp_program"
    group = "method"
    lane = "compress"
    role = "autowsp"
    kl_cap: float = 0.5
    mode: str | None = None  # "single" | "random" | "fixed" controls

    @staticmethod
    def _quantize_prefix(prog):
        """Steps through the last quantize/requantize op — the quantized
        baseline a compress program starts from and must not degrade."""
        steps = wsp.normalize_program(prog)["steps"]
        qi = max(
            (i for i, s in enumerate(steps)
             if s["op"] in ("quantize", "requantize")),
            default=None,
        )
        return {"steps": steps[:qi + 1]} if qi is not None else None

    def _programs(self, ctx, search_ctx, score_fn, kl_fn):
        """Return (chosen_program, meta_extra) for this adapter's mode."""
        if self.mode == "fixed":
            return {
                "steps": [
                    {"op": "quantize", "scheme": "hqq", "bits": 4,
                     "group_size": 64},
                    # requant fold: the other real deployment mode —
                    # keeps this fixed-order control a distinct artifact
                    # from autowsp_quant_repair's side patch
                    {"op": "repair", "rank": 16, "trust_radius": 0.1,
                     "mode": "requant"},
                ]
            }, {"fixed_program": True}
        n = int(ctx.trials or 8)
        # One search per (n, seed) per run: the program/single/random
        # adapters sample the identical deterministic program pool and
        # score it with the identical objective — running three searches
        # reproduced the same trials byte-for-byte at 3x the cost.
        sc = _fp_cache(ctx).setdefault("wsp_search", {})
        key = (n, ctx.seed)
        if key not in sc:
            # cert_fn measures drift after every block — the quantize
            # step's certificate is the quantized baseline the rest of
            # the program must improve on
            sc[key] = wsp.search_programs(
                ctx.harness, search_ctx, score_fn, n_programs=n,
                kl_fn=kl_fn, seed=ctx.seed,
                cert_fn=lambda h: {"kl": kl_fn(h)},
            )
        out = sc[key]
        best = out["best"]
        errored = [t for t in out["trials"] if "error" in t]
        meta = {"trials": n, "n_valid": out["n_valid"],
                "n_errored": len(errored),
                # first apply-failures surface here so a veto row records
                # *why* the program pool collapsed (e.g. device mismatches
                # on Kaggle T4) instead of an unexplained KL=0
                "trial_errors": [t["error"] for t in errored[:3]],
                "pareto": [
                    {"source": t["source"], "objective": t["objective"],
                     "kl": t["kl"], "bpw": t["bits_per_weight"]}
                    for t in out["pareto"][:8]
                ]}
        if self.mode == "single":
            valid = [t for t in out["trials"] if "objective" in t]
            singles = [
                t for t in valid
                if len(wsp.normalize_program(t["program"])["steps"]) == 1
            ]
            if not singles:
                # fall back to a plain 4-bit quantize single-step
                return {"steps": [{"op": "quantize", "scheme": "hqq",
                                   "bits": 4, "group_size": 64}]}, {
                    **meta, "single_fallback": True}
            best1 = min(singles, key=lambda t: (t["objective"], t["kl"]))
            return best1["program"], {**meta, "single": best1["source"]}
        if self.mode == "random":
            rng = random.Random(ctx.seed + 991)
            prog = wsp.sample_program(rng)
            n_steps = len(wsp.normalize_program(
                best["program"] if best else prog)["steps"])
            while len(wsp.normalize_program(prog)["steps"]) != n_steps:
                prog = wsp.sample_program(rng)
            return prog, {**meta, "random_program": wsp.program_source(prog)}
        return (best["program"] if best else None), meta

    def prepare(self, ctx) -> bm.Handle:
        teacher = _val_teacher(ctx)
        orig, calib, calib_prompts = _capture_fp_state(
            ctx, self.repair_tensors)
        search_ctx = {
            "calib_prompts": calib_prompts,
            "calib_inputs": calib,
            # per-prepare, not the v11 lane-lifetime dict: the trials
            # below reuse one X so a dict is worth it for *this* prepare
            # only — it dies with search_ctx when prepare returns.
            "repair_precomp": {},
            "repair_device": _fp_cache(ctx)["solve_device"],
            "orig": orig,
            "directions_fn": (
                lambda source=None: ctx.directions
                or {"u": {"residual": {}}}
            ),
            "k0_fn": None,
            "train": ctx.train, "val": ctx.val,
            "sequences": ctx.sequences,
            "directions": ctx.directions,
            "model_id": ctx.model_id, "benchmark": ctx.benchmark,
            "seed": ctx.seed, "storage_dir": ctx.storage_dir,
            "max_new_tokens": ctx.max_new_tokens,
            "rollout_tokens": ctx.rollout_tokens,
            "ngram": ctx.ngram,
            "ppl_texts": ctx.ppl_texts,
            "neutral_texts": ctx.neutral_texts,
        }
        score_fn = _val_score_fn(ctx)
        kl_fn = _kl_fn(ctx, teacher)
        meta: dict = {"mechanism": "wsp_program_search", "mode": self.mode}
        prog, extra = self._programs(ctx, search_ctx, score_fn, kl_fn)
        meta.update(extra)
        if prog is None:
            return bm.Handle(
                meta={**meta,
                      "veto": "no valid program found "
                              f"(n_valid={meta.get('n_valid')}, "
                              f"n_errored={meta.get('n_errored')}, "
                              f"errors={meta.get('trial_errors')}) — "
                              "behaves as unedited"})
        meta["program"] = prog
        meta["program_source"] = wsp.program_source(prog)

        # -- prepare-time preflight on the chosen program -------------------
        # The program's own quantize prefix is the baseline it must
        # improve: v8 compared every candidate straight to fp16, so the
        # ~0.5 KL cap was unreachable for the whole program pool (even
        # quantize+repair lands ~0.4; sampled programs were 1.7-6.9).
        # Now the guardrail is relative — a program deploys when it does
        # not degrade the quantized model it starts from — while the
        # absolute fp16 caps still bound the deployed drift.
        base_prog = self._quantize_prefix(prog)
        bkey = wsp.program_source(base_prog) if base_prog else None
        basec = _fp_cache(ctx).setdefault("wsp_base", {})
        if base_prog is not None and bkey not in basec:
            b_ctx = {**search_ctx, "packed": None}
            applied_b, _ = wsp.apply_program(
                ctx.harness, base_prog, b_ctx)
            try:
                b_g = _guard(ctx, teacher,
                             kl_cap=float("inf"),
                             ppl_cap_pct=float("inf"))
                b_s = score_fn(ctx.harness)
                basec[bkey] = {
                    "kl": b_g["kl"], "ppl": b_g["ppl"],
                    "objective": b_s.get("objective"),
                }
            finally:
                srch.revert(applied_b)
        qbase = basec.get(bkey) or {}
        meta["quantized_baseline"] = {
            "program": bkey, **qbase,
        }

        prog_ctx = {**search_ctx, "packed": None}
        try:
            applied, record = wsp.apply_program(
                ctx.harness, prog, prog_ctx)
        except Exception as e:
            return bm.Handle(
                kind="error",
                meta={**meta, "error": f"{type(e).__name__}: {e}"})
        pre = _guard(ctx, teacher, kl_cap=self.kl_cap)
        try:
            pscore = score_fn(ctx.harness)
        finally:
            srch.revert(applied)
        meta["preflight"] = pre
        meta["score"] = {
            k: v for k, v in pscore.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        meta["program_record"] = {
            "source": record["source"],
            "steps": [
                {"op": s["op"], "params": s["params"],
                 "cost_bytes": s["cost_bytes"],
                 "certificate": s["certificate"]}
                for s in record["steps"]
            ],
            "total_cost_bytes": record["total_cost_bytes"],
            "footprint": record.get("footprint"),
        }
        veto = None
        if not pre["ok"]:
            veto = (
                f"guardrail failed: kl={pre['kl']:.4f} vs cap "
                f"{self.kl_cap} (to fp16); ppl={pre['ppl']:.3f} vs "
                f"{pre['ppl_ref']:.3f} fp ref +15% — behaves as unedited"
                if pre["ppl_ref"] is not None else
                f"guardrail failed: kl={pre['kl']:.4f} vs cap "
                f"{self.kl_cap} (to fp16) — behaves as unedited")
        elif qbase:
            # relative check: the program may not degrade the quantized
            # model it builds on (KL/PPL margins) nor lose val accuracy
            worse = []
            kl_margin = max(0.05, 0.10 * qbase["kl"])
            if pre["kl"] > qbase["kl"] + kl_margin:
                worse.append(
                    f"kl={pre['kl']:.4f} exceeds quantized baseline "
                    f"{qbase['kl']:.4f}+{kl_margin:.3f}")
            if (qbase.get("ppl")
                    and pre["ppl"] > qbase["ppl"] * 1.15):
                worse.append(
                    f"ppl={pre['ppl']:.3f} exceeds quantized baseline "
                    f"{qbase['ppl']:.3f}+15%")
            if (qbase.get("objective") is not None
                    and pscore.get("objective") is not None
                    and pscore["objective"]
                    > qbase["objective"] + 1e-6):
                worse.append(
                    f"val objective {pscore['objective']:.4f} worse "
                    f"than quantized baseline "
                    f"{qbase['objective']:.4f}")
            if worse:
                veto = ("program does not improve its quantized "
                        "baseline: " + "; ".join(worse)
                        + " — behaves as unedited")
        # The applied program already packed a footprint — keep it on
        # the row even when vetoed, so the audit sees the artifact the
        # guardrail rejected rather than an empty compress block.
        comp = _compress_meta(
            prog_ctx.get("quant_spec") or {}, prog_ctx.get("packed") or {},
            extra_bytes=sum(
                s["cost_bytes"] for s in record["steps"]
                if s["op"] not in ("quantize", "requantize")
            ),
            harness=ctx.harness)
        if veto is not None:
            return bm.Handle(meta={**meta, "veto": veto, "compress": comp})
        meta["compress"] = comp
        groups = prog_ctx.get("edit_groups") or []

        # the score-time ctx keeps ``calib_inputs``/``orig`` — the
        # shared fp captures the preflight solved against (a recaptured
        # X would deploy a different delta than the guardrail measured)
        # — but not the search's ``repair_precomp`` store, which is
        # ~GB-scale and rebuilt per apply call instead.
        apply_ctx = {
            k: v for k, v in search_ctx.items()
            if k != "repair_precomp"
        }

        def apply():
            pc = {**apply_ctx, "packed": None, "repair_precomp": {}}
            applied, _ = wsp.apply_program(ctx.harness, prog, pc)
            return applied

        return bm.Handle(
            kind="weights", apply=apply, revert=srch.revert, meta=meta,
            artifacts={"groups": groups, "program": prog},
        )

    repair_tensors = REPAIR_TENSORS


class WSPProgram(_WSPProgram):
    name = "autowsp_wsp_program"


class WSPProgramSingle(_WSPProgram):
    """CONTROL: the best single-block program found by the same search."""

    name = "autowsp_wsp_single"
    group = "control"
    role = "control"
    mode = "single"


class WSPProgramRandom(_WSPProgram):
    """CONTROL: a random program of the same length as the winner."""

    name = "autowsp_wsp_random"
    group = "control"
    role = "control"
    mode = "random"


class WSPProgramFixed(_WSPProgram):
    """CONTROL: the fixed hand-written order quantize -> repair."""

    name = "autowsp_wsp_fixed"
    group = "control"
    role = "control"
    mode = "fixed"


# --- GPTQ/GPTAQ (the reproduced compress-lane SOTA) ------------------------------
#
# GPTAQ = the ICML-2025 asymmetric-calibration quantizer (clean-room
# implementation in autowsp/core/gptq.py — the upstream repo ships no
# license). GPTQ is the identical code path with the asymmetric residual
# term switched off. Both are *baselines*; the autowsp_* variants layer
# the TurboQuant rotation (+rot) and the closed-form WSP repair (+wsp)
# on top so the ablation table reads exactly which component helps.


#: Seed openers for the general-English calibration rows (the fp model
#: continues each one). Disjoint from every reported probe text — the
#: neutral KL sentences, the ppl texts and the neutral-completion
#: prompts — by construction and by test.
GENERAL_CALIB_SEEDS = (
    "The history of the printing press begins in",
    "Most deserts receive less than ten inches of rain a year, and",
    "When the orchestra finished the final movement,",
    "A good night's sleep matters because",
    "The city council voted on Monday to",
    "Volcanoes form where tectonic plates",
    "She opened the old wooden box and found",
    "The first step in learning a new language is",
    "Railways changed nineteenth-century travel by",
    "In the small fishing village on the coast,",
    "Honeybees communicate the location of flowers by",
    "The museum's new exhibition explores",
    "Electric cars differ from petrol cars in that",
    "During the winter months, many birds",
    "The novel follows a young detective who",
    "Clean drinking water is essential for",
)


def _calib_ids(ctx, spec=None):
    """Calibration as packed token-id rows for the sequential driver.

    The published recipe calibrates GPTQ/GPTAQ on ~128x2048 tokens of
    C4/WikiText; the bench's prompt corpus is short (~45-token prompts),
    so the T4-scale approximation packs the train prompts (deduped,
    shuffled) into ``spec.calib_seqs`` sequences, each optionally
    extended to ``spec.calib_seq_len`` tokens by greedy fp continuations
    (``calib_gen_tokens``, on at most ``calib_gen_rows`` rows) — a slice
    of the model's own distribution, EOS included where the fp answer
    ends. ``calib_general_rows`` reserves rows of fp continuations of
    ``GENERAL_CALIB_SEEDS`` so the Gram covers general English too;
    with ``calib_general_temp`` > 0 each row is its own seeded sample
    (greedy continuations of a few openers collapse into repetition,
    so the general slice covered little more than its seeds).

    Train only: val is the selection split and ``ppl_texts`` /
    ``neutral_texts`` are the reported probes — v16 calibrated on all
    three, so its prepare-time beat check and its reported neutral KL
    both measured text the quantizer had fit. Cached on ctx per row-mix
    signature; rows are LongTensors which the capture helper forwards
    directly.
    """
    spec = spec or {}
    n_seq = int(spec.get("calib_seqs", 24))
    seq_len = int(spec.get("calib_seq_len", 512))
    gen = int(spec.get("calib_gen_tokens", 0))
    gen_rows = int(spec.get("calib_gen_rows", n_seq))
    n_general = int(spec.get("calib_general_rows", 0))
    temp = float(spec.get("calib_general_temp", 0.0))
    cache = _fp_cache(ctx).setdefault("calib_ids", {})
    key = (n_seq, seq_len, gen, gen_rows, n_general, temp)
    if key in cache:
        return cache[key]
    harness = ctx.harness
    pool = list(dict.fromkeys(
        s["prompt"] for s in (ctx.train or []) if s.get("prompt")))
    if not pool:
        pool = ["The quick brown fox jumps over the lazy dog."] * 4
    rng = random.Random(0)
    rng.shuffle(pool)
    seqs = []
    max_pos = int(getattr(
        getattr(harness.model, "config", None),
        "max_position_embeddings", 0) or 0)
    limit = min(seq_len, max_pos) if max_pos else seq_len

    def _pack_rows(src, count):
        """count rows of `limit` tokens packed from the enc list."""
        out = []
        for i in range(count):
            row, n, j = [], 0, i
            while n < limit:
                e = src[j % len(src)]
                take = min(limit - n, int(e.shape[-1]))
                row.append(e[:take])
                n += take
                j += 1
            out.append(torch.cat(row)[:limit])
        return out

    # general-English rows: the fp model's own continuations of fixed
    # seed openers, so the Hessian covers the general domain without
    # ever seeing the probe sentences themselves.
    n_general = max(0, min(n_general, n_seq))
    if n_general:
        seeds = list(GENERAL_CALIB_SEEDS)
        enc = [harness.encode(p).reshape(-1).cpu() for p in seeds]
        if temp > 0:
            # round r = one seeded sample per opener, cached whole (a
            # larger slice extends a smaller one); rounds are streamed
            # into rows so an early EOS never duplicates a sample
            stream, r = [], 0
            while sum(int(t.shape[-1]) for t in stream) < n_general * limit:
                gens = _cached_gens(
                    ctx, ("general", r, limit, temp),
                    lambda r=r: _fp_samples(
                        harness, seeds, limit, temp, seed=r))
                stream += [torch.cat([e, g.reshape(-1).cpu()])
                           for e, g in zip(enc, gens)]
                r += 1
            flat = torch.cat(stream)
            seqs.extend(flat[i * limit:(i + 1) * limit]
                        for i in range(n_general))
        else:
            gens = _cached_gens(
                ctx, ("general", limit),
                lambda: _fp_continuations(harness, seeds, limit))
            seqs.extend(_pack_rows(
                [torch.cat([e, g.reshape(-1).cpu()])
                 for e, g in zip(enc, gens)], n_general))
    n_rest = n_seq - len(seqs)
    n_gen = max(0, min(gen_rows, n_rest)) if gen > 0 else 0
    if n_gen:
        srcs = [pool[i % len(pool)] for i in range(n_gen)]
        enc = [harness.encode(p).reshape(-1).cpu() for p in srcs]
        # generated continuations must fit the model's context window:
        # cap at max_position_embeddings - longest prompt
        longest = max(int(e.shape[-1]) for e in enc)
        gen_cap = max(0, min(gen, (max_pos - longest) if max_pos else gen))
        if gen_cap:
            gens = _cached_gens(
                ctx, ("answers", tuple(srcs), gen_cap),
                lambda: _fp_continuations(harness, srcs, gen_cap))
        else:
            gens = [
                torch.empty(0, dtype=torch.long, device="cpu")] * len(srcs)
        for i, (e, g) in enumerate(zip(enc, gens)):
            parts = [e, g.reshape(-1).cpu()]
            n = sum(int(p.shape[-1]) for p in parts)
            j = i  # pack-fill from other pool prompts if gen came short
            while n < limit:
                e2 = enc[j % len(enc)]
                take = min(limit - n, int(e2.shape[-1]))
                parts.append(e2[:take])
                n += take
                j += 1
            seqs.append(torch.cat(parts)[:limit])
    n_rest = n_seq - len(seqs)
    if n_rest:
        # pack: concatenate pool prompts until each row reaches seq_len
        enc = [harness.encode(p).reshape(-1).cpu() for p in pool]
        seqs.extend(_pack_rows(enc, n_rest))
    cache[key] = seqs
    return seqs


def _cached_gens(ctx, key, make):
    """fp calibration generations, once per lane run: specs that differ
    only in row mix (e.g. the 4-bit and 3-bit headlines) share them."""
    cache = _fp_cache(ctx).setdefault("calib_gens", {})
    if key not in cache:
        cache[key] = make()
    return cache[key]


def _fp_continuations(harness, prompts, max_new_tokens):
    """Greedy fp continuations (cut after the first EOS, kept in-row)."""
    try:
        return harness.generate_batch(prompts, max_new_tokens=max_new_tokens)
    except Exception:
        return [harness.generate(p, max_new_tokens=max_new_tokens)
                for p in prompts]


def _fp_samples(harness, prompts, max_new_tokens, temperature,
                seed: int = 0, batch: int = 16):
    """Seeded nucleus samples from the fp model (EOS kept in-row); the
    global RNG state is left untouched."""
    devices = list(range(torch.cuda.device_count())) \
        if torch.cuda.is_available() else []
    kw = {"do_sample": True, "temperature": temperature, "top_p": 0.95,
          "top_k": 0}
    out = []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for i in range(0, len(prompts), batch):
            chunk = prompts[i:i + batch]
            try:
                out += harness._generate_chunk(chunk, max_new_tokens, **kw)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                # no left-padded batch path (tokenizer/model) — sample
                # one prompt at a time, like _fp_continuations
                out += [harness.generate(p, max_new_tokens=max_new_tokens,
                                         **kw) for p in chunk]
    return out


def _calib_prompts(ctx):
    """String calibration — train[:8], the general seeds as fallback
    (never the reported probe texts)."""
    return ([s["prompt"] for s in ctx.train[:8]]
            or list(GENERAL_CALIB_SEEDS))


def _gptaq_spec_key(spec):
    """Canonical cache key for one packed quantization — every field
    that changes the packed codes or the captured calibration.

    Rotation fields are normalised to what the driver consumes: with
    ``rot`` off they are inert, and the driver's default rotation kind
    is ``"qr"`` — so an explicit ``rot_kind="qr"`` spec and one that
    leaves the key out produce bit-identical packed artifacts and must
    share the run instead of paying for it twice (the v14 headline and
    the v15 qr control are exactly that pair).
    """
    rot = bool(spec.get("rot"))
    return (
        spec.get("scheme"), spec.get("bits"),
        spec.get("bitalloc_target"), spec.get("bitalloc_max_cols"),
        spec.get("bitalloc_score"), repr(spec.get("bitalloc_bits")),
        spec.get("group_size"), spec.get("alpha"),
        spec.get("percdamp"), spec.get("actorder"),
        spec.get("static_groups"), spec.get("mse"),
        spec.get("norm"), spec.get("grid"), spec.get("maxshrink"),
        rot,
        (spec.get("rot_seed", spec.get("seed")) if rot else None),
        ((spec.get("rot_kind") or "qr") if rot else None),
        spec.get("calib_seqs"), spec.get("calib_seq_len"),
        spec.get("calib_gen_tokens"), spec.get("calib_gen_rows"),
        spec.get("calib_general_rows"), spec.get("calib_general_temp"),
        spec.get("calib_keep_tokens"),
        spec.get("calib_batch"), str(spec.get("calib_dtype")),
        repr(sorted((spec.get("tensors") or {}).items()))
        if isinstance(spec.get("tensors"), dict) else spec.get("tensors"),
    )


#: Positions the repair path reads back out of the driver's trajectory
#: captures — the same mapping ``_GPTAQRepair._repair_calib`` applies.
#: Every quantizable tensor maps to the shared input position its
#: activation Gram was captured at; adapters keep ``repair_tensors`` to
#: a subset, so the extra entries cost nothing but the ~1 GiB capture
#: store the lane already pays for two positions.
_REPAIR_POS_MAP = {
    "self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in",
    "self_attn.v_proj": "attn_in", "self_attn.o_proj": "o_in",
    "mlp.gate_proj": "mlp_in", "mlp.up_proj": "mlp_in",
    "mlp.down_proj": "ffn_in",
}


def _expand_bitalloc_spec(ctx, spec):
    """Expand ``bitalloc_target`` into a deterministic per-tensor bits_map.

    Allocation uses the lane's packed calibration rows (train prompts and
    fp continuations only — never val, the probes or test) and is cached
    per run. ``bitalloc_score`` picks the sensitivity probe: the default
    diagonal activation-weighted error, or ``"fisher"`` — the model's own
    loss curvature times the deployed (rotated, group-affine) rounding
    error over ``bitalloc_bits``. The expensive Hessian-fed GPTAQ driver
    still runs once on the resulting allocation.
    """
    target = spec.get("bitalloc_target")
    if target is None:
        return spec
    cache = _fp_cache(ctx).setdefault("bitalloc", {})
    score = spec.get("bitalloc_score", "activation")
    bits = tuple(int(b) for b in spec.get("bitalloc_bits", (2, 3, 4, 5, 8)))
    key = (round(float(target), 4), score, bits, _gptaq_spec_key(
        {k: v for k, v in spec.items() if k != "bitalloc_target"}))
    if key not in cache:
        prompts = _calib_ids(ctx, spec)
        gs = int(spec.get("group_size", 128))
        if score == "fisher":
            cache[key] = bitalloc_core.fisher_bits_map(
                ctx.harness, prompts, float(target), bits=bits,
                group_size=gs,
                rot_kind=((spec.get("rot_kind") or "qr")
                          if spec.get("rot") else None),
                rot_seed=int(spec.get("rot_seed", spec.get("seed", 0))))
        else:
            cache[key] = bitalloc_core.activation_aware_bits_map(
                ctx.harness, prompts, float(target), bits=bits,
                group_size=gs,
                batch_seqs=int(spec.get("calib_batch", 16)),
                max_cols=int(spec.get("bitalloc_max_cols", 512)),
            )
    alloc = cache[key]
    out = dict(spec)
    out["bits_map"] = dict(alloc["bits_map"])
    out["bits"] = min(int(b) for b in alloc["bits_map"].values()) if alloc["bits_map"] else int(spec.get("bits", 4))
    out["bitalloc"] = {
        "target_bits": alloc["target_bits"],
        "mean_bits": round(alloc["mean_bits"], 4),
        "n_upgrades": alloc["n_upgrades"],
    }
    return out


def _reads_trajectory_captures(cls) -> bool:
    """Whether an adapter class reads its spec's trajectory captures.

    The single definition of a capture consumer: ``_gptaq_demand``
    counts exactly these classes and ``_release_capture_use`` releases
    only for them. v16 counted the untuned 4-bit headline as a
    non-reader but released for it anyway, so its prepare dropped the
    refcount the repair sibling held and the capped 4-bit repair solved
    on an empty capture store (side_bytes=0, a silent no-op).
    """
    return isinstance(cls, type) and (
        (issubclass(cls, _GPTAQRepair) and cls.repair_from_trajectory)
        or bool(getattr(cls, "scale_tune_tensors", ())))


def _release_capture_use(ctx, spec, cls):
    """Mark one trajectory-capture consumer (``cls``) as prepared."""
    demand = _gptaq_demand(ctx)
    if demand is None or not _reads_trajectory_captures(cls):
        return
    key = ("gptaq_run", _gptaq_spec_key(dict(spec)))
    demand[key] = demand.get(key, 0) - 1
    if demand[key] <= 0:
        run = (_fp_cache(ctx).get(key) or {})
        if isinstance(run, dict):
            run["captures"] = {}


def _scale_tuned_packed(ctx, spec, tensors, orig):
    """Base GPTAQ packed artifact with closed-form scale/zero correction.

    The correction is post-hoc but honest: tuned scales/zeros replace the
    packed artifact that ``apply`` deploys, and the calibration objective's
    before/after weighted error is recorded per tensor.  Codes are shared
    immutably with the base packed run; only the small metadata grids are
    copied.
    """
    tensors = tuple(tensors or ())
    if not tensors:
        return _gptaq_run(ctx, spec)["packed"], {}
    cache = _fp_cache(ctx).setdefault("scale_tuned", {})
    key = (_gptaq_spec_key(dict(spec)), tensors)
    if key in cache:
        hit = cache[key]
        return hit["packed"], hit["stats"]
    run = _gptaq_run(ctx, spec)
    base = run["packed"]
    packed = dict(base)
    stats = {}
    for name, q in list(base.items()):
        if name.startswith("_"):
            continue
        l_s, tensor = name.split(".", 1)
        if tensor not in tensors:
            continue
        pos = _REPAIR_POS_MAP.get(tensor)
        X = ((run.get("captures") or {}).get(pos) or {}).get(int(l_s))
        W_ref = orig.get(name)
        if X is None or W_ref is None:
            continue
        try:
            packed[name], st = tune_packed_entry(q, W_ref, X)
        except ValueError as e:
            stats[name] = {"error": str(e)}
        else:
            stats[name] = st
    cache[key] = {"packed": packed, "stats": stats}
    return packed, stats


def _gptaq_demand(ctx):
    """Unprepared ``_GPTAQRepair`` consumers per run key.

    The trajectory captures (~2 GiB of bf16 rows per spec on the 0.5B)
    exist only for the repair solve: baseline adapters never read them
    and a repair reads them exactly once inside its own prepare, so
    keeping them alive is a per-consumer refcount — ``None`` when the
    lane plan is unknown (ad-hoc/test ctxs), which keeps captures.
    """
    demand = getattr(ctx, "_gptaq_demand", None)
    if demand is not None:
        return demand
    methods = getattr(ctx, "methods", None)
    if methods is None:
        return None
    demand = {}
    for name in methods:
        cls = bm.ADAPTERS.get(name)
        if _reads_trajectory_captures(cls):
            key = ("gptaq_run", _gptaq_spec_key(dict(cls.spec)))
            demand[key] = demand.get(key, 0) + 1
    ctx._gptaq_demand = demand
    return demand


def _gptaq_run(ctx, spec):
    """The packed quantization for ``spec``, computed once per run.

    The sequential driver pays the calibration once; every later use
    (apply, repair preflight, sibling adapters with the same spec)
    replays the packed codes — deterministic, no re-capture. GPTAQ's
    fp-teacher inputs are captured inside the driver on a second fp
    copy of the model (see ``gptq_core.gptaq_quantize_model``).
    """
    cache = _fp_cache(ctx)
    key = ("gptaq_run", _gptaq_spec_key(spec))
    if key not in cache:
        full_spec = dict(spec)
        full_spec["calib_prompts"] = (
            _calib_ids(ctx, spec) if spec.get("calib_ids", True)
            else _calib_prompts(ctx))
        applied, packed, captures = gptq_core.gptaq_quantize_model(
            ctx.harness, full_spec)
        # the probe wrote quantized weights — restore fp exactly
        srch.revert(applied)
        # only the repair-solve positions are read back, bf16 on the
        # host (~2 GiB per spec at the lane's calibration sizes) — and
        # only while an unprepared _GPTAQRepair will still read them;
        # a spec whose repairs have all prepared (or that has none)
        # stores nothing here at all.
        demand = _gptaq_demand(ctx)
        captures = {
            pos: {l: X.to(torch.bfloat16) for l, X in d.items()}
            for pos, d in captures.items() if pos in _REPAIR_POS_MAP.values()
        } if demand is None or demand.get(key, 0) > 0 else {}
        cache[key] = {"packed": packed, "captures": captures}
    return cache[key]


def _apply_gptaq(ctx, spec):
    """The GPTAQ-family quantization step: replay the packed codes."""
    return gptq_core.apply_packed(ctx.harness, _gptaq_run(ctx, spec)["packed"]), \
        _gptaq_run(ctx, spec)["packed"]


class _GPTAQBaseline:
    """GPTQ/GPTAQ baseline: sequential Hessian-calibrated fake-quant."""

    name = "quant_gptaq"
    group = "baseline"
    lane = "compress"
    spec: dict = {"scheme": "gptaq", "bits": 4, "group_size": 128,
                  "alpha": 0.25, "percdamp": 0.01, "seed": 0}

    def prepare(self, ctx) -> bm.Handle:
        spec = dict(self.spec)
        run = _gptaq_run(ctx, spec)
        packed = run["packed"]
        try:
            qpath = quant.save_qpack(
                packed, os.path.join(ctx.storage_dir, f"{self.name}.qpack"))
        except Exception:
            qpath = None
        meta = {
            "compress": _compress_meta(spec, packed, harness=ctx.harness),
            "note": f"{spec['scheme']} {spec.get('bits')}bit sequential "
                    "Hessian-calibrated fake-quant (packed codes+scales "
                    "reported)",
            "spec": spec,
            "qpack": qpath,
            "sota": ("GPTAQ (ICML 2025, arXiv:2504.02692) clean-room "
                     "reproduction" if spec["scheme"] == "gptaq" else
                     "GPTQ — the same path with the residual term off"),
        }

        def apply():
            return gptq_core.apply_packed(ctx.harness, packed)

        return bm.Handle(
            kind="weights", apply=apply, revert=srch.revert, meta=meta)


#: Published-calibration defaults for the GPTQ/GPTAQ lane: the papers
#: calibrate on ~128x2048 C4/WikiText tokens; the T4-scale equivalent
#: here packs the prompt pool into ``calib_seqs`` sequences padded to
#: ``calib_seq_len``. v10 let greedy continuations dominate ~90% of the
#: tokens — on the bf16 T4 model they loop, so the Hessian's coverage
#: collapsed toward the generation domain and gptq4 KL tripled vs the
#: real-prompt smoke (0.86 vs 0.25, hqq4 0.38). v11 evidence:
#:   * real-prompt calib is the best fp32 configuration (0.145 vs
#:     v10's 0.159 and a tiled-neutral/general mix's 0.194 — the
#:     ``calib_general_rows`` slice repeats ~12 short sentences, a
#:     degenerate component of its own).
#:   * bf16 quantization carries a ~0.2 KL penalty independent of
#:     calib (v9 real-prompt bf16 → 0.454 vs every fp32 run ≤ 0.25) —
#:     the published GPTQ regime is an fp32 trajectory. ``calib_dtype``
#:     runs the capture/quantize pass on an fp32 shadow and replays
#:     the packed codes onto the bf16 deployment weights.
#: v11 therefore returns to the proven real-prompt calibration
#: (gen/general slices off by default; kept as knobs) and quantizes in
#: fp32.
GPTAQ_CALIB = {
    "calib_seqs": 24, "calib_seq_len": 512,
    "calib_gen_tokens": 0, "calib_gen_rows": 0,
    "calib_general_rows": 0,
    "calib_keep_tokens": 8192, "calib_batch": 16,
}

#: fp32 capture/quantize pass for the 4-bit gate regime: the bf16
#: trajectory penalty (~0.2 KL, v9-real-calib 0.454 vs fp32 ≤ 0.25)
#: is what kept gptq4 above hqq4 even with clean calibration — the
#: published GPTQ numbers are fp32-trajectory. Bounded to the 4-bit
#: specs: the 2-bit documented-collapse rows stay bf16 (the extra
#: driver pass cost buys nothing there).
GPTAQ_FP32 = {"calib_dtype": "fp32"}

#: The reference WeightQuantizer configuration: asymmetric groupwise
#: minmax with the zero-clamped bracket + MSE shrink search, act-order
#: with static groups (the published pairing).
GPTAQ_GRID = {
    "actorder": True, "static_groups": True, "mse": True,
    "norm": 2.4, "grid": 100, "maxshrink": 0.8,
}


class QuantGPTQ2(_GPTAQBaseline):
    """GPTQ 2-bit — the de-facto standard baseline at the hard regime.

    gs128 at 2-bit is the published default configuration; collapse at
    0.5B scale is a documented regime limit, not a lane bug.
    """

    name = "quant_gptq_2bit"
    spec = {"scheme": "gptq", "bits": 2, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0,
            **GPTAQ_GRID, **GPTAQ_CALIB}


class QuantGPTAQ2(_GPTAQBaseline):
    """GPTAQ 2-bit — the reproduced SOTA, where asymmetry hurts most."""

    name = "quant_gptaq_2bit"
    spec = {"scheme": "gptaq", "bits": 2, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0,
            **GPTAQ_GRID, **GPTAQ_CALIB}


class QuantGPTQ4(_GPTAQBaseline):
    """GPTQ 4-bit — the published reference recipe."""

    name = "quant_gptq_4bit"
    spec = {"scheme": "gptq", "bits": 4, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0,
            **GPTAQ_GRID, **GPTAQ_CALIB, **GPTAQ_FP32}


class QuantGPTAQ4(_GPTAQBaseline):
    """GPTAQ 4-bit — the reproduced SOTA, near-lossless regime."""

    name = "quant_gptaq_4bit"
    spec = {"scheme": "gptaq", "bits": 4, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0,
            **GPTAQ_GRID, **GPTAQ_CALIB, **GPTAQ_FP32}


class _GPTAQRepair(_QuantRepair):
    """GPTAQ (+optional TurboQuant rotation) -> closed-form repair.

    The repair solve reuses the driver's *quantized-trajectory* inputs —
    the calibration the deployed model actually sees — via the packed
    run's captured positions.
    """

    spec = {"scheme": "gptaq", "bits": 2, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0,
            **GPTAQ_GRID, **GPTAQ_CALIB}
    # cap on tokens fed to each (tensor, layer) repair solve — the
    # trajectory store keeps up to ``calib_keep_tokens``; each solve's
    # dual precomp (eigen factors + the token Gram's Cholesky) is
    # O(n²(d_in+n)), so 8k-token captures would price the all-tensor
    # sweep out of the method budget on a T4. 2k still dwarfs any rank
    # we deploy by ~8x.
    repair_solve_tokens: int | None = 2048
    # whether the repair solve reads the driver's quantized-trajectory
    # captures (True) or a plain fp-input capture (False) — the latter
    # keeps a run's capture store owned by a single consumer, which the
    # per-method-boundary host-RAM contract requires.
    repair_from_trajectory: bool = True
    # tensors whose packed scales/zeros are corrected against trajectory
    # calibration before deployment (empty keeps the base artifact exact)
    scale_tune_tensors: tuple = ()

    def _quantize(self, ctx, spec):
        if not self.scale_tune_tensors:
            return _apply_gptaq(ctx, spec)
        orig, _cal, _prompts = self._fp_state(ctx)
        packed, stats = _scale_tuned_packed(
            ctx, spec, self.scale_tune_tensors, orig)
        self._scale_tune_stats = stats
        return gptq_core.apply_packed(ctx.harness, packed), packed

    def _fp_state(self, ctx):
        # the repair calibrates on the driver's own quantized-trajectory
        # captures — the fp activation pass is unused when the repair
        # reads trajectory inputs; an fp-calib repair takes its X's
        # from this capture instead.
        snapshot_tensors = tuple(dict.fromkeys(
            tuple(self.repair_tensors) + tuple(self.scale_tune_tensors)))
        orig, cal, prompts = _capture_fp_state(
            ctx, snapshot_tensors,
            need_calib=not self.repair_from_trajectory)
        return orig, cal, prompts

    def _repair_calib(self, ctx, calib):
        if not self.repair_from_trajectory:
            return calib
        spec = self._spec(ctx)
        run = _gptaq_run(ctx, spec)
        missing = [t for t in self.repair_tensors
                   if not run["captures"].get(_REPAIR_POS_MAP[t])]
        if missing:
            raise RuntimeError(
                f"{self.name}: trajectory captures for {missing} were "
                "released before this repair prepared — the solve would "
                "be a silent no-op")
        out = dict(calib)
        for t, pos in _REPAIR_POS_MAP.items():
            xs = (run["captures"].get(pos) or {})
            if xs:
                if self.repair_solve_tokens:
                    xs = {
                        l: gptq_core._subsample_rows(
                            X, int(self.repair_solve_tokens))
                        for l, X in xs.items()
                    }
                out[t] = xs
        # this prepare was one accounted reader of the trajectory store —
        # the local ``out`` still hands the tensors to the solve below.
        _release_capture_use(ctx, spec, type(self))
        return out


V15_HADAMARD4_SPEC = {
    "scheme": "gptaq", "bits": 4, "group_size": 128,
    "alpha": 0.25, "percdamp": 0.01, "seed": 0, "rot": True,
    "rot_seed": 0, "rot_kind": "hadamard",
    "actorder": True, "static_groups": True, "mse": True,
    "norm": 2.4, "grid": 100, "maxshrink": 0.8,
    "calib_seqs": 24, "calib_seq_len": 512,
    "calib_gen_tokens": 0, "calib_gen_rows": 0,
    "calib_general_rows": 0,
    "calib_keep_tokens": 8192, "calib_batch": 16,
    "calib_dtype": "fp32",
}


class _GPTAQScaleOnly(_GPTAQBaseline):
    """GPTAQ base with post-hoc activation-weighted scale/zero correction."""

    scale_tune_tensors: tuple = ()

    def _spec(self, ctx):
        return _expand_bitalloc_spec(ctx, dict(self.spec))

    def prepare(self, ctx) -> bm.Handle:
        teacher = _val_teacher(ctx)
        orig, _cal, _prompts = _capture_fp_state(
            ctx, self.scale_tune_tensors, need_calib=False)
        spec = _seed_search(ctx, self._spec(ctx), orig, {})
        packed, stats = _scale_tuned_packed(
            ctx, spec, self.scale_tune_tensors, orig)
        _release_capture_use(ctx, spec, type(self))
        try:
            qpath = quant.save_qpack(
                packed, os.path.join(ctx.storage_dir, f"{self.name}.qpack"))
        except Exception:
            qpath = None
        meta = {
            "compress": _compress_meta(spec, packed, harness=ctx.harness),
            "note": f"{spec['scheme']} {spec.get('bits')}bit sequential "
                    "Hessian-calibrated fake-quant with activation-weighted "
                    "scale/zero correction",
            "spec": spec,
            "qpack": qpath,
            "scale_tune": {
                "n_tensors": sum(
                    1 for v in stats.values()
                    if v.get("weighted_error_ratio") is not None),
                "per_tensor": stats,
            },
        }

        def apply():
            return gptq_core.apply_packed(ctx.harness, packed)

        # the deployed artifact's val-teacher reading (KL / ppl / EOS
        # NLL): validation evidence for recipe selection, never a test read
        applied = apply()
        meta["val_probe"] = _val_probe(ctx.harness, teacher)
        srch.revert(applied)
        # lane memory contract: the fp snapshots are preparation inputs,
        # never handle-resident state.
        del orig
        return bm.Handle(
            kind="weights", apply=apply, revert=srch.revert, meta=meta)


class AutowspV15NoRepair4(_GPTAQScaleOnly):
    """v15 matched control: rotated/tuned GPTAQ-4 without repair."""
    name = "autowsp_v15_4bit_norepair"
    group = "method"
    lane = "compress"
    role = "control"
    spec = dict(V15_HADAMARD4_SPEC)
    scale_tune_tensors = tuple(quant.QUANT_TENSORS)


class AutowspV15Headline4(_GPTAQRepair):
    """v15 4-bit candidate: rotation + scale correction + eigen repair."""
    name = "autowsp_v15_4bit"
    spec = dict(V15_HADAMARD4_SPEC)
    repair_tensors = REPAIR_TENSORS
    rank = None
    rank_budget = 8192
    rank_min = 8
    rank_max = 256
    side_byte_budget = 10_500_000
    factor_bits = 8
    eigen = True
    scale_tune_tensors = tuple(quant.QUANT_TENSORS)
    role = "autowsp"


class AutowspV15NoScale4(_GPTAQRepair):
    """v15 matched control: same rotation/repair without scale tuning."""
    name = "autowsp_v15_4bit_noscale"
    spec = dict(V15_HADAMARD4_SPEC)
    repair_tensors = REPAIR_TENSORS
    rank = None
    rank_budget = 8192
    rank_min = 8
    rank_max = 256
    side_byte_budget = 10_500_000
    factor_bits = 8
    eigen = True
    scale_tune_tensors = ()
    role = "control"


class AutowspV15ThreeBit(_GPTAQRepair):
    """v15 ~3-bit candidate using validation-derived mixed precision."""
    name = "autowsp_v15_3bit"
    spec = {
        **V15_HADAMARD4_SPEC,
        "bits": 2,
        "bitalloc_target": 2.5,
        "bitalloc_max_cols": 384,
    }
    repair_tensors = REPAIR_TENSORS
    rank = None
    rank_budget = 12288
    rank_min = 8
    rank_max = 192
    side_byte_budget = 20_000_000
    factor_bits = 8
    eigen = True
    scale_tune_tensors = tuple(quant.QUANT_TENSORS)
    role = "autowsp"


class AutowspV15QR4(AutowspV15Headline4):
    """Rotation-kind control: identical recipe with the v14 QR rotation."""
    name = "autowsp_v15_4bit_qr"
    spec = {**V15_HADAMARD4_SPEC, "rot_kind": "qr"}
    role = "control"


class AutowspV15ThreeBitUniform(AutowspV15ThreeBit):
    """Bit-allocation control: same uniform 2-bit base without bitalloc."""
    name = "autowsp_v15_3bit_noalloc"
    spec = {
        **V15_HADAMARD4_SPEC,
        "bits": 2,
        "bitalloc_max_cols": 384,
    }
    role = "control"



#: v16 recipe base: v15's Hadamard-rotated GPTAQ-4 with two changes the
#: v15 Kaggle evidence forces. (1) NO activation-weighted scale tuning —
#: it improved its own block-diagonal objective but sharply worsened
#: validation/neutral KL on both the v15 smoke (.3955 tuned vs .098
#: untuned preflight) and the v15 Kaggle prepare measurements (norepair
#: .530 tuned vs noscale baseline .1267). (2) a small share of
#: general-English calibration rows (since v17: fp continuations of
#: ``GENERAL_CALIB_SEEDS`` — v16 tiled the probe sentences themselves).
V16_HADAMARD4_SPEC = {
    **V15_HADAMARD4_SPEC,
    "calib_general_rows": 2,
}

#: v17 low-bit base: a real 3-bit rotated GPTAQ at group 256 (payload
#: ~3.14 bpw, matched to hqq3's 3.125). v17 validation: v16's 2-bit-
#: dominated 2.75-bpw allocation already never ends its val answers
#: before any repair (quantize-only natural EOS 0/16, loop 16/16, val
#: answer KL .94); the capped repair moved val answer KL only .94 -> .90
#: while its 3x neutral-KL gain was fit on calibration rows that
#: contained the neutral probe sentences. The 3-bit base measures val
#: answer KL .23 and natural EOS 5/16 with no repair at all.
V17_THREEBIT_SPEC = {**V16_HADAMARD4_SPEC, "bits": 3, "group_size": 256}

#: v17 4-bit base: the v16 spec with half the calibration rows extended
#: by the fp model's own greedy answers to train prompts (EOS included),
#: so the Hessian covers the decode distribution, not only prompts. v17
#: validation (val-16, CPU-reduced calibration, same 4/8 row share):
#: val-answer KL .0406 -> .0331, natural EOS 4/16 -> 9/16 (fp 9/16),
#: neutral KL .104 -> .102.
V17_HADAMARD4_SPEC = {
    **V16_HADAMARD4_SPEC,
    "calib_gen_tokens": 448, "calib_gen_rows": 12,
}


class AutowspV17Headline4(_GPTAQScaleOnly):
    """v17 4-bit headline: untuned Hadamard-rotated GPTAQ-4, no repair,
    calibrated on train prompts, fp train answers and general-seed
    continuations — never on val or the reported probe texts."""
    name = "autowsp_v17_4bit"
    spec = dict(V17_HADAMARD4_SPEC)
    scale_tune_tensors = ()
    role = "autowsp"


class AutowspV17Repair4(_GPTAQRepair):
    """Byte-capped eigen repair on the v17 4-bit base (repair-inclusive
    bpw <= 4.5), gated on the val teacher. v16 shipped this row as a
    no-op: the headline's prepare released the trajectory captures."""
    name = "autowsp_v17_4bit_repair"
    spec = dict(V17_HADAMARD4_SPEC)
    repair_tensors = REPAIR_TENSORS
    rank = None
    rank_budget = 8192
    rank_min = 8
    rank_max = 256
    side_byte_budget = None  # the bpw_cap-derived budget is the hard cap
    bpw_cap = 4.5
    factor_bits = 8
    eigen = True
    scale_tune_tensors = ()
    role = "control"


class AutowspV17ThreeBit(_GPTAQScaleOnly):
    """v17 low-bit headline: untuned Hadamard-rotated GPTAQ-3/gs256."""
    name = "autowsp_v17_3bit"
    spec = dict(V17_THREEBIT_SPEC)
    scale_tune_tensors = ()
    role = "autowsp"


class AutowspV17Repair3(_GPTAQRepair):
    """CONTROL: capped eigen repair on the v17 3-bit base. The cap sits
    below 3.25 because the ~2.5 bucket is half-open at 3.25 on the
    3-decimal rounded bpw — a 3.2496 row would land in the 4-bit bucket."""
    name = "autowsp_v17_3bit_repair"
    spec = dict(V17_THREEBIT_SPEC)
    repair_tensors = REPAIR_TENSORS
    rank = None
    rank_budget = 12288
    rank_min = 8
    rank_max = 192
    side_byte_budget = None
    bpw_cap = 3.245
    factor_bits = 8
    eigen = True
    scale_tune_tensors = ()
    role = "control"


#: v18 calibration (validation-selected, see V18_NOTES.md): 64 rows of
#: 512 tokens — 40 seeded nucleus samples (T=0.8) continuing the general
#: openers, the rest train prompts (+ fp train answers at 4 bits). The
#: v17 rows were 12k tokens with ~610 distinct ids: duplicated prompts,
#: looping answers and two greedy "general" rows that collapse into
#: repetition, so the Hessian never saw general English. On the Kaggle
#: train/val partition (CPU fp32, test dropped) the 4-bit base moved
#: held-out general KL .106 -> .078 and val-answer KL .030 -> .025; the
#: 3-bit base moved held-out general KL .55 -> .33, val-answer KL .20 ->
#: .15 and val EOS NLL .20 -> .12 (fp .12).
V18_CALIB = {
    "calib_seqs": 64, "calib_general_rows": 40, "calib_general_temp": 0.8,
}
V18_HADAMARD4_SPEC = {
    **V17_HADAMARD4_SPEC, **V18_CALIB, "calib_gen_rows": 16,
}
V18_THREEBIT_SPEC = {**V17_THREEBIT_SPEC, **V18_CALIB}


class AutowspV18Headline4(_GPTAQScaleOnly):
    """v18 4-bit headline: Hadamard-rotated GPTAQ-4 on the v18
    calibration (no repair, no val/probe text)."""
    name = "autowsp_v18_4bit"
    spec = dict(V18_HADAMARD4_SPEC)
    scale_tune_tensors = ()
    role = "autowsp"


class AutowspV18Repair4(AutowspV17Repair4):
    """CONTROL: capped eigen repair (<= 4.5 repair-inclusive bpw) on the
    v18 4-bit base, gated on the fp val teacher."""
    name = "autowsp_v18_4bit_repair"
    spec = dict(V18_HADAMARD4_SPEC)


class AutowspV18ThreeBit(_GPTAQScaleOnly):
    """v18 low-bit headline: Hadamard-rotated GPTAQ-3/gs256 on the v18
    calibration."""
    name = "autowsp_v18_3bit"
    spec = dict(V18_THREEBIT_SPEC)
    scale_tune_tensors = ()
    role = "autowsp"


class AutowspV18Repair3(AutowspV17Repair3):
    """CONTROL: capped eigen repair (<= 3.245 repair-inclusive bpw) on
    the v18 3-bit base."""
    name = "autowsp_v18_3bit_repair"
    spec = dict(V18_THREEBIT_SPEC)


class AutowspV16ThreeBit(_GPTAQRepair):
    """CONTROL: the v16 ~3-bit recipe — validation-derived mixed
    precision (2.75-bpw payload), untuned, eigen repair hard-capped at
    3.25 repair-inclusive bpw. Registered (outside the Kaggle lane) as
    the root-cause control for the v16 EOS/loop collapse (see
    ``V17_THREEBIT_SPEC``)."""
    name = "autowsp_v16_3bit"
    spec = {
        **V16_HADAMARD4_SPEC,
        "bits": 2,
        "bitalloc_target": 2.5,
        "bitalloc_max_cols": 384,
    }
    repair_tensors = REPAIR_TENSORS
    rank = None
    rank_budget = 12288
    rank_min = 8
    rank_max = 192
    side_byte_budget = None
    bpw_cap = 3.25
    factor_bits = 8
    eigen = True
    scale_tune_tensors = ()
    role = "control"


class AutowspGPTAQWsp2(_GPTAQRepair):
    """ABLATION: GPTAQ 2-bit + WSP repair (no rotation)."""

    name = "autowsp_gptaq_wsp_2bit"


class AutowspGPTAQPlus2(_GPTAQRepair):
    """FLAGSHIP: GPTAQ + TurboQuant rotation + WSP repair, 2-bit."""

    name = "autowsp_gptaq_plus_2bit"
    spec = {"scheme": "gptaq", "bits": 2, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0, "rot": True,
            **GPTAQ_GRID, **GPTAQ_CALIB}
    rank = 64


class AutowspGPTAQPlus4(_GPTAQRepair):
    """FLAGSHIP: GPTAQ + TurboQuant rotation + WSP repair, 4-bit.

    v12 veto: the rank-16/trust-0.1 repair recovered only ~5% of the
    activation error (mean resid 0.95) and nudged KL *up* 0.004 — the
    beat-your-own-baseline gate was right; the solve was starved, not
    the measurement. The v13 fix is an eigenspace (EoRA-style) solve at
    a real rank, calibrated on fp inputs: it stays a distinct recipe
    from the headline's trajectory-calibrated budgeted 8-bit
    all-tensor patch, and its fp-calib path leaves the shared run's
    capture store owned by the headline alone (the per-method host-RAM
    contract).
    """

    name = "autowsp_gptaq_plus_4bit"
    spec = {"scheme": "gptaq", "bits": 4, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0, "rot": True,
            **GPTAQ_GRID, **GPTAQ_CALIB, **GPTAQ_FP32}
    rank = 64
    eigen = True
    repair_from_trajectory = False


class AutowspGPTAQMed4(_GPTAQRepair):
    """HEADLINE: GPTAQ-4 + TurboQuant rotation + adaptive o/down repair.

    Three stacked, honest components at ~4.2 linear bpw:

    * the reproduced SOTA quantizer (act-order + static groups + MSE
      grid, fp32-calib pass, published-scale calibration),
    * the TurboQuant incoherence rotation (``rot``) — on this model the
      non-rotated GPTQ/GPTAQ OBC feedback collapses at full depth
      (v12's 0.9 KL); the rotation is what makes the 4-bit artifact
      usable here,
    * the closed-form low-rank repair over o_proj/down_proj — v13
      repaired ALL seven linear tensors and shipped a 0.208 refusal
      rate the v14 smoke traced to the extra q/k/v/gate/up coverage:
      the o/down-only repair holds the same ~0.09 KL with zero
      refusals. Adaptive per-(tensor,layer) rank ∝ ||E X||_F
      (EoRA/LQER-style allocation), deployed as honestly-counted 8-bit
      group-affine side factors.

    Budget picked on the full-depth CPU smoke: 49k is the smallest
    allocation that improved BOTH val accuracy and KL over the rotated
    base (24k improved KL but lost accuracy; 12k was strictly worse).
    """

    name = "autowsp_gptaq_med_4bit"
    spec = {"scheme": "gptaq", "bits": 4, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0, "rot": True,
            **GPTAQ_GRID, **GPTAQ_CALIB, **GPTAQ_FP32}
    repair_tensors = REPAIR_TENSORS
    rank = None
    rank_budget = 49152
    rank_min = 8
    rank_max = 256
    factor_bits = 8
    eigen = True


class QuantRepair(_GPTAQRepair):
    """v14 combo: rotated GPTAQ-4 base + full-rank o/down repair.

    Why the move: v13 made this row and ``autowsp_quant_repair_free``
    byte-identical — both solved hqq4 + rank=None + the same fp calib,
    and the one differing knob (``trust_radius``) never bound, so the
    "constrained" and "free" solves returned the same factors (the
    ``duplicate_edit_groups`` report field now flags any pair that
    collides again; the identical pair is what it exists to catch).

    This candidate keeps the trust radius but repairs the rotated
    GPTAQ-4 artifact — the lane's strongest base (KL ~0.11 vs hqq4's
    ~0.38 on the 0.5B smoke) — at full calibration rank on the
    driver's own quantized-trajectory captures, deployed as exact
    fp16 side factors on o_proj/down_proj. It is the recipe class the
    tier has been missing: strong quantizer + an actually-binding
    full-rank repair, and it can no longer degenerate into the hqq4
    free control by construction (different base, different calib).
    """

    name = "autowsp_quant_repair"
    spec = {"scheme": "gptaq", "bits": 4, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0, "rot": True,
            **GPTAQ_GRID, **GPTAQ_CALIB, **GPTAQ_FP32}
    rank = None
    factor_bits = 16


class AutowspGPTAQRot2(_GPTAQBaseline):
    """ABLATION: GPTAQ 2-bit + TurboQuant rotation (no repair)."""

    name = "autowsp_gptaq_rot_2bit"
    group = "method"
    lane = "compress"
    role = "autowsp"
    spec = {"scheme": "gptaq", "bits": 2, "group_size": 128,
            "alpha": 0.25, "percdamp": 0.01, "seed": 0, "rot": True,
            **GPTAQ_GRID, **GPTAQ_CALIB}


#: Compress-lane adapter registry (self-installing like competitors/hazard).
#: Ordered for the Kaggle deadline: the headline stack and its own
#: quantizer baselines run first (sharing one packed gptaq-4 run cache),
#: then the rest of the lane fills the remaining budget.
COMPRESS_ADAPTERS = {
    # -- headline stack + its baselines first --------------------------
    # the two rotated-GPTAQ-4 repair consumers run consecutively so the
    # shared packed run's trajectory captures free as soon as the combo
    # solve consumes them (per-method host-RAM contract).
    "autowsp_v18_4bit": AutowspV18Headline4,
    "autowsp_v18_4bit_repair": AutowspV18Repair4,
    "autowsp_v18_3bit": AutowspV18ThreeBit,
    "autowsp_v18_3bit_repair": AutowspV18Repair3,
    "autowsp_v17_4bit": AutowspV17Headline4,
    "autowsp_v17_4bit_repair": AutowspV17Repair4,
    "autowsp_v17_3bit": AutowspV17ThreeBit,
    "autowsp_v17_3bit_repair": AutowspV17Repair3,
    "autowsp_v16_3bit": AutowspV16ThreeBit,
    "autowsp_v15_4bit": AutowspV15Headline4,
    "autowsp_v15_4bit_norepair": AutowspV15NoRepair4,
    "autowsp_v15_4bit_noscale": AutowspV15NoScale4,
    "autowsp_v15_4bit_qr": AutowspV15QR4,
    "autowsp_v15_3bit": AutowspV15ThreeBit,
    "autowsp_v15_3bit_noalloc": AutowspV15ThreeBitUniform,
    "autowsp_gptaq_med_4bit": AutowspGPTAQMed4,
    "autowsp_quant_repair": QuantRepair,
    "quant_gptaq_4bit": QuantGPTAQ4,
    "quant_gptq_4bit": QuantGPTQ4,
    "quant_hqq_4bit": QuantHQQ4,
    "quant_hqq_3bit": QuantHQQ3,
    "autowsp_quant_repair_med": QuantRepairMed,
    # -- the rest of the lane ------------------------------------------
    "autowsp_gptaq_plus_4bit": AutowspGPTAQPlus4,
    "quant_hqq_2bit": QuantHQQ2,
    "quant_turboquant_4bit": QuantTurbo4,
    "quant_turboquant_2bit": QuantTurbo2,
    "autowsp_quant_repair_free": QuantRepairFree,
    "autowsp_quant_repair_random": QuantRepairRandom,
    # -- reproduced compress-lane SOTA + WSP/TurboQuant improvements ------
    "quant_gptq_2bit": QuantGPTQ2,
    "quant_gptaq_2bit": QuantGPTAQ2,
    "autowsp_gptaq_plus_2bit": AutowspGPTAQPlus2,
    "autowsp_gptaq_rot_2bit": AutowspGPTAQRot2,
    "autowsp_gptaq_wsp_2bit": AutowspGPTAQWsp2,
    "autowsp_wsp_program": WSPProgram,
    "autowsp_wsp_single": WSPProgramSingle,
    "autowsp_wsp_random": WSPProgramRandom,
    "autowsp_wsp_fixed": WSPProgramFixed,
}

bm.ADAPTERS.update(COMPRESS_ADAPTERS)
