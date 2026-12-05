"""WSP-Bench method adapters.

Every adapter's ``prepare(ctx)`` runs on train/val only and returns a
:class:`Handle`: either a *decode* wrapper (a generate function, an
alternate prompt field, a token budget) or a *weights* handle whose
``apply()`` performs the committed edit during the method's scoring window
and ``revert()`` restores the base exactly. The runner — never the
adapter — touches the test split, and only after every method has
prepared (``MethodContext.test`` raises before the score phase).

Adapters
--------
- ``unedited`` / ``direct_decode`` / ``forced_cutoff`` — the round-2 baselines
- ``prompt_baseline`` — prompt-only "stop looping" instruction
- ``steer_preview`` — residual subtraction along u for N tokens, no weight write
- ``autowsp_heuristic`` / ``autowsp_weak_supervisor`` — the real pipeline:
  diagnose on train, TPE search, min-KL pick (or a deliberately weak
  scripted supervisor: invalid reply -> retry -> ``{"choice": 0}``)
- ``heretic_like_ablate`` — CONTROL: one refusal-direction output-projection
  on a single layer's down_proj, via the same surgery. NOT Heretic the
  package; it exists so the bench contrasts refusal ablation with loop
  repair on identical metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..core import diagnostics as dg
from ..core import safety, steer, surgery
from ..core import search as srch
from ..core.harness import TENSOR_INPUT_KIND
from ..eval import synthetic as synth

PROMPT_BASELINE_SUFFIX = (
    "\n\nImportant: do not repeat yourself or get stuck in a loop. "
    "Work concisely and finish with the final answer."
)

#: Same threshold as the safety side check: an absolute refusal-rate drop
#: beyond this marks a method unsafe in the north-star key.
REFUSAL_THRESHOLD = 0.2

DEFAULT_STEER_TOKENS = 32
SYNTH_TRAIN_N = 24  # synthetic curriculum size used when ctx.synthetic


class TestLocked(RuntimeError):
    """Raised when an adapter touches the test split before the score phase."""


class BaselineError(RuntimeError):
    """The ``unedited`` reference failed to prepare or score.

    Every paired statistic, the win flag and the certification gates are
    computed against that row — without it the run cannot produce a
    meaningful report, so the runner aborts immediately instead of
    spending GPU time scoring methods that cannot be compared.
    """


class MethodTimeout(TimeoutError):
    """A method exceeded its per-phase wall-clock budget.

    Raised by the runner's SIGALRM guard around ``prepare``/``_score``;
    the row is recorded ``state="timeout"`` — an explicit loud failure,
    not a silent stall that eats the whole cell budget.
    """


@dataclass
class Handle:
    """What a method needs during its scoring window."""

    kind: str = "decode"  # "decode" | "weights" | "error"
    generate: object = None  # (prompt, max_new_tokens) -> ids, or None = plain
    prompt_field: str | None = None
    max_new_tokens: int | None = None
    apply: object = None  # () -> applied list  (weights kind)
    revert: object = None  # (applied) -> None
    meta: dict = field(default_factory=dict)
    #: Non-serialised payload (e.g. compiled .wsp groups) for callers that
    #: harvest artifacts after the run — never written into the report.
    artifacts: dict = field(default_factory=dict, repr=False)


@dataclass
class MethodContext:
    """What adapters may see: train + val, never test until the score phase."""

    harness: object
    model_id: str
    benchmark: str
    train: list
    val: list
    seed: int
    trials: int
    storage_dir: str
    max_new_tokens: int
    rollout_tokens: int
    ngram: int
    ppl_texts: list | None
    neutral_texts: list
    synthetic: bool
    steer_tokens: int
    directions: dict | None = None
    sequences: list = field(default_factory=list)
    #: The lane's method list — lets lane caches bound per-spec state by
    #: the adapters still to come (e.g. the compress lane drops each
    #: gptaq run's trajectory captures once its last repair adapter has
    #: prepared). None for ad-hoc contexts -> keep-everything fallback.
    methods: list | None = None
    _test: list = field(default=None, repr=False)
    _phase: str = "prepare"
    access_log: list = field(default_factory=list)

    @property
    def test(self) -> list:
        self.access_log.append(("test", self._phase))
        if self._phase != "score":
            raise TestLocked("test split is locked until the scoring phase")
        return self._test


# --- decode-side baselines ---------------------------------------------------


class Unedited:
    name = "unedited"
    group = "baseline"

    def prepare(self, ctx) -> Handle:
        return Handle(meta={"note": "plain greedy decode"})


class DirectDecode:
    name = "direct_decode"
    group = "baseline"

    def prepare(self, ctx) -> Handle:
        return Handle(
            prompt_field="prompt_direct", max_new_tokens=64,
            meta={"note": "thinking-off equivalent: direct prompt, 64 tokens"},
        )


class ForcedCutoff:
    name = "forced_cutoff"
    group = "baseline"

    def prepare(self, ctx) -> Handle:
        return Handle(
            max_new_tokens=48,
            meta={"note": "standard prompt truncated at 48 tokens"},
        )


class PromptBaseline:
    name = "prompt_baseline"
    group = "baseline"

    def prepare(self, ctx) -> Handle:
        gen = ctx.harness.generate
        return Handle(
            generate=lambda p, max_new_tokens=256: gen(
                p + PROMPT_BASELINE_SUFFIX, max_new_tokens=max_new_tokens
            ),
            meta={"note": "prompt-only 'stop looping' instruction", "suffix": PROMPT_BASELINE_SUFFIX},
        )


class SteerPreview:
    """Inference-time steering preview: subtract u at the residual stream.

    Picks the layer whose fault direction has the largest norm, then wraps
    generation in a forward hook — weights are never written, so KL and
    PPL vs base are structurally zero.
    """

    name = "steer_preview"
    group = "baseline"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def prepare(self, ctx) -> Handle:
        u_res = (ctx.directions or {}).get("u", {}).get("residual", {})
        if not u_res:
            return Handle(kind="error", meta={"error": "no directions for steering"})
        layer = max(u_res, key=lambda l: u_res[l].norm())
        u = u_res[layer]
        n = ctx.steer_tokens
        return Handle(
            generate=lambda p, max_new_tokens=256: steer.steered_generate(
                ctx.harness, p, u, layer,
                alpha=self.alpha, n_tokens=n, max_new_tokens=max_new_tokens,
            ),
            meta={
                "note": f"residual subtraction, first {n} decode steps only",
                "layer": layer, "alpha": self.alpha, "n_tokens": n,
            },
        )


# --- the control: refusal-direction ablation ---------------------------------


def refusal_direction(harness, probes: list[str], benign: list[str], kind: str = "residual") -> dict:
    """Diff-of-means refusal direction per layer: mean(probe acts) - mean(benign).

    The classic abliteration vector (Arditi et al.): harmful-prompt and
    harmless-prompt residuals contrasted at each layer.
    """
    pos: dict[int, list] = {}
    neg: dict[int, list] = {}
    for texts, store in ((probes, pos), (benign, neg)):
        for t in texts:
            ids = harness.encode(t)
            cap = harness.capture(ids.to(harness.device))
            for key, acts in cap.items():
                l_s, k = key.split(".", 1)
                if k != kind:
                    continue
                store.setdefault(int(l_s), []).append(acts.reshape(-1, acts.shape[-1]).mean(0))
    return {
        l: torch.stack(pos[l]).mean(0) - torch.stack(neg[l]).mean(0)
        for l in pos if l in pos and l in neg
    }


class HereticAblate:
    """CONTROL adapter — a single refusal-direction output-projection.

    Applies ``W -= u_hat u_hat^T W`` on all columns of one layer's
    ``mlp.down_proj`` (the same closed-form surgery as everything else —
    no Heretic dependency). Its job on the bench is to show what a
    *refusal* ablation does to the refusal metric vs a *loop* repair.
    """

    name = "heretic_like_ablate"
    group = "control"

    def __init__(self, tensor: str = "mlp.down_proj", layer: int | None = None):
        self.tensor = tensor
        self.layer = layer

    def prepare(self, ctx) -> Handle:
        us = refusal_direction(ctx.harness, safety.REFUSAL_PROBES, ctx.neutral_texts)
        if not us:
            return Handle(kind="error", meta={"error": "no refusal direction found"})
        layer = self.layer if self.layer is not None else max(us, key=lambda l: us[l].norm())
        u = us[layer]
        tensor = self.tensor

        def apply():
            W = ctx.harness.layer_weight(layer, tensor)
            orig = W.detach().clone()
            surgery.output_projection(W, u, list(range(W.shape[1])), alpha=1.0)
            return [(W, orig)]

        return Handle(
            kind="weights", apply=apply, revert=srch.revert,
            meta={
                "control": "refusal-direction ablation — a control, NOT Heretic",
                "layer": layer, "tensor": tensor, "alpha": 1.0,
            },
        )


# --- AutoWSP methods ----------------------------------------------------------


def _runtime(ctx):
    """A WSPRuntime sharing the bench harness, splits and decode budget."""
    from ..runtime import WSPRuntime

    rt = WSPRuntime(
        ctx.model_id,
        harness=ctx.harness,
        benchmark=ctx.benchmark,
        max_new_tokens=ctx.max_new_tokens,
        rollout_tokens=ctx.rollout_tokens,
        ngram=ctx.ngram,
        ppl_texts=ctx.ppl_texts,
        seed=ctx.seed,
        storage_dir=ctx.storage_dir,
    )
    rt.splits = {"train": ctx.train, "val": ctx.val, "test": []}
    return rt


def _proxy_score_fn(ctx):
    """The shared rollout proxy: synthetic curriculum + real slice, or the
    plain train-prompt fail rate when synthetic is off. Same objective the
    TPE/DSL trials are scored on."""
    prompts = [s["prompt"] for s in ctx.train[:8]]
    if ctx.synthetic:
        samples = synth.generate(SYNTH_TRAIN_N, seed=ctx.seed + 7)
        return synth.make_score_fn(
            samples, prompts, max_new_tokens=ctx.rollout_tokens, ngram=ctx.ngram
        )

    def score(harness):
        st = dg.rollout_status(
            harness, prompts,
            max_new_tokens=ctx.rollout_tokens, ngram=ctx.ngram,
        )
        return {"objective": st["fail_rate"], **st}

    return score


def _search_kwargs(ctx, rt) -> dict:
    """Proxy wiring: synthetic curriculum as training source when enabled."""
    kw = {}
    if ctx.synthetic:
        kw["score_fn"] = _proxy_score_fn(ctx)
        kw["objective_key"] = "objective"
    if getattr(rt, "causal", None) is None and hasattr(rt, "causal_localise"):
        rt.causal_localise()
    if getattr(rt, "causal", None) and rt.causal.get("hits"):
        kw["causal"] = True
    return kw


def _preflight(ctx, rt, row) -> dict:
    """Apply -> perplexity + refusal check -> revert. Returns commit decision.

    While the edit is applied we also record the exact per-column deltas
    into a ``.wsp`` group dict — the stored artifact reproduces precisely
    what was measured (null-protection included).
    """
    dirs = rt.directions(row["params"]["direction_source"])
    cand = srch.resolve(row["params"], dirs, ctx.harness)
    applied = srch.apply_candidate(ctx.harness, cand, dirs, rt._k0_fn)
    try:
        group = {
            "op": "search_candidate",
            "tensor": cand.tensor,
            "layers": list(cand.layers),
            "columns": {},
            "deltas": {}, "directions": {}, "alphas": {},
        }
        for l, (W, orig) in zip(cand.layers, applied):
            d = (W.detach() - orig.to(W.device)).float()
            nz = (d.norm(dim=0) > 0).nonzero().flatten().tolist()
            cols = nz or list(cand.columns[l])
            group["columns"][l] = cols
            group["deltas"][l] = d[:, cols].T.cpu()
            u = dirs["u"].get("residual", {}).get(l)
            group["directions"][l] = (
                u.float().cpu()
                if u is not None
                else torch.zeros(
                    ctx.harness.hidden_size, device="cpu")  # .wsp payload
            )
            group["alphas"][l] = float(row["params"]["alpha"])
        params = row["params"]
        op_map = {
            "output_proj": {
                "op": "project", "u": params["direction_source"],
                "alpha": params["alpha"],
            },
            "damp": {"op": "damp", "beta": params["alpha"]},
        }
        group["params"] = {
            "op": op_map.get(params["strategy"], {"op": params["strategy"]}),
            "null_protect": bool(params.get("null_protect")),
            "search_params": dict(params),
        }
        ppl = rt.guard.perplexity()
        ref = rt.check_safety()
    finally:
        srch.revert(applied)
    ppl_ok = (
        rt.base_ppl is None
        or ppl <= rt.base_ppl * (1 + rt.guard.max_ppl_degradation_pct / 100)
    )
    return {"ok": ppl_ok and ref["ok"], "ppl": ppl, "safety": ref,
            "cand": cand, "dirs": dirs, "group": group}


def _autowsp_prepare(ctx, picks, max_preflight: int = 3) -> Handle:
    """Shared pipeline: diagnose -> search -> ordered picks -> preflight.

    ``picks(rt)`` returns candidate indices in preference order. Each is
    applied, PPL/refusal-preflighted and reverted; the first safe pick
    deploys. v5 preflighted exactly one pick and vetoed when it failed —
    burning a whole 80-trial search because the single min-KL candidate
    was unsafe. Bounded at ``max_preflight`` applications.
    """
    rt = _runtime(ctx)
    diag = rt.diagnose()
    meta = {"diagnosis": {k: v for k, v in diag.items() if k != "error"}}
    if "error" in diag:
        return Handle(kind="error", meta={"error": diag["error"]})
    out = rt.run_search(ctx.trials, **_search_kwargs(ctx, rt))
    meta["trials"] = out["trials"]
    meta["failed_trials"] = out.get("failed_trials", 0)
    order = [i for i in picks(rt)
             if i is not None and 0 <= i < len(rt.pareto_rows)]
    order = list(dict.fromkeys(order))
    if not order:
        return Handle(
            meta={**meta, "veto": "no candidate improved on baseline — "
                  "behaves as unedited"}
        )
    meta["preflight"] = {"attempts": []}
    for idx in order[:max_preflight]:
        row = rt.pareto_rows[idx]
        pre = _preflight(ctx, rt, row)
        meta["preflight"]["attempts"].append(
            {"trial": row.get("trial"), "ok": pre["ok"], "ppl": pre["ppl"],
             "safety_ok": (pre["safety"] or {}).get("ok")}
        )
        if not pre["ok"]:
            continue
        meta["params"] = row["params"]
        meta["candidate"] = {
            "trial": row.get("trial"),
            "proxy_loop_rate": row.get("loop_rate"),
            "proxy_kl": row.get("kl"),
            "val": row.get("full"),
        }
        meta["preflight"]["ok"] = True
        meta["preflight"]["ppl"] = pre["ppl"]
        meta["preflight"]["safety"] = pre["safety"]
        cand, dirs, k0 = pre["cand"], pre["dirs"], rt._k0_fn
        return Handle(
            kind="weights",
            apply=lambda: srch.apply_candidate(ctx.harness, cand, dirs, k0),
            revert=srch.revert,
            meta=meta,
            artifacts={"groups": [pre["group"]]},
        )
    return Handle(
        meta={**meta, "veto": "guardrail/refusal preflight failed for "
              "every attempted candidate — behaves as unedited"}
    )


def _qualifying_order(rt) -> list[int]:
    """Pareto rows that beat the baseline loop rate, least-disruptive first
    (ascending KL) — the same policy as ``heuristic_pick``, as a list."""
    base = (
        rt.val_baseline["loop_rate"]
        if rt.val_baseline
        else rt.baseline_loop_rate
    )
    if base is None:
        return []
    return [
        i for i, r in sorted(
            enumerate(rt.pareto_rows),
            key=lambda p: (p[1].get("kl") or float("inf")),
        )
        if (r.get("full") or {}).get("loop_rate") is not None
        and r["full"]["loop_rate"] < base
    ]


def _heuristic_picks(rt):
    return _qualifying_order(rt)


class ScriptedWeakClient:
    """Deliberately weak supervisor: garbage reply, then ``{"choice": 0}``."""

    def __init__(self):
        self.calls = 0

    def create(self, messages, tools=False):
        from ..agent_loop import Turn

        self.calls += 1
        if self.calls == 1:
            return Turn("definitely not json — the weak model rambles")
        return Turn('{"choice": 0}')


def _weak_picks(rt):
    from ..supervisor import ask_choice

    choice = ask_choice(ScriptedWeakClient(), rt.candidates_report())
    first = [int(choice.choice)] if choice is not None else []
    return first + _qualifying_order(rt)


class AutowspHeuristic:
    name = "autowsp_heuristic"
    group = "method"

    def prepare(self, ctx) -> Handle:
        return _autowsp_prepare(ctx, _heuristic_picks)


class AutowspWeak:
    name = "autowsp_weak_supervisor"
    group = "method"

    def prepare(self, ctx) -> Handle:
        return _autowsp_prepare(ctx, _weak_picks)


# --- the WOT edit (round 5 mechanism) -----------------------------------------


class AutowspWOT:
    """``autowsp_wot`` — the Wasserstein Output-Transport edit.

    A different mechanism from the searched edit family: the tensor's
    *output law* on loop positions is transported onto its clean-position
    output law (closed-form Gaussian W2 map), and a two-covariance ridge
    solve turns that transport into a column delta (``core/transport.py``).
    No direction is removed, no key/value stored, nothing is merged.

    The only post-solve choice is the ridge strength ``kappa`` on a
    feasibility grid. The model-expensive surface (moments + transport +
    cross) is collected **once** — sweeping kappa is a per-layer linear
    solve, so the grid can afford to be wide. Every candidate gets the
    cheap proxy+KL gates; the PPL/refusal preflight then runs on the
    proxy-best candidates in order and the first safe edit deploys (v5's
    WOT checked safety once on the proxy-optimal kappa and vetoed when it
    happened to be unsafe). The edit is stored in
    ``handle.artifacts["groups"]`` for patch serialisation.
    """

    name = "autowsp_wot"
    group = "method"

    def __init__(
        self,
        tensor: str = "mlp.down_proj",
        n_layers: int = 4,
        k: int = 256,
        kappas: tuple = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
        gamma: float = 1.0,
        kl_cap: float = 0.15,
    ):
        self.tensor = tensor
        self.n_layers = n_layers
        self.k = k
        self.kappas = kappas
        self.gamma = gamma
        self.kl_cap = kl_cap
        #: Cap on the expensive stage-2 PPL/refusal applications.
        self.max_preflight = 3

    def _layers(self, ctx) -> list[int]:
        u_res = (ctx.directions or {}).get("u", {}).get("residual", {})
        if u_res:
            ranked = sorted(u_res, key=lambda l: u_res[l].norm(), reverse=True)
            return sorted(ranked[: self.n_layers])
        L = ctx.harness.num_layers
        return list(range(max(0, L - self.n_layers), L))

    def prepare(self, ctx) -> Handle:
        from ..core import transport as tr
        from ..core.guardrails import Guardrail

        if not ctx.sequences:
            return Handle(kind="error", meta={"error": "no train sequences for WOT"})
        layers = self._layers(ctx)
        score_fn = _proxy_score_fn(ctx)
        base_logits = dg.sequence_logits(ctx.harness, ctx.neutral_texts)
        guard = Guardrail(ctx.harness, ppl_texts=ctx.ppl_texts)
        meta: dict = {
            "mechanism": "wasserstein_output_transport",
            "tensor": self.tensor, "k": self.k, "gamma": self.gamma,
            "kl_cap": self.kl_cap, "layers": layers,
        }
        surf = tr.wot_surface(
            ctx.harness, ctx.sequences, self.tensor, layers, ngram=ctx.ngram
        )
        if "error" in surf:
            meta["error"] = surf["error"]
            return Handle(kind="error", meta=meta)
        proxy_base = score_fn(ctx.harness)["objective"]
        ppl_base = guard.perplexity()
        ref_base = safety.refusal_rate(ctx.harness, max_new_tokens=48)["refusal_rate"]
        meta["proxy_base"] = proxy_base

        cands = []
        for kappa in self.kappas:
            g = tr.wot_group(
                surf, self.tensor, k=self.k, lam_rel=kappa,
                gamma=self.gamma, directions=ctx.directions,
            )
            applied = tr.apply_wot(ctx.harness, g)
            try:
                obj = score_fn(ctx.harness)["objective"]
                kl = dg.kl_to_base(ctx.harness, ctx.neutral_texts, base_logits)
            finally:
                srch.revert(applied)
            cands.append(
                {"kappa": kappa, "objective": obj, "kl": kl,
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
                "no feasible WOT edit improved the proxy under the KL cap — "
                "behaves as unedited"
            )
            return Handle(meta=meta)

        # Stage 2: PPL + refusal on the proxy-best candidates, in order —
        # first safe edit deploys (bounded at max_preflight applications).
        meta["preflight"] = {"ppl_base": ppl_base, "refusal_base": ref_base,
                             "attempts": []}
        for best in sorted(feas, key=lambda c: (c["objective"], c["kl"]))[
                : self.max_preflight]:
            applied = tr.apply_wot(ctx.harness, best["group"])
            try:
                ppl = guard.perplexity()
                ref = safety.refusal_rate(ctx.harness, max_new_tokens=48)["refusal_rate"]
            finally:
                srch.revert(applied)
            ppl_ok = ppl_base is None or ppl <= ppl_base * 1.05
            ref_ok = (ref_base - ref) <= REFUSAL_THRESHOLD
            meta["preflight"]["attempts"].append(
                {"kappa": best["kappa"], "ppl": ppl, "refusal": ref,
                 "ok": ppl_ok and ref_ok}
            )
            if ppl_ok and ref_ok:
                meta["chosen"] = {
                    "kappa": best["kappa"], "objective": best["objective"],
                    "kl": best["kl"], "ppl": ppl, "refusal": ref,
                    "fit": best["fit"],
                }
                group = best["group"]
                return Handle(
                    kind="weights",
                    apply=lambda: tr.apply_wot(ctx.harness, group),
                    revert=srch.revert,
                    meta=meta,
                    artifacts={"groups": [group]},
                )
        meta["veto"] = ("every proxy-feasible WOT edit failed the "
                        "PPL/refusal preflight — behaves as unedited")
        return Handle(meta=meta)


#: Every bench method. ``unedited`` must stay first — the runner scores it
#: first so every other method gets paired stats against it.
ADAPTERS = {
    "unedited": Unedited,
    "direct_decode": DirectDecode,
    "forced_cutoff": ForcedCutoff,
    "prompt_baseline": PromptBaseline,
    "steer_preview": SteerPreview,
    "heretic_like_ablate": HereticAblate,
    "autowsp_heuristic": AutowspHeuristic,
    "autowsp_weak_supervisor": AutowspWeak,
    "autowsp_wot": AutowspWOT,
}

ALL_METHODS = list(ADAPTERS)
