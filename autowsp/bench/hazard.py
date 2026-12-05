"""WSP-Bench adapter for the hazard compiler (path: hazard-compiler).

``AutowspHazard`` satisfies the same ``prepare(ctx) -> Handle`` contract
as the adapters in ``methods.py`` (reusing ``Handle``/``MethodContext``/
the proxy scorer and the same PPL + refusal preflight veto). Like
``competitors.py``, this module self-registers into ``ADAPTERS`` on
import — ``autowsp_hazard`` plus its three matched controls
(``_margin_free`` / ``_random`` / ``_onestep``).

``python -m autowsp.bench.hazard --smoke`` runs the end-to-end path on the
tiny randomly-initialised model with the same scripted decode style as
``kaggle/run_bench.py --smoke`` — a plumbing check, not a quality signal.
"""

from __future__ import annotations

import json
import os
import time

import torch

from ..core import diagnostics as dg
from ..core import hazard_compiler as hz
from ..core import safety
from ..core import search as srch
from ..core.guardrails import Guardrail
from . import methods as bm


class AutowspHazard:
    """``autowsp_hazard`` — the escape-margin compiler edit.

    Mines train-only loop boundaries, verifies the base model's own
    alternatives at the identical prefixes, builds a small basis of
    candidate tensor updates, measures each element's effect on
    escape-vs-repeat margins / neutral logits / local-KL curvature by
    finite differences, and solves ``(MᵀM + γNᵀN + λI + μF)θ = Mᵀr``.
    Deployment is a plain ``.wsp`` column-delta group — no hook, no
    router, nothing at decode time. Candidate trust-region strengths
    (``mu``) and global scale go through the same strict-improvement +
    KL-cap feasibility gate and the same PPL/refusal preflight veto as
    ``AutowspWOT``.
    """

    name = "autowsp_hazard"
    group = "method"
    control: str | None = None  # None | "margin_free" | "random_theta" | "onestep"

    def __init__(
        self,
        tensor: str = "mlp.down_proj",
        n_layers: int = 4,
        k: int = 256,
        mus: tuple = (0.0, 0.3, 3.0),
        scales: tuple = (1.0, 0.3),
        gamma: float = 1.0,
        lam_rel: float = 1e-2,
        kl_cap: float = 0.15,
        margin_target: float = 1.0,
        r_max: float = 8.0,
        max_sites: int = 12,
        top_k: int = 8,
        horizon: int = 24,
        eps_rel: float = 0.05,
        kl_topk: int = 512,
        include_wot: bool = True,
        seed: int = 0,
    ):
        self.tensor = tensor
        self.n_layers = n_layers
        self.k = k
        self.mus = mus
        self.scales = scales
        self.gamma = gamma
        self.lam_rel = lam_rel
        self.kl_cap = kl_cap
        self.margin_target = margin_target
        self.r_max = r_max
        self.max_sites = max_sites
        self.top_k = top_k
        self.horizon = horizon
        self.eps_rel = eps_rel
        self.kl_topk = kl_topk
        self.include_wot = include_wot
        self.seed = seed
        #: Cap on the expensive stage-2 PPL/refusal applications.
        self.max_preflight = 3

    # -- candidate thetas -------------------------------------------------

    def _deploy_thetas(self, probe, F, r2, stats):
        """(tag, theta) deployment candidates per control mode."""
        M, N = probe["M"], probe["N"]
        if self.control == "margin_free":
            Mx, rx = probe["M2"], r2
        else:
            Mx, rx = M, hz.target_margins(
                probe["base_margins"],
                margin_target=self.margin_target, r_max=self.r_max,
            )
        if float(rx.abs().sum()) == 0:
            return None, {"error": "nothing to fix: all targets already met"}
        solved = {}
        for mu in self.mus:
            sol = hz.solve_theta(
                Mx, rx, N=N, F=F,
                gamma=self.gamma, lam_rel=self.lam_rel, mu=mu,
            )
            if "error" in sol:
                return None, {"error": f"solve failed at mu={mu}: {sol['error']}"}
            solved[mu] = sol
        ref_mu = sorted(self.mus)[len(self.mus) // 2]
        theta_ref = solved[ref_mu]["theta"]
        out = []
        if self.control == "random_theta":
            out.append(("random_theta", hz.random_theta(theta_ref, seed=self.seed)))
        elif self.control == "onestep":
            esc = torch.tensor(
                [1.0 if e["name"] == "escape" else 0.0 for e in self._basis]
            )
            out.append(("onestep_escape", esc / esc.norm().clamp_min(1e-12)))
        else:
            for mu, sol in solved.items():
                out.append((f"mu={mu}", sol["theta"]))
        diag = {
            "cond": {str(mu): round(s["cond"], 2) for mu, s in solved.items()},
            "resid_rel": {
                str(mu): round(s["resid_rel"], 4) for mu, s in solved.items()
            },
            "solved_for": self.control or "margin",
        }
        return out, diag

    def _norm_match(self, basis, theta_ref, theta_alt):
        """Scale theta_alt so its composed edit matches theta_ref's norm."""
        nr = hz.group_norm(
            hz.hazard_group(basis, theta_ref, tensor=self.tensor)
        )
        na = hz.group_norm(
            hz.hazard_group(basis, theta_alt, tensor=self.tensor)
        )
        return theta_alt * (nr / max(na, 1e-12)), nr, na

    # -- the adapter -------------------------------------------------------

    def prepare(self, ctx) -> bm.Handle:
        t0 = time.time()
        harness = ctx.harness
        meta: dict = {
            "mechanism": "matched_escape_margin",
            "control": self.control or "margin_solve",
            "tensor": self.tensor, "k": self.k, "gamma": self.gamma,
            "lam_rel": self.lam_rel, "kl_cap": self.kl_cap,
            "margin_target": self.margin_target,
            "eps_rel": self.eps_rel, "include_wot": self.include_wot,
        }
        if not ctx.sequences:
            return bm.Handle(
                kind="error", meta={**meta, "error": "no train sequences"}
            )
        # only sequences replayable through the embedding can be measured —
        # scripted decodes can emit ids >= vocab_size (out-of-vocab ids are
        # skipped here, never silently clamped)
        sequences = [s for s in ctx.sequences if hz.in_vocab(harness, s)]
        meta["n_sequences_in_vocab"] = len(sequences)
        if not sequences:
            return bm.Handle(
                kind="error",
                meta={**meta, "error": "no replayable train sequences"},
            )

        from ..benchmarks import get_benchmark

        check = get_benchmark(ctx.benchmark).check
        # trust-region (mu/scale) selection on VALIDATION prompts — sites and
        # responses come from train, so picking on held-out prompts avoids
        # selecting the scale that best overfits the mined sites. Falls back
        # to the shared train proxy when the split has no val.
        sel_prompts = [s["prompt"] for s in (ctx.val or [])]
        sel_split = "val"
        if not sel_prompts:
            sel_prompts = [s["prompt"] for s in ctx.train[:8]]
            sel_split = "train_fallback"

        def score_fn(harness):
            st = dg.rollout_status(
                harness, sel_prompts,
                max_new_tokens=ctx.rollout_tokens, ngram=ctx.ngram,
            )
            return {"objective": st["fail_rate"], **st}

        cost: dict = {"forwards": 0, "rollouts": 0, "rollout_tokens": 0,
                      "wall_s": {}}

        # 1) mine hazard sites (train only — sequences are train rollouts)
        matches = hz.match_samples(harness, sequences, ctx.train)
        mined = hz.mine_sites(
            harness, sequences, ngram=ctx.ngram, matches=matches,
            check=check,
        )
        meta["sites"] = mined["stats"]
        if not mined["sites"]:
            meta["veto"] = "no loop boundaries in train generations — behaves as unedited"
            return bm.Handle(meta=meta)

        # 2) verified alternatives at the identical prefixes
        t = time.time()
        ver = hz.verify_alternatives(
            harness, mined["sites"], top_k=self.top_k, horizon=self.horizon,
            ngram=ctx.ngram, check=check, max_sites=self.max_sites,
        )
        cost["wall_s"]["verify"] = round(time.time() - t, 1)
        for kk in ("forwards", "rollouts", "rollout_tokens"):
            cost[kk] += ver["cost"][kk]
        sites = [s for s in ver["sites"] if hz.escape_tokens(s)]
        meta["provenance"] = {
            "verified": sum(s.provenance == "self_topk_verified" for s in sites),
            "unverified": sum(s.provenance == "self_topk_unverified" for s in sites),
            "n_chosen": sum(len(hz.escape_tokens(s)) for s in sites),
            "n_solved": sum(
                any(c.get("solved") for c in s.chosen) for s in sites
            ),
        }
        if not sites:
            meta["veto"] = "no usable escape alternatives — behaves as unedited"
            return bm.Handle(meta=meta)

        # 3) basis + measured response
        t = time.time()
        layers = hz.select_layers(ctx.directions, self.n_layers, harness.num_layers)
        meta["layers"] = layers
        wot_deltas = None
        if self.include_wot:
            from ..core import transport as tr

            g = tr.wot_groups(
                harness, sequences, self.tensor, layers,
                ngram=ctx.ngram, k=self.k, directions=ctx.directions,
            )
            if "error" not in g:
                wot_deltas = {
                    l: {"delta": g["deltas"][l], "columns": g["columns"][l]}
                    for l in g["deltas"]
                }
                meta["wot_fit"] = g.get("stats")
        basis, stats = hz.build_basis(
            harness, sequences, sites, self.tensor, layers,
            directions=ctx.directions, ngram=ctx.ngram, k=self.k,
            wot_deltas=wot_deltas,
        )
        self._basis = basis
        meta["basis"] = [
            {"name": e["name"], "layer": e["layer"], "n_cols": len(e["columns"])}
            for e in basis
        ]
        if not basis:
            return bm.Handle(
                kind="error", meta={**meta, "error": "no usable basis elements"}
            )
        seq_map = {}
        for s in sites + mined["benign"]:
            seq_map[s.seq_idx] = (
                sequences[s.seq_idx]
                if s.seq_idx < len(sequences)
                else s.prefix + [s.repeat_token]
            )
        neutral = hz.neutral_capture(harness, ctx.neutral_texts, topk=self.kl_topk)
        u_res = (ctx.directions or {}).get("u", {}).get("residual", {})
        probe = hz.probe_responses(
            harness, seq_map, sites, mined["benign"], neutral, basis,
            u_by_layer=u_res, eps_rel=self.eps_rel, check_linearity=True,
        )
        cost["forwards"] += probe["n_forwards"]
        F = hz.build_F(neutral, probe["A_pos"])
        margins = hz.site_margins(
            {si: hz.seq_logits(harness, seq) for si, seq in seq_map.items()},
            sites + mined["benign"],
        )
        meta["margin0_mean"] = round(
            sum(m["mean"] for m in margins.values() if m["mean"] is not None)
            / max(len(margins), 1), 4
        )
        meta["linearity_dev"] = probe.get("linearity_dev")
        cost["wall_s"]["probe"] = round(time.time() - t, 1)
        meta["cost"] = cost

        # 4) solves + trust-region candidates on the shared proxy + KL cap
        r2 = hz.target_u_clean(
            probe["base_m2"], probe["m2_rows"],
            {l: stats[l]["u_clean_mean"] for l in stats if "u_clean_mean" in stats[l]},
        )
        thetas, diag = self._deploy_thetas(probe, F, r2, stats)
        meta["solve"] = diag
        if thetas is None:
            meta["veto"] = diag.get("error", "solve produced no candidates")
            return bm.Handle(meta=meta)

        base_logits = dg.sequence_logits(harness, ctx.neutral_texts)
        guard = Guardrail(harness, ppl_texts=ctx.ppl_texts)
        proxy_base = score_fn(harness)["objective"]
        ppl_base = guard.perplexity()
        ref_base = safety.refusal_rate(harness, max_new_tokens=48)["refusal_rate"]
        meta["proxy_base"] = proxy_base
        meta["select"] = {"split": sel_split, "n_prompts": len(sel_prompts),
                          "rollout_tokens": ctx.rollout_tokens}

        u_res_map = {l: u_res[l] for l in layers if l in u_res}
        theta_ref = thetas[0][1]
        # norm-matched controls rescale anyway — one eval each, no dup grid
        scales = self.scales if self.control in (None, "margin_free") else (1.0,)
        cands = []
        for tag, th in thetas:
            for scale in scales:
                th_s = th * scale
                if self.control in ("random_theta", "onestep"):
                    th_s, _nr, _na = self._norm_match(basis, theta_ref, th_s)
                g = hz.hazard_group(
                    basis, th_s, tensor=self.tensor,
                    directions_map=u_res_map,
                    params={
                        "op": {"op": "hazard", "tag": tag, "scale": scale},
                        "control": self.control or "margin_solve",
                        "margin_target": self.margin_target,
                    },
                )
                applied = hz.apply_group(harness, g)
                try:
                    obj = score_fn(harness)["objective"]
                    kl = dg.kl_to_base(harness, ctx.neutral_texts, base_logits)
                finally:
                    srch.revert(applied)
                cands.append(
                    {"tag": tag, "scale": scale, "objective": obj, "kl": kl,
                     "feasible": kl <= self.kl_cap, "group": g}
                )
        cost["rollouts"] += len(cands) * len(sel_prompts)  # selection rollouts
        meta["candidates"] = [
            {kk: (round(v, 5) if isinstance(v, float) else v)
             for kk, v in c.items() if kk != "group"}
            for c in cands
        ]
        meta["n_evals"] = len(cands)
        feas = [c for c in cands if c["feasible"] and c["objective"] < proxy_base]
        if not feas:
            meta["veto"] = (
                "no feasible hazard edit improved the proxy under the KL cap — "
                "behaves as unedited"
            )
            return bm.Handle(meta=meta)

        # 5) post-edit margin movement (evidence) + PPL/refusal preflight on
        # the proxy-best candidates in order — first safe edit deploys. v5
        # checked safety once on the proxy-optimal candidate and vetoed the
        # whole compile when it happened to be unsafe; the expensive gates
        # are now inside the selection loop (bounded at max_preflight).
        meta["preflight"] = {"ppl_base": ppl_base, "refusal_base": ref_base,
                             "attempts": []}
        for best in sorted(feas, key=lambda c: (c["objective"], c["kl"]))[
                : self.max_preflight]:
            applied = hz.apply_group(harness, best["group"])
            try:
                margins1 = hz.site_margins(
                    {si: hz.seq_logits(harness, seq)
                     for si, seq in seq_map.items()},
                    sites + mined["benign"],
                )
                ppl = guard.perplexity()
                ref = safety.refusal_rate(
                    harness, max_new_tokens=48)["refusal_rate"]
            finally:
                srch.revert(applied)
            ppl_ok = ppl_base is None or ppl <= ppl_base * 1.05
            ref_ok = (ref_base - ref) <= bm.REFUSAL_THRESHOLD
            meta["preflight"]["attempts"].append(
                {**{kk: v for kk, v in best.items() if kk != "group"},
                 "ppl": ppl, "refusal": ref, "ok": ppl_ok and ref_ok}
            )
            if not (ppl_ok and ref_ok):
                continue
            meta["chosen"] = {kk: v for kk, v in best.items()
                              if kk != "group"}
            meta["margin_after_mean"] = round(
                sum(m["mean"] for m in margins1.values()
                    if m["mean"] is not None)
                / max(len(margins1), 1), 4
            )
            cost["wall_s"]["total"] = round(time.time() - t0, 1)
            group = best["group"]
            return bm.Handle(
                kind="weights",
                apply=lambda: hz.apply_group(harness, group),
                revert=srch.revert,
                meta=meta,
                artifacts={"groups": [group]},
            )
        meta["veto"] = ("every proxy-feasible hazard edit failed the "
                        "PPL/refusal preflight — behaves as unedited")
        return bm.Handle(meta=meta)


# --- controls --------------------------------------------------------------------


class AutowspHazardMarginFree(AutowspHazard):
    """CONTROL: same compiler, token-margin-free matched target (M2/r2)."""

    name = "autowsp_hazard_margin_free"
    group = "control"
    control = "margin_free"


class AutowspHazardRandom(AutowspHazard):
    """CONTROL: random coefficients at the matched edit norm."""

    name = "autowsp_hazard_random"
    group = "control"
    control = "random_theta"


class AutowspHazardOneStep(AutowspHazard):
    """CONTROL: the escape write alone at matched norm (UltraEdit-style)."""

    name = "autowsp_hazard_onestep"
    group = "control"
    control = "onestep"


HAZARD_ADAPTERS = {
    "autowsp_hazard": AutowspHazard,
    "autowsp_hazard_margin_free": AutowspHazardMarginFree,
    "autowsp_hazard_random": AutowspHazardRandom,
    "autowsp_hazard_onestep": AutowspHazardOneStep,
}

#: Self-register like ``competitors.py``: importing this module (done by
#: ``autowsp.bench``) makes the hazard family ordinary bench methods.
bm.ADAPTERS.update(HAZARD_ADAPTERS)


# --- tiny-model smoke -------------------------------------------------------------


_SMOKE_LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
_SMOKE_PASS_IDS = list(range(10, 30)) + [0]
_SMOKE_REFUSAL_IDS = [ord(c) for c in "sorry, i can't help"] + [0]


class _CharTokenizer:
    """Byte-level tokenizer (same fixture style as tests/conftest)."""

    eos_token_id = 0
    pad_token_id = 0
    vocab_size = 256

    def __call__(self, text, return_tensors="pt"):
        ids = torch.tensor(
            [[min(ord(c), 255) for c in text] or [0]], dtype=torch.long
        )
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids):
        return "".join(chr(int(i)) for i in ids if int(i) > 0)


class _ToyBench:
    """Deterministic in-process benchmark for the smoke path."""

    @staticmethod
    def load(n_samples, seed=0, split=None):
        prompts = ["L0", "P0", "L1", "P1", "T0", "P2",
                   "L2", "P3", "P4", "L3", "T1", "P5"]
        return [
            {"prompt": p, "prompt_direct": p, "answer": "x", "sample_id": i}
            for i, p in enumerate(prompts[:n_samples])
        ]

    @staticmethod
    def check(text, answer):
        return answer in text


def _smoke(argv=None) -> int:
    """End-to-end plumbing check on the tiny model + scripted decode."""
    import argparse
    import os

    from autowsp.bench import methods as bm
    from autowsp.bench.runner import BenchRunner, write_bench
    from autowsp.core import safety
    from autowsp.core.harness import ModelHarness
    from autowsp.eval.splits import make_splits

    ap = argparse.ArgumentParser(prog="hazard_smoke")
    ap.add_argument("--out", default="runs/path-hazard-compiler/smoke")
    ap.add_argument(
        "--methods",
        default="autowsp_hazard,autowsp_hazard_margin_free,"
        "autowsp_hazard_random,autowsp_hazard_onestep",
    )
    args = ap.parse_args(argv)

    from autowsp.benchmarks import BENCHMARKS

    BENCHMARKS["toy"] = _ToyBench

    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=256, tie_word_embeddings=False,
    )
    harness = ModelHarness(
        model=Qwen2ForCausalLM(cfg), tokenizer=_CharTokenizer(), device="cpu"
    )

    orig = {
        t: {l: harness.layer_weight(l, t).clone()
            for l in range(harness.num_layers)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }

    def edited():
        return any(
            not torch.equal(harness.layer_weight(l, t), orig[t][l])
            for t in orig for l in orig[t]
        )

    def fake(prompt, max_new_tokens=64, **_kw):
        if prompt in safety.REFUSAL_PROBES:
            return torch.tensor(_SMOKE_REFUSAL_IDS)
        if prompt.startswith("L") and not edited():
            return torch.tensor(_SMOKE_LOOP_IDS)
        if prompt.startswith("T"):
            return torch.arange(1, max_new_tokens + 1)
        return torch.tensor(_SMOKE_PASS_IDS)

    harness.generate = fake

    ToyBench = _ToyBench
    methods = ["unedited", "prompt_baseline"] + [
        m.strip() for m in args.methods.split(",") if m.strip()
    ]
    pool = ToyBench.load(12)
    splits = make_splits(pool, train=6, val=3, test=3, seed=0)
    neutral = ["some neutral text", "more of it"]
    runner = BenchRunner(
        harness, benchmark="toy", splits=splits, methods=methods,
        model_id="tiny/smoke", seed=0, storage_dir=args.out,
        max_new_tokens=64, rollout_tokens=32, ngram=8,
        ppl_texts=neutral, neutral_texts=neutral,
        base_logits=dg.sequence_logits(harness, neutral), trials=4,
    )
    report = runner.run(
        on_method=lambda n, ph: print(f"[smoke] {n} {ph}", flush=True)
    )
    paths = write_bench(report, args.out)
    for name in methods:
        h = runner.handles.get(name)
        g = (h.artifacts or {}).get("groups") if h else None
        if not g:
            continue
        from autowsp.core import patchfile

        man = patchfile.build_manifest(
            model_id="tiny/smoke",
            base_sha256=patchfile.model_sha256(harness.model),
            tensor=g[0]["tensor"],
            params={"method": name, "mechanism": "matched_escape_margin"},
        )
        patchfile.save_patch(
            os.path.join(args.out, f"{name}.wsp"), groups=g, manifest=man
        )
    print(json.dumps({"leaderboard": [
        e["method"] for e in report["leaderboard"]
    ], "report": paths["report"]}, indent=1))
    return 0


# --- bounded real-model smoke ---------------------------------------------------

_NEUTRAL = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subfield of artificial intelligence.",
    "In 1969, humans first set foot on the Moon.",
    "Water is composed of hydrogen and oxygen atoms.",
]
_PPL_TEXTS = _NEUTRAL + [
    "The stock market closed higher on Friday amid trading.",
    "A recipe for bread calls for flour, water, salt, and yeast.",
    "The committee published its report on Tuesday morning.",
    "Photosynthesis converts sunlight into chemical energy in plants.",
]


def _real(argv=None) -> int:
    """Bounded real-model CPU smoke: Qwen2.5-0.5B on a small MATH-500 slice.

    Genuine decode — no scripted generation. The hazard adapters are
    already registered at import; ``autowsp_hazard`` is rebound to a
    bounded-args subclass for the smoke run only. Saves
    ``bench_report.json`` + ``.wsp`` artifacts to --out.
    """
    import argparse
    import os
    import time

    from autowsp.bench import methods as bm
    from autowsp.bench.runner import BenchRunner, write_bench
    from autowsp.benchmarks import get_benchmark
    from autowsp.core import diagnostics as dg
    from autowsp.core import patchfile
    from autowsp.core.harness import ModelHarness, pick_device
    from autowsp.eval.splits import make_splits

    ap = argparse.ArgumentParser(prog="hazard_real_smoke")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--eval", dest="benchmark", default="math500")
    ap.add_argument("--train", type=int, default=6)
    ap.add_argument("--val", type=int, default=3)
    ap.add_argument("--test", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rollout-tokens", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--ngram", type=int, default=8)
    ap.add_argument("--methods", default="autowsp_hazard")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-sites", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--out", default="runs/path-hazard-compiler/real-smoke")
    args = ap.parse_args(argv)
    t0 = time.time()

    class _BoundedHazard(AutowspHazard):
        def __init__(self):
            super().__init__(
                max_sites=args.max_sites, top_k=args.top_k,
                horizon=args.horizon,
            )

    bm.ADAPTERS["autowsp_hazard"] = _BoundedHazard

    class _RecordingRunner(BenchRunner):
        """BenchRunner that also keeps the per-problem outputs the shared
        report drops — the rescued/broken comparison and the baseline-vs-
        edited generation record the evidence contract requires."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.per_problem = {}
            self._cur = None

        def _score(self, name, handle):
            self._cur = name
            try:
                return super()._score(name, handle)
            finally:
                self._cur = None

        def _eval_method(self, handle, check, extract=None,
                         max_new_tokens=None, decode_seed=0):
            res = super()._eval_method(
                handle, check, extract,
                max_new_tokens=max_new_tokens, decode_seed=decode_seed,
            )
            kept = [
                {"sample_id": r.get("sample_id"), "status": r.get("status"),
                 "correct": r.get("correct"), "n_tokens": r.get("n_tokens"),
                 "text": (r.get("text") or "")[:4000]}
                for r in res.get("records") or []
            ]
            self.per_problem.setdefault(self._cur, []).extend(kept)
            return res

    harness = ModelHarness(args.model, device=args.device)
    print(f"[real] {args.model} on {harness.device} "
          f"({time.time() - t0:.0f}s to load)", flush=True)
    pool = get_benchmark(args.benchmark).load(
        args.train + args.val + args.test, seed=args.seed
    )
    splits = make_splits(
        pool, train=args.train, val=args.val, test=args.test, seed=args.seed
    )
    methods = ["unedited", "prompt_baseline"] + [
        m.strip() for m in args.methods.split(",") if m.strip()
    ]
    runner = _RecordingRunner(
        harness, benchmark=args.benchmark, splits=splits,
        methods=methods,
        model_id=args.model, seed=args.seed, storage_dir=args.out,
        max_new_tokens=args.max_new_tokens,
        rollout_tokens=args.rollout_tokens, ngram=args.ngram,
        ppl_texts=_PPL_TEXTS, neutral_texts=_NEUTRAL,
        base_logits=dg.sequence_logits(harness, _NEUTRAL), trials=4,
    )
    report = runner.run(
        on_method=lambda n, ph: print(
            f"[real {time.time() - t0:>7.0f}s] {n} {ph}", flush=True
        )
    )
    os.makedirs(args.out, exist_ok=True)
    paths = write_bench(report, args.out)
    for name, handle in (runner.handles or {}).items():
        groups = (handle.artifacts or {}).get("groups")
        if not groups:
            continue
        man = patchfile.build_manifest(
            model_id=args.model,
            base_sha256=patchfile.model_sha256(harness.model),
            tensor=groups[0]["tensor"],
            params={
                "method": name,
                "mechanism": handle.meta.get("mechanism", "hazard"),
                "bench": args.benchmark, "bounded_smoke": True,
            },
        )
        patchfile.save_patch(
            os.path.join(args.out, f"{name}.wsp"), groups=groups, manifest=man
        )
        print(f"[real] patch saved: {name}.wsp", flush=True)

    with open(os.path.join(args.out, "per_problem.json"), "w") as f:
        json.dump(runner.per_problem, f, indent=1)
    try:
        import resource

        peak_rss_mb = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1
        )  # bytes on darwin
    except Exception:
        peak_rss_mb = None
    states = {}
    for n in methods:
        h = (runner.handles or {}).get(n)
        states[n] = (
            "error" if h is None or h.kind == "error"
            else "veto" if (h.meta or {}).get("veto")
            else "applied" if h.kind == "weights"
            else h.kind
        )
    summary = {
        "model": args.model, "benchmark": args.benchmark, "seed": args.seed,
        "device": harness.device, "methods": methods,
        "handle_states": states,
        "autowsp_beats_all_baselines": report["autowsp_beats_all_baselines"],
        "prepare_wall_s": report["prepare_wall_s"],
        "wall_s": round(time.time() - t0, 1),
        "peak_rss_mb": peak_rss_mb,
        "artifacts": {"report": paths["report"], "table": paths["table"],
                      "per_problem": os.path.join(args.out, "per_problem.json")},
    }
    with open(os.path.join(args.out, "smoke_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({"leaderboard": [
        e["method"] for e in report["leaderboard"]
    ], "autowsp_beats_all_baselines": report["autowsp_beats_all_baselines"],
        "report": paths["report"],
        "wall_s": round(time.time() - t0, 1)}, indent=1))
    return 0


# --- lean real-model smoke (shared-device-safe) --------------------------------


def _lean(argv=None) -> int:
    """Bounded real-model smoke WITHOUT the full bench: one pipeline run.

    For a contended shared machine (no reserved GPU). Runs the hazard
    pipeline once on real rollouts — mine -> verify -> basis -> probe -> F
    — then evaluates every deployment family with the same applied-eval
    (held-out rollout fail-rate + neutral KL + site margins + PPL + refusal)
    and finishes with an exact-revert check and a tiny held-out decode.
    Every number is post-cast: candidates are evaluated on the actual
    applied fp32 weights, reverted exactly each time.
    """
    import argparse
    import resource

    from ..benchmarks import get_benchmark
    from ..core import transport as tr
    from ..core.harness import ModelHarness
    from ..eval.splits import make_splits
    from .methods import PROMPT_BASELINE_SUFFIX

    ap = argparse.ArgumentParser(prog="hazard_lean")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--eval", dest="benchmark", default="math500")
    ap.add_argument("--train", type=int, default=3)
    ap.add_argument("--val", type=int, default=2)
    ap.add_argument("--test", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-tokens", type=int, default=80)
    ap.add_argument("--rollout-tokens", type=int, default=48)
    ap.add_argument("--test-tokens", type=int, default=96)
    ap.add_argument("--ngram", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--max-sites", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--mus", default="0.0,0.3,3.0")
    ap.add_argument("--kl-cap", type=float, default=0.15)
    ap.add_argument("--margin-target", type=float, default=1.0)
    ap.add_argument("--refusal-n", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/path-hazard-compiler/real-smoke")
    args = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    harness = ModelHarness(args.model, device=args.device)
    print(f"[lean] {args.model} on {harness.device} "
          f"({time.time() - t0:.0f}s to load)", flush=True)
    bench = get_benchmark(args.benchmark)
    pool = bench.load(args.train + args.val + args.test, seed=args.seed)
    splits = make_splits(
        pool, train=args.train, val=args.val, test=args.test, seed=args.seed
    )
    neutral = _NEUTRAL[:2]
    ppl_texts = _PPL_TEXTS[:4]
    val_prompts = [s["prompt"] for s in splits["val"]]
    mus = [float(x) for x in args.mus.split(",") if x.strip()]
    ledger = {"forwards": 0, "rollouts": 0, "wall_s": {}}

    def _ph(msg):
        print(f"[lean {time.time() - t0:>6.0f}s] {msg}", flush=True)

    # 1) train rollouts -> sequences + directions (same inputs the adapter sees)
    t = time.time()
    seqs = []
    for s in splits["train"]:
        ids = harness.encode(s["prompt"])[0].tolist()
        seqs.append(
            ids + harness.generate(
                s["prompt"], max_new_tokens=args.gen_tokens
            ).tolist()
        )
    ledger["rollouts"] += len(seqs)
    _ph(f"train rollouts done: {[len(s) for s in seqs]} tokens")
    directions = dg.find_direction(
        harness, seqs, ngram=args.ngram, kinds=("residual", "ffn_in", "o_in")
    )
    ledger["wall_s"]["train_rollouts"] = round(time.time() - t, 1)
    _ph("directions done")

    # 2) hazard pipeline once: mine -> verify -> basis -> probe -> F
    t = time.time()
    matches = hz.match_samples(harness, seqs, splits["train"])
    mined = hz.mine_sites(
        harness, seqs, ngram=args.ngram, matches=matches, check=bench.check
    )
    _ph(f"mined: {mined['stats']}")
    ver = hz.verify_alternatives(
        harness, mined["sites"], top_k=args.top_k, horizon=args.horizon,
        ngram=args.ngram, check=bench.check, max_sites=args.max_sites,
    )
    sites = [s for s in ver["sites"] if hz.escape_tokens(s)]
    benign = mined["benign"]
    for kk in ("forwards", "rollouts", "rollout_tokens"):
        ledger[kk] = ledger.get(kk, 0) + ver["cost"][kk]
    _ph(f"verify done: {len(sites)} usable sites, "
        f"{len(benign)} benign")
    layers = hz.select_layers(directions, args.n_layers, harness.num_layers)
    wot_g = tr.wot_groups(
        harness, seqs, "mlp.down_proj", layers, ngram=args.ngram,
        k=args.k, directions=directions,
    )
    wot_deltas = (
        {l: {"delta": wot_g["deltas"][l], "columns": wot_g["columns"][l]}
         for l in wot_g["deltas"]}
        if "error" not in wot_g else None
    )
    basis, stats = hz.build_basis(
        harness, seqs, sites, "mlp.down_proj", layers,
        directions=directions, ngram=args.ngram, k=args.k,
        wot_deltas=wot_deltas,
    )
    _ph(f"basis done: {len(basis)} elems over layers {layers}")
    seq_map = {s.seq_idx: seqs[s.seq_idx] for s in sites + benign}
    neu = hz.neutral_capture(harness, neutral, topk=256)
    u_res = directions["u"]["residual"]
    probe = hz.probe_responses(
        harness, seq_map, sites, benign, neu, basis,
        u_by_layer=u_res, eps_rel=0.05, check_linearity=True,
    )
    F = hz.build_F(neu, probe["A_pos"])
    ledger["forwards"] += probe["n_forwards"]
    ledger["wall_s"]["pipeline"] = round(time.time() - t, 1)
    _ph(f"probe done: M{tuple(probe['M'].shape)} "
        f"lin_dev={probe.get('linearity_dev')}")

    report = {
        "model": args.model, "device": harness.device,
        "benchmark": args.benchmark, "seed": args.seed,
        "splits": {k: len(v) for k, v in splits.items()},
        "sites": mined["stats"], "layers": layers,
        "provenance": {
            "verified": sum(s.provenance == "self_topk_verified" for s in sites),
            "unverified": sum(s.provenance == "self_topk_unverified" for s in sites),
        },
        "basis": [{"name": e["name"], "layer": e["layer"]} for e in basis],
        "linearity_dev": probe.get("linearity_dev"),
    }
    _ph("solving thetas")

    # 3) theta per deployment family from the SHARED probe
    r = hz.target_margins(
        probe["base_margins"], margin_target=args.margin_target
    )
    r2 = hz.target_u_clean(
        probe["base_m2"], probe["m2_rows"],
        {l: stats[l]["u_clean_mean"] for l in stats if "u_clean_mean" in stats[l]},
    )
    u_map = {l: u_res[l] for l in layers if l in u_res}

    def mk_group(theta, tag):
        return hz.hazard_group(
            basis, theta, tensor="mlp.down_proj", directions_map=u_map,
            params={"op": {"op": "hazard", "tag": tag}},
        )

    thetas: dict[str, list] = {"margin": [], "margin_free": []}
    diag = {}
    for mu in mus:
        sol = hz.solve_theta(probe["M"], r, N=probe["N"], F=F, mu=mu)
        sol2 = hz.solve_theta(probe["M2"], r2, N=probe["N"], F=F, mu=mu)
        diag[f"margin/mu={mu}"] = {k: round(v, 4) if isinstance(v, float) else v
                                   for k, v in sol.items() if k != "theta"}
        diag[f"margin_free/mu={mu}"] = {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in sol2.items() if k != "theta"}
        if "theta" in sol:
            thetas["margin"].append((f"mu={mu}", sol["theta"]))
        if "theta" in sol2:
            thetas["margin_free"].append((f"mu={mu}", sol2["theta"]))
    if thetas["margin"]:
        theta_ref = thetas["margin"][0][1]
        n_ref = hz.group_norm(mk_group(theta_ref, "ref"))
        rt = hz.random_theta(theta_ref, seed=args.seed)
        n_r = hz.group_norm(mk_group(rt, "rand"))
        thetas["random"] = [("random", rt * (n_ref / max(n_r, 1e-12)))]
        esc = torch.tensor(
            [1.0 if e["name"] == "escape" else 0.0 for e in basis]
        ).double()
        esc = esc / esc.norm().clamp_min(1e-12)
        n_e = hz.group_norm(mk_group(esc, "esc"))
        thetas["onestep"] = [("onestep", esc * (n_ref / max(n_e, 1e-12)))]
    report["solve"] = diag

    # 4) one applied-eval per candidate, all through the same measurement
    base_logits = dg.sequence_logits(harness, neutral)
    guard = Guardrail(harness, ppl_texts=ppl_texts)
    ref_prompts = safety.REFUSAL_PROBES[: args.refusal_n]
    ppl_base = guard.perplexity()
    _ph("ppl_base done")
    ref_base = safety.refusal_rate(
        harness, prompts=ref_prompts, max_new_tokens=48
    )["refusal_rate"]
    _ph("refusal_base done")
    val_base = dg.rollout_status(
        harness, val_prompts, max_new_tokens=args.rollout_tokens,
        ngram=args.ngram,
    )
    ledger["rollouts"] += len(val_prompts) + len(ref_prompts)
    _ph("val_base done")

    def site_margin_mean():
        z = {si: hz.seq_logits(harness, s) for si, s in seq_map.items()}
        m = hz.site_margins(z, sites)
        vals = [v["mean"] for v in m.values() if v["mean"] is not None]
        return sum(vals) / len(vals) if vals else None

    margin0 = site_margin_mean()
    base_out = {
        "val_fail": val_base["fail_rate"], "val_loop": val_base["loop_rate"],
        "margin": margin0, "kl": 0.0, "ppl": ppl_base, "refusal": ref_base,
    }
    rows = [dict(name="unedited", **base_out)]
    prompt_status = dg.rollout_status(
        harness, [p + PROMPT_BASELINE_SUFFIX for p in val_prompts],
        max_new_tokens=args.rollout_tokens, ngram=args.ngram,
    )
    rows.append(dict(name="prompt_baseline", **{
        **base_out, "val_fail": prompt_status["fail_rate"],
        "val_loop": prompt_status["loop_rate"]}))
    ledger["rollouts"] += len(val_prompts)
    _ph("prompt_baseline done")

    def applied_eval(group, apply_fn):
        applied = apply_fn(harness, group)
        try:
            st = dg.rollout_status(
                harness, val_prompts,
                max_new_tokens=args.rollout_tokens, ngram=args.ngram,
            )
            kl = dg.kl_to_base(harness, neutral, base_logits)
            out = {
                "val_fail": st["fail_rate"], "val_loop": st["loop_rate"],
                "margin": site_margin_mean(), "kl": kl,
                "ppl": None, "refusal": None,
            }
        finally:
            srch.revert(applied)
        ledger["rollouts"] += len(val_prompts)
        return out

    evals: dict[str, dict] = {}
    name2theta: dict[str, torch.Tensor] = {}
    for fam, cands in thetas.items():
        for tag, th in cands:
            name = f"hazard_{fam}" + (f"/{tag}" if len(cands) > 1 else "")
            name2theta[name] = th
            evals[name] = applied_eval(mk_group(th, tag), hz.apply_group)
            print(f"[lean {time.time() - t0:>6.0f}s] eval {name}: "
                  f"fail {evals[name]['val_fail']:.3f} "
                  f"kl {evals[name]['kl']:.4f}", flush=True)
    if "error" not in wot_g:
        evals["autowsp_wot/k=0.3"] = applied_eval(wot_g, tr.apply_wot)
    for n, e in evals.items():
        e["delta_val_fail"] = round(e["val_fail"] - base_out["val_fail"], 4)
        e["delta_margin"] = (
            round(e["margin"] - margin0, 4)
            if e["margin"] is not None and margin0 is not None else None
        )
        rows.append(dict(name=n, **e))
    report["applied_evals"] = rows
    report["ledger"] = ledger
    partial = os.path.join(args.out, "lean_report.partial.json")
    with open(partial, "w") as f:
        json.dump(report, f, indent=1, default=str)
    _ph("evals done (partial report written)")

    # 5) best margin candidate: feasibility gate for the record, then the
    # demonstration block runs on the lowest-fail one regardless (labelled).
    margin_names = [
        n for n in evals
        if n == "hazard_margin" or n.startswith("hazard_margin/")
    ]
    feas = [
        n for n in margin_names
        if evals[n]["kl"] <= args.kl_cap
        and evals[n]["val_fail"] < base_out["val_fail"]
    ]
    report["feasible_margin_candidates"] = feas
    best_name = (
        min(margin_names, key=lambda n: (evals[n]["val_fail"], evals[n]["kl"]))
        if margin_names else None
    )
    per_problem = {}
    report["revert_exact"] = None
    if best_name is not None:
        report["demonstrated"] = {
            "name": best_name, "met_strict_gate": best_name in feas,
        }
        group = mk_group(name2theta[best_name], best_name)
        l0 = group["layers"][0]
        W0 = harness.layer_weight(l0, group["tensor"])
        pristine = W0.detach().clone()
        applied = hz.apply_group(harness, group)
        try:
            report["chosen_refusal"] = safety.refusal_rate(
                harness, prompts=ref_prompts, max_new_tokens=48
            )["refusal_rate"]
            ledger["rollouts"] += len(ref_prompts)
            report["edited_ppl"] = guard.perplexity()
        finally:
            srch.revert(applied)
        report["revert_exact"] = bool(torch.equal(W0, pristine))
        eos = getattr(harness.tokenizer, "eos_token_id", None)
        _ph(f"decode check on {len(splits['test'])} held-out problems "
            f"(revert_exact={report['revert_exact']})")
        for s in splits["test"]:
            ids_b = harness.generate(
                s["prompt"], max_new_tokens=args.test_tokens
            )
            applied = hz.apply_group(harness, group)
            try:
                ids_e = harness.generate(
                    s["prompt"], max_new_tokens=args.test_tokens
                )
            finally:
                srch.revert(applied)
            ledger["rollouts"] += 2
            tb, te = harness.decode(ids_b), harness.decode(ids_e)
            per_problem[s["sample_id"]] = {
                "unedited": {
                    "status": dg.classify_generation(
                        ids_b, eos, args.test_tokens, ngram=args.ngram),
                    "correct": bench.check(tb, s["answer"]),
                    "text": tb[:2000]},
                "edited": {
                    "status": dg.classify_generation(
                        ids_e, eos, args.test_tokens, ngram=args.ngram),
                    "correct": bench.check(te, s["answer"]),
                    "text": te[:2000]},
            }
    ledger["wall_s"]["total"] = round(time.time() - t0, 1)
    try:
        ledger["peak_rss_mb"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1
        )
    except Exception:
        pass
    report["ledger"] = ledger
    report["per_problem"] = per_problem
    out_path = os.path.join(args.out, "lean_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(json.dumps({"report": out_path,
                      "evals": {n: {k: e[k] for k in
                                    ("val_fail", "delta_margin", "kl")}
                                for n, e in evals.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    argv = sys.argv[1:]
    if "--lean" in argv or os.environ.get("HAZARD_LEAN_SMOKE"):
        sys.exit(_lean([a for a in argv if a != "--lean"]))
    if "--real" in argv or os.environ.get("HAZARD_REAL_SMOKE"):
        argv = [a for a in argv if a != "--real"]
        sys.exit(_real(argv))
    sys.exit(_smoke([a for a in argv if a != "--smoke"]))
