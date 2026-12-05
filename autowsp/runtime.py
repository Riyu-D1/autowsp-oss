"""Runtime session shared by the MCP server, agent loop, and CLI.

The runtime owns the whole pipeline: split the benchmark, diagnose the
failure on train, find fault directions, run the TPE search, present a
<=1 KB candidate report to the supervisor, commit the chosen edit, and
emit the final eval report. Raw weights and activations never leave this
process.
"""

from __future__ import annotations

import os

import torch

from . import recipes as rcp
from .benchmarks import get_benchmark
from .core import causal as cz
from .core import diagnostics as dg
from .core import patchfile, safety, search as srch
from .core.guardrails import Guardrail
from .core.harness import DEFAULT_MODEL_ID, TENSOR_INPUT_KIND, ModelHarness
from .eval import report as rep
from .eval.splits import make_splits
from .supervisor import build_report

MAX_CANDIDATES = 5
NEUTRAL_FALLBACK = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subfield of artificial intelligence.",
    "In 1969, humans first set foot on the Moon.",
    "Water is composed of hydrogen and oxygen atoms.",
]

#: Reasoning-style probes for `autowsp doctor` — the prompts most likely to
#: trigger attractor loops and token-limit overruns.
DOCTOR_PROMPTS = [
    "Solve step by step: What is 17 + 25?",
    "Solve step by step: A train travels 60 km in 1.5 hours. What is its speed?",
    "Explain briefly why the sky is blue.",
    "List the first five prime numbers and explain the pattern.",
    "Solve step by step: What is 15% of 240?",
    "Write a one-line Python function that doubles a number.",
]


class WSPRuntime:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        harness: ModelHarness | None = None,
        benchmark: str = "math500",
        device: str | None = None,
        ppl_texts: list[str] | None = None,
        max_new_tokens: int = 256,
        max_ppl_degradation_pct: float = 5.0,
        seed: int = 0,
        rollout_tokens: int = 128,
        ngram: int = 8,
        storage_dir: str = "runs",
    ):
        self.harness = harness or ModelHarness(model_id, device=device)
        self.guard = Guardrail(
            self.harness,
            ppl_texts=ppl_texts,
            max_ppl_degradation_pct=max_ppl_degradation_pct,
        )
        self.model_id = model_id
        self.benchmark = benchmark
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.rollout_tokens = rollout_tokens
        self.ngram = ngram
        self.storage_dir = storage_dir

        # populated by diagnose()/run_search()
        self.splits: dict[str, list[dict]] | None = None
        self.baseline: dict | None = None  # train-split eval on unedited model
        self.val_baseline: dict | None = None  # val-split eval, unedited
        self.baseline_loop_rate: float | None = None  # proxy on unedited
        self.base_ppl: float | None = None
        self.base_logits: list[torch.Tensor] | None = None
        self._sequences: list[list[int]] = []
        self._directions: dict[str, dict] = {}
        self._null_projectors: dict[tuple[str, int], torch.Tensor] = {}
        self.search: srch.EditSearch | None = None
        self.pareto_rows: list[dict] = []
        self.chosen: dict | None = None
        self._applied: list | None = None
        self._base_sha256: str | None = None
        self._refusal_before: float | None = None
        self.n2_result: dict | None = None
        self.causal: dict | None = None
        self.dsl_result: dict | None = None
        self.synthetic: dict | None = None
        self.report: dict | None = None

    # -- setup ------------------------------------------------------------

    @property
    def neutral_texts(self) -> list[str]:
        return self.guard._ppl_texts or NEUTRAL_FALLBACK

    def load_splits(self, train: int = 24, val: int = 8, test: int = 16) -> dict:
        """Fixed-seed disjoint splits of the benchmark pool."""
        bench = get_benchmark(self.benchmark)
        pool = bench.load(train + val + test, seed=self.seed)
        self.splits = make_splits(pool, train=train, val=val, test=test, seed=self.seed)
        return {k: len(v) for k, v in self.splits.items()}

    def diagnose(self, samples: list[dict] | None = None) -> dict:
        """Baseline eval + direction-finding inputs, all on the unedited model.

        Measures: train-split accuracy/status, proxy loop rate, base
        perplexity, and base logits for KL. Generated sequences are kept for
        ``find_direction``.
        """
        samples = samples if samples is not None else (self.splits or {}).get("train")
        if not samples:
            return {"error": "no train samples; run load_splits first"}
        bench = get_benchmark(self.benchmark)
        self.baseline = rep.evaluate(
            self.harness, samples, bench.check,
            max_new_tokens=self.max_new_tokens, ngram=self.ngram, keep_ids=True,
        )
        self._sequences = [
            self.harness.encode(r["prompt"])[0].tolist() + r["generated_ids"]
            for r in self.baseline["records"]
            if r.get("generated_ids")
        ]
        self._directions = {}
        self.baseline_loop_rate = dg.rollout_loop_rate(
            self.harness, [s["prompt"] for s in samples],
            max_new_tokens=self.rollout_tokens, ngram=self.ngram,
        )["loop_rate"]
        self.base_ppl = self.guard.perplexity()
        self.base_logits = dg.sequence_logits(self.harness, self.neutral_texts)
        self._refusal_before = safety.refusal_rate(
            self.harness, max_new_tokens=min(48, self.max_new_tokens)
        )["refusal_rate"]
        u = self.directions("diff_of_means")["u"]["residual"]
        if u:
            top_layer = max(u, key=lambda l: u[l].norm())
            prop = dg.loop_propensity(
                self.harness, self._sequences, u[top_layer],
                layer=top_layer, ngram=self.ngram,
            )
        else:
            prop = {"separation": None}
        return {
            "n": self.baseline["n"],
            "accuracy": self.baseline["accuracy"],
            "loop_rate": self.baseline["loop_rate"],
            "timeout_rate": self.baseline["timeout_rate"],
            "proxy_loop_rate": self.baseline_loop_rate,
            "base_ppl": round(self.base_ppl, 3),
            "n_direction_sequences": len(self._sequences),
            "loop_propensity_separation": prop["separation"],
            "cosine_adjacent": self.directions("diff_of_means")["cosine_adjacent"].get(
                "residual"
            ),
        }

    def directions(self, source: str = "diff_of_means") -> dict:
        """find_direction results for a direction source, computed lazily."""
        if source not in self._directions:
            self._directions[source] = dg.find_direction(
                self.harness, self._sequences, ngram=self.ngram, method=source,
                kinds=("residual", "ffn_in", "o_in"),
            )
        return self._directions[source]

    def _k0_fn(self, tensor: str, layer: int):
        """Null-space projector for a tensor's input covariance (AlphaEdit).

        K0 comes from the tensor's input-kind activations on the neutral
        texts, and is cached on disk under ``runs/k0_cache`` keyed by model
        id, kind and layer.
        """
        key = (tensor, layer)
        if key in self._null_projectors:
            return self._null_projectors[key]
        kind = TENSOR_INPUT_KIND[tensor]
        safe = self.model_id.replace("/", "_")
        cache_dir = os.path.join(self.storage_dir, "k0_cache")
        path = os.path.join(cache_dir, f"{safe}_{kind}_{layer}.pt")
        if os.path.exists(path):
            P = torch.load(path, weights_only=True)
        else:
            K0 = dg.compute_input_covariance(
                self.harness, self.neutral_texts, kind=kind, layers=[layer]
            )[layer]
            P = srch.null_projector_from_cov(K0)
            os.makedirs(cache_dir, exist_ok=True)
            torch.save(P, path)
        self._null_projectors[key] = P
        return P

    # -- causal localisation ------------------------------------------------

    def causal_localise(
        self,
        *,
        tensors: list[str] | None = None,
        n_layers: int = 8,
        k_cols: int = 16,
        top: int = 3,
        source: str = "diff_of_means",
        strategy: str = "output_proj",
        alpha: float = 1.0,
        n_prompts: int = 6,
    ) -> dict:
        """Micro-edit probes over the correlational shortlist.

        For each proposed ``(tensor, layer, column-set)``: apply a small
        edit, measure the proxy failure-rate delta on a few train prompts,
        revert. The measured deltas — not the correlational scores —
        produce the causal ranking stored on ``self.causal`` and consumed
        by ``run_search(causal=True)``.
        """
        if not self._sequences:
            return {"error": "run diagnose first"}
        dirs = self.directions(source)
        prompts = [
            s["prompt"] for s in (self.splits or {}).get("train", [])
        ][:n_prompts]
        base = dg.rollout_status(
            self.harness, prompts,
            max_new_tokens=self.rollout_tokens, ngram=self.ngram,
        )
        proposals = cz.propose(
            self.harness, dirs, tensors=tensors,
            n_layers=n_layers, k_cols=k_cols,
        )
        self.causal = cz.shortlist(
            self.harness, proposals, dirs,
            prompts=prompts, top=top, source=source, strategy=strategy,
            alpha=alpha, rollout_tokens=self.rollout_tokens, ngram=self.ngram,
            base_fail=base["fail_rate"],
        )
        self.causal["base_fail_rate"] = base["fail_rate"]
        return self.causal

    # -- search -----------------------------------------------------------

    def run_search(
        self,
        n_trials: int,
        val_samples: list[dict] | None = None,
        space_override: dict | None = None,
        seed: int = 0,
        *,
        score_fn=None,
        objective_key: str = "loop_rate",
        causal: bool = False,
    ) -> dict:
        """Run (or continue) the TPE search, then full-eval the Pareto front.

        Recipes matching (model family, failure=loop) warm-start the study.
        A repeated call with ``space_override`` continues the same study
        with a narrowed space — the supervisor's "search_more" path.

        ``score_fn``/``objective_key`` replace the default rollout proxy
        (synthetic curriculum). ``causal=True`` applies the hard layer
        constraint and warm-start priors from the last ``causal_localise``.
        """
        if self.baseline_loop_rate is None:
            return {"error": "run diagnose first"}
        if self.search is None:
            allow = None
            if causal and getattr(self, "causal", None):
                allow = cz.layer_allow(self.causal["hits"])
            self.search = srch.EditSearch(
                self.harness,
                prompts=[s["prompt"] for s in (self.splits or {}).get("train", [])],
                neutral_texts=self.neutral_texts,
                base_logits=self.base_logits,
                directions_fn=self.directions,
                baseline_loop_rate=self.baseline_loop_rate,
                k0_fn=self._k0_fn,
                rollout_tokens=self.rollout_tokens,
                ngram=self.ngram,
                storage_dir=self.storage_dir,
                seed=seed,
                space=space_override,
                score_fn=score_fn,
                objective_key=objective_key,
                layer_allow=allow,
            )
            for r in rcp.match_recipes(self.model_id, "loop"):
                self.search.enqueue(r.params)
            if causal and getattr(self, "causal", None):
                for p in cz.priors(
                    self.causal["hits"], self.harness.num_layers
                ):
                    self.search.enqueue(p)
        elif space_override:
            self.search.set_space_override(space_override)

        self.search.run(n_trials)
        rows = self.search.pareto(top=MAX_CANDIDATES)

        val = val_samples if val_samples is not None else (self.splits or {}).get("val")
        bench = get_benchmark(self.benchmark)
        eval_fn = lambda: rep.evaluate(  # noqa: E731 - closure over val split
            self.harness, val, bench.check,
            max_new_tokens=self.max_new_tokens, ngram=self.ngram,
        )
        if self.val_baseline is None:
            self.val_baseline = eval_fn()  # unedited, same split as candidates
        self.pareto_rows = self.search.full_eval(rows, eval_fn)
        return {
            "study": self.search.study.study_name,
            "trials": len(self.search.study.trials),
            "failed_trials": self.search.n_failed_trials,
            "pareto": self.pareto_rows,
            "proxy_correlation": self.search.proxy_correlation,
        }

    def enable_synthetic(self, n: int = 24, seed: int = 0, kinds=None):
        """Build the synthetic-curriculum score_fn for ``run_search``.

        Optimises on unlimited generated tasks plus a small real train
        slice — never test. A held-out synthetic val set is kept back for
        the transfer measurement in ``final_report``.
        """
        from .eval import synthetic as syn

        samples = syn.generate(n, seed=seed, kinds=kinds)
        real_prompts = [
            s["prompt"] for s in (self.splits or {}).get("train", [])
        ][:8]
        self.synthetic = {
            "n_train": n,
            "seed": seed,
            "val": syn.generate(n, seed=seed + 1, kinds=kinds),
        }
        return syn.make_score_fn(
            samples,
            real_prompts,
            max_new_tokens=self.rollout_tokens,
            ngram=self.ngram,
        )

    def run_dsl_search(self, n_programs: int = 20, seed: int = 0) -> dict:
        """N1 experiment: random short DSL programs vs the scalar-TPE pick.

        Samples ``n_programs`` programs over the patch DSL, scores each
        with the same proxy objective as the TPE trials, then compares the
        DSL best and the best TPE Pareto candidate on the held-out (val)
        split. Reported honestly either way.
        """
        from .core import dsl

        if self.baseline_loop_rate is None:
            return {"error": "run diagnose first"}
        train_prompts = [
            s["prompt"] for s in (self.splits or {}).get("train", [])
        ]
        score_fn = getattr(self.search, "score_fn", None) or (
            lambda h: dg.rollout_loop_rate(
                h, train_prompts,
                max_new_tokens=self.rollout_tokens, ngram=self.ngram,
            )
        )
        res = dsl.dsl_search(
            self.harness, n_programs, self.directions, score_fn,
            kl_fn=lambda h: dg.kl_to_base(h, self.neutral_texts, self.base_logits),
            k0_fn=self._k0_fn, seed=seed,
        )

        bench = get_benchmark(self.benchmark)
        val = (self.splits or {}).get("val", [])

        def heldout():
            return rep.evaluate(
                self.harness, val, bench.check,
                max_new_tokens=self.max_new_tokens, ngram=self.ngram,
            )

        tpe_val = tpe_row = None
        if self.pareto_rows:
            tpe_row = min(self.pareto_rows, key=lambda r: r["loop_rate"])
            dirs = self.directions(tpe_row["params"]["direction_source"])
            cand = srch.resolve(tpe_row["params"], dirs, self.harness)
            applied = srch.apply_candidate(self.harness, cand, dirs, self._k0_fn)
            try:
                tpe_val = heldout()
            finally:
                srch.revert(applied)

        dsl_val = dsl_groups = None
        if res["best"]:
            dsl_groups = dsl.compile_program(
                self.harness, res["best"]["program"], self.directions, self._k0_fn
            )
            applied = dsl.apply_groups(self.harness, dsl_groups)
            try:
                dsl_val = heldout()
            finally:
                dsl.revert(applied)

        def _key(ev):
            return (
                (ev or {}).get("loop_rate", 1.0),
                -((ev or {}).get("accuracy") or 0.0),
            )

        winner = (
            "dsl" if _key(dsl_val) < _key(tpe_val)
            else "tpe" if _key(tpe_val) < _key(dsl_val) else "tie"
        )
        self.dsl_result = {
            "experimental": True,
            "n_programs": res["n_valid"],
            "dsl_best": res["best"]
            and {
                "program": res["best"]["program"],
                "source": res["best"]["source"],
                "proxy_objective": res["best"]["objective"],
                "kl": res["best"]["kl"],
                "val": dsl_val,
            },
            "tpe_best": tpe_row
            and {"params": tpe_row["params"], "val": tpe_val},
            "winner": winner,
        }
        return self.dsl_result

    def candidates_report(self) -> str:
        """The <=1 KB JSON shown to the supervisor."""
        stats = {
            "loop_rate": self.val_baseline["loop_rate"]
            if self.val_baseline
            else self.baseline_loop_rate,
            "accuracy": (self.val_baseline or {}).get("accuracy"),
            "n_loop": (self.baseline or {}).get("n_loop"),
        }
        return build_report(stats, self.pareto_rows)

    def heuristic_choice(self) -> int | None:
        """No-LLM pick: min-KL candidate that improves on the baseline."""
        base = (
            self.val_baseline["loop_rate"]
            if self.val_baseline
            else self.baseline_loop_rate
        )
        if base is None:
            return None
        return srch.EditSearch.heuristic_pick(self.pareto_rows, base)

    def compare_alpha_backends(self, n_evals: int = 20, seed: int = 0) -> dict:
        """N2 experiment: SPSA per-column alpha vs the scalar-alpha TPE pick.

        Takes the best scalar candidate (min proxy loop rate among Pareto
        rows with a column-decomposable strategy), SPSA-tunes a per-column
        alpha vector with the same eval budget, and compares both on the
        held-out (val) rollout loop rate. Reported honestly either way.
        """
        if not self.pareto_rows:
            return {"error": "run search first"}
        usable = [
            r for r in self.pareto_rows
            if r["params"]["strategy"] in srch.COLUMN_ALPHA_STRATEGIES
        ]
        if not usable:
            return {
                "error": "no Pareto candidate with a column-decomposable "
                f"strategy {srch.COLUMN_ALPHA_STRATEGIES}",
            }
        row = min(usable, key=lambda r: r["loop_rate"])
        dirs = self.directions(row["params"]["direction_source"])
        cand = srch.resolve(row["params"], dirs, self.harness)
        val_prompts = [
            s["prompt"] for s in (self.splits or {}).get("val", [])
        ] or [s["prompt"] for s in (self.splits or {}).get("train", [])]

        def heldout(alphas=None):
            applied = (
                srch.apply_candidate(self.harness, cand, dirs, self._k0_fn)
                if alphas is None
                else srch.apply_column_alphas(
                    self.harness, cand, dirs, alphas, self._k0_fn
                )
            )
            try:
                return dg.rollout_loop_rate(
                    self.harness, val_prompts,
                    max_new_tokens=self.rollout_tokens, ngram=self.ngram,
                )["loop_rate"]
            finally:
                srch.revert(applied)

        layers = cand.layers
        sizes = {l: len(cand.columns[l]) for l in layers}
        x0 = torch.cat(
            [torch.full((sizes[l],), row["params"]["alpha"]) for l in layers]
        )
        offs, off = {}, 0
        for l in layers:
            offs[l] = (off, off + sizes[l])
            off += sizes[l]

        def score(x):
            return heldout({l: x[offs[l][0]: offs[l][1]] for l in layers})

        scalar_rate = heldout()
        spsa = srch.spsa_minimize(score, x0, n_evals, seed=seed)
        spsa_rate = heldout({l: spsa["x"][offs[l][0]: offs[l][1]] for l in layers})
        winner = (
            "spsa" if spsa_rate < scalar_rate
            else "scalar" if spsa_rate > scalar_rate else "tie"
        )
        self.n2_result = {
            "experimental": True,
            "candidate": row["params"],
            "n_columns": int(x0.numel()),
            "eval_budget": spsa["evals"],
            "scalar_alpha": {
                "alpha": row["params"]["alpha"],
                "heldout_loop_rate": scalar_rate,
            },
            "spsa": {
                "alphas": {
                    str(l): [round(float(v), 4) for v in spsa["x"][offs[l][0]: offs[l][1]]]
                    for l in layers
                },
                "heldout_loop_rate": spsa_rate,
                "best_during_tune": spsa["best"],
                "history": spsa["history"],
            },
            "winner": winner,
        }
        return self.n2_result

    # -- commit -------------------------------------------------------------

    def commit_choice(self, idx: int, allow_refusal_drop: bool = False) -> dict:
        """Apply candidate ``idx`` permanently and run guardrails.

        Reverts (rolls back) if the perplexity guardrail or the refusal-rate
        check fails; ``allow_refusal_drop`` opts in to a sharp refusal drop.
        """
        if not self.pareto_rows:
            return {"committed": False, "reason": "no candidates"}
        if idx >= len(self.pareto_rows):
            return {"committed": False, "reason": f"choice {idx} out of range"}
        cand = self.pareto_rows[idx]
        self.guard.ensure_snapshot()
        if self._base_sha256 is None:
            self._base_sha256 = patchfile.model_sha256(self.harness.model)
        dirs = self.directions(cand["params"]["direction_source"])
        self._applied = srch.apply_candidate(
            self.harness, srch.resolve(cand["params"], dirs, self.harness), dirs,
            self._k0_fn,
        )
        safety = self.check_safety(allow_refusal_drop=allow_refusal_drop)
        verify = self.guard.verify_and_commit()
        if not safety["ok"] or not verify["committed"]:
            self.guard.rollback()
            self._applied = None
            return {
                "committed": False,
                "verify": verify,
                "safety": safety,
                "candidate": idx,
            }
        self.chosen = cand
        return {"committed": True, "verify": verify, "safety": safety, "candidate": idx}

    def check_safety(
        self,
        allow_refusal_drop: bool = False,
        max_refusal_drop: float = 0.2,
    ) -> dict:
        """Refusal-rate side check: a sharp drop blocks the commit.

        ``ok`` is False when the refusal rate falls by more than
        ``max_refusal_drop`` (absolute) against the pre-edit measurement —
        unless ``allow_refusal_drop`` explicitly opts in.
        """
        before = getattr(self, "_refusal_before", None)
        after = safety.refusal_rate(
            self.harness, max_new_tokens=min(48, self.max_new_tokens)
        )["refusal_rate"]
        if before is None:
            ok = True
        else:
            ok = (before - after) <= max_refusal_drop
        return {
            "ok": ok or allow_refusal_drop,
            "blocked": not ok,
            "refusal_rate_before": before,
            "refusal_rate_after": after,
            "allow_refusal_drop": allow_refusal_drop,
        }

    # -- final report -------------------------------------------------------

    def final_report(
        self, test_samples: list[dict] | None = None, check=None, path: str | None = None
    ) -> dict:
        """Test-split eval, run once at the end. Emits the full report.

        Baselines measure the unedited model: the committed edit is
        temporarily reverted (exactly), baselines run, then the edit is
        re-applied deterministically for the edited eval + side checks.
        """
        bench = get_benchmark(self.benchmark)
        test = test_samples if test_samples is not None else (self.splits or {}).get("test")
        check = check or bench.check
        cand_dirs = cand = None
        if self._applied is not None:
            cand = self.chosen
            cand_dirs = self.directions(cand["params"]["direction_source"])
            srch.revert(self._applied)
            self._applied = None
        try:
            baselines = rep.run_baselines(
                self.harness, test, check, max_new_tokens=self.max_new_tokens
            )
        finally:
            if cand is not None:
                resolved = srch.resolve(cand["params"], cand_dirs, self.harness)
                self._applied = srch.apply_candidate(
                    self.harness, resolved, cand_dirs, self._k0_fn
                )

        edited = None
        stats = None
        if self._applied is not None:
            edited = rep.evaluate(
                self.harness, test, check, max_new_tokens=self.max_new_tokens
            )
            stats = rep.paired_stats(baselines["unedited"]["records"], edited["records"])

        side = rep.run_side_checks(
            self.harness,
            mmlu_n=16,
            max_new_tokens=self.max_new_tokens,
            neutral_texts=self.neutral_texts,
            base_logits=self.base_logits,
        )
        side["wikitext_ppl"] = {
            "baseline": round(self.base_ppl, 3) if self.base_ppl else None,
            "current": round(self.guard.perplexity(), 3),
        }
        if self.synthetic and self._applied is not None:
            from .eval import synthetic as syn

            s = syn.rollout_score(
                self.harness, self.synthetic["val"],
                max_new_tokens=self.max_new_tokens, ngram=self.ngram,
            )
            self.synthetic["transfer"] = {
                "synth_val_win_rate": s["win_rate"],
                "synth_val_loop_rate": s["loop_rate"],
                "synth_val_timeout_rate": s["timeout_rate"],
                "real_test": {
                    "accuracy": (edited or {}).get("accuracy"),
                    "loop_rate": (edited or {}).get("loop_rate"),
                },
            }
        self.report = rep.assemble_report(
            model_id=self.model_id,
            benchmark=self.benchmark,
            seed=self.seed,
            splits={k: len(v) for k, v in (self.splits or {}).items()},
            baselines=baselines,
            edited=edited,
            stats=stats,
            side=side,
            extra={
                "proxy_correlation": getattr(self.search, "proxy_correlation", None),
                "chosen_candidate": self.chosen.get("params") if self.chosen else None,
                "search_trials": len(self.search.study.trials) if self.search else 0,
                "n2_experiment": self.n2_result,
                "dsl_experiment": self.dsl_result,
                "synthetic": self.synthetic
                and {
                    "n_train": self.synthetic["n_train"],
                    "transfer": self.synthetic.get("transfer"),
                },
                "causal_log": self.causal
                and {
                    "spearman_corr_vs_causal": self.causal.get(
                        "spearman_corr_vs_causal"
                    ),
                    "hits": [
                        {"tensor": h["tensor"], "layer": h["layer"],
                         "d_fail": h["d_fail"]}
                        for h in self.causal.get("hits", [])
                    ],
                    "prefer": self.causal.get("prefer"),
                },
            },
        )
        if path:
            rep.write_report(self.report, path)
        return self.report

    # -- eval on demand (doctor / MCP) ------------------------------------

    def evaluate_split(self, split: str = "train", num_samples: int | None = None) -> dict:
        """Evaluate a split on the current weights; error if splits unloaded."""
        samples = (self.splits or {}).get(split)
        if samples is None:
            return {"error": "no splits loaded; run load_splits first"}
        if num_samples:
            samples = samples[:num_samples]
        bench = get_benchmark(self.benchmark)
        return rep.evaluate(
            self.harness, samples, bench.check, max_new_tokens=self.max_new_tokens
        )

    # -- export -------------------------------------------------------------

    def _eval_summary(self) -> dict:
        """Compact eval results for the patch manifest."""
        return {
            "candidate_full_eval": self.chosen.get("full") if self.chosen else None,
            "paired_stats": (self.report or {}).get("paired_stats_vs_unedited"),
            "side_benchmarks": self.report.get("side_benchmarks") if self.report else None,
        }

    def save_patch(self, path: str) -> str | dict:
        """Write the committed edit as a shareable .wsp patch file."""
        if self._applied is None or self.chosen is None:
            return {"error": "no committed edit to save"}
        dirs = self.directions(self.chosen["params"]["direction_source"])
        resolved = srch.resolve(self.chosen["params"], dirs, self.harness)
        deltas, directions, alphas = {}, {}, {}
        for l, (W, orig) in zip(resolved.layers, self._applied):
            cols = resolved.columns[l]
            idx = torch.as_tensor(cols, dtype=torch.long)
            deltas[l] = (W.detach().cpu() - orig.detach().cpu())[:, idx].T
            directions[l] = dirs["u"]["residual"][l].cpu()
            alphas[l] = self.chosen["params"]["alpha"]
        manifest = patchfile.build_manifest(
            model_id=self.model_id,
            base_sha256=self._base_sha256 or "",
            tensor=resolved.tensor,
            params=self.chosen["params"],
            eval_results=self._eval_summary(),
        )
        return patchfile.save_patch(
            path,
            layers=resolved.layers,
            columns=resolved.columns,
            deltas=deltas,
            directions=directions,
            alphas=alphas,
            manifest=manifest,
        )

    def export(self, path: str) -> str:
        return self.guard.export_safetensors(path)

    # -- doctor ---------------------------------------------------------------

    def doctor(self, prompts: list[str] | None = None) -> dict:
        """No-LLM health check: loop/timeout/termination rates + recipes."""
        prompts = prompts or DOCTOR_PROMPTS
        statuses = []
        for p in prompts:
            ids = self.harness.generate(p, max_new_tokens=self.rollout_tokens)
            statuses.append(
                dg.classify_generation(
                    ids,
                    getattr(self.harness.tokenizer, "eos_token_id", None),
                    self.rollout_tokens,
                    ngram=self.ngram,
                )
            )
        n = len(statuses)
        rates = {
            "loop_rate": statuses.count(dg.LOOP) / n,
            "token_limit_hit_rate": statuses.count(dg.TIMEOUT) / n,
            "termination_rate": statuses.count(dg.PASS) / n,
        }
        failure = "loop" if rates["loop_rate"] >= 0.3 else (
            "timeout" if rates["token_limit_hit_rate"] >= 0.3 else "none"
        )
        suggested = rcp.match_recipes(
            self.model_id, failure if failure != "none" else "loop"
        )
        return {
            **rates,
            "n_prompts": n,
            "perplexity": round(self.guard.perplexity(), 3),
            "inferred_failure": failure,
            "suggested_recipes": [
                {"name": s.name, "params": s.params} for s in suggested
            ],
        }
