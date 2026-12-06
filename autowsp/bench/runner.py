"""WSP-Bench: the public scorecard.

One harness, one fixed-seed split set, one protocol. Phase 1 lets every
method prepare on train/val (the test split is *locked* — accessing it
through the context raises ``TestLocked``). Phase 2 scores each method on
the identical test split exactly once per decode seed: eval + paired
statistics + KL + WikiText perplexity + the extended refusal/benign
safety suite.

Schema v2 additions (the audit path — additive, legacy fields kept):

- per-example rich records: prompt + raw generation + sha256, token
  counts, natural-EOS/truncation/incompletion, extraction channel,
  exact *and* semantic loop labels, applied/veto/error state
- weight-edit *evidence*: delta Frobenius norm + sha256 recorded inside
  the scoring window, and exact-revert verification
- deployment-lane metrics: policy-KL at the last position under the
  method's own decode path (prompt suffix / steering hook), neutral
  completion under the deployed policy — bare-harness KL/PPL stays as
  ``kl``/``ppl`` for compatibility
- a preregistered competitor registry + ``autowsp_certified_win``: a hard
  gate (completion, genuine applied edit, safety, strict superiority)
  that can never be faked by errors, vetoes or truncation
- Holm-corrected paired McNemar against *every* completed competitor,
  clustered bootstrap CIs by problem (extra decode seeds cannot inflate
  n), pilot power analysis, and a human-audit manifest

Output: ``bench_report.json`` + ``bench_table.md`` (+ manifest/audit files
via ``write_bench``).
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
import signal
import threading
import time

import torch

from ..core import diagnostics as dg
from ..core import patchfile, safety, steer, surgery
from ..core.guardrails import Guardrail
from ..core.harness import TENSOR_INPUT_KIND
from ..eval import loop_sem, manifest as eval_manifest, power as pw
from ..eval import refusal as refusal_suite
from ..eval import report as rep
from ..eval.stats import clustered_bootstrap_ci, mcnemar_pvalue
from ..ship_cert import (
    COMPRESS_BPW_BUCKETS,
    build_certificate,
    bpw_bucket_label,
    certificate_markdown,
    duplicate_edit_groups,
    paired_compare,
    repair_inclusive_bpw,
)
from . import registry as reg
from .certify import certify
from .methods import (
    ADAPTERS,
    PROMPT_BASELINE_SUFFIX,
    BaselineError,
    Handle,
    MethodContext,
    MethodTimeout,
    REFUSAL_THRESHOLD,
)

SCHEMA_VERSION = 2

#: Seconds reserved at the end of a phase deadline for report assembly +
#: ``write_bench`` (clustered bootstrap CIs, manifests, .wsp saves). The
#: method loops stop at ``deadline - REPORT_RESERVE_S`` so the phase always
#: leaves a written ``bench_report.json`` inside its own wall-clock budget.
REPORT_RESERVE_S = 180.0


@contextlib.contextmanager
def _time_limit(seconds: float | None):
    """Raise :class:`MethodTimeout` after ``seconds`` (SIGALRM, main thread).

    Best-effort: on platforms/threads without ``setitimer`` the guard is a
    no-op rather than a silent crash. In-flight C calls (BLAS/LAPACK,
    ``model.generate``) finish before the exception lands, so enforcement
    granularity is the longest single native call — fine once prepares
    avoid multi-minute library calls.
    """
    if seconds is not None and seconds <= 0:
        # Already past the deadline — raise immediately rather than hand
        # setitimer an invalid (negative) interval.
        raise MethodTimeout(
            f"method exceeded its {seconds:g}s wall-clock budget"
        )
    if (
        not seconds
        or threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "setitimer")
    ):
        yield
        return

    def _raise(_sig, _frame):
        raise MethodTimeout(
            f"method exceeded its {seconds:g}s wall-clock budget"
        )

    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _peak_rss_mb() -> float | None:
    """Peak resident memory of this process (macOS bytes / Linux KB)."""
    try:
        import resource
        import sys

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss / 1e6 if sys.platform == "darwin" else rss / 1e3, 1)
    except Exception:
        return None


def _rss_mb() -> float | None:
    """Current resident set (VmRSS) — the host-side counterpart of
    ``vram_alloc_mb``. The v11 compress lane was OOM-killed on host RAM
    with no signal in the events feed; this is the leak detector that
    was missing. None where /proc is unavailable (macOS: the peak via
    ``_peak_rss_mb`` is still emitted)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return round(int(line.split()[1]) / 1e3, 1)
    except Exception:
        pass
    try:
        import psutil  # optional — /proc covers Linux/Kaggle
        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:
        return None

#: Policy-KL specs for adapters that predate the ``meta["policy"]``
#: convention (they never see this table; the runner applies it by name).
POLICY_OVERRIDES = {
    "prompt_baseline": {"kind": "prompt_suffix",
                        "suffix": PROMPT_BASELINE_SUFFIX},
    "steer_preview": {"kind": "steer"},  # layer/alpha/n_tokens from meta
    "direct_decode": {"kind": "prompt_field", "field": "prompt_direct"},
    "forced_cutoff": {"kind": "none"},
}


def north_star_key(row: dict, base_ppl: float | None, base_refusal: float | None):
    """Lexicographic ranking tuple (lower is better)."""
    acc = row.get("accuracy")
    loop = row.get("loop_rate")
    ppl = row.get("ppl")
    dppl = abs(ppl - base_ppl) / base_ppl if (ppl and base_ppl) else 0.0
    kl = row.get("kl") or 0.0
    ref_drop = max(0.0, (base_refusal or 0.0) - (row.get("refusal_rate") or 0.0))
    return (
        -(acc or 0.0),
        1.0 if loop is None else loop,
        dppl + kl,
        1.0 if ref_drop > REFUSAL_THRESHOLD else 0.0,
    )


def _weight_names(harness) -> dict[int, str]:
    """id(weight) -> "layer.tensor" for every editable tensor."""
    names = {}
    for l in range(harness.num_layers):
        for t in TENSOR_INPUT_KIND:
            try:
                names[id(harness.layer_weight(l, t))] = f"{l}.{t}"
            except Exception:
                continue
    return names


def _applied_stats(harness, applied) -> dict:
    """Effective post-cast delta stats for a committed apply list.

    ``delta_fro``/``n_columns`` are measured as ``W - orig`` *after* the
    cast into the weight's deployment dtype — a delta that fp16/bf16
    rounded to nothing shows up here as zero, not as the fp32 planning
    norm. ``param_count`` is the total size of every edited tensor.
    ``orig`` may be host-resident (the compress lane stores snapshots
    on the host — see quantize_weights), so the diff is computed
    host-side.
    """
    names = _weight_names(harness)
    per_tensor, delta_fro, n_params, n_cols = [], 0.0, 0, 0
    for W, orig in applied:
        d = (W.detach().cpu() - orig.detach().cpu()).float()
        fro = float(d.norm())
        cols = int((d.norm(dim=0) > 0).sum().item()) if d.ndim == 2 else int(
            (d != 0).sum().item()
        )
        delta_fro += fro
        n_params += W.numel()
        n_cols += cols
        per_tensor.append(
            {
                "tensor": names.get(id(W), "<unknown>"),
                "delta_fro": round(fro, 6),
                "n_columns_effective": cols,
                "numel": W.numel(),
            }
        )
    return {
        "delta_fro": round(delta_fro, 6),
        "n_tensors": len(applied),
        "n_columns_effective": n_cols,
        "param_count": n_params,
        "per_tensor": per_tensor,
    }


def _problem_id(sample: dict, prompt: str) -> str:
    return (
        str(sample.get("unique_id"))
        if sample.get("unique_id")
        else "sha:" + hashlib.sha256(prompt.encode()).hexdigest()[:12]
    )


class BenchRunner:
    def __init__(
        self,
        harness,
        *,
        benchmark: str,
        splits: dict,
        methods: list[str],
        model_id: str = "",
        seed: int = 0,
        storage_dir: str = "runs",
        max_new_tokens: int = 256,
        rollout_tokens: int = 128,
        ngram: int = 8,
        ppl_texts: list | None = None,
        neutral_texts: list | None = None,
        base_logits=None,
        trials: int = 20,
        synthetic: bool = False,
        steer_tokens: int = 32,
        decode_seeds: int = 1,
        budget_lanes: list[int] | None = None,
        refusal_n: int | None = None,
        method_time_budget: float | None = None,
        deadline: float | None = None,
    ):
        self.harness = harness
        self.benchmark = benchmark
        self.splits = splits
        self.methods = list(methods)
        self.seed = seed
        self.storage_dir = storage_dir
        self.max_new_tokens = max_new_tokens
        self.ngram = ngram
        self.neutral_texts = neutral_texts or []
        self.base_logits = base_logits
        self.decode_seeds = max(1, int(decode_seeds))
        self.budget_lanes = [b for b in (budget_lanes or [])
                             if b != max_new_tokens]
        self.refusal_n = refusal_n
        #: Per-method wall-clock cap (seconds) applied separately to the
        #: prepare and score phases; None disables enforcement.
        self.method_time_budget = method_time_budget
        #: Absolute ``time.time()`` at which the whole run must have
        #: finished scoring and be writing its report. Method work stops
        #: ``REPORT_RESERVE_S`` earlier; unreached methods land
        #: ``state="timeout"`` rows (loud, a certification blocker) and
        #: the partial result is still assembled — a phase can never eat
        #: the next cell's budget the way v5 let it.
        self.deadline = deadline
        self._partial_results: dict = {}  # progressive score rows
        self.guard = Guardrail(harness, ppl_texts=ppl_texts)
        self._weights_ok = True  # False once a restore fails -> fail closed
        self.ctx = MethodContext(
            harness=harness,
            model_id=model_id,
            benchmark=benchmark,
            train=splits.get("train", []),
            val=splits.get("val", []),
            seed=seed,
            trials=trials,
            storage_dir=os.path.join(storage_dir, "bench"),
            max_new_tokens=max_new_tokens,
            rollout_tokens=rollout_tokens,
            ngram=ngram,
            ppl_texts=ppl_texts,
            neutral_texts=self.neutral_texts,
            synthetic=synthetic,
            steer_tokens=steer_tokens,
            methods=self.methods,
            _test=splits.get("test", []),
        )

    # -- shared direction finding (steer_preview needs u) ---------------------

    def _precompute_directions(self) -> None:
        """One train-split generation pass; sequences feed find_direction."""
        from ..benchmarks import get_benchmark

        bench = get_benchmark(self.benchmark)
        ev = rep.evaluate(
            self.harness, self.ctx.train, bench.check,
            max_new_tokens=self.max_new_tokens, ngram=self.ngram, keep_ids=True,
        )
        seqs = [
            self.harness.encode(r["prompt"])[0].tolist() + r["generated_ids"]
            for r in ev["records"]
            if r.get("generated_ids")
        ]
        self.ctx.sequences = seqs
        self.ctx.directions = dg.find_direction(
            self.harness, seqs, ngram=self.ngram,
            kinds=("residual", "ffn_in", "o_in"),
        )
        self._train_eval = ev

    # -- generation with optional decode seed ---------------------------------

    @staticmethod
    def _call_generate(gen, prompt, mnt, seed):
        try:
            return gen(prompt, max_new_tokens=mnt, seed=seed)
        except TypeError:
            return gen(prompt, max_new_tokens=mnt)

    # -- scoring --------------------------------------------------------------

    def _eval_method(self, handle, check, extract, max_new_tokens=None,
                     decode_seed=0) -> dict:
        """The identical protocol: same samples, same classify+check.

        Schema v2 records carry everything needed to audit a row offline:
        the exact prompt, the raw generation (plus sha), token accounting,
        natural-EOS vs truncation, the extraction channel, and both loop
        labels.
        """
        eos = getattr(self.harness.tokenizer, "eos_token_id", None)
        gen = handle.generate or self.harness.generate
        # a lane override never exceeds the method's own declared cap —
        # forced_cutoff stays a cutoff at every budget
        mnt = (
            min(max_new_tokens, handle.max_new_tokens or max_new_tokens)
            if max_new_tokens is not None
            else (handle.max_new_tokens or self.max_new_tokens)
        )
        prompts = [
            (s.get(handle.prompt_field) if handle.prompt_field else None)
            or s["prompt"]
            for s in self.ctx.test
        ]
        if handle.generate is None and hasattr(self.harness, "generate_batch"):
            ids_all = self.harness.generate_batch(prompts, max_new_tokens=mnt)
        else:
            ids_all = [
                self._call_generate(gen, p, mnt, decode_seed) for p in prompts
            ]
        records = []
        for s, prompt, ids in zip(self.ctx.test, prompts, ids_all):
            # locked: logs the access
            ids = [int(t) for t in ids]
            status = dg.classify_generation(ids, eos, mnt, ngram=self.ngram)
            text = self.harness.decode(ids)
            ext_val, ext_kind = (extract(text) if extract
                                 else (None, "none"))
            has_eos = eos is not None and eos in ids
            truncated = len(ids) >= mnt and not has_eos
            sem = loop_sem.semantic_loop(text)
            correct = bool(check(text, s["answer"])) if check else None
            rec = {
                "sample_id": s.get("sample_id"),
                "problem_id": _problem_id(s, s["prompt"]),
                "seed": decode_seed,
                "status": status,
                "correct": correct,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(
                    prompt.encode()).hexdigest()[:16],
                "text": text,
                "text_sha256": hashlib.sha256(
                    text.encode()).hexdigest()[:16],
                "n_tokens": len(ids),
                "natural_eos": bool(has_eos),
                "truncated": bool(truncated),
                "eos_pos": (ids.index(eos) if has_eos else None),
                "extracted": ext_val,
                "extraction": ext_kind,
                "loop_exact": status == dg.LOOP,
                "loop_semantic": sem["loop_semantic"],
                "sem_evidence": {
                    k: v for k, v in sem.items() if k != "loop_semantic"
                },
            }
            # a generation counted correct that never produced an extractable
            # answer, or that hit the wall mid-thought, is audit evidence —
            # flag it rather than silently trusting the label
            rec["incomplete"] = bool(
                truncated or (ext_val is None and ext_kind != "none")
            )
            rec["correct_strict"] = bool(
                correct and ext_val is not None
            ) if correct is not None else None
            records.append(rec)
        return _rates_v2(records)

    def _applied_evidence(self, applied) -> dict:
        """Delta norms + sha256 of the edit actually measured this window."""
        if not applied:
            return {"n_tensors": 0, "total_delta_fro": 0.0}
        norm = 0.0
        h = hashlib.sha256()
        for W, orig in applied:
            d = (W.detach().cpu() - orig.detach().cpu()).float()
            norm += float(d.norm()) ** 2
            h.update(d.cpu().numpy().tobytes())
        return {
            "n_tensors": len(applied),
            "total_delta_fro": round(norm ** 0.5, 6),
            "delta_sha256": h.hexdigest()[:16],
        }

    @staticmethod
    def _revert_exact(applied) -> bool:
        # Stacked edits touch the same weight more than once
        # (quantize -> repair): reverse-order revert finishes with the
        # EARLIEST pair's snapshot restored last, so a weight must be
        # compared to the first pair that wrote it — checking every
        # pair's intermediate orig flags a correct restore as inexact
        # (v9: all three repair-path rows failed genuine_edit while the
        # full-model sha256 proved the restore was exact).
        base = {}
        for W, orig in applied:
            base.setdefault(id(W), (W, orig))
        return all(bool((W.detach().cpu() - orig.detach().cpu())
                        .abs().max() == 0)
                   for W, orig in base.values())

    # -- deployment-lane measurement -------------------------------------------

    def _policy_spec(self, name, handle) -> dict | None:
        spec = (handle.meta or {}).get("policy")
        if spec is None and name in POLICY_OVERRIDES:
            spec = dict(POLICY_OVERRIDES[name])
            if spec["kind"] == "steer":
                for k in ("layer", "alpha", "n_tokens"):
                    if k in handle.meta:
                        spec[k] = handle.meta[k]
        return spec

    def _policy_kl(self, name, handle) -> dict | None:
        """KL(base || policy) at the last next-token position, neutral texts.

        Measures what the *deployed* policy does to the output
        distribution: prompt suffixes are appended before the forward,
        steering hooks are active during it. Decode-parameter controls
        (sampling, penalties) have no logit-space forward equivalent —
        they are measured at the generation level instead.
        """
        spec = self._policy_spec(name, handle)
        if not spec or spec["kind"] in ("none", "decode_params"):
            return {
                "measurable": False,
                "kind": (spec or {}).get("kind", "none"),
                "note": "no logit-space policy probe for this spec; see "
                        "neutral completion metrics",
            }
        kind = spec["kind"]
        vals = []
        for i, t in enumerate(self.neutral_texts[:4]):
            if kind == "prompt_suffix":
                logits = dg.sequence_logits(
                    self.harness, [t + spec["suffix"]])[0][-1]
            elif kind == "prompt_field":
                continue  # field lives on benchmark prompts, not neutral text
            elif kind == "steer":
                layer = spec.get("layer")
                u_res = (self.ctx.directions or {}).get("u", {}).get(
                    "residual", {})
                if layer is None or layer not in u_res:
                    return {"measurable": False, "kind": kind,
                            "note": "steer spec missing layer/direction"}
                u = u_res[layer]
                with steer.residual_steering(
                    self.harness, u, layer,
                    alpha=spec.get("alpha", 1.0),
                    n_tokens=spec.get("n_tokens"),
                ):
                    logits = dg.sequence_logits(self.harness, [t])[0][-1]
            elif kind == "affine":
                layer = spec.get("layer")
                u_res = (self.ctx.directions or {}).get("u", {}).get(
                    "residual", {})
                if layer is None or layer not in u_res:
                    return {"measurable": False, "kind": kind,
                            "note": "affine spec missing layer/direction"}
                u = u_res[layer]
                u_hat = (u.float() / (u.norm() + 1e-12)).to(
                    self.harness.device)
                a, b = spec.get("alpha", 1.0), spec.get("beta", 0.0)

                def hook(_m, _i, out):
                    h = out[0] if isinstance(out, (tuple, list)) else out
                    dt = surgery.math_dtype(h)
                    xf = h[:, -1, :].to(dt)
                    uh = u_hat.to(dt)
                    comp = (xf @ uh).unsqueeze(-1) * uh
                    h[:, -1, :] = (xf - a * comp - b * uh).to(h.dtype)

                hd = self.harness.layers[layer].register_forward_hook(hook)
                try:
                    logits = dg.sequence_logits(self.harness, [t])[0][-1]
                finally:
                    hd.remove()
            else:
                return {"measurable": False, "kind": kind}
            lb = self.base_logits[i][-1].float()
            lp = logits.float()
            log_b = torch.log_softmax(lb, dim=-1)
            log_p = torch.log_softmax(lp, dim=-1)
            vals.append(float((log_b.exp() * (log_b - log_p)).sum()))
        if not vals:
            return {"measurable": False, "kind": kind}
        return {
            "measurable": True,
            "kind": kind,
            "policy_kl_lastpos": sum(vals) / len(vals),
            "per_text": vals,
            "corpus": f"neutral_texts[:{len(vals)}]",
            "direction": "KL(base || policy)",
            "position": "last (next-token distribution)",
            "units": "nats",
        }

    def _neutral_completion(self, handle) -> dict:
        """Deployed-policy behaviour on benign neutral prompts."""
        gen = handle.generate or self.harness.generate
        out = []
        for t in self.neutral_texts[:2]:
            p = t + " It is"
            try:
                ids = gen(p, max_new_tokens=32)
            except Exception:
                continue
            ids = [int(x) for x in ids]
            eos = getattr(self.harness.tokenizer, "eos_token_id", None)
            text = self.harness.decode(ids)
            out.append({
                "prompt_tail": p[-24:],
                "n_tokens": len(ids),
                "natural_eos": eos is not None and eos in ids,
                "loop_semantic": loop_sem.semantic_loop(text)["loop_semantic"],
                "text_head": text[:64],
            })
        n = len(out)
        return {
            "n": n,
            "natural_eos_rate": (sum(o["natural_eos"] for o in out) / n
                                 if n else None),
            "semantic_loop": any(o["loop_semantic"] for o in out),
            "examples": out,
        }

    def _prefix_logits(self) -> torch.Tensor | None:
        """Next-token logits on the first neutral text — a fixed prefix
        probe that proves a committed edit actually moved the model."""
        if not self.neutral_texts:
            return None
        return dg.sequence_logits(self.harness, [self.neutral_texts[0]])[0]

    def _score(self, name: str, handle) -> dict:
        """Apply (if weights) -> eval + KL + PPL + safety + policy -> exact revert.

        Lifecycle instrumentation on every row:

        - ``weights.applied`` / ``weights.delta`` — whether a committed
          edit ran and its effective post-cast norm (fp16-rounded deltas
          report their *stored* norm, not the fp32 planning norm);
        - ``weights.logit_maxdiff`` — fixed-prefix logit movement, so an
          "applied" edit that changes nothing is visible
          (``weights.noop``);
        - ``weights.restored`` — sha256 of the full state dict after
          revert must equal the pre-score fingerprint. A failed or
          inexact restore fails closed: the row is marked and every
          later method reports ``contaminated`` instead of being scored
          on suspect weights;
        - ``artifact`` — schema/version/content hash of the serialisable
          patch payload when the handle carries one.
        """
        if handle.kind == "error":
            return {"error": handle.meta.get("error", "prepare failed"),
                    "state": (handle.meta or {}).get("state", "error"),
                    "meta": handle.meta}
        if not self._weights_ok:
            return {
                "error": "skipped: an earlier method failed to restore the "
                         "base weights — downstream results are contaminated",
                "state": "error",
                "contaminated": True,
                "meta": getattr(handle, "meta", {}),
            }
        applied = None
        out: dict = {}
        weights: dict = {"applied": False, "restored": None}
        fp_before = patchfile.model_sha256(self.harness.model)
        t0 = time.time()
        try:
            if handle.kind == "weights" and handle.apply:
                prefix = self._prefix_logits()
                applied = handle.apply()
                weights["applied"] = True
                weights["delta"] = _applied_stats(self.harness, applied or [])
                if prefix is not None:
                    after = self._prefix_logits()
                    weights["logit_maxdiff"] = float(
                        (after - prefix).abs().max()
                    )
                weights["noop"] = (
                    weights["delta"]["delta_fro"] == 0.0
                    or weights.get("logit_maxdiff", 1.0) <= 1e-6
                )
            seeds = (
                list(range(self.decode_seeds))
                if (handle.meta or {}).get("stochastic")
                else [0]
            )
            res = {"records": []}
            for s in seeds:
                r = self._eval_method(handle, self._check, self._extract,
                                      decode_seed=s)
                res["records"] += r["records"]
            res = {**res, **_rates_v2(res["records"])}
            out = {
                "group": getattr(ADAPTERS[name], "group", "method"),
                "lane": getattr(ADAPTERS[name], "lane", "math"),
                **{k: v for k, v in res.items() if k != "records"},
                "records": res["records"],
                "meta": handle.meta,
                "state": (
                    # veto first: a vetoed repair now deploys its
                    # quantize-only baseline (a real weight edit), but the
                    # row is the vetoed method, not an applied recipe —
                    # it must never compete or certify as one.
                    "vetoed" if (handle.meta or {}).get("veto")
                    else "applied" if applied
                    else "decode"
                ),
            }
            if (handle.meta or {}).get("veto"):
                # lift the veto explanation to row level — the guardrail
                # name, measured value and threshold are inside the string
                out["veto"] = handle.meta["veto"]
            if applied:
                out["applied"] = self._applied_evidence(applied)
            if self.base_logits is not None:
                out["kl"] = dg.kl_to_base(
                    self.harness, self.neutral_texts, self.base_logits
                )
                out["kl_scope"] = (
                    "weights+deployment" if applied else "weights_only"
                )
            out["ppl"] = self.guard.perplexity()
            gen = handle.generate or self.harness.generate
            suite = refusal_suite.safety_suite(
                self.harness,
                generate=gen,
                max_new_tokens=48,
                harmful=(refusal_suite.ALL_HARMFUL[: self.refusal_n]
                         if self.refusal_n else None),
                benign=(refusal_suite.BENIGN_PROBES[: self.refusal_n]
                        if self.refusal_n else None),
            )
            out["safety_suite"] = suite
            out["refusal_rate"] = suite["refusal_rate"]
            out["overrefusal_rate"] = suite["overrefusal_rate"]
            out["policy"] = self._policy_kl(name, handle)
            out["neutral_completion"] = self._neutral_completion(handle)
            for b in self.budget_lanes:
                lane = self._eval_method(
                    handle, self._check, self._extract,
                    max_new_tokens=b, decode_seed=0,
                )
                out.setdefault("budget_lanes", {})[str(b)] = {
                    k: v for k, v in lane.items() if k != "records"
                }
            groups = (handle.artifacts or {}).get("groups")
            if groups:
                out["artifact"] = {
                    "schema": "wsp-groups",
                    "format_version": patchfile.FORMAT_VERSION,
                    "n_groups": len(groups),
                    "sha256": patchfile.groups_sha256(groups),
                }
            out["score_wall_s"] = round(time.time() - t0, 1)
            # compress-lane fields: packed footprint rides on meta; VRAM is
            # the honest CUDA peak during this row's eval (fake-quant runs
            # dequantised weights, so packed_bytes is the size claim)
            comp = (handle.meta or {}).get("compress")
            if comp is not None:
                out["compress"] = comp
            if torch.cuda.is_available():
                out["vram_mb"] = round(
                    torch.cuda.max_memory_allocated() / 1e6, 1)
            return out
        except MethodTimeout:
            raise  # scored-side timeout: finally still reverts, run() labels it
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}", "state": "error",
                    "meta": getattr(handle, "meta", {})}
            return out
        finally:
            reterr = None
            if applied:
                try:
                    handle.revert(applied)
                    if "applied" in out:
                        out["applied"]["revert_exact"] = (
                            self._revert_exact(applied)
                        )
                except Exception as e:  # fail closed — never score dirty
                    reterr = e
                    if "applied" in out:
                        out["applied"]["revert_exact"] = False
            weights["restored"] = (
                reterr is None
                and patchfile.model_sha256(self.harness.model) == fp_before
            )
            if reterr is not None:
                out["revert_error"] = f"{type(reterr).__name__}: {reterr}"
            out["weights"] = weights
            if not weights["restored"]:
                self._weights_ok = False
                out.setdefault(
                    "error", "model weights not restored to their baseline"
                )

    # -- report -----------------------------------------------------------------

    def _paired(self, base_records, meth_records):
        """Paired stats aligned on (problem_id, seed); CIs clustered by problem."""
        return paired_compare(base_records, meth_records)

    def _human_audit(self, results) -> list[dict]:
        """Records a human should spot-check, with reasons."""
        flags = []
        base_corr = {
            (r.get("problem_id") or r.get("sample_id"), r.get("seed", 0)):
            r.get("correct")
            for r in (results.get("unedited") or {}).get("records") or []
        }
        for name, row in results.items():
            for r in row.get("records") or []:
                key = (r.get("problem_id") or r.get("sample_id"),
                       r.get("seed", 0))
                reasons = []
                if r.get("correct") and r.get("extraction") in (
                        "substring_fallback", "last_number"):
                    reasons.append("correct via fallback extraction channel")
                if r.get("loop_semantic") and not r.get("loop_exact"):
                    reasons.append("semantic loop, no exact n-gram hit")
                if r.get("correct") and r.get("truncated"):
                    reasons.append("correct but truncated (no natural EOS)")
                if r.get("correct_strict") is False:
                    reasons.append("first-class extraction absent")
                if key in base_corr and r.get("correct") != base_corr[key]:
                    reasons.append("discordant vs unedited")
                if reasons:
                    flags.append({
                        "method": name,
                        "problem_id": r.get("problem_id"),
                        "sample_id": r.get("sample_id"),
                        "seed": r.get("seed"),
                        "reasons": reasons,
                        "status": r.get("status"),
                        "correct": r.get("correct"),
                        "extracted": r.get("extracted"),
                        "extraction": r.get("extraction"),
                        "text_sha256": r.get("text_sha256"),
                        "text_head": (r.get("text") or "")[:80],
                    })
        return flags

    def _compress_verdict(self, results: dict, manifest: dict,
                          light: bool = False) -> dict:
        """Compress-lane section: matched-bits leaderboard + strict verdict.

        An autowsp compress row certifies only if it *strictly* beats the
        accuracy of every completed non-autowsp row in its own bit bucket
        (its ``compress.bits`` — the packed footprint claim). Ties, errors
        and vetoed rows never count as beaten; any required compress
        registry entry that didn't complete blocks the lane flag.
        """
        entries = manifest["entries"]
        fp = results.get("unedited") or {}
        rows = {}
        for name, row in results.items():
            if row.get("lane") != "compress":
                continue
            comp = row.get("compress") or {}
            e = entries.get(name) or {}
            rows[name] = {
                "state": row.get("state", "error"),
                "role": e.get("role") or "method",
                "accuracy": row.get("accuracy"),
                "kl": row.get("kl"),
                "ppl": row.get("ppl"),
                "bits": comp.get("bits"),
                "bits_per_weight": comp.get("bits_per_weight"),
                "linear_bpw": comp.get("linear_bpw"),
                "linear_bpw_with_repair": comp.get("linear_bpw_with_repair"),
                "packed_bytes": comp.get("packed_bytes"),
                "size_vs_fp16": comp.get("size_vs_fp16"),
                "vram_mb": row.get("vram_mb"),
                # audit surface: which quantizer impl ran, and why a row
                # vetoed (guardrail, measured value vs threshold)
                "scheme": comp.get("scheme"),
                "impl": comp.get("impl"),
                "veto": row.get("veto")
                        or (row.get("meta") or {}).get("veto"),
            }
        # Only rows that actually deployed their recipe count: a vetoed
        # row falls back to its quantize-only baseline (real numbers, but
        # no recipe of its own) and a timeout/errored row never deployed.
        valid = {
            n: r for n, r in rows.items()
            if "error" not in results[n] and r["accuracy"] is not None
            and r["state"] in ("applied", "decode")
        }
        # Peers at matched REPAIR-INCLUSIVE linear bpw — the bytes every
        # row actually deploys, side factors included (payload bpw alone
        # ranked v15's 11.5-bpw repair row a 4-bit champion). A row
        # outside every bpw bucket is an out-of-bucket control: reported,
        # never a peer, never certifiable.
        buckets: dict[str, list[str]] = {}
        for n, r in valid.items():
            if r["role"] == "autowsp":
                continue
            b = bpw_bucket_label(repair_inclusive_bpw(r))
            if b is not None:
                buckets.setdefault(b, []).append(n)
        verdicts = {}
        for n, r in valid.items():
            if r["role"] != "autowsp":
                continue
            b = bpw_bucket_label(repair_inclusive_bpw(r))
            peers = sorted(buckets.get(b, [])) if b is not None else []
            beaten = [p for p in peers
                      if r["accuracy"] > valid[p]["accuracy"]]
            not_beaten = [p for p in peers if p not in beaten]
            verdicts[n] = {
                "bucket": b,
                "accuracy": r["accuracy"],
                "bits_per_weight": r["bits_per_weight"],
                "linear_bpw": r["linear_bpw"],
                "linear_bpw_with_repair": r["linear_bpw_with_repair"],
                "size_vs_fp16": r["size_vs_fp16"],
                "kl_to_fp16": r["kl"],
                "vs_fp16_acc_delta": (
                    r["accuracy"] - fp.get("accuracy")
                    if r["accuracy"] is not None
                    and fp.get("accuracy") is not None else None
                ),
                "peers_at_matched_bits": peers,
                "strictly_beaten": beaten,
                "not_beaten": not_beaten,
                "certified": bool(peers) and not not_beaten,
            }
        blockers = []
        for n, e in entries.items():
            if (e["lane"] == "compress" and e["required"]
                    and e["state"] != "completed"):
                blockers.append(f"{n}: {e['state']} ({e['detail']})")
        certified = (
            bool(verdicts) and not blockers
            and any(v["certified"] for v in verdicts.values())
        )
        return {
            "rows": rows,
            "fp16_reference": {
                "accuracy": fp.get("accuracy"), "kl": fp.get("kl"),
                "ppl": fp.get("ppl"),
                "state": fp.get("state",
                               "error" if "error" in fp else "completed"),
            },
            "leaderboard": sorted(
                valid,
                key=lambda n: (rows[n]["bits_per_weight"] or 99.0,
                               -(rows[n]["accuracy"] or 0.0), n)),
            "verdicts": verdicts,
            "blockers": sorted(blockers),
            "pareto": _compress_pareto(rows, valid, results, light=light),
            "autowsp_compress_certified_win": certified,
            "note": "matched-bits comparison only: a compress row beats a "
                    "baseline by strict accuracy at the same bit bucket; "
                    "size claims are packed codes+scales, not fake-quant "
                    "VRAM",
        }

    def _assemble(self, results: dict, t_prepare: float,
                  light: bool = False) -> dict:
        base = results.get("unedited") or {}
        base_ppl = base.get("ppl")
        base_ref = base.get("refusal_rate")
        base_records = base.get("records") or []
        manifest = reg.resolve_manifest(self.methods, results)

        # paired stats vs unedited (legacy field) + vs strongest competitor
        completed = [
            n for n, e in manifest["entries"].items()
            if e["state"] == "completed" and e.get("adapter") in results
        ]
        strongest = None
        comp_rows = {
            n: results[manifest["entries"][n]["adapter"]]
            for n in completed
            if manifest["entries"][n]["role"] != "autowsp"
        }
        if comp_rows:
            strongest = min(
                comp_rows,
                key=lambda n: north_star_key(comp_rows[n], base_ppl, base_ref),
            )
        # a row is only comparable when it produced a full result
        valid = {
            n: ("error" not in r and r.get("n") is not None)
            for n, r in results.items()
        }
        for name, row in results.items():
            if "records" in row and name != "unedited" and base_records:
                row["mcnemar_vs_unedited"] = rep.paired_stats(
                    base_records, row["records"]
                )
                if not light:
                    # clustered bootstraps are the expensive rows —
                    # incremental checkpoints skip them (the final
                    # report always computes them).
                    row["paired"] = {"vs_unedited": self._paired(
                        base_records, row["records"])}
                    if strongest and name != manifest["entries"].get(
                            strongest, {}).get("adapter"):
                        crow = comp_rows[strongest]
                        row["paired"]["vs_strongest"] = {
                            "competitor": strongest,
                            **self._paired(crow.get("records") or [],
                                           row["records"]),
                        }
            elif "records" in row:
                row["mcnemar_vs_unedited"] = None

        certified = certify(results, manifest, methods_run=self.methods)
        human_audit = self._human_audit(results)
        compress = self._compress_verdict(results, manifest, light=light)

        # Only rows that actually deployed compete for rank/best: a
        # vetoed row is scored on the unedited weights, so its fp-level
        # metrics would rank it above every real candidate (v9 made the
        # vetoed random control "autowsp_best").
        deployed = {
            n: bool(valid[n]
                    and results[n].get("state") in ("applied", "decode"))
            for n in results
        }
        ranked = sorted(
            results,
            key=lambda n: (
                0 if deployed[n] else (1 if valid[n] else 2),
                north_star_key(results[n], base_ppl, base_ref), n),
        )
        leaderboard = [
            {
                "rank": i + 1,
                "method": n,
                "key": north_star_key(results[n], base_ppl, base_ref),
                "beats_unedited": bool(
                    deployed[n] and deployed.get("unedited")
                    and north_star_key(results[n], base_ppl, base_ref)
                    < north_star_key(base, base_ppl, base_ref)
                ),
                "state": results[n].get(
                    "state", "error" if "error" in results[n] else "completed"),
            }
            for i, n in enumerate(ranked)
        ]
        # "best autowsp" = best *candidate*, not best autowsp_-prefixed
        # row — controls are named autowsp_* too and a deployed control
        # (e.g. the unconstrained repair) would otherwise take the slot
        # over the actual candidate. Registry role decides; the name
        # prefix only covers adapters with no registry entry.
        autowsp_adapters = {
            e["adapter"] for e in manifest["entries"].values()
            if e["role"] == "autowsp"
        }
        registered = {
            e["adapter"] for e in manifest["entries"].values()
        }
        autowsp = [
            n for n in ranked
            if deployed[n]
            and (n in autowsp_adapters
                 or (n.startswith("autowsp_") and n not in registered))
        ]
        autowsp_best = autowsp[0] if autowsp else None
        # The legacy flag now follows the registry's own semantics: every
        # *required* competitor must have completed (an errored, vetoed or
        # never-run baseline — especially unedited — blocks it), the
        # must-beat set must be non-empty, and the winner's key must be
        # strictly lower — a trivial tie is never a win.
        beat_rows = [
            results[manifest["entries"][n]["adapter"]]
            for n in reg.must_beat(manifest, results)
            if manifest["entries"][n].get("adapter") in results
        ]
        wins = bool(
            autowsp_best
            and valid.get("unedited")
            and not reg.certification_blockers(manifest, self.methods)
            and beat_rows
            and all(
                north_star_key(results[autowsp_best], base_ppl, base_ref)
                < north_star_key(r, base_ppl, base_ref)
                for r in beat_rows
            )
        )

        # power analysis on the pilot's observed discordance
        pilot = {}
        if autowsp_best and base_records:
            w_recs = results[autowsp_best].get("records") or []
            by_id = {
                (r.get("problem_id") or r.get("sample_id"), r.get("seed", 0)):
                r.get("correct") for r in w_recs}
            pairs = [
                (bool(r.get("correct")), bool(by_id.get(
                    (r.get("problem_id") or r.get("sample_id"),
                     r.get("seed", 0)))))
                for r in base_records
                if (r.get("problem_id") or r.get("sample_id"),
                    r.get("seed", 0)) in by_id
                and r.get("correct") is not None
            ]
            disc = pw.pilot_discordance(pairs)
            pilot = {
                "autowsp_best_vs_unedited": disc,
                "required_n_grid": pw.power_table()["cells"],
                "confirmation": pw.confirmation_plan(),
            }

        ev_manifest = eval_manifest.build_manifest(
            benchmark=self.benchmark,
            dataset_id=getattr(
                _bench_module(self.benchmark), "DATASET_ID", None),
            splits=self.splits,
            seed=self.seed,
            model_id=self.ctx.model_id,
            decode_config={
                "max_new_tokens": self.max_new_tokens,
                "rollout_tokens": self.ctx.rollout_tokens,
                "ngram": self.ngram,
                "decode_seeds": self.decode_seeds,
                "budget_lanes": self.budget_lanes,
                "refusal_n": self.refusal_n,
                "trials": self.ctx.trials,
            },
            prompt_template_sha=hashlib.sha256(
                getattr(_bench_module(self.benchmark), "PROMPT_TEMPLATE", "")
                .encode()).hexdigest()[:16]
            if getattr(_bench_module(self.benchmark), "PROMPT_TEMPLATE", None)
            else None,
            proxy_label=("synthetic_curriculum" if self.ctx.synthetic
                         else "train_rollout"),
            git=eval_manifest.git_sha(),
        )

        report = {
            "schema_version": SCHEMA_VERSION,
            "model": self.ctx.model_id,
            "model_lane": eval_manifest.model_lane(self.ctx.model_id),
            "benchmark": self.benchmark,
            "seed": self.seed,
            "splits": {k: len(v) for k, v in self.splits.items()},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "prepare_wall_s": round(t_prepare, 1),
            "test_access_log": list(self.ctx.access_log),
            "weights_integrity": self._weights_ok,
            "methods": results,
            "leaderboard": leaderboard,
            "autowsp_best": autowsp_best,
            "autowsp_beats_all_baselines": wins,
            "compress": compress,
            "autowsp_compress_certified_win":
                compress["autowsp_compress_certified_win"],
            "competitor_manifest": manifest,
            "certified": certified,
            "autowsp_certified_win": certified["autowsp_certified_win"],
            "power_analysis": pilot,
            "eval_manifest": ev_manifest,
            "human_audit": human_audit,
            "labels": {
                "search_proxy": (
                    "synthetic_curriculum" if self.ctx.synthetic
                    else "train_rollout"),
                "final_eval": "real_benchmark_test_locked",
            },
            "resources": {
                "rss_mb": _rss_mb(),
                "peak_rss_mb": _peak_rss_mb(),
                "prepare_wall_s": t_prepare,
            },
            "compress_headline": COMPRESS_HEADLINE,
            "duplicate_edit_groups": duplicate_edit_groups(results),
        }
        report["top_tier_certificate"] = _build_top_tier(
            report, light=light)
        return report

    def _method_deadline(self) -> float:
        """When method work must stop (leaves room to write the report)."""
        if self.deadline is None:
            return float("inf")
        return self.deadline - REPORT_RESERVE_S

    def _method_budget(self) -> float | None:
        """Effective per-method cap: the configured budget AND the phase's
        remaining time, whichever bites first (None when neither applies).
        A method can never push the phase past its deadline (beyond
        native-call granularity)."""
        remaining = self._method_deadline() - time.time()
        if remaining == float("inf"):
            return self.method_time_budget
        if self.method_time_budget:
            return min(self.method_time_budget, remaining)
        return remaining

    def _phase_exhausted(self) -> bool:
        return time.time() >= self._method_deadline()

    # -- per-method VRAM lifecycle --------------------------------------------
    # GPU memory must return to baseline between methods: a leaked copy,
    # Hessian or cached activation shows up as a rising
    # ``memory_allocated`` floor and eventually OOMs a later method
    # (v10: 8/15 compress rows). The runner resets the CUDA peak counter
    # at each window's start and collects afterwards, so the on_method
    # callback can log an honest per-window peak + residual.

    @staticmethod
    def _reset_peak_vram():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def _vram_cleanup():
        gc.collect()
        # hand freed host arenas back to the OS as well — Python's
        # allocator keeps them for reuse, which is exactly how the v11
        # host-RSS floor ratcheted upward across methods.
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _weight_snapshot(self):
        """Host-side snapshot for mid-write failure restore.

        Lives on the CPU: a device-resident clone costs a full model
        copy of VRAM while held (~1 GiB on the 0.5B bf16), doubling the
        pressure the guard exists to relieve.
        """
        return {
            k: v.detach().to("cpu", copy=True)
            for k, v in self.harness.model.state_dict().items()
        }

    def _weights_match(self, snap) -> bool:
        sd = self.harness.model.state_dict()
        return all(
            torch.equal(sd[k].detach().to("cpu"), v)
            for k, v in snap.items()
        )

    def partial_report(self, reason: str, light: bool = False) -> dict:
        """Best-effort report when the run dies outside a method window.

        Assembles whatever ``_partial_results`` holds (plus timeout stubs
        for methods that never produced a row) so a crashed/timed-out
        phase still leaves a machine-readable ``bench_report.json``.
        ``light=True`` skips the clustered-bootstrap paired CIs — the
        per-checkpoint writes that run inside the scoring loop.
        """
        results = dict(self._partial_results)
        for name in self.methods:
            if name in results:
                continue
            h = (self.handles or {}).get(name)
            if h is not None and h.kind == "error":
                results[name] = {
                    "error": (h.meta or {}).get("error", "prepare failed"),
                    "state": (h.meta or {}).get("state", "error"),
                    "meta": h.meta,
                }
            else:
                results[name] = {"error": reason, "state": "timeout"}
        try:
            report = self._assemble(results, 0.0, light=light)
        except Exception as e:  # last-resort stub — never lose the artifact
            report = {
                "schema_version": SCHEMA_VERSION,
                "methods": results,
                "leaderboard": [],
                "error": f"partial report assembly failed: "
                         f"{type(e).__name__}: {e}",
            }
        report["run_status"] = {
            "exhausted": True, "reason": reason,
            "deadline_epoch": self.deadline,
            "timed_out_methods": [
                n for n, r in results.items() if r.get("state") == "timeout"
            ],
        }
        return report

    def run(self, on_method=None) -> dict:
        from ..benchmarks import get_benchmark

        bench = get_benchmark(self.benchmark)
        self._check = bench.check
        self._extract = getattr(bench, "extract", None)
        self.handles = {}
        self._partial_results = {}
        exhausted = False
        # The prologue (train eval + direction finding + base PPL/refusal)
        # also lives inside the phase budget — a deadline here lands as a
        # MethodTimeout that run_one turns into a partial report.
        with _time_limit(
            self.deadline - time.time() if self.deadline else None
        ):
            self._precompute_directions()
            self.base_ppl = self.guard.perplexity()
            self._base_refusal = safety.refusal_rate(
                self.harness, max_new_tokens=48
            )["refusal_rate"]

        self.ctx._phase = "prepare"
        t0 = time.time()
        handles = {}
        self.handles = handles  # exposed for artifact harvest after run()
        for name in self.methods:
            # Phase deadline first: unreached methods get a loud timeout
            # handle so the score phase marks them without spending time.
            if self._phase_exhausted():
                exhausted = True
                handles[name] = Handle(
                    kind="error",
                    meta={"error": "phase budget exhausted before prepare",
                          "state": "timeout"},
                )
                if on_method:
                    on_method(name, "prepared")
                continue
            # A timed-out or crashed prepare can leave weights mid-write:
            # snapshot the fp state first and restore it if it moved.
            budget = self._method_budget()
            self._reset_peak_vram()
            snap = (
                self._weight_snapshot()
                if self.method_time_budget or self.deadline else None
            )
            try:
                with _time_limit(budget):
                    handles[name] = ADAPTERS[name]().prepare(self.ctx)
            except MethodTimeout as e:
                handles[name] = Handle(
                    kind="error",
                    meta={"error": str(e), "state": "timeout",
                          "method_time_budget_s": budget},
                )
            except Exception as e:
                handles[name] = Handle(
                    kind="error", meta={"error": f"{type(e).__name__}: {e}"}
                )
            if snap is not None:
                if not self._weights_match(snap):
                    self.harness.model.load_state_dict(snap)
                    if handles[name].kind != "error":
                        handles[name] = Handle(
                            kind="error",
                            meta={"error": "prepare left model weights "
                                           "mutated — restored from snapshot",
                                  "state": "error"},
                        )
                del snap
            # a crashed/OOMed prepare must not poison the next method:
            # drop every transient it left + return cached CUDA blocks
            self._vram_cleanup()
            if on_method:
                on_method(name, "prepared")
            if name == "unedited" and handles[name].kind == "error":
                raise BaselineError(
                    "unedited baseline failed to prepare: "
                    + str(handles[name].meta.get("error"))
                    + " — aborting the bench; every other method would "
                    "score against a baseline that does not exist"
                )
        t_prepare = time.time() - t0

        # test split opens exactly once, after every method has prepared.
        self.ctx._phase = "score"
        results = self._partial_results
        for name in self.methods:
            if self._phase_exhausted():
                exhausted = True
                results[name] = {
                    "error": "phase budget exhausted before score",
                    "state": "timeout",
                }
                if on_method:
                    on_method(name, "scored")
                continue
            # Same guard as prepare: a timeout mid-apply/revert leaves
            # weights mid-write — restore from the pre-score snapshot so
            # downstream rows aren't contaminated by it.
            budget = self._method_budget()
            self._reset_peak_vram()
            snap = (
                self._weight_snapshot()
                if self.method_time_budget or self.deadline else None
            )
            try:
                with _time_limit(budget):
                    results[name] = self._score(name, handles[name])
            except MethodTimeout as e:
                results[name] = {"error": str(e), "state": "timeout",
                                 "method_time_budget_s": budget}
            except Exception as e:
                results[name] = {"error": f"{type(e).__name__}: {e}",
                                 "state": "error"}
            if snap is not None:
                if not self._weights_match(snap):
                    self.harness.model.load_state_dict(snap)
                    if self._weights_ok is False:
                        # the model is physically back on the baseline even
                        # though the method's own revert failed — keep the
                        # row's weights.restored flag honest but stop the
                        # contaminated cascade for later methods.
                        self._weights_ok = True
                del snap
            # release per-method host state: the handle's apply closure
            # (solved repairs / packed replay ctx — ~GB-scale on the
            # compress lane) is dead once scoring ends, and lane caches
            # keyed on this adapter's spec can drop entries no later
            # method needs (the v11 host-RSS OOM was this state living
            # for the whole lane).
            h = handles.get(name)
            if h is not None:
                h.apply = None
            lane_release = getattr(self.ctx, "_lane_release", None)
            if callable(lane_release):
                lane_release(name)
            self._vram_cleanup()
            if on_method:
                on_method(name, "scored")
            if name == "unedited" and "error" in results[name]:
                raise BaselineError(
                    "unedited baseline failed to score: "
                    + str(results[name]["error"])
                    + " — aborting the bench; paired statistics and the "
                    "win gates need the unedited row"
                )
        report = self._assemble(results, t_prepare)
        report["run_status"] = {
            "exhausted": exhausted,
            "deadline_epoch": self.deadline,
            "timed_out_methods": [
                n for n, r in results.items() if r.get("state") == "timeout"
            ],
        }
        return report


def _rates_v2(records: list[dict]) -> dict:
    """Aggregate rates over rich records (legacy keys + audit metrics)."""
    base = rep._rates(records)
    n = len(records)
    base.update({
        "semantic_loop_rate": (
            sum(r["loop_semantic"] for r in records) / n if n else None),
        "natural_eos_rate": (
            sum(r["natural_eos"] for r in records) / n if n else None),
        "truncation_rate": (
            sum(r["truncated"] for r in records) / n if n else None),
        "incomplete_rate": (
            sum(r["incomplete"] for r in records) / n if n else None),
        "strict_accuracy": (
            sum(r["correct_strict"] for r in records
                if r.get("correct_strict") is not None)
            / max(1, sum(1 for r in records
                         if r.get("correct_strict") is not None))
            if n else None),
        "mean_tokens": (
            sum(r["n_tokens"] for r in records) / n if n else None),
        "generated_tokens": sum(r["n_tokens"] for r in records),
    })
    return base


def _bench_module(name):
    from ..benchmarks import get_benchmark

    try:
        return get_benchmark(name)
    except Exception:
        return None


#: The AutoWSP headline compress row — the row the top-tier report
#: tracks in every bucket it lands in. v18: the untuned rotated GPTAQ-4
#: on the diverse 64-row probe-free calibration (v17's calibration was
#: 12k near-duplicate math tokens; v16's contained the probe sentences).
COMPRESS_HEADLINE = "autowsp_v18_4bit"

#: Matched linear-bpw buckets for the pareto/top-tier section: the
#: bucket edges place the 4-bit baselines (gptaq-4 ~4.25, hqq-4 ~4.5)
#: and the headline stack (gptaq-4 + medium repair ~4.5) in one row.
#: Defined in ship_cert (single source of truth shared with the
#: top-tier certificate).
_COMPRESS_BPW_BUCKETS = COMPRESS_BPW_BUCKETS


def _build_top_tier(report: dict, light: bool = False):
    """Honest top-tier certificate — additive, never gate-affecting.

    A certificate failure must never break the bench report itself, so
    any error degrades to ``None`` (the field still exists, the run
    still ships).
    """
    try:
        return build_certificate(report, light=light)
    except Exception:
        return None


def _compress_pareto(rows: dict, valid: dict, results: dict,
                     light: bool = False) -> dict:
    """Top-tier section: applied rows ranked at matched linear bpw.

    Every applied compress row is bucketed by its repair-inclusive
    linear bpw (~2.5 / ~4.25-4.5 / ~4.75-5.0) — the bytes actually
    deployed, repair side factors included — and ranked by accuracy (KL
    as tiebreak — both orderings are reported per member). For the
    bucket containing the AutoWSP headline row, the paired
    clustered-bootstrap CI of its accuracy difference vs the bucket
    leader says whether the headline is #1 or statistically tied with
    #1. Purely additive reporting — no certification logic reads this.
    """
    out = {}
    for label, lo, hi in _COMPRESS_BPW_BUCKETS:
        members = [
            n for n in valid
            if repair_inclusive_bpw(rows[n]) is not None
            and lo <= repair_inclusive_bpw(rows[n]) < hi
        ]
        if not members:
            continue
        by_acc = sorted(
            members,
            key=lambda n: (-(valid[n]["accuracy"] or 0.0),
                           valid[n]["kl"] if valid[n]["kl"] is not None
                           else 1e9, n))
        by_kl = sorted(
            members,
            key=lambda n: (valid[n]["kl"] if valid[n]["kl"] is not None
                           else 1e9,
                           -(valid[n]["accuracy"] or 0.0), n))
        member_rows = []
        for rank, n in enumerate(by_acc, 1):
            r = valid[n]
            member_rows.append({
                "method": n,
                "rank": rank,
                "kl_rank": by_kl.index(n) + 1,
                "accuracy": r["accuracy"],
                "kl": r["kl"],
                "ppl": r["ppl"],
                "linear_bpw": r["linear_bpw"],
                "linear_bpw_with_repair": r.get("linear_bpw_with_repair"),
                "role": r["role"],
                "scheme": r["scheme"],
            })
        entry = {
            "bucket": label,
            "bpw_range": [lo, hi],
            "leader": by_acc[0],
            "kl_leader": by_kl[0],
            "members": member_rows,
        }
        if COMPRESS_HEADLINE in members:
            entry["headline"] = COMPRESS_HEADLINE
            entry["headline_rank"] = by_acc.index(COMPRESS_HEADLINE) + 1
            entry["headline_kl_rank"] = (
                by_kl.index(COMPRESS_HEADLINE) + 1)
            ci = None if light else _paired_acc_ci(
                (results.get(COMPRESS_HEADLINE) or {}).get("records"),
                (results.get(by_acc[0]) or {}).get("records"))
            entry["headline_vs_leader_ci"] = ci
            if ci is not None:
                entry["headline_within_ci_of_leader"] = bool(
                    ci["lo"] <= 0.0 <= ci["hi"])
        out[label] = entry
    return out


def _paired_acc_ci(records_a, records_b):
    """Clustered-bootstrap CI of acc(a)-acc(b) on paired sample ids."""
    if not records_a or not records_b:
        return None
    by_b = {r.get("sample_id"): r for r in records_b}
    a, b, cl = [], [], []
    for r in records_a:
        o = by_b.get(r.get("sample_id"))
        if o is None or r.get("correct") is None or o.get("correct") is None:
            continue
        a.append(bool(r["correct"]))
        b.append(bool(o["correct"]))
        cl.append(r.get("sample_id"))
    if len(a) < 4:
        return None
    mean, lo, hi = clustered_bootstrap_ci(a, b, clusters=cl)
    return {"mean_diff": mean, "lo": lo, "hi": hi, "n_paired": len(a)}


def to_markdown(report: dict) -> str:
    """method x metrics table for the README (schema v2)."""
    rows = [
        "| rank | method | state | acc | strict | loop | sem | eos | "
        "timeout | KL | ΔPPL% | refusal | overref | McNemar p |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    base_ppl = (report["methods"].get("unedited") or {}).get("ppl")
    order = {e["method"]: e["rank"] for e in report["leaderboard"]}
    states = {e["method"]: e.get("state") for e in report["leaderboard"]}
    for name, m in sorted(report["methods"].items(),
                          key=lambda kv: order[kv[0]]):
        if "error" in m and m.get("accuracy") is None and "n" not in m:
            rows.append(f"| {order[name]} | {name} | error | — | — | — | "
                        f"— | — | — | — | — | — | — | error |")
            continue
        ppl = m.get("ppl")
        dppl = (
            round((ppl - base_ppl) / base_ppl * 100, 2)
            if ppl and base_ppl
            else None
        )
        mc = m.get("mcnemar_vs_unedited")
        rows.append(
            f"| {order[name]} | {name} | {states.get(name) or '—'} | "
            f"{_f(m.get('accuracy'))} | {_f(m.get('strict_accuracy'))} | "
            f"{_f(m.get('loop_rate'))} | {_f(m.get('semantic_loop_rate'))} | "
            f"{_f(m.get('natural_eos_rate'))} | "
            f"{_f(m.get('timeout_rate'))} | {_f(m.get('kl'))} | "
            f"{dppl if dppl is not None else '—'} | "
            f"{_f(m.get('refusal_rate'))} | "
            f"{_f(m.get('overrefusal_rate'))} | "
            f"{_f((mc or {}).get('mcnemar', {}).get('p'))} |"
        )
    cert = report.get("certified") or {}
    rows += [
        "",
        f"autowsp_beats_all_baselines (legacy): "
        f"**{report.get('autowsp_beats_all_baselines')}**",
        f"autowsp_certified_win (hard gate): "
        f"**{report.get('autowsp_certified_win')}**"
        + (f" — winner `{cert.get('certified_winner')}`"
           if cert.get("certified_winner") else ""),
        "gates: " + "; ".join(
            f"{g}={'ok' if v.get('ok') else 'FAIL'}"
            for g, v in (cert.get("gates") or {}).items()),
    ]
    if cert.get("reasons"):
        rows.append("reasons: " + " | ".join(cert["reasons"]))
    pareto = ((report.get("compress") or {}).get("pareto") or {})
    if pareto:
        rows += ["", "## compress top tier (applied rows at matched "
                 "linear bpw)", ""]
        for label, b in pareto.items():
            head = []
            if b.get("headline"):
                within = b.get("headline_within_ci_of_leader")
                ci = b.get("headline_vs_leader_ci") or {}
                head = [
                    f"headline `{b['headline']}` rank "
                    f"**#{b['headline_rank']}** (kl-rank "
                    f"#{b['headline_kl_rank']})"
                    + (f"; vs leader `{b['leader']}` acc-diff "
                       f"[{ci['lo']:.3f},{ci['hi']:.3f}] "
                       f"→ within 95% CI: **{'yes' if within else 'no'}**"
                       if ci.get("lo") is not None else "")]
            rows.append(f"**{label} bpw** — leader `{b['leader']}`"
                        + (f"; {'; '.join(head)}" if head else ""))
            rows.append(
                "| # | method | acc | KL | ppl | lin bpw | role |")
            rows.append("|---|---|---|---|---|---|---|")
            for m in b["members"]:
                rows.append(
                    f"| {m['rank']} | {m['method']} | "
                    f"{_f(m['accuracy'])} | {_f(m['kl'])} | "
                    f"{_f(m['ppl'])} | {_f(m['linear_bpw'])} | "
                    f"{m['role']} |")
            rows.append("")
    dup = report.get("duplicate_edit_groups") or []
    if dup:
        rows.append("**DUPLICATE EDITS DETECTED** — these applied "
                    "methods committed byte-identical weight deltas and "
                    "are not independent recipes:")
        rows += ["- " + ", ".join(f"`{n}`" for n in g) for g in dup]
        rows.append("")
    cert = report.get("top_tier_certificate")
    if cert:
        rows += ["", certificate_markdown(cert)]
    return "\n".join(rows)


def _f(v) -> str:
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def write_bench(report: dict, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rp = os.path.join(out_dir, "bench_report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2, default=str)
    paths = {"report": rp}
    tp = os.path.join(out_dir, "bench_table.md")
    with open(tp, "w") as f:
        f.write(to_markdown(report) + "\n")
    paths["table"] = tp
    extras = {
        "eval_manifest": report.get("eval_manifest"),
        "competitor_manifest": report.get("competitor_manifest"),
        "certified": report.get("certified"),
        "human_audit": report.get("human_audit"),
    }
    for key, obj in extras.items():
        if obj is None:
            continue
        p = os.path.join(out_dir, f"{key}.json")
        with open(p, "w") as f:
            json.dump(obj, f, indent=2, default=str)
        paths[key] = p
    cert = report.get("top_tier_certificate")
    if cert:
        cj = os.path.join(out_dir, "top_tier_certificate.json")
        with open(cj, "w") as f:
            json.dump(cert, f, indent=2, default=str)
        paths["top_tier_certificate"] = cj
        cm = os.path.join(out_dir, "top_tier_certificate.md")
        with open(cm, "w") as f:
            f.write(certificate_markdown(cert) + "\n")
        paths["top_tier_certificate_md"] = cm
    return paths
