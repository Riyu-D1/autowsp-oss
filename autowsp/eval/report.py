"""Eval protocol runner: baselines, paired stats, side checks, report.json.

Baselines always run so an edit is never credited for what a decode setting
would have done anyway (the hedwigai analysis showed most of the WSP gain was
loop removal: with thinking off the base model nearly matched the edit, and a
forced cut-off recovered a third of it). For non-thinking models the
equivalent decode baseline is a short direct-answer decode on
``prompt_direct`` (no step-by-step scaffold); ``forced_cutoff`` truncates the
standard decode and scores whatever answer the truncated text contains.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from ..core import diagnostics as dg
from . import sidebench
from .stats import mcnemar_pvalue, paired_bootstrap_ci


@dataclass
class BaselineConfig:
    name: str
    prompt_field: str = "prompt"
    max_new_tokens: int | None = None  # None -> caller default


#: Baselines that always run. ``direct_decode`` is the thinking-off
#: equivalent for models without a thinking mode: a short direct-answer
#: prompt with a small decode budget.
BASELINE_CONFIGS = [
    BaselineConfig("unedited"),
    BaselineConfig("direct_decode", prompt_field="prompt_direct", max_new_tokens=64),
    BaselineConfig("forced_cutoff", max_new_tokens=48),
]


def _rates(records: list[dict]) -> dict:
    n = len(records)
    scored = [r for r in records if r["correct"] is not None]
    return {
        "n": n,
        "accuracy": (
            sum(r["correct"] for r in scored) / len(scored) if scored else None
        ),
        "loop_rate": sum(r["status"] == dg.LOOP for r in records) / n if n else None,
        "timeout_rate": (
            sum(r["status"] == dg.TIMEOUT for r in records) / n if n else None
        ),
        "pass_rate": sum(r["status"] == dg.PASS for r in records) / n if n else None,
        "n_loop": sum(r["status"] == dg.LOOP for r in records),
        "n_timeout": sum(r["status"] == dg.TIMEOUT for r in records),
        "n_pass": sum(r["status"] == dg.PASS for r in records),
        "records": records,
    }


def evaluate(
    harness,
    samples: list[dict],
    check=None,
    *,
    prompt_field: str = "prompt",
    max_new_tokens: int = 256,
    ngram: int = 8,
    min_repeats: int = 3,
    keep_ids: bool = False,
) -> dict:
    """Generate on each sample, classify pass/loop/timeout, score correctness.

    Returns rates plus per-sample records (``sample_id``, ``status``,
    ``correct``) — enough for paired statistics against a later eval on the
    same split. With ``keep_ids`` the records also carry ``prompt`` and
    ``generated_ids`` so callers can reconstruct full sequences for
    direction finding.
    """
    eos = getattr(harness.tokenizer, "eos_token_id", None)
    prompts = [(s.get(prompt_field) or s["prompt"]) for s in samples]
    gen_batch = getattr(harness, "generate_batch", None)
    new_ids_all = (
        gen_batch(prompts, max_new_tokens=max_new_tokens)
        if gen_batch
        else [harness.generate(p, max_new_tokens=max_new_tokens) for p in prompts]
    )
    records = []
    for s, prompt, new_ids in zip(samples, prompts, new_ids_all):
        status = dg.classify_generation(
            new_ids, eos, max_new_tokens, ngram=ngram, min_repeats=min_repeats
        )
        text = harness.decode(new_ids)
        rec = {
            "sample_id": s.get("sample_id"),
            "status": status,
            "correct": bool(check(text, s["answer"])) if check else None,
        }
        if keep_ids:
            rec["prompt"] = prompt
            rec["generated_ids"] = [int(t) for t in new_ids]
        records.append(rec)
    return _rates(records)


def run_baselines(
    harness,
    samples: list[dict],
    check,
    *,
    max_new_tokens: int = 256,
    configs: list[BaselineConfig] | None = None,
) -> dict[str, dict]:
    """Run every baseline decode config on the same split."""
    out = {}
    for cfg in configs or BASELINE_CONFIGS:
        tokens = cfg.max_new_tokens or max_new_tokens
        out[cfg.name] = evaluate(
            harness,
            samples,
            check,
            prompt_field=cfg.prompt_field,
            max_new_tokens=tokens,
        )
    return out


def _paired(records_a: list[dict], records_b: list[dict], key: str):
    """Align two record lists on sample_id; return parallel value lists."""
    by_id_b = {r["sample_id"]: r for r in records_b}
    a_vals, b_vals = [], []
    for r in records_a:
        other = by_id_b.get(r["sample_id"])
        if other is None or r[key] is None or other[key] is None:
            continue
        a_vals.append(r[key])
        b_vals.append(other[key])
    return a_vals, b_vals


def paired_stats(base_records: list[dict], edit_records: list[dict]) -> dict:
    """Bootstrap CIs for accuracy/loop-rate deltas + McNemar on correctness.

    Compares the edited model against the ``unedited`` baseline on the same
    samples — the pairing is what makes the comparison honest.
    """
    base_corr, edit_corr = _paired(
        base_records, edit_records, "correct"
    )
    base_loop = [r["status"] == dg.LOOP for r in base_records]
    by_id = {r["sample_id"]: r["status"] for r in edit_records}
    edit_loop = [by_id.get(r["sample_id"], "") == dg.LOOP for r in base_records]

    acc_diff, acc_lo, acc_hi = paired_bootstrap_ci(
        [float(c) for c in base_corr], [float(c) for c in edit_corr]
    )
    loop_diff, loop_lo, loop_hi = paired_bootstrap_ci(
        [float(x) for x in base_loop], [float(x) for x in edit_loop]
    )
    b = sum(1 for x, y in zip(base_corr, edit_corr) if x and not y)
    c = sum(1 for x, y in zip(base_corr, edit_corr) if not x and y)
    return {
        "n_paired": len(base_corr),
        "accuracy_diff": acc_diff,
        "accuracy_diff_ci95": [acc_lo, acc_hi],
        "loop_rate_diff": loop_diff,
        "loop_rate_diff_ci95": [loop_lo, loop_hi],
        "mcnemar": {"b": b, "c": c, "p": mcnemar_pvalue(b, c)},
    }


def run_side_checks(
    harness,
    *,
    guard=None,
    mmlu_n: int = 24,
    max_new_tokens: int = 256,
    neutral_texts: list[str] | None = None,
    base_logits: list | None = None,
) -> dict:
    """Side benchmarks. Each entry is a result dict or {"skipped": reason}.

    - ``ifeval_lite``: built-in instruction-following checks (always offline)
    - ``mmlu``: subject subset, skipped gracefully without network
    - ``wikitext_ppl``: current perplexity (and baseline if a Guardrail is given)
    - ``kl_to_base``: mean token-level KL(base || edited) on neutral prompts;
      requires ``base_logits`` captured before any edit
    """
    out: dict = {}

    try:
        res = evaluate(
            harness,
            sidebench.IFEVAL_LITE,
            sidebench.check_ifeval,
            max_new_tokens=max_new_tokens,
        )
        out["ifeval_lite"] = {k: v for k, v in res.items() if k != "records"}
    except Exception as e:  # pragma: no cover - defensive
        out["ifeval_lite"] = {"skipped": f"{type(e).__name__}: {e}"}

    try:
        samples = sidebench.mmlu_samples(n=mmlu_n)
        res = evaluate(
            harness, samples, sidebench.check_mmlu, max_new_tokens=16
        )
        out["mmlu"] = {k: v for k, v in res.items() if k != "records"}
    except Exception as e:
        out["mmlu"] = {"skipped": f"{type(e).__name__}: {e}"}

    if guard is not None:
        try:
            out["wikitext_ppl"] = {
                "baseline": guard.baseline_ppl,
                "current": guard.perplexity(),
            }
        except Exception as e:
            out["wikitext_ppl"] = {"skipped": f"{type(e).__name__}: {e}"}

    if base_logits is not None and neutral_texts:
        try:
            out["kl_to_base"] = dg.kl_to_base(harness, neutral_texts, base_logits)
        except Exception as e:
            out["kl_to_base"] = {"skipped": f"{type(e).__name__}: {e}"}

    return out


def assemble_report(
    *,
    model_id: str,
    benchmark: str,
    seed: int,
    splits: dict[str, int],
    baselines: dict[str, dict],
    edited: dict | None,
    stats: dict | None,
    side: dict | None,
    extra: dict | None = None,
) -> dict:
    """Build the report dict. Records stay in the report for reproducibility."""
    return {
        "model": model_id,
        "benchmark": benchmark,
        "seed": seed,
        "splits": splits,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "baselines": baselines,
        "edited": edited,
        "paired_stats_vs_unedited": stats,
        "side_benchmarks": side,
        **(extra or {}),
    }


def write_report(report: dict, path: str) -> str:
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return path
