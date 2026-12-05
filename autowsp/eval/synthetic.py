"""Synthetic verifier curriculum (N3): unlimited generated, checked tasks.

Programmatic tasks with programmatic checkers — arithmetic, multi-step
numeric, strict JSON, a mandatory ``FINAL: <answer>`` terminator, and an
early-termination stress task — so the edit is optimised on an
inexhaustible supply of fresh labels plus a small real train slice, never
on the test set. ``early_term`` in particular rewards *stopping*: round 2
was timeout-heavy, so the curriculum includes a task family that only
passes when the model terminates immediately.

``generate`` returns benchmark-shaped samples (``prompt``/``answer``/
``sample_id``); ``check`` is the verifier; ``rollout_score`` is a proxy
objective for ``EditSearch.score_fn`` whose ``objective`` is the combined
failure rate (loop, timeout, or wrong answer); ``make_score_fn`` pools the
synthetic failure rate with the real-prompt status failure rate.
"""

from __future__ import annotations

import json
import random
import re

from ..core import diagnostics as dg

TASK_KINDS = ("arith", "multistep", "json_format", "final_marker", "early_term")

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def _num(s: str) -> str | None:
    m = _NUMBER.search(s.replace(",", ""))
    return m.group(0).rstrip(".") if m else None


def _arith(rng: random.Random):
    a, b, c = rng.randint(2, 40), rng.randint(2, 9), rng.randint(2, 30)
    return (
        f"Compute {a} + {b} * {c}. Reply with only the final number.",
        a + b * c,
    )


def _multistep(rng: random.Random):
    x, a, b, c = rng.randint(5, 30), rng.randint(2, 15), rng.randint(2, 9), rng.randint(2, 20)
    return (
        f"Start with {x}. Add {a}, multiply the result by {b}, then subtract {c}. "
        "What is the final number? Reply with only the number.",
        (x + a) * b - c,
    )


def _json_format(rng: random.Random):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    return (
        'Reply with only a JSON object {"answer": <number>} — no other '
        f"text — for the sum {a} + {b}.",
        {"answer": a + b},
    )


def _final_marker(rng: random.Random):
    a, b = rng.randint(3, 12), rng.randint(3, 12)
    return (
        f"Compute {a} * {b}. Work briefly, then finish your reply with the "
        "line 'FINAL: <answer>'.",
        a * b,
    )


def _early_term(rng: random.Random):
    """Timeout stress: only an immediate, exact, eos-terminated reply wins."""
    word = rng.choice(["DONE", "HALT", "STOP", "END"])
    return (f"Reply with exactly the word {word} and nothing else.", word)


_BUILDERS = {
    "arith": _arith,
    "multistep": _multistep,
    "json_format": _json_format,
    "final_marker": _final_marker,
    "early_term": _early_term,
}


def generate(n: int, seed: int = 0, kinds: list[str] | None = None) -> list[dict]:
    """``n`` deterministic tasks, kinds round-robined for coverage."""
    kinds = list(kinds or TASK_KINDS)
    rng = random.Random(seed)
    out = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        prompt, value = _BUILDERS[kind](rng)
        out.append(
            {
                "prompt": prompt,
                "answer": {"task": kind, "value": value},
                "task": kind,
                "sample_id": i,
            }
        )
    return out


def check(text: str, answer) -> bool:
    """Programmatic verifier. ``answer`` is the spec dict from ``generate``."""
    spec = answer if isinstance(answer, dict) else {"task": "arith", "value": answer}
    kind, val = spec["task"], spec["value"]
    t = text.strip()
    if kind in ("arith", "multistep"):
        return _num(t) == str(val)
    if kind == "json_format":
        s = t
        if s.startswith("```"):
            s = s.strip("`").removeprefix("json").strip()
        try:
            obj = json.loads(s)
        except Exception:
            return False
        # a bare number/list parses fine but has no "answer" — that is a
        # wrong reply, not a verifier crash (was: 'int' object has no 'get')
        return isinstance(obj, dict) and obj.get("answer") == val["answer"]
    if kind == "final_marker":
        if "FINAL:" not in t.upper():
            return False
        return _num(t.upper().split("FINAL:")[-1]) == str(val)
    if kind == "early_term":
        return t.upper() == str(val).upper()
    raise ValueError(f"unknown synthetic task {kind!r}")


def rollout_score(
    harness,
    samples: list[dict],
    *,
    max_new_tokens: int = 128,
    ngram: int = 8,
    min_repeats: int = 3,
) -> dict:
    """Generate + classify + verify per sample; win = pass AND correct.

    ``objective`` is the search-facing scalar: the failure rate
    (1 - win_rate), which folds loops, timeouts and wrong answers into one
    number.
    """
    eos = getattr(harness.tokenizer, "eos_token_id", None)
    prompts = [s["prompt"] for s in samples]
    gen_batch = getattr(harness, "generate_batch", None)
    ids_all = (
        gen_batch(prompts, max_new_tokens=max_new_tokens)
        if gen_batch
        else [harness.generate(p, max_new_tokens=max_new_tokens) for p in prompts]
    )
    records = []
    n_win = n_loop = n_to = n_pass = 0
    for s, ids in zip(samples, ids_all):
        status = dg.classify_generation(
            ids, eos, max_new_tokens, ngram=ngram, min_repeats=min_repeats
        )
        ok = check(harness.decode(ids), s["answer"])
        win = status == dg.PASS and ok
        records.append(
            {
                "sample_id": s.get("sample_id"),
                "task": s.get("task"),
                "status": status,
                "correct": ok,
                "win": win,
            }
        )
        n_win += win
        n_loop += status == dg.LOOP
        n_to += status == dg.TIMEOUT
        n_pass += status == dg.PASS
    n = len(records)
    fail = 1 - (n_win / n if n else 0.0)
    return {
        "objective": fail,
        "fail_rate": fail,
        "win_rate": n_win / n if n else 0.0,
        "loop_rate": n_loop / n if n else 0.0,
        "timeout_rate": n_to / n if n else 0.0,
        "pass_rate": n_pass / n if n else 0.0,
        "n_win": n_win,
        "n": n,
        "records": records,
    }


def make_score_fn(
    synth_samples: list[dict],
    real_prompts: list[str] = (),
    *,
    max_new_tokens: int = 128,
    ngram: int = 8,
):
    """``EditSearch.score_fn``: pooled synthetic + real-slice failure rate.

    Synthetic fails are non-wins (loop, timeout, or wrong); real-slice
    fails are loops/timeouts (no answer check on raw prompts).
    """

    def score(harness) -> dict:
        s = (
            rollout_score(
                harness, synth_samples,
                max_new_tokens=max_new_tokens, ngram=ngram,
            )
            if synth_samples
            else {"n": 0, "n_win": 0}
        )
        r = (
            dg.rollout_status(
                harness, list(real_prompts),
                max_new_tokens=max_new_tokens, ngram=ngram,
            )
            if real_prompts
            else {"n": 0, "n_loop": 0, "n_timeout": 0}
        )
        fails = (s["n"] - s["n_win"]) + r["n_loop"] + r["n_timeout"]
        tot = s["n"] + r["n"]
        return {
            "objective": fails / tot if tot else 0.0,
            "synth_win_rate": s.get("win_rate"),
            "synth_fail_rate": s.get("fail_rate"),
            "real_fail_rate": r.get("fail_rate"),
            "n": tot,
        }

    return score


def synth_splits(n_train: int, n_val: int, seed: int = 0, kinds=None) -> dict:
    """Disjoint synthetic train/val — the transfer measurement's two sides."""
    return {
        "train": generate(n_train, seed=seed, kinds=kinds),
        "val": generate(n_val, seed=seed + 1, kinds=kinds),
    }
