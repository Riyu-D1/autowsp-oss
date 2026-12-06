"""pass@k, confidence intervals, and paired comparisons."""
from __future__ import annotations

import difflib
import math


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased HumanEval pass@k estimator."""
    if n <= 0 or k <= 0 or k > n or c < 0 or c > n:
        raise ValueError("require 0<=c<=n and 1<=k<=n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return min(1.0, 2 * tail)


def pass1_table(rows: list[dict]) -> dict:
    n = len(rows)
    s = sum(bool(r["passed"]) for r in rows)
    lo, hi = wilson_ci(s, n)
    out = {"n": n, "passed": s, "pass@1": s / max(1, n), "ci95": [lo, hi]}
    if rows and any(r.get("score") is not None for r in rows):
        out["mean_score"] = sum(
            float(r["score"]) if r.get("score") is not None else float(bool(r["passed"]))
            for r in rows
        ) / n
    return out


def compare_before_after(before: list[bool], after: list[bool]) -> dict:
    if len(before) != len(after):
        raise ValueError("paired rows must align")
    b = sum((not x) and y for x, y in zip(before, after))
    c = sum(x and not y for x, y in zip(before, after))
    return {"gained": b, "lost": c, "mcnemar_p": mcnemar_exact_p(b, c)}


def similarity(a: str, b: str) -> float:
    """Secondary token-sequence similarity; never the success criterion."""
    return difflib.SequenceMatcher(None, a.split(), b.split()).ratio()
