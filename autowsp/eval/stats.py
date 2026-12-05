"""Statistics: paired bootstrap CIs, McNemar's exact test, Spearman's rho,
plus the audit machinery: Wilson intervals, Holm correction, exact McNemar
power and problem-clustered bootstrap.

Pure-Python implementations so the eval protocol needs no scipy.
"""

from __future__ import annotations

import math
import random


def _ranks(xs: list[float]) -> list[float]:
    """Average ranks for ties (1-based)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation; NaN if either side is constant or n < 2."""
    if len(x) != len(y):
        raise ValueError("spearman inputs must have equal length")
    n = len(x)
    if n < 2:
        return float("nan")
    rx, ry = _ranks([float(v) for v in x]), _ranks([float(v) for v in y])
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return float("nan")
    return cov / math.sqrt(vx * vy)


def paired_bootstrap_ci(
    a: list[float],
    b: list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for ``mean(b - a)`` over paired samples.

    Returns ``(point_estimate, lo, hi)``. Resampling is over sample indices so
    the pairing (per-problem outcomes before/after an edit) is preserved.
    """
    diffs = [float(bb) - float(aa) for aa, bb in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return (float("nan"),) * 3
    if n == 1:
        return (diffs[0], diffs[0], diffs[0])
    rng = random.Random(seed)
    means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (sum(diffs) / n, lo, hi)


def mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant pair counts.

    ``b`` = samples right before and wrong after; ``c`` = wrong before, right
    after. Under H0 the discordant pairs split 50/50; the exact binomial test
    is preferred at these sample sizes.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * cdf)


# --- audit statistics ---------------------------------------------------------


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k/n``.

    Preferred over the normal approximation at the small probe counts the
    safety suite runs (n ~ 24-48), and valid at k = 0 / n.
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    z = _norm_ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (centre - half) / denom), min(1.0, (centre + half) / denom))


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's approximation)."""
    if p <= 0 or p >= 1:
        raise ValueError("p must lie in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[i])
        running = max(running, adj)
        out[i] = running
    return out


def mcnemar_power_exact(
    n_paired: int,
    p_disc: float,
    p_gain_given_disc: float,
    alpha: float = 0.05,
) -> float:
    """Exact power of the two-sided McNemar test.

    ``n_paired`` independent paired questions; each pair is discordant with
    probability ``p_disc``; conditional on being discordant it is a
    "gained by the edit" outcome with probability ``p_gain_given_disc``
    (0.5 = no effect). Power sums over D ~ Bin(n, p_disc) the probability
    that the exact binomial test on D discordant pairs rejects at ``alpha``.
    """
    if n_paired <= 0 or p_disc <= 0:
        return 0.0
    pmf_disc = _binom_pmf(n_paired, p_disc)
    power = 0.0
    for d in range(1, n_paired + 1):
        if pmf_disc[d] < 1e-12:
            continue
        pmf_alt = _binom_pmf(d, p_gain_given_disc)
        # critical set: c values whose two-sided exact p < alpha — a lower
        # tail {c <= k*} mirrored at the top {c >= d - k*}
        cdf0 = _binom_pmf(d, 0.5)
        run = 0.0
        k_star = -1
        for k in range(d // 2 + 1):
            run += cdf0[k]
            if 2.0 * run < alpha:
                k_star = k
            else:
                break
        if k_star < 0:
            continue
        power += pmf_disc[d] * (
            sum(pmf_alt[: k_star + 1]) + sum(pmf_alt[d - k_star :])
        )
    return power


def _binom_pmf(n: int, p: float) -> list[float]:
    """Binomial(n, p) PMF, mode-relative so no overflow/underflow at n~4000."""
    if n <= 0:
        return [1.0]
    if p <= 0:
        return [1.0] + [0.0] * n
    if p >= 1:
        return [0.0] * n + [1.0]
    m = min(int((n + 1) * p), n)
    rel = [0.0] * (n + 1)
    rel[m] = 1.0
    for i in range(m, 0, -1):
        rel[i - 1] = rel[i] * (i / (n - i + 1)) * ((1 - p) / p)
    for i in range(m, n):
        rel[i + 1] = rel[i] * ((n - i) / (i + 1)) * (p / (1 - p))
    s = sum(rel)
    return [r / s for r in rel]


def mcnemar_required_n(
    p_disc: float,
    p_gain_given_disc: float,
    alpha: float = 0.05,
    power: float = 0.8,
    n_max: int = 4000,
) -> int | None:
    """Smallest paired-n reaching ``power`` by bisection (None if > n_max)."""
    lo, hi = 1, n_max
    if mcnemar_power_exact(hi, p_disc, p_gain_given_disc, alpha) < power:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if mcnemar_power_exact(mid, p_disc, p_gain_given_disc, alpha) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def clustered_bootstrap_ci(
    a: list[float],
    b: list[float],
    clusters: list | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired bootstrap CI resampling *clusters* (e.g. problems), not cells.

    ``a``/``b`` are paired outcome lists; ``clusters[i]`` names the cluster
    cell ``i`` belongs to. Repeated decode seeds on the same problem share a
    cluster, so extra seeds cannot inflate the effective sample size — the
    unit of independence is the problem, not the (problem, seed) pair.
    ``clusters=None`` degenerates to :func:`paired_bootstrap_ci`.
    """
    if clusters is None:
        return paired_bootstrap_ci(a, b, n_boot=n_boot, alpha=alpha, seed=seed)
    by_cluster: dict[object, list[int]] = {}
    for i, cl in enumerate(clusters):
        by_cluster.setdefault(cl, []).append(i)
    names = sorted(by_cluster, key=str)
    diffs = [float(bb) - float(aa) for aa, bb in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        tot = 0.0
        cnt = 0
        for _ in range(len(names)):
            idxs = by_cluster[names[rng.randrange(len(names))]]
            for i in idxs:
                tot += diffs[i]
                cnt += 1
        means.append(tot / max(cnt, 1))
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (sum(diffs) / n, lo, hi)
