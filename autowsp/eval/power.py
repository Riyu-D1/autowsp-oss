"""Power analysis and confirmation-run planning.

n=48 paired questions is a pilot, not proof. This module turns the
pilot's observed discordance into the n a real confirmation run needs —
exact McNemar power (not the normal approximation the brief quotes), a
Holm-corrected multiplicity variant, and a disjoint-test planner that
locates a seed whose selection does not overlap an already-exposed
question set (the v3 test 48 are development/replay evidence only).
"""

from __future__ import annotations

import math

from .stats import holm_adjust, mcnemar_power_exact, mcnemar_required_n


def pilot_discordance(paired: list[tuple[bool, bool]]) -> dict:
    """Discordance stats from paired (base_correct, method_correct) cells.

    Returns the empirical discordance rate and the observed gain share —
    the two ingredients exact power needs. Too few discordant pairs means
    the pilot cannot ground a power claim; the caller should fall back to
    a declared range.
    """
    n = len(paired)
    b = sum(1 for x, y in paired if x and not y)      # lost by the method
    c = sum(1 for x, y in paired if not x and y)      # gained by the method
    disc = (b + c) / n if n else 0.0
    q = c / (b + c) if (b + c) else 0.5
    return {"n": n, "lost": b, "gained": c,
            "p_disc": disc, "p_gain_given_disc": q}


def required_n_for_gain(
    acc_gain: float,
    p_disc: float,
    alpha: float = 0.05,
    power: float = 0.8,
    n_comparisons: int = 1,
    n_max: int = 4000,
) -> dict:
    """Paired questions needed to detect ``acc_gain`` at the given power.

    The accuracy gain equals ``p_disc * (2q - 1)`` where q is the
    discordance gain share, so a 5-point gain at discordance 0.2-0.3 maps
    to q ~ 0.75-0.83. With ``n_comparisons`` > 1 the per-test alpha is
    Holm-adjusted (worst case: alpha / m for the smallest p-value family).
    """
    if not 0 < p_disc < 1:
        raise ValueError("p_disc must lie in (0, 1)")
    q = (acc_gain / p_disc + 1) / 2
    if not 0 < q < 1:
        return {"required_n": None,
                "reason": f"gain {acc_gain} unreachable at discordance {p_disc}"}
    alpha_eff = alpha / n_comparisons  # Holm worst-case for the family
    n = mcnemar_required_n(p_disc, q, alpha=alpha_eff, power=power, n_max=n_max)
    return {
        "required_n": n,
        "alpha_eff": alpha_eff,
        "p_disc": p_disc,
        "p_gain_given_disc": round(q, 4),
        "power": power,
        "n_comparisons": n_comparisons,
        "at_n": {
            str(k): round(
                mcnemar_power_exact(k, p_disc, q, alpha=alpha_eff), 4
            )
            for k in (48, 250, 500, 1000)
        },
    }


def power_table(
    disc_values: tuple = (0.2, 0.3),
    acc_gain: float = 0.05,
    n_comparisons: tuple = (1, 10),
    alpha: float = 0.05,
    power: float = 0.8,
) -> dict:
    """The preregistered sample-size grid from the shared evidence contract."""
    cells = {}
    for d in disc_values:
        for m in n_comparisons:
            r = required_n_for_gain(
                acc_gain, d, alpha=alpha, power=power, n_comparisons=m
            )
            cells[f"disc={d}/m={m}"] = r["required_n"]
    return {"acc_gain": acc_gain, "power": power, "alpha": alpha, "cells": cells}


def plan_disjoint_test(
    pool_ids: list,
    exposed_ids: set,
    n_test: int,
    *,
    seed: int = 0,
    shuffle_fn=None,
) -> dict:
    """Select ``n_test`` ids disjoint from ``exposed_ids`` by construction.

    Rejection sampling cannot work here (a 250-of-500 draw overlaps any
    exposed 96 with probability ~1), so the selection rule is explicit:
    shuffle the *unexposed remainder* of the pool and take the first n.
    ``shuffle_fn(seed)`` must permute ``pool_ids`` under the benchmark's
    own rule; the exposed set is only ever used to exclude, never to peek
    at test content.
    """
    if shuffle_fn is None:
        import random as _random

        def shuffle_fn(seed):
            idx = list(range(len(pool_ids)))
            _random.Random(seed).shuffle(idx)
            return [pool_ids[i] for i in idx]

    exposed = set(exposed_ids)
    available = [i for i in shuffle_fn(seed) if i not in exposed]
    sel = available[:n_test]
    return {
        "seed": seed,
        "n_test": len(sel),
        "requested": n_test,
        "overlap": 0,
        "shortfall": max(0, n_test - len(sel)),
        "test_ids": sel,
        "rule": "seeded shuffle of pool minus exposed ids",
    }


def confirmation_plan(
    *,
    pool_size: int = 500,
    exposed_n: int = 96,
    target_gain: float = 0.05,
    p_disc_range: tuple = (0.2, 0.3),
    n_comparisons: int = 10,
    alpha: float = 0.05,
    power: float = 0.8,
) -> dict:
    """A confirmation-run plan given the v3 exposure and target effect.

    The v3 run exposed 96 of MATH-500 (32/16/48). A confirmation test must
    draw from the untouched remainder; ``plan_disjoint_test`` finds the
    seed, and ``required_n_for_gain`` sizes it — the plan caps the test
    size at what the untouched pool can supply.
    """
    untouched = pool_size - exposed_n
    grid = power_table(
        disc_values=p_disc_range, acc_gain=target_gain,
        n_comparisons=(1, n_comparisons), alpha=alpha, power=power,
    )
    reachable = [v for v in grid["cells"].values() if v is not None]
    worst = max(reachable) if reachable else None
    enough = worst is not None and untouched >= worst
    return {
        "pool_size": pool_size,
        "exposed_n": exposed_n,
        "untouched_n": untouched,
        "required_n_grid": grid["cells"],
        "largest_required_n": worst,
        "untouched_pool_sufficient": enough,
        "note": (
            "Untouched MATH-500 covers the 10-comparison 5-point target."
            if enough else
            "MATH-500 alone cannot supply the required n without reusing "
            "exposed questions — add an external disjoint problem set."
        ),
    }


def report_power(
    pvals_by_pair: dict[str, float], alpha: float = 0.05
) -> dict:
    """Holm-adjust the family of pairwise McNemar p-values for the report."""
    names = sorted(pvals_by_pair)
    raw = [pvals_by_pair[n] for n in names]
    adj = holm_adjust(raw)
    return {
        "method": "holm",
        "alpha": alpha,
        "family_size": len(names),
        "adjusted": {
            n: {"p_raw": p, "p_holm": a, "significant": a < alpha}
            for n, p, a in zip(names, raw, adj)
        },
    }
