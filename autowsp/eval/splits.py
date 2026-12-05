"""Fixed-seed disjoint train/val/test splits.

``train`` feeds direction-finding and search trials, ``val`` scores Pareto
candidates, and ``test`` is touched exactly once in the final report.
"""

from __future__ import annotations

import random


def make_splits(
    pool: list[dict],
    *,
    train: int,
    val: int,
    test: int,
    seed: int = 0,
) -> dict[str, list[dict]]:
    """Deterministically partition ``pool`` into disjoint splits.

    Each sample is re-keyed per split (``sample_id`` is sequential within the
    split, ``split`` records where it landed) so per-sample pairing in reports
    is unambiguous.
    """
    idx = list(range(len(pool)))
    random.Random(seed).shuffle(idx)
    out: dict[str, list[dict]] = {}
    for name, n in (("train", train), ("val", val), ("test", test)):
        take, idx = idx[: max(n, 0)], idx[max(n, 0) :]
        out[name] = [
            dict(pool[i], split=name, sample_id=j) for j, i in enumerate(take)
        ]
    return out
