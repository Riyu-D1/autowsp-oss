"""Supervisor choice protocol: a strict, pydantic-validated JSON exchange.

The runtime does the hard work (directions, search, scoring). The
supervisor only sees a <=1 KB report of failure stats and the top
candidates, and replies ``{"choice": idx | "search_more",
"space_override": {...}}``. One retry on invalid output, then the caller
falls back to the heuristic pick — so a weak or absent supervisor degrades
gracefully instead of breaking the run.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

REPORT_BUDGET_BYTES = 1024


class SupervisorChoice(BaseModel):
    """Validated supervisor reply."""

    choice: int | Literal["search_more"]
    space_override: dict[str, list] | None = None

    @field_validator("choice")
    @classmethod
    def _nonneg(cls, v):
        if isinstance(v, int) and v < 0:
            raise ValueError("choice index must be >= 0")
        return v


def build_report(
    failure_stats: dict, candidates: list[dict], max_candidates: int = 5
) -> str:
    """The <=1 KB JSON the supervisor sees: baseline + ranked candidates.

    Each candidate is compressed to index, metric deltas vs baseline, and
    KL — everything needed to choose, nothing else.
    """
    cands = []
    for i, c in enumerate(candidates[:max_candidates]):
        full = c.get("full") or {}
        cands.append(
            {
                "i": i,
                "d_loop": _delta(full.get("loop_rate"), failure_stats.get("loop_rate")),
                "d_acc": _delta(full.get("accuracy"), failure_stats.get("accuracy")),
                "kl": c.get("kl"),
                "edit": _short_edit(c),
            }
        )
    report = {"failure": failure_stats, "candidates": cands}
    raw = json.dumps(report, separators=(",", ":"))
    while len(raw) > REPORT_BUDGET_BYTES and cands:
        cands.pop()  # drop the weakest candidate until it fits
        report["candidates"] = cands
        raw = json.dumps(report, separators=(",", ":"))
    return raw


def _delta(new, old):
    if new is None or old is None:
        return None
    return round(new - old, 4)


def _short_edit(c: dict) -> str:
    p = c.get("params", {})
    layers = c.get("layers") or []
    lr = f"L{layers[0]}-{layers[-1]}" if layers else "L?"
    return (
        f"{p.get('tensor', '?')} {lr} k{p.get('k', '?')} "
        f"a{p.get('alpha', '?')} {p.get('strategy', '?')}"
    )


CHOICE_INSTRUCTIONS = (
    "You are the AutoWSP supervisor. The runtime searched weight edits for a "
    "model that fails by repeating itself. Reply with ONLY a JSON object:\n"
    '{"choice": <candidate index> | "search_more", '
    '"space_override": {"alpha": [lo, hi], "k": [lo, hi], '
    '"layer_center": [lo, hi], "layer_width": [lo, hi], '
    '"strategy": [...], "tensor": [...], "direction_source": [...]}}\n'
    "Pick the candidate with the best loop/accuracy gain at acceptable KL, "
    "or ask for more search with a narrowed space. No prose, only JSON."
)


def parse_choice(text: str) -> SupervisorChoice:
    """Parse and validate a supervisor reply; raises on invalid."""
    # tolerate code fences / surrounding prose: take the outermost {...}
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    return SupervisorChoice.model_validate(json.loads(text[start : end + 1]))


def ask_choice(client, report_json: str, retries: int = 1) -> SupervisorChoice | None:
    """Ask the supervisor for a choice; None after ``retries`` invalid replies.

    ``client`` is any supervisor client with ``create(messages) -> Turn``.
    Messages ask for strict JSON; each invalid reply gets one correction
    round before giving up (caller then uses the heuristic pick).
    """
    messages = [
        {"role": "system", "content": CHOICE_INSTRUCTIONS},
        {"role": "user", "content": report_json},
    ]
    for _ in range(retries + 1):
        try:
            turn = client.create(messages, tools=False)
            return parse_choice(turn.text or "")
        except (ValidationError, ValueError, KeyError, json.JSONDecodeError) as e:
            messages.append(
                {
                    "role": "user",
                    "content": f"Invalid ({type(e).__name__}). Reply with only the JSON object.",
                }
            )
    return None
