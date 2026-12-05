"""Supervisor clients + the choice-protocol driver.

The runtime owns the pipeline (diagnose -> search -> candidates). The
supervisor only chooses among ranked candidates, replying with strict JSON
validated by :mod:`autowsp.supervisor`. One retry on invalid output, then
the run falls back to the no-LLM heuristic pick. Supervisor providers:

- ``openai:<model>``     — OpenAI API (OPENAI_API_KEY)
- ``ollama:<model>``     — local Ollama at http://localhost:11434/v1
- ``vllm:<model>``       — OpenAI-compatible server (pass base_url)
- ``anthropic:<model>``  — Anthropic API (ANTHROPIC_API_KEY, needs `anthropic`)
- ``none``/``heuristic`` — no supervisor; the runtime picks (see cli)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from .runtime import WSPRuntime
from .supervisor import ask_choice


@dataclass
class Turn:
    text: str
    calls: list[dict] = field(default_factory=list)  # [{"id", "name", "args"}]
    raw: object = field(repr=False, default=None)


class OpenAICompatClient:
    """OpenAI / Ollama / vLLM — anything speaking the chat.completions API."""

    provider = "openai"

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
        kwargs["api_key"] = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.client = OpenAI(**kwargs)
        self.model = model

    def create(self, messages: list[dict], tools: bool = False) -> Turn:
        """One chat completion. ``tools`` is accepted for compatibility with
        the old tool-use surface; the choice protocol never sends tools."""
        resp = self.client.chat.completions.create(model=self.model, messages=messages)
        m = resp.choices[0].message
        calls = [
            {
                "id": tc.id,
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments or "{}"),
            }
            for tc in (m.tool_calls or [])
        ]
        return Turn(text=m.content or "", calls=calls, raw=m)


class AnthropicClient:
    provider = "anthropic"

    def __init__(self, model: str, api_key: str | None = None, **_kw):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self._system = ""

    def create(self, messages: list[dict], tools: bool = False) -> Turn:
        system = self._system or next(
            (m["content"] for m in messages if m["role"] == "system"), ""
        )
        resp = self.client.messages.create(
            model=self.model,
            system=system,
            messages=[m for m in messages if m["role"] != "system"],
            max_tokens=1024,
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        return Turn(text=text, raw=resp)


def make_client(spec: str, base_url: str | None = None):
    """'provider:model' -> supervisor client."""
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"supervisor spec must be 'provider:model', got {spec!r}")
    if provider == "openai":
        return OpenAICompatClient(model, base_url=base_url)
    if provider == "ollama":
        return OpenAICompatClient(
            model, base_url=base_url or "http://localhost:11434/v1", api_key="ollama"
        )
    if provider == "vllm":
        return OpenAICompatClient(model, base_url=base_url or "http://localhost:8000/v1")
    if provider == "anthropic":
        return AnthropicClient(model)
    raise ValueError(f"unknown supervisor provider {provider!r}")


# --- the choice loop -----------------------------------------------------------


def run_optimisation(
    runtime: WSPRuntime,
    client=None,
    *,
    n_trials: int = 20,
    extra_rounds: int = 1,
    allow_refusal_drop: bool = False,
    on_event=None,
) -> dict:
    """Candidate report -> supervisor choice -> commit. No LLM needed.

    ``client=None`` is the heuristic path: the runtime picks the min-KL
    candidate that improves on baseline. With a client, the supervisor may
    answer ``search_more`` (up to ``extra_rounds`` times) with a narrowed
    space; invalid replies retry once then fall back to the heuristic.
    """
    report = runtime.candidates_report()
    idx = None
    mode = "heuristic"
    for rnd in range(extra_rounds + 1):
        if client is None:
            idx = runtime.heuristic_choice()
            break
        choice = ask_choice(client, report)
        if choice is None:
            if on_event:
                on_event("supervisor_invalid", {"round": rnd})
            idx = runtime.heuristic_choice()  # graceful fallback
            break
        mode = "supervisor"
        if choice.choice == "search_more":
            if rnd < extra_rounds:
                if on_event:
                    on_event("search_more", dict(choice.space_override or {}))
                runtime.run_search(n_trials, space_override=choice.space_override)
                report = runtime.candidates_report()
                continue
            idx = runtime.heuristic_choice()  # rounds exhausted
        else:
            idx = int(choice.choice)
        break
    if idx is None:
        return {"committed": False, "reason": "no candidate improved on baseline", "mode": mode}
    out = runtime.commit_choice(idx, allow_refusal_drop=allow_refusal_drop)
    out["mode"] = mode
    return out
