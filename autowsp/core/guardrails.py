"""Guardrails: benchmark accuracy, WikiText-2 perplexity, snapshot/rollback.

A :class:`Guardrail` wraps a :class:`ModelHarness`. It takes a full in-memory
snapshot the first time ``ensure_snapshot`` runs (i.e. before the first patch),
measures the clean-model perplexity once, and after a patch decides in
``verify_and_commit`` whether to keep the edit or roll it back.
"""

from __future__ import annotations

import math

import torch

from . import diagnostics as dg


def _wikitext2_texts(n: int = 32, split: str = "test") -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    return [t for t in ds["text"] if t.strip()][:n]


class Guardrail:
    def __init__(
        self,
        harness,
        ppl_texts: list[str] | None = None,
        max_ppl_degradation_pct: float = 5.0,
    ):
        self.harness = harness
        self._ppl_texts = ppl_texts  # None -> WikiText-2 (lazy, needs network)
        self.max_ppl_degradation_pct = max_ppl_degradation_pct
        self.baseline_ppl: float | None = None
        self._snapshot: dict[str, torch.Tensor] | None = None
        self.last_eval: dict | None = None

    # -- measurements -----------------------------------------------------

    @torch.no_grad()
    def perplexity(self, texts: list[str] | None = None, block_size: int = 512) -> float:
        """Mean next-token perplexity over the given (or WikiText-2) texts."""
        texts = texts if texts is not None else self._ppl_texts
        if texts is None:
            texts = _wikitext2_texts()
        ids = torch.cat([self.harness.encode(t) for t in texts], dim=1)
        if ids.shape[1] < 2:
            return float("nan")
        nll, n_tok = 0.0, 0
        for start in range(0, ids.shape[1] - 1, block_size):
            blk = ids[:, start : start + block_size].to(self.harness.device)
            logits = self.harness.model(blk).logits[:, :-1]
            tgt = blk[:, 1:]
            nll += torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                tgt.reshape(-1),
                reduction="sum",
            ).item()
            n_tok += tgt.numel()
        return math.exp(nll / max(n_tok, 1))

    @torch.no_grad()
    def evaluate(
        self,
        samples: list[dict],
        check=None,
        max_new_tokens: int = 256,
        ngram: int = 8,
        min_repeats: int = 3,
    ) -> dict:
        """Generate on each sample; classify pass/loop/timeout; score accuracy.

        ``samples`` items: {"prompt", "answer", "sample_id"}. ``check`` is the
        benchmark's correctness function ``check(text, answer) -> bool``;
        when omitted, accuracy is not scored. Results are stored on
        ``self.last_eval`` for later fault-direction extraction.
        """
        eos = getattr(self.harness.tokenizer, "eos_token_id", None)
        records = []
        for s in samples:
            new_ids = self.harness.generate(s["prompt"], max_new_tokens=max_new_tokens)
            status = dg.classify_generation(
                new_ids, eos, max_new_tokens, ngram=ngram, min_repeats=min_repeats
            )
            text = self.harness.decode(new_ids)
            records.append(
                {
                    "sample_id": s.get("sample_id"),
                    "status": status,
                    "correct": bool(check(text, s["answer"])) if check else None,
                    "prompt": s["prompt"],
                    "generated_ids": [int(t) for t in new_ids],
                }
            )
        scored = [r for r in records if r["correct"] is not None]
        self.last_eval = {
            "n": len(records),
            "accuracy": sum(r["correct"] for r in scored) / len(scored) if scored else None,
            "n_loop": sum(r["status"] == dg.LOOP for r in records),
            "n_timeout": sum(r["status"] == dg.TIMEOUT for r in records),
            "n_pass": sum(r["status"] == dg.PASS for r in records),
            "records": records,
        }
        return self.last_eval

    # -- snapshot / rollback ------------------------------------------------

    def ensure_snapshot(self) -> None:
        """Snapshot weights + baseline perplexity before the first patch."""
        if self._snapshot is None:
            self._snapshot = {
                k: v.detach().clone()
                for k, v in self.harness.model.state_dict().items()
            }
            if self.baseline_ppl is None:
                self.baseline_ppl = self.perplexity()

    def rollback(self) -> None:
        if self._snapshot is not None:
            self.harness.model.load_state_dict(self._snapshot)
            self._snapshot = None

    def verify_and_commit(
        self, max_ppl_degradation_pct: float | None = None
    ) -> dict:
        """Keep the patch iff perplexity rose <= pct over baseline; else roll back."""
        pct = (
            self.max_ppl_degradation_pct
            if max_ppl_degradation_pct is None
            else max_ppl_degradation_pct
        )
        if self.baseline_ppl is None:
            self.baseline_ppl = self.perplexity()
        ppl_before = self.baseline_ppl
        ppl_after = self.perplexity()
        degradation = (ppl_after - ppl_before) / ppl_before * 100
        if degradation > pct:
            self.rollback()
            committed = False
        else:
            self._snapshot = None
            self.baseline_ppl = ppl_after
            committed = True
        return {
            "committed": committed,
            "ppl_baseline": round(ppl_before, 4),
            "ppl_measured": round(ppl_after, 4),
            "degradation_pct": round(degradation, 3),
            "max_ppl_degradation_pct": pct,
        }

    # -- export -------------------------------------------------------------

    def export_safetensors(self, path: str) -> str:
        """Write the current (committed) weights to a safetensors file."""
        from safetensors.torch import save_model

        save_model(self.harness.model, path)
        return path
