"""MATH-500 benchmark (HuggingFaceH4/MATH-500)."""

from __future__ import annotations

import re

DATASET_ID = "HuggingFaceH4/MATH-500"

PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Put your final answer inside \\boxed{{}}.\n\n{problem}\n\nSolution:"
)

# Thinking-off equivalent: no step-by-step scaffold, short direct answer.
DIRECT_TEMPLATE = "{problem}\n\nAnswer with the final expression only."


def load(n_samples: int = 50, seed: int = 0, split: str = "test") -> list[dict]:
    """Return [{"prompt", "answer", "sample_id", ...provenance}]. Needs network once."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split=split).shuffle(seed=seed)
    rows = ds.select(range(min(n_samples, len(ds))))
    out = []
    for i, r in enumerate(rows):
        out.append(
            {
                "prompt": PROMPT_TEMPLATE.format(problem=r["problem"]),
                "prompt_direct": DIRECT_TEMPLATE.format(problem=r["problem"]),
                "answer": str(r["answer"]),
                "sample_id": i,
                # dataset provenance — the key disjointness is checked on
                "unique_id": r.get("unique_id"),
                "subject": r.get("subject"),
                "level": r.get("level"),
            }
        )
    return out


def _extract_boxed(text: str) -> str | None:
    """Last \\boxed{...} in the text, brace-aware."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth, start = 1, idx + len("\\boxed{")
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j]
    return None


def _normalize(ans: str) -> str:
    s = ans.strip().strip("$").replace(" ", "").replace("\\!", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\d?frac", "frac", s)
    s = s.rstrip(".")
    return s.lower()


def extract(generated_text: str) -> tuple[str | None, str]:
    """The answer the checker would read, plus the extraction channel.

    ``("boxed", s)`` — a real \boxed{...} was found; ``("substring", None)``
    means the checker fell back to a whole-text substring match and there
    is no extracted answer to audit; this distinction separates extraction
    errors from genuinely wrong mathematics.
    """
    pred = _extract_boxed(generated_text)
    if pred is not None:
        return (pred, "boxed")
    return (None, "substring_fallback")


def check(generated_text: str, answer: str) -> bool:
    """True if the generated text's boxed answer matches the gold answer."""
    pred = _extract_boxed(generated_text)
    if pred is not None:
        return _normalize(pred) == _normalize(answer)
    return _normalize(answer) in _normalize(generated_text)
