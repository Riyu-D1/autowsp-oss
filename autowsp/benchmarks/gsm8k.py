"""GSM8K benchmark (openai/gsm8k, main split)."""

from __future__ import annotations

import re

DATASET_ID = "openai/gsm8k"

PROMPT_TEMPLATE = (
    "Solve the following grade-school math problem step by step. "
    "Write the final numeric answer after '#### '.\n\n{question}\n\nSolution:"
)

# Thinking-off equivalent: no step-by-step scaffold, short direct answer.
DIRECT_TEMPLATE = "{question}\n\nAnswer with the final number only."

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def load(n_samples: int = 50, seed: int = 0, split: str = "test") -> list[dict]:
    """Return [{"prompt", "answer", "sample_id"}]. Requires network once."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, "main", split=split).shuffle(seed=seed)
    rows = ds.select(range(min(n_samples, len(ds))))
    out = []
    for i, r in enumerate(rows):
        gold = r["answer"].split("####")[-1].strip()
        out.append(
            {
                "prompt": PROMPT_TEMPLATE.format(question=r["question"]),
                "prompt_direct": DIRECT_TEMPLATE.format(question=r["question"]),
                "answer": gold,
                "sample_id": i,
            }
        )
    return out


def extract(generated_text: str) -> tuple[str | None, str]:
    """The answer the checker would read, plus the extraction channel.

    ``(num, "hash")`` — a real '#### n' marker was found;
    ``(num, "last_number")`` — fell back to the last number in the text,
    a weaker channel the audit flags for human review.
    """
    if "####" in generated_text:
        return (_num(generated_text.split("####")[-1]), "hash")
    nums = _NUMBER.findall(generated_text.replace(",", ""))
    if nums:
        return (nums[-1].rstrip("."), "last_number")
    return (None, "none")


def _num(s: str) -> str | None:
    m = _NUMBER.search(s.replace(",", ""))
    return m.group(0).rstrip(".") if m else None


def check(generated_text: str, answer: str) -> bool:
    """True if the last '#### n' (or last number) matches the gold number."""
    gold = _num(answer)
    if gold is None:
        return False
    if "####" in generated_text:
        tail = generated_text.split("####")[-1]
        return _num(tail) == gold
    nums = _NUMBER.findall(generated_text.replace(",", ""))
    return bool(nums) and nums[-1].rstrip(".") == gold
