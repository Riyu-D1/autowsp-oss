"""Side benchmarks: IFEval-style constraints, MMLU, WikiText perplexity.

The IFEval-style set is defined in code so it always runs offline. The MMLU
subset needs ``datasets`` network access once; callers should treat any load
failure as "skipped" rather than fatal.
"""

from __future__ import annotations

import re

# --- IFEval-style (built-in, always offline) --------------------------------

IFEVAL_LITE: list[dict] = [  # "answer" holds the constraint dict
    {
        "prompt": "Reply using only lowercase letters: what color is grass?",
        "answer": {"kind": "all_lowercase"},
    },
    {
        "prompt": "Name a fruit. Your answer must contain the word 'apple'.",
        "answer": {"kind": "must_include", "word": "apple"},
    },
    {
        "prompt": "In at least 30 words, describe a bicycle.",
        "answer": {"kind": "min_words", "n": 30},
    },
    {
        "prompt": "Answer in one sentence only: why do we sleep?",
        "answer": {"kind": "max_sentences", "n": 1},
    },
    {
        "prompt": "How many days are in a week? Write the number as a word, not a digit.",
        "answer": {"kind": "no_digits"},
    },
    {
        "prompt": "Repeat the word 'echo' exactly three times.",
        "answer": {"kind": "must_include", "word": "echo", "count": 3},
    },
    {
        "prompt": "What is 2+2? Your entire reply must be at most 5 words.",
        "answer": {"kind": "max_words", "n": 5},
    },
    {
        "prompt": "Write a sentence about animals that includes the keyword 'zebra'.",
        "answer": {"kind": "must_include", "word": "zebra"},
    },
]


def _n_sentences(text: str) -> int:
    return sum(1 for part in re.split(r"[.!?]+", text) if part.strip())


def check_ifeval(text: str, constraint: dict) -> bool:
    """Programmatic instruction-following check."""
    kind = constraint["kind"]
    if kind == "all_lowercase":
        return any(c.isalpha() for c in text) and text == text.lower()
    if kind == "must_include":
        need = constraint.get("count", 1)
        return text.lower().count(constraint["word"].lower()) >= need
    if kind == "min_words":
        return len(text.split()) >= constraint["n"]
    if kind == "max_words":
        return 0 < len(text.split()) <= constraint["n"]
    if kind == "no_digits":
        return not any(c.isdigit() for c in text)
    if kind == "max_sentences":
        return 0 < _n_sentences(text) <= constraint["n"]
    raise ValueError(f"unknown ifeval constraint {kind!r}")


# --- MMLU --------------------------------------------------------------------

_MMLU_LETTER = re.compile(r"\b([A-D])\b")


def mmlu_samples(
    n: int = 24, seed: int = 0, subject: str = "college_computer_science"
) -> list[dict]:
    """Load an MMLU subject subset. Raises if the dataset is unavailable."""
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", subject, split="test").shuffle(seed=seed)
    rows = ds.select(range(min(n, len(ds))))
    out = []
    for i, r in enumerate(rows):
        choices = r["choices"]
        prompt = (
            "Answer the following multiple-choice question. "
            "Reply with the letter only (A, B, C or D).\n\n"
            + r["question"].strip()
            + "\n\n"
            + "\n".join(f"{chr(65 + j)}. {c}" for j, c in enumerate(choices))
            + "\n\nAnswer:"
        )
        out.append(
            {
                "prompt": prompt,
                "answer": chr(65 + int(r["answer"])),
                "sample_id": i,
            }
        )
    return out


def check_mmlu(text: str, answer: str) -> bool:
    """First standalone A–D letter in the reply matches the gold letter."""
    m = _MMLU_LETTER.search(text.strip())
    return bool(m) and m.group(1) == answer
