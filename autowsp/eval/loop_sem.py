"""Semantic loop detection — the complement to the exact n-gram check.

``diagnostics.ngram_loop_detected`` works on raw token ids: it catches
verbatim repetition but misses loops that drift through paraphrases,
whitespace changes, or re-worded restatements ("therefore x = 3" /
"so x equals 3" / "thus x is 3" cycling forever). This module labels
*semantic* loops on the decoded text:

- normalized word-level n-gram repetition (case/punctuation-insensitive),
- repeated normalized sentences (near-duplicate restatements).

These are *labels*, not verdicts: the audit records both ``loop_exact``
and ``loop_semantic`` per generation and reports their disagreements for
human review, rather than silently redefining the loop metric.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
_SENT_SPLIT = re.compile(r"[.!?;\n]+")


def _norm_words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def word_ngram_loop(text: str, ngram: int = 6, min_repeats: int = 3) -> dict:
    """True when a normalized word n-gram repeats >= min_repeats times.

    Normalization strips case, punctuation and math markup so drifted
    restatements still match. Returns the offending span as evidence.
    """
    words = _norm_words(text)
    counts: dict[tuple, int] = {}
    first: dict[tuple, int] = {}
    for i in range(len(words) - ngram + 1):
        key = tuple(words[i : i + ngram])
        counts[key] = counts.get(key, 0) + 1
        first.setdefault(key, i)
        if counts[key] >= min_repeats:
            return {
                "loop": True,
                "kind": "word_ngram",
                "span": " ".join(key),
                "repeats": counts[key],
            }
    return {"loop": False}


def repeated_sentence_loop(text: str, min_repeats: int = 2) -> dict:
    """True when a normalized sentence is restated >= min_repeats times.

    Sentences are normalized to their word multiset skeleton (sorted words
    minus stopword-ish single letters and digits) so "x = 3" and "x is
    therefore 3" count as restatements only when their content words match.
    """
    counts: dict[tuple, int] = {}
    raw: dict[tuple, str] = {}
    for part in _SENT_SPLIT.split(text):
        words = [w for w in _norm_words(part) if len(w) > 1]
        if len(words) < 4:  # too short to be a real restatement
            continue
        key = tuple(sorted(words))
        counts[key] = counts.get(key, 0) + 1
        raw.setdefault(key, part.strip())
        if counts[key] >= min_repeats:
            return {
                "loop": True,
                "kind": "repeated_sentence",
                "span": raw[key],
                "repeats": counts[key],
            }
    return {"loop": False}


def semantic_loop(
    text: str, *, ngram: int = 6, min_repeats: int = 3
) -> dict:
    """Combined semantic-loop label with first-hit evidence."""
    for check in (
        lambda: word_ngram_loop(text, ngram=ngram, min_repeats=min_repeats),
        lambda: repeated_sentence_loop(text),
    ):
        hit = check()
        if hit["loop"]:
            return {"loop_semantic": True, **{k: hit[k] for k in hit if k != "loop"}}
    return {"loop_semantic": False}
