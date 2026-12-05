"""Eval manifest: dataset provenance, split fingerprints, decode config.

Every bench run writes a manifest declaring *what was actually measured*:
which dataset revision, which prompts landed in which split (sha256
fingerprints, not the prompts themselves), which decode budget and EOS
policy, which model lane (base/instruct/reasoner — they are not
interchangeable), and whether the test fingerprint collides with an
already-exposed set such as the v3 test 48.
"""

from __future__ import annotations

import hashlib
import json
import subprocess

#: Known exposures: fingerprints of test sets already used for candidate
#: selection or published leaderboard tables. Anything colliding is
#: development/replay evidence, never confirmation evidence.
KNOWN_EXPOSURES = {
    "math500|seed=0|32/16/48": {
        "run": "v3 (Kaggle riyanshd1/autowsp-wsp-bench-gpu v3, 2026-11-06)",
        "status": "exposed — replay evidence only",
    }
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_fingerprint(samples: list[dict]) -> str:
    """Stable fingerprint of a split's question identities."""
    keys = [
        s.get("unique_id") or sha256_text(s.get("prompt", ""))[:16]
        for s in samples
    ]
    return sha256_text("|".join(sorted(str(k) for k in keys)))[:16]


def split_signature(splits: dict) -> str:
    """``name=size`` signature used for exposure lookup, e.g. '32/16/48'."""
    return "/".join(str(len(splits[k])) for k in ("train", "val", "test"))


def model_lane(model_id: str) -> str:
    """Classify the deployment lane: base / instruct / reasoner.

    Qwen2.5 base is not a thinking model; instruct-tuned and reasoning
    models have different native budgets and prompt templates, so lanes
    are never silently merged.
    """
    m = model_id.lower()
    if any(t in m for t in ("qwq", "r1", "-reason", "thinking", "-think")):
        return "reasoner"
    if "instruct" in m or "-chat" in m or "-it" in m.split("/")[-1]:
        return "instruct"
    return "base"


#: Advisory native decode budgets per lane — what the model's own
#: distribution supports before truncation artefacts dominate.
NATIVE_BUDGETS = {"base": 512, "instruct": 2048, "reasoner": 32768}


def git_sha(cwd: str | None = None) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=cwd, timeout=5,
        ).stdout.strip() or None
    except Exception:
        return None


def build_manifest(
    *,
    benchmark: str,
    dataset_id: str | None,
    splits: dict,
    seed: int,
    model_id: str,
    decode_config: dict,
    prompt_template_sha: str | None = None,
    proxy_label: str = "train_rollout",
    git: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Assemble the manifest dict for one bench run.

    ``decode_config`` carries the declared protocol knobs (budgets, ngram,
    sampling); ``proxy_label`` marks whether the search objective was the
    synthetic curriculum or a real train rollout — synthetic search must
    never be mislabeled as the real test result.
    """
    sig = f"{benchmark}|seed={seed}|{split_signature(splits)}"
    lane = model_lane(model_id)
    m = {
        "schema": "eval_manifest/v1",
        "benchmark": benchmark,
        "dataset_id": dataset_id,
        "seed": seed,
        "splits": {
            k: {
                "n": len(v),
                "fingerprint": split_fingerprint(v),
                "sample_ids": [s.get("sample_id") for s in v],
                "unique_ids": [
                    s.get("unique_id") for s in v if s.get("unique_id")
                ],
            }
            for k, v in splits.items()
        },
        "split_signature": sig,
        "model": {"id": model_id, "lane": lane,
                  "native_budget_advisory": NATIVE_BUDGETS.get(lane)},
        "decode": decode_config,
        "prompt_template_sha256": prompt_template_sha,
        "surfaces": {
            "search_proxy": proxy_label,
            "final_eval": "real_benchmark_test_locked",
        },
        "code_sha": git,
        "exposure": KNOWN_EXPOSURES.get(
            sig, {"status": "no known prior exposure"}
        ),
        "eos_policy": (
            "generation stops at the model's native EOS ids "
            "(tokenizer + generation_config); a completion counts as "
            "natural only when an EOS id was actually generated inside "
            "the token budget"
        ),
        **(extra or {}),
    }
    return m


def write_manifest(manifest: dict, path: str) -> str:
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return path
