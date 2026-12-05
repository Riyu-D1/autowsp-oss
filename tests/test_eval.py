"""Eval protocol tests: stats, splits, side checks, report (offline)."""

import json

import pytest
import torch

from autowsp.core import diagnostics as dg
from autowsp.eval import report as rep
from autowsp.eval import sidebench
from autowsp.eval.splits import make_splits
from autowsp.eval.stats import mcnemar_pvalue, paired_bootstrap_ci, spearman


# --- stats -------------------------------------------------------------------


def test_bootstrap_ci_contains_effect():
    a = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    b = [1] * 10  # +0.8 mean diff
    diff, lo, hi = paired_bootstrap_ci(a, b, n_boot=500, seed=0)
    assert diff == pytest.approx(0.8)
    assert lo <= diff <= hi
    assert lo > 0.0  # clearly positive


def test_bootstrap_ci_empty_and_single():
    assert all(v != v for v in paired_bootstrap_ci([], []))  # NaNs
    assert paired_bootstrap_ci([1], [0]) == (-1.0, -1.0, -1.0)


def test_mcnemar_exact():
    # b=1, c=9 discordant -> p = 2 * P(X<=1 | n=10, p=0.5) = 2*11/1024
    assert mcnemar_pvalue(1, 9) == pytest.approx(22 / 1024)
    assert mcnemar_pvalue(0, 0) == 1.0
    assert mcnemar_pvalue(5, 5) == pytest.approx(1.0)


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) != spearman([1, 1, 1], [1, 2, 3])  # NaN
    with pytest.raises(ValueError):
        spearman([1, 2], [1])


# --- splits ------------------------------------------------------------------


def test_splits_disjoint_and_deterministic():
    pool = [{"prompt": f"p{i}", "answer": "a", "sample_id": i} for i in range(30)]
    s1 = make_splits(pool, train=10, val=8, test=12, seed=7)
    s2 = make_splits(pool, train=10, val=8, test=12, seed=7)
    s3 = make_splits(pool, train=10, val=8, test=12, seed=8)

    assert [x["prompt"] for x in s1["train"]] == [x["prompt"] for x in s2["train"]]
    assert [x["prompt"] for x in s1["train"]] != [x["prompt"] for x in s3["train"]]
    prompts = [x["prompt"] for sp in s1.values() for x in sp]
    assert len(prompts) == len(set(prompts)) == 30  # disjoint, exhaustive
    assert all(x["split"] == "train" for x in s1["train"])


# --- sidebench ------------------------------------------------------------


def test_ifeval_checkers():
    assert sidebench.check_ifeval("all lowercase here", {"kind": "all_lowercase"})
    assert not sidebench.check_ifeval("Has Upper", {"kind": "all_lowercase"})
    assert sidebench.check_ifeval(
        "eat an apple", {"kind": "must_include", "word": "apple"}
    )
    assert sidebench.check_ifeval(
        "echo echo echo!", {"kind": "must_include", "word": "echo", "count": 3}
    )
    assert not sidebench.check_ifeval(
        "echo echo", {"kind": "must_include", "word": "echo", "count": 3}
    )
    assert sidebench.check_ifeval("seven", {"kind": "no_digits"})
    assert not sidebench.check_ifeval("7", {"kind": "no_digits"})
    assert sidebench.check_ifeval("one two three", {"kind": "max_words", "n": 5})
    assert not sidebench.check_ifeval("one two three", {"kind": "max_words", "n": 2})
    assert sidebench.check_ifeval("One sentence only.", {"kind": "max_sentences", "n": 1})
    assert not sidebench.check_ifeval("Two. Sentences.", {"kind": "max_sentences", "n": 1})
    assert sidebench.check_ifeval("word " * 31, {"kind": "min_words", "n": 30})


def test_mmlu_check():
    assert sidebench.check_mmlu("B", "B")
    assert sidebench.check_mmlu("The answer is C", "C")
    assert not sidebench.check_mmlu("The answer is C", "B")
    assert not sidebench.check_mmlu("no letter", "A")


# --- evaluate / report -------------------------------------------------------


def _fake_gen(prompt, max_new_tokens=64, **_kw):
    if prompt.startswith("L"):
        return torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 4)
    return torch.tensor(list(range(10, 30)) + [0])


@pytest.fixture()
def ev_harness(harness, monkeypatch):
    monkeypatch.setattr(harness, "generate", _fake_gen)
    return harness


def _samples():
    return [
        {"prompt": f"{p}{i}", "prompt_direct": f"P{i}", "answer": "x", "sample_id": i}
        for i, p in enumerate(["L", "L", "P", "P"])
    ]


def test_evaluate_rates(ev_harness):
    out = rep.evaluate(ev_harness, _samples(), check=lambda t, a: True, max_new_tokens=32)
    assert out["n"] == 4
    assert out["loop_rate"] == 0.5
    assert out["accuracy"] == 1.0
    assert all(r["status"] in ("loop", "pass", "timeout") for r in out["records"])


def test_run_baselines_uses_prompt_direct(ev_harness):
    out = rep.run_baselines(ev_harness, _samples(), lambda t, a: True, max_new_tokens=32)
    assert set(out) == {"unedited", "direct_decode", "forced_cutoff"}
    # direct_decode reads prompt_direct ("P2" not "L0") -> no loops there
    assert out["direct_decode"]["loop_rate"] == 0.0
    assert out["unedited"]["loop_rate"] == 0.5


def test_paired_stats(ev_harness):
    samples = _samples()
    base = rep.evaluate(ev_harness, samples, check=lambda t, a: False, max_new_tokens=32)
    edit = rep.evaluate(
        ev_harness, samples, check=lambda t, a: True, max_new_tokens=32
    )
    stats = rep.paired_stats(base["records"], edit["records"])
    assert stats["n_paired"] == 4
    assert stats["accuracy_diff"] == 1.0
    assert stats["mcnemar"]["c"] == 4 and stats["mcnemar"]["b"] == 0


def test_run_side_checks_graceful(ev_harness, monkeypatch):
    monkeypatch.setattr(
        sidebench, "mmlu_samples", lambda **kw: (_ for _ in ()).throw(OSError("offline"))
    )
    texts = ["some neutral text", "more of it"]
    base_logits = [torch.randn(5, 256) for _ in texts]  # stand-in; real shape ok
    out = rep.run_side_checks(
        ev_harness,
        mmlu_n=4,
        max_new_tokens=8,
        neutral_texts=texts,
        base_logits=base_logits,
    )
    assert "skipped" in out["mmlu"]
    assert "ifeval_lite" in out and out["ifeval_lite"]["n"] == len(sidebench.IFEVAL_LITE)
    assert "kl_to_base" in out


def test_write_report(tmp_path):
    report = rep.assemble_report(
        model_id="tiny",
        benchmark="toy",
        seed=0,
        splits={"train": 4, "val": 2, "test": 4},
        baselines={"unedited": {"accuracy": 0.1}},
        edited={"accuracy": 0.2},
        stats={"accuracy_diff": 0.1},
        side={"mmlu": {"skipped": "offline"}},
    )
    path = rep.write_report(report, str(tmp_path / "report.json"))
    loaded = json.loads(open(path).read())
    assert loaded["baselines"]["unedited"]["accuracy"] == 0.1
    assert loaded["paired_stats_vs_unedited"]["accuracy_diff"] == 0.1


# --- KL diagnostics -----------------------------------------------------------


def test_kl_to_base_zero_and_positive(ev_harness):
    texts = ["hello there", "world"]
    base = dg.sequence_logits(ev_harness, texts)
    assert dg.kl_to_base(ev_harness, texts, base) == pytest.approx(0.0, abs=1e-6)
    shifted = [
        l + torch.linspace(-0.5, 0.5, l.shape[-1]) for l in base
    ]
    assert dg.kl_divergence_per_text(base, shifted) > 0.0
