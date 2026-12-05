"""Runtime tests: diagnose -> search -> choose -> commit -> report (offline)."""

import json

import pytest
import torch

from autowsp.benchmarks import BENCHMARKS
from autowsp.runtime import WSPRuntime


class ToyBench:
    """Offline benchmark; L-prefix prompts loop until the model is edited."""

    @staticmethod
    def load(n_samples, seed=0, split=None):
        prompts = ["L0", "P0", "L1", "P1", "T0", "P2",
                   "L2", "P3", "P4", "L3", "T1", "P5"]
        return [
            {"prompt": p, "prompt_direct": p, "answer": "x", "sample_id": i}
            for i, p in enumerate(prompts[:n_samples])
        ]

    @staticmethod
    def check(text, answer):
        return True


@pytest.fixture(autouse=True)
def toy_benchmark():
    BENCHMARKS["toy"] = ToyBench
    yield
    BENCHMARKS.pop("toy")


@pytest.fixture()
def rt(harness, monkeypatch, tmp_path):
    """Runtime whose fake decoder stops looping once layer-1 down_proj moves."""
    W_ref = harness.layer_weight(1, "mlp.down_proj")
    orig = W_ref.clone()

    def fake_generate(prompt, max_new_tokens=64, **_kw):
        edited = not torch.equal(W_ref, orig)
        if prompt.startswith("L") and not edited:
            return torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 4)  # 8-gram loops
        if prompt.startswith("T"):
            return torch.arange(1, max_new_tokens + 1)  # limit, no eos
        return torch.tensor(list(range(10, 30)) + [0])  # eos -> pass

    monkeypatch.setattr(harness, "generate", fake_generate)
    return WSPRuntime(
        model_id="tiny/toy",
        harness=harness,
        benchmark="toy",
        ppl_texts=["some wikitext-ish text", "and some more of it"],
        max_new_tokens=64,
        rollout_tokens=32,
        # the random-init model's ppl is unstable under any edit; mechanics
        # tests use a permissive guardrail (real runs keep the default 5%)
        max_ppl_degradation_pct=1e9,
        storage_dir=str(tmp_path / "runs"),
    )


@pytest.fixture()
def rt_diagnosed(rt):
    rt.load_splits(train=6, val=3, test=3)
    rt.diagnose()
    return rt


def test_load_splits_and_diagnose(rt):
    sizes = rt.load_splits(train=6, val=3, test=3)
    assert sizes == {"train": 6, "val": 3, "test": 3}
    diag = rt.diagnose()
    assert diag["n"] == 6
    assert diag["accuracy"] == 1.0  # toy check always true
    assert diag["proxy_loop_rate"] >= 0.0
    assert diag["base_ppl"] > 1.0
    assert rt._sequences and rt.baseline_loop_rate is not None


def test_run_search_produces_pareto(rt_diagnosed):
    out = rt_diagnosed.run_search(n_trials=4)
    assert out["trials"] >= 4
    assert isinstance(out["pareto"], list)
    assert "spearman_proxy_vs_full_loop" in out["proxy_correlation"]
    assert rt_diagnosed.val_baseline is not None


def test_candidates_report_small(rt_diagnosed):
    rt_diagnosed.run_search(n_trials=4)
    raw = rt_diagnosed.candidates_report()
    assert len(raw) <= 1024
    parsed = json.loads(raw)
    assert "failure" in parsed and "candidates" in parsed


def test_search_more_continues_study(rt_diagnosed):
    rt_diagnosed.run_search(n_trials=2)
    n1 = len(rt_diagnosed.search.study.trials)
    rt_diagnosed.run_search(n_trials=2, space_override={"alpha": [0.9, 1.1]})
    assert len(rt_diagnosed.search.study.trials) == n1 + 2
    assert rt_diagnosed.search.space["alpha"] == [0.9, 1.1]
    with pytest.raises(ValueError):
        rt_diagnosed.search.set_space_override({"bogus": [1, 2]})


def test_commit_choice_and_final_report(rt_diagnosed, monkeypatch):
    rt_diagnosed.run_search(n_trials=6)
    idx = rt_diagnosed.heuristic_choice()
    if idx is None:  # pareto may contain only non-improving edits
        idx = 0
        rt_diagnosed.pareto_rows[idx]["full"]["loop_rate"] = -1  # force pick
    out = rt_diagnosed.commit_choice(idx)
    assert out["committed"] is True, out

    monkeypatch.setattr(
        "autowsp.eval.report.sidebench.mmlu_samples",
        lambda **kw: (_ for _ in ()).throw(OSError("offline")),
    )
    report = rt_diagnosed.final_report()
    assert set(report["baselines"]) == {"unedited", "direct_decode", "forced_cutoff"}
    assert report["edited"] is not None
    assert "accuracy_diff_ci95" in report["paired_stats_vs_unedited"]
    assert report["side_benchmarks"]["mmlu"]["skipped"]
    assert "kl_to_base" in report["side_benchmarks"]


def test_commit_out_of_range(rt_diagnosed):
    rt_diagnosed.run_search(n_trials=2)
    out = rt_diagnosed.commit_choice(99)
    assert out["committed"] is False


def test_evaluate_split_errors_before_splits(rt):
    assert "error" in rt.evaluate_split("train")
    rt.load_splits(train=4, val=2, test=2)
    ev = rt.evaluate_split("train", num_samples=2)
    assert ev["n"] == 2
