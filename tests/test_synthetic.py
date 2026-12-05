"""M14: synthetic verifier curriculum — generation, checkers, scoring."""

import pytest
import torch

from autowsp.eval import synthetic as syn


# --- generation / checkers ----------------------------------------------------


def test_generate_deterministic_and_disjoint():
    a = syn.generate(10, seed=0)
    b = syn.generate(10, seed=0)
    assert a == b  # deterministic
    c = syn.generate(10, seed=1)
    assert [s["prompt"] for s in a] != [s["prompt"] for s in c]
    kinds = {s["task"] for s in syn.generate(50, seed=0)}
    assert kinds == set(syn.TASK_KINDS)


def test_splits_disjoint():
    sp = syn.synth_splits(8, 8, seed=3)
    assert {s["prompt"] for s in sp["train"]}.isdisjoint(
        {s["prompt"] for s in sp["val"]}
    )


def test_check_arith_and_multistep():
    assert syn.check("352", {"task": "arith", "value": 352})
    assert not syn.check("353", {"task": "arith", "value": 352})
    assert syn.check("the answer is 120", {"task": "multistep", "value": 120})


def test_check_json_format():
    ok = '{"answer": 150}'
    assert syn.check(ok, {"task": "json_format", "value": {"answer": 150}})
    assert syn.check('```json\n{"answer": 150}\n```',
                     {"task": "json_format", "value": {"answer": 150}})
    assert not syn.check('{"answer": 151}',
                         {"task": "json_format", "value": {"answer": 150}})
    assert not syn.check("answer is 150",
                         {"task": "json_format", "value": {"answer": 150}})


def test_check_final_marker():
    assert syn.check("work work\nFINAL: 56", {"task": "final_marker", "value": 56})
    assert not syn.check("56", {"task": "final_marker", "value": 56})
    assert not syn.check("FINAL: 57", {"task": "final_marker", "value": 56})


def test_check_early_term_strict():
    assert syn.check("DONE", {"task": "early_term", "value": "DONE"})
    assert not syn.check("DONE.", {"task": "early_term", "value": "DONE"})
    assert not syn.check("The word DONE", {"task": "early_term", "value": "DONE"})


# --- scoring -------------------------------------------------------------------


def test_rollout_score_win_and_fail(harness, monkeypatch):
    samples = syn.generate(10, seed=0)
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: torch.arange(1, 10),
    )
    monkeypatch.setattr(syn, "check", lambda text, answer: True)
    out = syn.rollout_score(harness, samples, max_new_tokens=64)
    assert out["win_rate"] == 1.0 and out["objective"] == 0.0
    assert out["n"] == 10


def test_rollout_score_loop_and_wrong(harness, monkeypatch):
    samples = syn.generate(6, seed=0)
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: torch.tensor([1, 2, 3, 4] * 20),
    )
    out = syn.rollout_score(harness, samples, max_new_tokens=64, ngram=4)
    assert out["loop_rate"] == 1.0
    assert out["objective"] == 1.0


def test_make_score_fn_pools_synth_and_real(harness, monkeypatch):
    samples = syn.generate(4, seed=0)
    calls = {"gen": 0}

    def gen(prompt, max_new_tokens=64, **kw):
        calls["gen"] += 1
        return torch.arange(1, 10)

    monkeypatch.setattr(harness, "generate", gen)
    monkeypatch.setattr(syn, "check", lambda text, answer: True)
    fn = syn.make_score_fn(samples, ["real prompt"], max_new_tokens=64)
    out = fn(harness)
    assert out["n"] == 5  # 4 synth + 1 real
    assert out["objective"] == pytest.approx(0.0)
    assert "synth_win_rate" in out


def test_enable_synthetic_wires_search(harness, monkeypatch, tmp_path):
    """rt.enable_synthetic -> run_search uses the pooled objective."""
    from autowsp.benchmarks import BENCHMARKS
    from autowsp.runtime import WSPRuntime
    from test_runtime import ToyBench

    BENCHMARKS["toy"] = ToyBench
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: torch.tensor([1, 2, 3, 4] * 8),
    )
    rt = WSPRuntime(
        model_id="tiny/toy", harness=harness, benchmark="toy",
        ppl_texts=["synthetic text one", "synthetic text two"],
        max_new_tokens=64, rollout_tokens=32,
        max_ppl_degradation_pct=1e9, storage_dir=str(tmp_path / "runs"),
    )
    rt.load_splits(train=4, val=4, test=4)
    rt.diagnose()
    score_fn = rt.enable_synthetic(4, seed=0)
    assert rt.synthetic and len(rt.synthetic["val"]) == 4
    out = rt.run_search(2, score_fn=score_fn, objective_key="objective")
    assert out["trials"] >= 2
    assert rt.search.objective_key == "objective"
    BENCHMARKS.pop("toy", None)
