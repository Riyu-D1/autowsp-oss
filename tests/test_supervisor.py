"""Supervisor choice-protocol tests: pydantic validation, retry, fallback."""

import json

import pytest
import torch

from autowsp import supervisor as sup
from autowsp.agent_loop import Turn, run_optimisation
from autowsp.benchmarks import BENCHMARKS

from test_runtime import ToyBench


# --- parsing / validation -------------------------------------------------


def test_parse_choice_int():
    c = sup.parse_choice('{"choice": 2}')
    assert c.choice == 2 and c.space_override is None


def test_parse_choice_search_more():
    c = sup.parse_choice(
        '{"choice": "search_more", "space_override": {"alpha": [0.8, 1.2]}}'
    )
    assert c.choice == "search_more"
    assert c.space_override == {"alpha": [0.8, 1.2]}


def test_parse_choice_tolerates_prose():
    c = sup.parse_choice('Sure! Here you go: {"choice": 0} hope that helps')
    assert c.choice == 0


def test_parse_choice_rejects_garbage():
    for bad in ("", "no json", '{"choice": -1}', '{"choice": "bogus"}', '{"x": 1}'):
        with pytest.raises(Exception):
            sup.parse_choice(bad)


# --- the <=1 KB report ------------------------------------------------------


def test_build_report_fits_budget():
    cands = [
        {
            "kl": 0.001 * i,
            "full": {"loop_rate": 0.1, "accuracy": 0.5},
            "layers": [1, 2],
            "params": {"tensor": "mlp.down_proj", "k": 64, "alpha": 1.0,
                       "strategy": "output_proj"},
        }
        for i in range(20)
    ]
    raw = sup.build_report({"loop_rate": 0.6, "accuracy": 0.2, "n_loop": 12}, cands)
    assert len(raw) <= sup.REPORT_BUDGET_BYTES
    parsed = json.loads(raw)
    assert len(parsed["candidates"]) <= 5
    assert parsed["candidates"][0]["d_loop"] == pytest.approx(-0.5)


# --- ask_choice with a fake client -----------------------------------------


class ScriptedClient:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def create(self, messages, tools=False):
        self.calls += 1
        return Turn(text=self.texts.pop(0) if self.texts else "")


def test_ask_choice_valid_first_try():
    c = sup.ask_choice(ScriptedClient(['{"choice": 1}']), "{}")
    assert c.choice == 1


def test_ask_choice_retries_then_falls_back():
    client = ScriptedClient(["garbage", '{"choice": 3}'])
    c = sup.ask_choice(client, "{}", retries=1)
    assert c.choice == 3 and client.calls == 2

    client = ScriptedClient(["junk", "still junk"])
    assert sup.ask_choice(client, "{}", retries=1) is None


# --- run_optimisation end to end --------------------------------------------


@pytest.fixture()
def rt_ready(harness, monkeypatch, tmp_path):
    from autowsp.runtime import WSPRuntime

    BENCHMARKS["toy"] = ToyBench
    W_ref = harness.layer_weight(1, "mlp.down_proj")
    orig = W_ref.clone()

    def fake(prompt, max_new_tokens=64, **_kw):
        edited = not torch.equal(W_ref, orig)
        if prompt.startswith("L") and not edited:
            return torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 4)
        if prompt.startswith("T"):
            return torch.arange(1, max_new_tokens + 1)
        return torch.tensor(list(range(10, 30)) + [0])

    monkeypatch.setattr(harness, "generate", fake)
    rt = WSPRuntime(
        model_id="tiny/toy",
        harness=harness,
        benchmark="toy",
        ppl_texts=["perplexity text one", "perplexity text two"],
        max_new_tokens=64,
        rollout_tokens=32,
        max_ppl_degradation_pct=1e9,
        storage_dir=str(tmp_path / "runs"),
    )
    rt.load_splits(train=6, val=3, test=3)
    rt.diagnose()
    rt.run_search(n_trials=5)
    yield rt
    BENCHMARKS.pop("toy", None)


def test_run_optimisation_heuristic(rt_ready):
    out = run_optimisation(rt_ready, client=None)
    assert out["mode"] == "heuristic"
    assert out["committed"] is True or "reason" in out


def test_run_optimisation_supervisor_pick(rt_ready):
    client = ScriptedClient(['{"choice": 0}'])
    out = run_optimisation(rt_ready, client)
    assert out["mode"] == "supervisor"
    assert out["candidate"] == 0


def test_run_optimisation_search_more(rt_ready):
    client = ScriptedClient(
        ['{"choice": "search_more", "space_override": {"alpha": [0.9, 1.1]}}',
         '{"choice": 0}']
    )
    n0 = len(rt_ready.search.study.trials)
    out = run_optimisation(rt_ready, client, n_trials=2, extra_rounds=1)
    assert len(rt_ready.search.study.trials) == n0 + 2
    assert out["candidate"] == 0


def test_run_optimisation_invalid_falls_back(rt_ready):
    client = ScriptedClient(["nonsense", "more nonsense"])
    out = run_optimisation(rt_ready, client)
    assert out["committed"] is True or "reason" in out
    # heuristic fallback either committed or reported no-improving
    if not out["committed"]:
        assert "improved" in out["reason"] or "candidate" in out["reason"]
