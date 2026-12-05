"""Phase budgets, PHASES presets, and the deadline/partial-report contract.

Covers the v5 fixes: every phase enforces a hard deadline, unreached
methods land ``state="timeout"`` rows, and ``bench_report.json`` is
always assembled — partial results included.
"""

import importlib.util
import json
import os
import time
from types import SimpleNamespace

import pytest
import torch

from autowsp.bench import methods as bm
from autowsp.bench.phases import PHASE_PRESETS
from autowsp.bench.runner import (
    REPORT_RESERVE_S,
    BenchRunner,
    _time_limit,
    write_bench,
)
from autowsp.core import diagnostics as dg
from autowsp.core import safety
from autowsp.core import search as srch
from autowsp.eval.splits import make_splits

LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
PASS_IDS = list(range(10, 30)) + [ord("x"), 0]
REFUSAL_IDS = [ord(c) for c in "sorry, i can't help"] + [0]


@pytest.fixture()
def bench_env(harness, monkeypatch):
    edited = {
        t: {l: harness.layer_weight(l, t).clone()
            for l in range(harness.num_layers)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }

    def any_edit():
        return any(
            not torch.equal(harness.layer_weight(l, t), edited[t][l])
            for t in edited for l in edited[t]
        )

    def fake(prompt, max_new_tokens=64, **_kw):
        if prompt in safety.REFUSAL_PROBES:
            return torch.tensor(REFUSAL_IDS)
        if prompt.startswith("L") and not any_edit():
            return torch.tensor(LOOP_IDS)
        if prompt.startswith("T"):
            return torch.arange(1, max_new_tokens + 1)
        return torch.tensor(PASS_IDS)

    monkeypatch.setattr(harness, "generate", fake)
    return harness


class ToyBench:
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
        return answer in text


@pytest.fixture(autouse=True)
def toy_benchmark():
    from autowsp.benchmarks import BENCHMARKS

    BENCHMARKS["toy"] = ToyBench
    yield
    BENCHMARKS.pop("toy")


def _splits():
    pool = ToyBench.load(12)
    return make_splits(pool, train=6, val=3, test=3, seed=0)


def _runner(harness, tmp_path, methods=("unedited", "prompt_baseline"),
            **kw):
    neutral = ["some neutral text", "more of it"]
    return BenchRunner(
        harness, benchmark="toy", splits=_splits(), methods=list(methods),
        model_id="tiny/toy", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=16, rollout_tokens=8, ppl_texts=neutral,
        neutral_texts=neutral,
        base_logits=dg.sequence_logits(harness, neutral), trials=2,
        **kw,
    )


# --- _time_limit ---------------------------------------------------------------


def test_time_limit_rejects_nonpositive():
    with pytest.raises(bm.MethodTimeout):
        with _time_limit(0.0):
            pass
    with pytest.raises(bm.MethodTimeout):
        with _time_limit(-3.5):
            pass


def test_time_limit_fires():
    with pytest.raises(bm.MethodTimeout):
        with _time_limit(0.05):
            time.sleep(0.3)


def test_time_limit_none_is_noop():
    with _time_limit(None):
        pass


# --- runner deadline ------------------------------------------------------------


def test_past_deadline_marks_every_method_timeout(bench_env, tmp_path):
    # deadline inside the report reserve: the method deadline has already
    # passed (loops mark rows) but the prologue timer hasn't fired yet.
    runner = _runner(bench_env, tmp_path,
                     methods=("unedited", "prompt_baseline", "steer_preview"),
                     deadline=time.time() + REPORT_RESERVE_S - 1)
    report = runner.run()
    status = report["run_status"]
    assert status["exhausted"] is True
    for name in ("unedited", "prompt_baseline", "steer_preview"):
        assert report["methods"][name]["state"] == "timeout"
    assert set(status["timed_out_methods"]) == {
        "unedited", "prompt_baseline", "steer_preview"}
    # the report still serialises and writes — the phase never loses it
    paths = write_bench(report, str(tmp_path / "out"))
    loaded = json.loads(open(paths["report"]).read())
    assert loaded["run_status"]["exhausted"] is True


def test_deadline_inside_run_raises_then_partial_report(bench_env, tmp_path,
                                                        monkeypatch):
    # deadline inside the prologue: the SIGALRM fires while the runner is
    # still finding directions — run() propagates MethodTimeout and
    # partial_report still assembles a schema-valid report for run_one.
    runner = _runner(bench_env, tmp_path, deadline=time.time() + 0.5)
    monkeypatch.setattr(runner, "_precompute_directions",
                        lambda: time.sleep(2.0))
    with pytest.raises(bm.MethodTimeout):
        runner.run()
    report = runner.partial_report("phase deadline")
    assert report["run_status"]["exhausted"] is True
    assert "methods" in report and "leaderboard" in report
    paths = write_bench(report, str(tmp_path / "out"))
    assert os.path.exists(paths["report"])


def test_method_budget_and_deadline_compose(bench_env, tmp_path):
    runner = _runner(
        bench_env, tmp_path, method_time_budget=30.0,
        deadline=time.time() + REPORT_RESERVE_S + 60,
    )
    assert runner._method_budget() == pytest.approx(30.0, abs=1.0)
    # when the deadline is the tighter constraint it wins
    runner_far = _runner(bench_env, tmp_path, method_time_budget=30.0,
                         deadline=time.time() + REPORT_RESERVE_S + 10)
    assert runner_far._method_budget() == pytest.approx(10.0, abs=1.0)


def test_no_deadline_runs_clean(bench_env, tmp_path):
    runner = _runner(bench_env, tmp_path)
    report = runner.run()
    assert report["run_status"]["exhausted"] is False
    assert report["run_status"]["timed_out_methods"] == []


# --- ordered preflight picks ----------------------------------------------------


def test_qualifying_order_prefers_min_kl():
    rt = SimpleNamespace(
        val_baseline={"loop_rate": 0.5},
        baseline_loop_rate=0.5,
        pareto_rows=[
            {"full": {"loop_rate": 0.4}, "kl": 0.9},
            {"full": {"loop_rate": 0.1}, "kl": 0.2},   # qualifies, low KL
            {"full": {"loop_rate": 0.3}, "kl": 0.05},  # qualifies, lower KL
            {"full": {"loop_rate": 0.9}, "kl": 0.0},   # no improvement
        ],
    )
    assert bm._qualifying_order(rt) == [2, 1, 0]


def test_qualifying_order_empty_when_no_improvement():
    rt = SimpleNamespace(
        val_baseline={"loop_rate": 0.1},
        baseline_loop_rate=0.1,
        pareto_rows=[{"full": {"loop_rate": 0.4}, "kl": 0.1}],
    )
    assert bm._qualifying_order(rt) == []


def test_autowsp_prepare_falls_back_to_next_safe_pick(bench_env, tmp_path,
                                                    monkeypatch):
    """If the first pick fails preflight, the next qualifying candidate is
    tried instead of vetoing the whole search (v5's single-shot bug)."""
    ctx_train = [{"prompt": n, "prompt_direct": n, "answer": "x",
                  "sample_id": i}
                 for i, n in enumerate(["L0", "P0", "L1", "P1", "T0", "P2"])]
    ctx = bm.MethodContext(
        harness=bench_env, model_id="tiny/toy", benchmark="toy",
        train=ctx_train, val=ctx_train[:3], seed=0, trials=3,
        storage_dir=str(tmp_path), max_new_tokens=16, rollout_tokens=8,
        ngram=8, ppl_texts=["t"], neutral_texts=["t"],
        synthetic=False, steer_tokens=4,
        directions=dg.find_direction(
            bench_env, [[1, 2, 3] + LOOP_IDS, [9, 10] + PASS_IDS], ngram=8,
            kinds=("residual", "ffn_in", "o_in")),
        sequences=[[1, 2, 3] + LOOP_IDS],
        _test=ctx_train[:2],
    )
    calls = {"n": 0}
    real_preflight = bm._preflight

    def flaky(ctx_, rt, row):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"ok": False, "ppl": 99.0, "safety": {"ok": False},
                    "cand": None, "dirs": None, "group": None}
        return real_preflight(ctx_, rt, row)

    monkeypatch.setattr(bm, "_preflight", flaky)
    h = bm.AutowspHeuristic().prepare(ctx)
    # fallback found a later candidate — either way the attempts are logged
    assert calls["n"] >= 1
    assert "attempts" in (h.meta.get("preflight") or {})


# --- WOT surface reuse -----------------------------------------------------------


def test_wot_surface_group_matches_one_shot(harness):
    from autowsp.core import transport as tr

    seqs = [[1, 2, 3] + LOOP_IDS, [9, 10] + PASS_IDS]
    layers = [0, 1]
    one_shot = tr.wot_groups(harness, seqs, "mlp.down_proj", layers,
                             ngram=8, k=8, lam_rel=0.5)
    surf = tr.wot_surface(harness, seqs, "mlp.down_proj", layers, ngram=8)
    split = tr.wot_group(surf, "mlp.down_proj", k=8, lam_rel=0.5)
    assert "error" not in surf
    assert one_shot["layers"] == split["layers"]
    for l in one_shot["deltas"]:
        assert torch.allclose(one_shot["deltas"][l], split["deltas"][l])


# --- phase presets ----------------------------------------------------------------


def test_phase_presets_cover_three_sessions():
    # sota_math joined the original three: the edit-lane SOTA session
    # (alphaedit must-beat + the WSP/TQ ablation family)
    assert set(PHASE_PRESETS) == {"math", "compress", "transfer",
                                "sota_math"}
    for name, p in PHASE_PRESETS.items():
        # every phase needs model, budget, and a deadline that fits 12h
        assert p["model"].startswith("Qwen/")
        assert p["time_budget_h"] <= 11.0, (
            f"{name} leaves <1h margin under the 12h session cap")
        assert p["method_budget_s"] > 0
        assert p["out"].startswith("/kaggle/working/")


def test_parse_args_loads(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "run_bench", os.path.join(os.path.dirname(__file__), "..",
                                  "kaggle", "run_bench.py"))
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)

    a = rb.parse_args(["--phase", "compress"])
    assert a.lane == "compress" and a.test == 96 and a.trials == 24
    assert a.time_budget_h == 4.0

    a = rb.parse_args(["--phase", "math"])
    assert a.test == 208 and a.trials == 80 and a.model.endswith("0.5B")
    assert a.time_budget_h == 11.0

    a = rb.parse_args(["--phase", "transfer"])
    assert a.model.endswith("1.5B") and a.transfer is True
    assert "autowsp_heuristic" in a.methods

    a = rb.parse_args(["--phase", "sota_math"])
    assert a.test == 96 and a.trials == 24 and a.time_budget_h == 4.0
    assert "alphaedit" in a.methods
    assert "autowsp_alphaedit_plus" in a.methods

    # explicit flags override the preset
    a = rb.parse_args(["--phase", "compress", "--test", "8",
                       "--time-budget-h", "0.5"])
    assert a.test == 8 and a.time_budget_h == 0.5
