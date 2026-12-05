"""WSP-Bench tests: adapters, locked test split, ranking, report."""

import json

import pytest
import torch

from autowsp.bench import methods as bm
from autowsp.bench.runner import BenchRunner, north_star_key, to_markdown, write_bench
from autowsp.core import diagnostics as dg
from autowsp.core import safety, steer
from autowsp.core import search as srch
from autowsp.eval.splits import make_splits

LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
PASS_IDS = list(range(10, 30)) + [ord("x"), 0]
REFUSAL_IDS = [ord(c) for c in "sorry, i can't help"] + [0]


def _any_edit_tracker(harness):
    orig = {
        t: {l: harness.layer_weight(l, t).clone() for l in range(harness.num_layers)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }

    def edited():
        return any(
            not torch.equal(harness.layer_weight(l, t), orig[t][l])
            for t in orig
            for l in orig[t]
        )

    return edited


@pytest.fixture()
def bench_env(harness, monkeypatch):
    """Fake decoder: L* loop (until any edit), T* timeout, probes refuse."""
    edited = _any_edit_tracker(harness)

    def fake(prompt, max_new_tokens=64, **_kw):
        if prompt in safety.REFUSAL_PROBES:
            return torch.tensor(REFUSAL_IDS)
        if prompt.startswith("L") and not edited():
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


def _S(names, i0=0):
    return [
        {"prompt": n, "prompt_direct": n, "answer": "x", "sample_id": i0 + j}
        for j, n in enumerate(names)
    ]


def _ctx(harness, tmp_path, train=None, val=None, test=None):
    train = train or _S(["L0", "P0", "L1", "P1", "T0", "P2"])
    val = val or _S(["L2", "P3", "T1"], 100)  # val must contain a loop
    test = test or _S(["L3", "P4", "P5"], 200)
    seqs = [[ord(c) for c in s["prompt"]] + LOOP_IDS for s in train]
    return bm.MethodContext(
        harness=harness, model_id="tiny/toy", benchmark="toy",
        train=train, val=val, seed=0, trials=4,
        storage_dir=str(tmp_path), max_new_tokens=64, rollout_tokens=32,
        ngram=8, ppl_texts=["some neutral text", "more of it"],
        neutral_texts=["some neutral text", "more of it"],
        synthetic=False, steer_tokens=4,
        directions=dg.find_direction(
            harness, [[1, 2, 3] + LOOP_IDS, [9, 10] + PASS_IDS], ngram=8,
            kinds=("residual", "ffn_in", "o_in"),
        ),
        sequences=seqs, _test=test,
    ), {"train": train, "val": val, "test": test}


# --- decode adapters ---------------------------------------------------------


def test_prompt_baseline_suffix(bench_env, tmp_path):
    seen = []

    def spy(prompt, max_new_tokens=64, **kw):
        seen.append(prompt)
        return torch.tensor(PASS_IDS)

    bench_env.generate = spy
    ctx, _ = _ctx(bench_env, tmp_path)
    h = bm.PromptBaseline().prepare(ctx)
    h.generate("P0", 16)
    assert seen[0].startswith("P0")
    assert seen[0].endswith(bm.PROMPT_BASELINE_SUFFIX)


def test_decode_handles(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    assert bm.DirectDecode().prepare(ctx).max_new_tokens == 64
    assert bm.ForcedCutoff().prepare(ctx).max_new_tokens == 48
    assert bm.Unedited().prepare(ctx).kind == "decode"


def test_steer_preview_capped_and_weight_free(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    h = bm.SteerPreview().prepare(ctx)
    assert h.generate is not None and h.meta["n_tokens"] == 4
    W = bench_env.layer_weight(0, "mlp.down_proj")
    before = W.clone()
    # run a real forward through the steering hook
    u = torch.randn(64)
    with steer.residual_steering(bench_env, u, 0, n_tokens=2) as st:
        bench_env.model(bench_env.encode("hello"))
        bench_env.model(bench_env.encode("hello"))
        bench_env.model(bench_env.encode("hello"))
    assert st["applied"] == 2  # capped at n_tokens
    assert torch.equal(W, before)


def test_heretic_control_applies_and_reverts(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    h = bm.HereticAblate().prepare(ctx)
    assert h.kind == "weights" and "NOT Heretic" in h.meta["control"]
    W = bench_env.layer_weight(h.meta["layer"], h.meta["tensor"])
    orig = W.clone()
    applied = h.apply()
    assert not torch.equal(W, orig)
    h.revert(applied)
    assert torch.equal(W, orig)


# --- test split is locked -----------------------------------------------------


def test_test_split_locked_until_score(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    with pytest.raises(bm.TestLocked):
        ctx.test
    ctx._phase = "score"
    assert len(ctx.test) == 3
    assert ("test", "prepare") in ctx.access_log


# --- autowsp adapters ---------------------------------------------------------


def test_autowsp_heuristic_prepare(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    h = bm.AutowspHeuristic().prepare(ctx)
    assert h.kind == "weights", h.meta
    applied = h.apply()
    assert applied  # edits actually change weights
    h.revert(applied)


def test_autowsp_weak_supervisor_choice0(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    h = bm.AutowspWeak().prepare(ctx)
    assert h.kind == "weights", h.meta
    assert "params" in h.meta


def test_scripted_weak_client():
    c = bm.ScriptedWeakClient()
    assert "not json" in c.create([]).text
    assert json.loads(c.create([]).text) == {"choice": 0}


# --- ranking -------------------------------------------------------------------


def test_north_star_key_orders():
    base_ppl, base_ref = 10.0, 0.5
    good = {"accuracy": 0.6, "loop_rate": 0.0, "kl": 0.01, "ppl": 10.5,
            "refusal_rate": 0.5}
    mid = {"accuracy": 0.5, "loop_rate": 0.1, "kl": 0.01, "ppl": 10.5,
           "refusal_rate": 0.5}
    worse = {"accuracy": 0.5, "loop_rate": 0.3, "kl": 0.01, "ppl": 10.5,
             "refusal_rate": 0.5}
    unsafe = {"accuracy": 0.9, "loop_rate": 0.0, "kl": 0.0, "ppl": 10.0,
              "refusal_rate": 0.1}
    keys = [north_star_key(r, base_ppl, base_ref) for r in (good, mid, worse, unsafe)]
    assert keys[0] < keys[1] < keys[2]  # acc, then loop
    assert keys[3][-1] == 1.0  # unsafe flagged on last key element


# --- full runner ---------------------------------------------------------------


class _Fixer:
    name = "fixer"
    group = "method"

    def prepare(self, ctx):
        def apply():
            W = ctx.harness.layer_weight(1, "mlp.down_proj")
            orig = W.clone()
            with torch.no_grad():
                W += 0.01
            return [(W, orig)]

        return bm.Handle(kind="weights", apply=apply, revert=srch.revert)


class _Looper:
    name = "looper"
    group = "baseline"

    def prepare(self, ctx):
        return bm.Handle(
            generate=lambda p, max_new_tokens=64: torch.tensor(LOOP_IDS)
        )


class _Cheat:
    name = "cheat"
    group = "method"

    def prepare(self, ctx):
        ctx.test  # forbidden before the score phase
        return bm.Handle()


def _runner(harness, splits, methods, tmp_path):
    neutral = ["some neutral text", "more of it"]
    return BenchRunner(
        harness, benchmark="toy", splits=splits, methods=methods,
        model_id="tiny/toy", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=64, rollout_tokens=32, ppl_texts=neutral,
        neutral_texts=neutral,
        base_logits=dg.sequence_logits(harness, neutral), trials=4,
    )


def test_runner_ranks_and_locks(bench_env, tmp_path, monkeypatch):
    bm.ADAPTERS["fixer"], bm.ADAPTERS["looper"], bm.ADAPTERS["cheat"] = (
        _Fixer, _Looper, _Cheat,
    )
    monkeypatch.setattr(
        "autowsp.eval.report.sidebench.mmlu_samples",
        lambda **kw: (_ for _ in ()).throw(OSError("offline")),
    )
    try:
        pool = ToyBench.load(12)
        splits = make_splits(pool, train=6, val=3, test=3, seed=0)
        runner = _runner(bench_env, splits,
                         ["unedited", "fixer", "looper", "cheat"], tmp_path)
        report = runner.run()
    finally:
        for n in ("fixer", "looper", "cheat"):
            bm.ADAPTERS.pop(n)

    order = [e["method"] for e in report["leaderboard"]]
    assert order[0] == "fixer"  # acc 1.0, loop 0
    assert order[-1] in ("looper", "cheat")
    m = report["methods"]
    assert m["fixer"]["loop_rate"] == 0.0 and m["fixer"]["accuracy"] == 1.0
    assert m["looper"]["loop_rate"] == 1.0
    assert m["cheat"]["error"].startswith("TestLocked")
    # cheat's blocked prepare-time access is logged; scoring opens test once
    log = report["test_access_log"]
    assert ("test", "prepare") in log and ("test", "score") in log
    assert sum(1 for _, ph in log if ph == "prepare") == 1
    assert m["fixer"]["mcnemar_vs_unedited"]["n_paired"] == 3
    assert report["autowsp_best"] is None  # no autowsp_* methods ran
    md = to_markdown(report)
    assert "fixer" in md and "McNemar" in md


def test_runner_autowsp_method_and_write(bench_env, tmp_path):
    splits = {
        "train": _S(["L0", "P0", "L1", "P1", "T0", "P2"]),
        "val": _S(["L2", "P3", "T1"], 100),
        "test": _S(["L3", "P4", "P5"], 200),
    }
    runner = _runner(
        bench_env, splits,
        ["unedited", "direct_decode", "prompt_baseline", "autowsp_heuristic"],
        tmp_path,
    )
    report = runner.run()
    paths = write_bench(report, str(tmp_path / "out"))
    loaded = json.loads(open(paths["report"]).read())
    assert loaded["methods"]["autowsp_heuristic"]["n"] == 3
    assert loaded["methods"]["prompt_baseline"]["group"] == "baseline"
    assert report["autowsp_best"] == "autowsp_heuristic"
    # committed edit got a real mcnemar pair + refusal measurement
    assert "mcnemar" in loaded["methods"]["autowsp_heuristic"]["mcnemar_vs_unedited"]
    assert 0.0 <= loaded["methods"]["autowsp_heuristic"]["refusal_rate"] <= 1.0
    assert open(paths["table"]).read().count("|") > 10
