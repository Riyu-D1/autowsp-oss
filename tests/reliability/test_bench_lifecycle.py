"""Bench lifecycle instrumentation: every scored method gets a baseline
weight fingerprint verified after its window, committed edits report
their effective post-cast delta + fixed-prefix logit movement, and a
failed restore fails closed — later methods are marked contaminated
instead of being scored on suspect weights.
"""

import pytest
import torch

from autowsp.bench import methods as bm
from autowsp.bench.runner import BenchRunner
from autowsp.core import diagnostics as dg
from autowsp.core import patchfile, safety, search as srch

from .conftest import attach_scripted_decode


@pytest.fixture()
def bench_env(harness, monkeypatch):
    attach_scripted_decode(harness)
    return harness


def _S(names, i0=0):
    return [
        {"prompt": n, "prompt_direct": n, "answer": "x", "sample_id": i0 + j}
        for j, n in enumerate(names)
    ]


def _splits():
    return {
        "train": _S(["L0", "P0", "L1", "P1", "T0", "P2"]),
        "val": _S(["L2", "P3", "T1"], 100),
        "test": _S(["L3", "P4", "P5"], 200),
    }


def _runner(harness, methods, tmp_path):
    neutral = ["some neutral text", "more of it"]
    return BenchRunner(
        harness, benchmark="toy", splits=_splits(), methods=methods,
        model_id="tiny/toy", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=64, rollout_tokens=32, ppl_texts=neutral,
        neutral_texts=neutral,
        base_logits=dg.sequence_logits(harness, neutral), trials=4,
    )


class _Fixer:
    """Weights handle: real edit + real revert."""

    name = "fixer"
    group = "method"

    def prepare(self, ctx):
        def apply():
            W = ctx.harness.layer_weight(1, "mlp.down_proj")
            orig = W.clone()
            with torch.no_grad():
                W += 0.01
            return [(W, orig)]

        group = {
            "tensor": "mlp.down_proj", "layers": [1],
            "columns": {1: [0, 1, 2]},
            "deltas": {1: torch.full((3, 64), 0.01)},
            "directions": {1: torch.zeros(64)},
            "alphas": {1: 1.0},
            "params": {"op": {"op": "damp", "beta": 1.0}},
        }
        return bm.Handle(kind="weights", apply=apply, revert=srch.revert,
                         artifacts={"groups": [group]})


class _Noop:
    """Weights handle whose apply() writes nothing — a no-op edit."""

    name = "nooper"
    group = "method"

    def prepare(self, ctx):
        def apply():
            W = ctx.harness.layer_weight(1, "mlp.down_proj")
            return [(W, W.clone())]  # returns pairs but writes nothing

        return bm.Handle(kind="weights", apply=apply, revert=srch.revert)


class _DirtyApply:
    """apply() writes a weight then raises before returning the pairs —
    the non-transactional pattern the fingerprint check exists to catch."""

    name = "dirty_apply"
    group = "method"

    def prepare(self, ctx):
        def apply():
            W = ctx.harness.layer_weight(0, "mlp.down_proj")
            with torch.no_grad():
                W += 1.0
            raise RuntimeError("apply crashed mid-write")

        return bm.Handle(kind="weights", apply=apply, revert=srch.revert)


class _BadRevert:
    """revert() raises — the fail-closed path."""

    name = "bad_revert"
    group = "method"

    def prepare(self, ctx):
        def apply():
            W = ctx.harness.layer_weight(1, "mlp.down_proj")
            orig = W.clone()
            with torch.no_grad():
                W += 0.01
            return [(W, orig)]

        def revert(_applied):
            raise RuntimeError("simulated revert failure")

        return bm.Handle(kind="weights", apply=apply, revert=revert)


def _run_with(harness, adapters, methods, tmp_path, monkeypatch):
    for a in adapters:
        bm.ADAPTERS[a.name] = a
    try:
        return _runner(harness, methods, tmp_path).run()
    finally:
        for a in adapters:
            bm.ADAPTERS.pop(a.name, None)


# --- instrumentation -------------------------------------------------------------


def test_weights_block_on_committed_edit(bench_env, tmp_path, monkeypatch):
    report = _run_with(bench_env, [_Fixer],
                       ["unedited", "fixer"], tmp_path, monkeypatch)
    m = report["methods"]
    w = m["fixer"]["weights"]
    assert w["applied"] is True
    assert w["restored"] is True
    assert w["delta"]["delta_fro"] > 0
    assert w["delta"]["n_columns_effective"] == 128  # all columns changed
    assert w["delta"]["param_count"] == 64 * 128
    assert w["logit_maxdiff"] > 0
    assert w["noop"] is False
    # unedited baseline: fingerprint verified, never applied
    assert m["unedited"]["weights"]["applied"] is False
    assert m["unedited"]["weights"]["restored"] is True
    assert report["weights_integrity"] is True
    art = m["fixer"]["artifact"]
    assert art["schema"] == "wsp-groups" and art["format_version"] == 2
    assert len(art["sha256"]) == 64


def test_noop_edit_is_flagged(bench_env, tmp_path, monkeypatch):
    report = _run_with(bench_env, [_Noop],
                       ["unedited", "nooper"], tmp_path, monkeypatch)
    w = report["methods"]["nooper"]["weights"]
    assert w["applied"] is True and w["noop"] is True
    assert w["delta"]["delta_fro"] == 0.0
    assert w["restored"] is True


def test_failed_apply_is_isolated_but_flagged(bench_env, tmp_path, monkeypatch):
    """apply() crashing mid-write: the row errors, the fingerprint check
    catches the dirty weight, and downstream methods are marked
    contaminated rather than scored."""
    W = bench_env.layer_weight(0, "mlp.down_proj")
    orig = W.clone()  # the dirty apply never restores -> we must
    try:
        report = _run_with(
            bench_env, [_DirtyApply],
            ["unedited", "dirty_apply", "prompt_baseline"], tmp_path,
            monkeypatch,
        )
        m = report["methods"]
        assert m["dirty_apply"]["error"].startswith("RuntimeError")
        assert m["dirty_apply"]["weights"]["restored"] is False
        assert m["prompt_baseline"]["contaminated"] is True
        assert "failed to restore" in m["prompt_baseline"]["error"]
        assert report["weights_integrity"] is False
    finally:
        with torch.no_grad():
            W.copy_(orig)


def test_revert_failure_fails_closed(bench_env, tmp_path, monkeypatch):
    W = bench_env.layer_weight(1, "mlp.down_proj")
    orig = W.clone()  # the bad revert never restores -> we must
    try:
        report = _run_with(
            bench_env, [_BadRevert],
            ["unedited", "bad_revert", "prompt_baseline"], tmp_path,
            monkeypatch,
        )
        m = report["methods"]
        assert "revert_error" in m["bad_revert"]
        assert m["bad_revert"]["weights"]["restored"] is False
        # scored metrics may still be present but the row is marked unsafe
        assert m["bad_revert"]["weights"]["applied"] is True
        assert m["prompt_baseline"]["contaminated"] is True
        assert report["weights_integrity"] is False
    finally:
        with torch.no_grad():
            W.copy_(orig)
