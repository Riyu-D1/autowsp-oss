"""Guardrail tests: perplexity, snapshot/rollback, safetensors export."""

import math

import pytest
import torch

from autowsp.core.guardrails import Guardrail


@pytest.fixture()
def guard(harness):
    return Guardrail(harness, ppl_texts=["the quick brown fox", "jumps over the lazy dog"])


def test_perplexity_finite(guard):
    ppl = guard.perplexity()
    assert math.isfinite(ppl) and ppl > 1.0


def test_evaluate_reports_statuses(guard, tokenizer):
    samples = [
        {"prompt": "ab", "answer": "x", "sample_id": 0},
        {"prompt": "cd", "answer": "y", "sample_id": 1},
    ]
    out = guard.evaluate(samples, check=lambda t, a: True, max_new_tokens=8)

    assert out["n"] == 2
    assert out["accuracy"] == 1.0
    assert out["n_loop"] + out["n_timeout"] + out["n_pass"] == 2
    assert len(out["records"]) == 2
    assert all(r["generated_ids"] for r in out["records"])


def test_rollback_restores_weights(harness, guard):
    W = harness.layer_weight(0, "mlp.down_proj")
    original = W.detach().clone()

    guard.ensure_snapshot()
    with torch.no_grad():
        W.add_(1.0)
    guard.rollback()

    assert torch.equal(W, original)


def test_verify_commits_small_change(guard, harness):
    W = harness.layer_weight(0, "mlp.down_proj")
    original = W.detach().clone()

    guard.ensure_snapshot()
    with torch.no_grad():
        W.add_(1e-6)  # imperceptible
    res = guard.verify_and_commit(max_ppl_degradation_pct=50.0)

    assert res["committed"] is True
    assert res["degradation_pct"] <= 50.0
    assert not torch.equal(W, original)  # edit kept


def test_verify_rolls_back_large_degradation(guard, harness, monkeypatch):
    W = harness.layer_weight(0, "mlp.down_proj")
    original = W.detach().clone()

    guard.ensure_snapshot()
    baseline = guard.baseline_ppl
    with torch.no_grad():
        W.add_(0.5)
    # A random-init model is already near-uniform, so a real weight edit can't
    # reliably push perplexity past the threshold — stub the measurement to
    # exercise the rollback decision deterministically.
    monkeypatch.setattr(guard, "perplexity", lambda *a, **k: baseline * 3)
    res = guard.verify_and_commit(max_ppl_degradation_pct=5.0)

    assert res["committed"] is False
    assert res["degradation_pct"] > 5.0
    assert torch.equal(W, original)  # rolled back


def test_export_safetensors(guard, tmp_path):
    path = guard.export_safetensors(str(tmp_path / "patched.safetensors"))
    from safetensors.torch import load_file

    sd = load_file(path)
    assert "model.layers.0.mlp.down_proj.weight" in sd
    assert sd["model.layers.0.mlp.down_proj.weight"].shape == (64, 128)
