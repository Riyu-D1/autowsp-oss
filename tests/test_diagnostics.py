"""Diagnostics tests: loop detection, fault vectors, SVD, projections."""

import json

import pytest
import torch

from autowsp.core import diagnostics as dg


# --- loop / timeout detection ---------------------------------------------

def test_ngram_loop_detected():
    ids = [1, 2, 3, 4] * 5
    assert dg.ngram_loop_detected(ids, ngram=4, min_repeats=3)


def test_ngram_no_loop_on_unique_tokens():
    ids = list(range(60))
    assert not dg.ngram_loop_detected(ids, ngram=4, min_repeats=3)


def test_classify_loop_beats_timeout():
    ids = [7, 8] * 32  # hits limit AND loops
    assert dg.classify_generation(ids, eos_token_id=0, max_new_tokens=32) == dg.LOOP


def test_classify_timeout():
    ids = list(range(1, 65))  # unique tokens, no eos, hits limit
    assert dg.classify_generation(ids, eos_token_id=0, max_new_tokens=64) == dg.TIMEOUT


def test_classify_pass():
    ids = [5, 9, 2, 200, 0]
    assert dg.classify_generation(ids, eos_token_id=0, max_new_tokens=64) == dg.PASS


# --- difference-in-means ----------------------------------------------------

def test_fault_vectors_by_layer():
    d = 8
    cap_loop = {"0.residual": torch.full((1, 5, d), 3.0), "0.down_proj": torch.ones(1, 5, d)}
    cap_pass = {"0.residual": torch.full((1, 5, d), 1.0), "0.down_proj": torch.ones(1, 5, d)}
    cap_timeout = {"0.residual": torch.full((1, 5, d), 99.0)}

    out = dg.fault_vectors_by_layer(
        [cap_loop, cap_pass, cap_timeout],
        [dg.LOOP, dg.PASS, dg.TIMEOUT],
        kind="residual",
    )

    assert set(out) == {0}
    assert torch.allclose(out[0], torch.full((d,), 2.0))  # 3 - 1, timeout ignored


def test_fault_vectors_requires_both_classes():
    cap = {"0.residual": torch.ones(1, 3, 4)}
    assert dg.fault_vectors_by_layer([cap], [dg.LOOP]) == {}


# --- SVD --------------------------------------------------------------------

def test_inspect_weight_rank_one():
    a = torch.randn(16)
    b = torch.randn(24)
    W = torch.outer(a, b)  # rank-1

    info = dg.inspect_weight(W, k=4)

    assert info["shape"] == [16, 24]
    expected_sv = float(a.norm() * b.norm())
    assert info["top_singular_values"][0] == pytest.approx(expected_sv, rel=1e-3)
    for s in info["top_singular_values"][1:]:
        assert s < 1e-4
    assert info["top_k_energy_fraction"] > 0.999


# --- unembedding projection ---------------------------------------------------

def test_unembedding_projection_finds_token(tokenizer):
    torch.manual_seed(1)
    W_u = 0.01 * torch.randn(256, 64)
    W_u[5] = 0.0
    W_u[5, 0] = 10.0  # token 5 aligned with e_0
    v = torch.zeros(64)
    v[0] = 1.0

    top = dg.unembedding_projection(v, W_u, tokenizer, k=3)

    assert top[0]["id"] == 5
    assert top[0]["score"] > top[1]["score"]


def test_summarize_fault_compact(harness):
    v = torch.randn(64)
    summary = dg.summarize_fault(v, layer=3, unembedding_W=harness.unembedding,
                                 tokenizer=harness.tokenizer)
    s = dg.compact_json(summary)
    parsed = json.loads(s)
    assert parsed["layer"] == 3
    assert len(parsed["top_amplified_tokens"]) == 8
    assert len(s) < 1500  # well under the <500-token budget
