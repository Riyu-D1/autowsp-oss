"""Deterministic direction finding + cheap proxy tests (tiny model, offline)."""

import pytest
import torch

from autowsp.core import diagnostics as dg
from autowsp.core.surgery import output_projection


# --- n-gram position labelling -------------------------------------------


def test_repeated_ngram_positions():
    ids = [1, 2, 3, 4] + [9] * 2 + [1, 2, 3, 4] * 2  # 4-gram repeats twice
    mask = dg.repeated_ngram_positions(ids, ngram=4)
    assert len(mask) == len(ids)
    assert mask[:6] == [False] * 6  # first occurrence + intervening tokens
    assert mask[6:] == [True] * 8  # both repeats marked


def test_repeated_ngram_positions_none():
    assert not any(dg.repeated_ngram_positions(list(range(40)), ngram=4))


# --- contrast_direction ----------------------------------------------------


def test_contrast_direction_diff_of_means():
    pos = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    neg = torch.tensor([[0.0, 1.0], [0.0, 3.0]])
    u = dg.contrast_direction(pos, neg, method="diff_of_means")
    assert torch.allclose(u, torch.tensor([2.0, -2.0]))


def test_contrast_direction_pca():
    torch.manual_seed(0)
    d = torch.tensor([1.0, 0.0, 0.0])
    pos = d * (1.0 + torch.randn(64, 1)) + torch.randn(64, 3) * 0.01
    neg = torch.randn(64, 3) * 0.01
    u = dg.contrast_direction(pos, neg, method="pca")
    assert abs(float(u[0])) > 0.9  # top PC is e0, sign-aligned with mean diff


def test_contrast_direction_bad_method():
    with pytest.raises(ValueError):
        dg.contrast_direction(torch.randn(4, 2), torch.randn(4, 2), method="x")


# --- find_direction on the tiny harness -----------------------------------

LOOP_SEQ = ([1, 2, 3, 4, 5, 6, 7, 8] * 3) + [9, 10, 11]
NEW_SEQ = list(range(40, 60))


def test_find_direction_shapes(harness):
    res = dg.find_direction(
        harness, [LOOP_SEQ, NEW_SEQ], ngram=8, kinds=("residual", "ffn_in")
    )
    assert res["n_pos"] > 0 and res["n_neg"] > 0
    assert res["layers"] == [0, 1, 2]
    assert res["u"]["residual"][0].shape == (harness.hidden_size,)
    assert res["u"]["ffn_in"][0].shape == (128,)  # d_ff of tiny model
    assert len(res["cosine_adjacent"]["residual"]) == 2
    assert res["mean_pos"]["residual"][0].shape == (harness.hidden_size,)


def test_find_direction_skips_unlabelled(harness):
    # a sequence too short to label and one with no repeats -> empty result
    res = dg.find_direction(harness, [[1, 2], list(range(3, 40))], ngram=8)
    assert res["u"]["residual"] == {}
    assert res["n_pos"] == 0


def test_find_direction_pca_method(harness):
    res = dg.find_direction(harness, [LOOP_SEQ, NEW_SEQ], ngram=8, method="pca")
    assert res["u"]["residual"][0].shape == (harness.hidden_size,)


# --- column ranking ----------------------------------------------------------


def test_rank_columns_alignment_times_activation():
    W = torch.zeros(8, 16)
    W[0, 3] = 5.0   # column 3 writes along e0
    W[1, 7] = 5.0   # column 7 writes along e1
    u = torch.zeros(8)
    u[0] = 1.0
    mean_act = torch.ones(16)
    mean_act[3] = 0.1  # damps column 3 below column 7's... but u only sees e0
    ranked = dg.rank_columns(W, u, mean_act=mean_act, k=2)
    assert ranked[0][0] == 3
    assert ranked[0][1] == pytest.approx(0.5)


def test_rank_columns_no_mean_act():
    W = torch.diag(torch.tensor([1.0, 9.0, 2.0]))
    u = torch.tensor([0.0, 1.0, 0.5])
    ranked = dg.rank_columns(W, u, k=1)
    assert ranked[0][0] == 1  # |u·W[:,1]| = 9 beats |u·W[:,2]| = 1


# --- loop propensity -----------------------------------------------------------


def test_loop_propensity_positive_for_true_direction(harness):
    res = dg.find_direction(harness, [LOOP_SEQ, NEW_SEQ], ngram=8)
    u = res["u"]["residual"][0]
    prop = dg.loop_propensity(harness, [LOOP_SEQ, NEW_SEQ], u, layer=0, ngram=8)
    assert prop["n_pos"] > 0
    # projecting onto the diff-of-means direction separates by construction
    assert prop["mean_pos"] - prop["mean_neg"] == pytest.approx(
        prop["separation"], abs=1e-4
    )
    assert prop["separation"] > 0


# --- rollout loop rate ---------------------------------------------------------


def test_rollout_loop_rate(harness, monkeypatch):
    def fake(prompt, max_new_tokens=64, **_kw):
        if prompt.startswith("L"):
            return torch.tensor([1, 2, 3, 4] * 8)
        return torch.arange(1, max_new_tokens + 1)

    monkeypatch.setattr(harness, "generate", fake)
    out = dg.rollout_loop_rate(harness, ["L0", "P0", "L1", "P1"], max_new_tokens=32)
    assert out == {"loop_rate": 0.5, "n_loop": 2, "n": 4}


# --- output_projection surgery -------------------------------------------------


def test_output_projection_removes_component():
    W = torch.randn(16, 24, dtype=torch.float64)
    u = torch.randn(16, dtype=torch.float64)
    cols = [0, 5, 11]
    rep = output_projection(W, u, cols, alpha=1.0)
    u_hat = u / u.norm()
    assert (u_hat @ W[:, cols]).norm() < 1e-10
    assert rep.strategy == "output_projection"
    assert rep.columns_touched == 3
    assert rep.fraction_changed == pytest.approx(3 / 24)


def test_output_projection_alpha_and_untouched():
    W = torch.randn(16, 24, dtype=torch.float64)
    W0 = W.clone()
    u = torch.randn(16, dtype=torch.float64)
    cols = [2, 4]
    output_projection(W, u, cols, alpha=0.5)
    u_hat = u / u.norm()
    # half the u-component removed from edited columns
    assert torch.allclose(u_hat @ W[:, cols], 0.5 * (u_hat @ W0[:, cols]))
    outside = [j for j in range(24) if j not in cols]
    assert torch.equal(W[:, outside], W0[:, outside])


def test_output_projection_validation():
    W = torch.randn(16, 24, dtype=torch.float64)
    with pytest.raises(ValueError):
        output_projection(W, torch.randn(8, dtype=torch.float64), [0])  # u in wrong space
    with pytest.raises(ValueError):
        output_projection(W, torch.randn(16, dtype=torch.float64), [])  # no columns
    with pytest.raises(ValueError):
        output_projection(W, torch.zeros(16, dtype=torch.float64), [0])  # zero u
