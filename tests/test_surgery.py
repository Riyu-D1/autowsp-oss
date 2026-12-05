"""Unit tests for closed-form surgery on synthetic CPU tensors."""

import pytest
import torch

from autowsp.core.surgery import (
    damp_columns,
    null_space_projection,
    rank_one_subtraction,
)

torch.manual_seed(0)


def _rand(d_out=32, d_in=48):
    return torch.randn(d_out, d_in, dtype=torch.float64)


def _orth(v):
    """A unit vector orthogonal to v."""
    u = torch.randn_like(v)
    u -= (u @ v) * v / (v @ v)
    return u / u.norm()


# --- rank-1 subtraction -------------------------------------------------

def test_rank_one_subtraction_neutralises_direction():
    W = _rand().clone()
    v = torch.randn(48, dtype=torch.float64)
    W_orig = W.clone()

    rep = rank_one_subtraction(W, v, alpha=1.0)

    v_hat = v / v.norm()
    assert torch.allclose(W @ v_hat, torch.zeros(32, dtype=torch.float64), atol=1e-10)
    assert rep.residual_norm < 1e-10
    assert rep.strategy == "rank_subtraction"


def test_rank_one_subtraction_preserves_orthogonal():
    W = _rand().clone()
    v = torch.randn(48, dtype=torch.float64)
    W_orig = W.clone()
    u = _orth(v)

    rank_one_subtraction(W, v, alpha=1.0)

    assert torch.allclose(W @ u, W_orig @ u, atol=1e-10)


def test_rank_one_subtraction_alpha_scales_removal():
    W = _rand().clone()
    v = torch.randn(48, dtype=torch.float64)
    W_orig = W.clone()

    rank_one_subtraction(W, v, alpha=0.5)

    v_hat = v / v.norm()
    assert torch.allclose(W @ v_hat, 0.5 * (W_orig @ v_hat), atol=1e-10)


def test_rank_one_subtraction_columns_restricted():
    W = _rand().clone()
    v = torch.randn(48, dtype=torch.float64)
    W_orig = W.clone()
    cols = [3, 7, 11, 42]

    rep = rank_one_subtraction(W, v, alpha=1.0, columns=cols)

    # untouched columns identical
    outside = [j for j in range(48) if j not in cols]
    assert torch.equal(W[:, outside], W_orig[:, outside])
    # masked direction neutralised
    vm = torch.zeros_like(v)
    vm[cols] = v[cols]
    assert (W @ (vm / vm.norm())).norm() < 1e-10
    # only 4 of 48 columns written
    assert rep.fraction_changed == pytest.approx(4 / 48)


# --- null-space projection ----------------------------------------------

def test_null_space_projection_annihilates_v():
    W = _rand().clone()
    v = torch.randn(48, dtype=torch.float64)

    rep = null_space_projection(W, v)

    assert (W @ v).norm() < 1e-10
    assert rep.strategy == "null_projection"
    assert rep.fraction_changed == 1.0


def test_null_space_projection_preserves_orthogonal():
    W = _rand().clone()
    v = torch.randn(48, dtype=torch.float64)
    W_orig = W.clone()
    u = _orth(v)

    null_space_projection(W, v)

    assert torch.allclose(W @ u, W_orig @ u, atol=1e-10)


def test_null_space_projection_restricted_columns():
    W = _rand().clone()
    v = torch.randn(48, dtype=torch.float64)
    W_orig = W.clone()
    cols = list(range(10))

    rep = null_space_projection(W, v, columns=cols)

    outside = list(range(10, 48))
    assert torch.equal(W[:, outside], W_orig[:, outside])
    assert rep.fraction_changed == pytest.approx(10 / 48)


# --- column damping ------------------------------------------------------

def test_damp_columns_scales_only_chosen():
    W = _rand().clone()
    W_orig = W.clone()
    cols = [0, 5, 47]

    rep = damp_columns(W, cols, factor=0.1)

    assert torch.allclose(W[:, cols], 0.1 * W_orig[:, cols])
    outside = [j for j in range(48) if j not in cols]
    assert torch.equal(W[:, outside], W_orig[:, outside])
    assert rep.fraction_changed == pytest.approx(3 / 48)
    assert rep.columns_touched == 3


def test_damp_columns_zero_kills_direction():
    W = _rand().clone()
    damp_columns(W, [1, 2], factor=0.0)
    assert W[:, [1, 2]].abs().sum() == 0


# --- validation ----------------------------------------------------------

def test_zero_vector_raises():
    W = _rand()
    with pytest.raises(ValueError):
        rank_one_subtraction(W, torch.zeros(48, dtype=torch.float64))


def test_shape_mismatch_raises():
    W = _rand()
    with pytest.raises(ValueError):
        null_space_projection(W, torch.randn(10, dtype=torch.float64))
