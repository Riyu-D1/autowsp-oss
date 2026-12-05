"""Transactional apply/rollback: a failure mid-apply must leave the model
exactly as found, and a failed revert must fail closed (RevertError) —
never silently score dirty weights.
"""

import pytest
import torch

from autowsp.core import diagnostics as dg
from autowsp.core import dsl, patchfile, search as srch, transport as tr

from .conftest import LOOP_SEQ, NEW_SEQ


def _dirs(harness):
    return dg.find_direction(
        harness, [LOOP_SEQ, NEW_SEQ], ngram=8,
        kinds=("residual", "ffn_in", "o_in"),
    )


def _params(strategy, **over):
    p = {
        "tensor": "mlp.down_proj",
        "layer_center": 0.5,
        "layer_width": 0.4,
        "k": 8,
        "alpha": 0.9,
        "strategy": strategy,
        "direction_source": "diff_of_means",
        "null_protect": False,
    }
    p.update(over)
    return p


def _state(harness):
    return {k: v.detach().clone() for k, v in harness.model.state_dict().items()}


def _assert_state(harness, before):
    after = harness.model.state_dict()
    for k, v in before.items():
        assert torch.equal(v, after[k]), f"{k} differs"


# --- mid-apply failure restores everything ----------------------------------


def test_apply_candidate_mid_failure_restores(harness, monkeypatch):
    """strategy_delta raising on layer 2 must roll back layer 1's write."""
    h = harness
    dirs = _dirs(h)
    cand = srch.resolve(_params("output_proj"), dirs, h)
    assert len(cand.layers) >= 2
    before = _state(h)
    calls = {"n": 0}
    real = srch.strategy_delta

    def boom(W, strategy, cols, alpha, v_in=None, u_out=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated mid-apply failure")
        return real(W, strategy, cols, alpha, v_in=v_in, u_out=u_out)

    monkeypatch.setattr(srch, "strategy_delta", boom)
    with pytest.raises(RuntimeError, match="simulated mid-apply"):
        srch.apply_candidate(h, cand, dirs)
    _assert_state(h, before)


def test_apply_candidate_missing_direction_restores(harness):
    """A directions dict missing an entry for a later layer raises AFTER
    earlier layers were written — the earlier write must be undone."""
    h = harness
    dirs = _dirs(h)
    cand = srch.resolve(_params("rank1"), dirs, h)
    assert len(cand.layers) >= 2
    # drop the input-space direction for a non-first layer
    victim = cand.layers[1]
    dirs["u"]["ffn_in"].pop(victim)
    before = _state(h)
    with pytest.raises(ValueError, match="requires v_in"):
        srch.apply_candidate(h, cand, dirs)
    _assert_state(h, before)


def test_apply_column_alphas_missing_layer_restores(harness):
    """An alphas KeyError mid-loop rolls back earlier layers."""
    h = harness
    dirs = _dirs(h)
    cand = srch.resolve(_params("output_proj"), dirs, h)
    assert len(cand.layers) >= 2
    alphas = {cand.layers[0]: torch.ones(len(cand.columns[cand.layers[0]]))}
    before = _state(h)
    with pytest.raises(KeyError):
        srch.apply_column_alphas(h, cand, dirs, alphas)
    _assert_state(h, before)


def test_apply_groups_mid_failure_restores(harness):
    """A malformed second group rolls back the first group's writes."""
    h = harness
    W0, W1 = (h.layer_weight(l, "mlp.down_proj") for l in (0, 1))
    groups = [
        {
            "tensor": "mlp.down_proj",
            "layers": [0],
            "columns": {0: [0, 1, 2]},
            "deltas": {0: torch.ones(3, W0.shape[0])},
            "directions": {0: torch.zeros(W0.shape[0])},
            "alphas": {0: 1.0},
        },
        {
            "tensor": "mlp.down_proj",
            "layers": [1],
            "columns": {1: [0, 1, 2]},
            "deltas": {1: torch.ones(3, W1.shape[0] + 7)},  # wrong d_out
            "directions": {1: torch.zeros(W1.shape[0])},
            "alphas": {1: 1.0},
        },
    ]
    o0, o1 = W0.clone(), W1.clone()
    with pytest.raises(RuntimeError):
        dsl.apply_groups(h, groups)
    assert torch.equal(W0, o0) and torch.equal(W1, o1)


def test_apply_wot_mid_failure_restores(harness):
    h = harness
    W0 = h.layer_weight(0, "mlp.down_proj")
    group = {
        "tensor": "mlp.down_proj",
        "layers": [0, 1],
        "columns": {0: [0, 1], 1: [0, 1]},
        "deltas": {
            0: torch.ones(2, W0.shape[0]),
            1: torch.ones(2, W0.shape[0] + 5),  # wrong d_out -> raises
        },
    }
    orig = W0.clone()
    with pytest.raises(RuntimeError):
        tr.apply_wot(h, group)
    assert torch.equal(W0, orig)


def test_apply_patch_mid_failure_restores(harness, tmp_path):
    h = harness
    W0 = h.layer_weight(0, "mlp.down_proj")
    patch = {
        "manifest": {},
        "groups": [
            {
                "tensor": "mlp.down_proj",
                "layers": [0],
                "columns": {0: [0, 1]},
                "deltas": {0: torch.ones(2, W0.shape[0])},
                "directions": {0: torch.zeros(W0.shape[0])},
                "alphas": {0: 1.0},
            },
            {
                "tensor": "mlp.down_proj",
                "layers": [0],
                "columns": {0: [2, 3]},
                "deltas": {0: torch.ones(2, W0.shape[0] + 3)},  # bad
                "directions": {0: torch.zeros(W0.shape[0])},
                "alphas": {0: 1.0},
            },
        ],
    }
    orig = W0.clone()
    with pytest.raises(RuntimeError):
        patchfile.apply_patch(h, patch)
    assert torch.equal(W0, orig)


# --- revert semantics ---------------------------------------------------------


def test_revert_restores_in_reverse_order_for_stacked_edits(harness):
    """Two edits to the same weight must restore the *base*, not the
    intermediate state (reverse-order restore)."""
    h = harness
    W = h.layer_weight(1, "mlp.down_proj")
    base = W.clone()
    applied = []
    with torch.no_grad():
        e1 = W.clone()
        W += 0.5
        applied.append((W, e1))
        e2 = W.clone()
        W += 0.5
        applied.append((W, e2))
    srch.revert(applied)
    assert torch.equal(W, base)


def test_revert_failure_raises_and_still_restores_rest(harness):
    """A pair that cannot restore does not stop the others; the failure is
    reported loudly as RevertError."""
    h = harness
    W0, W1 = (h.layer_weight(l, "mlp.down_proj") for l in (0, 1))
    o0, o1 = W0.clone(), W1.clone()
    with torch.no_grad():
        W0 += 1.0
        W1 += 1.0
    bad_orig = torch.zeros(3, 3)  # wrong shape -> copy_ fails
    with pytest.raises(srch.RevertError):
        srch.revert([(W0, bad_orig), (W1, o1)])
    assert torch.equal(W1, o1)  # the good pair still restored
    assert not torch.equal(W0, o0)  # the bad one stayed dirty — surfaced
    with torch.no_grad():
        W0.copy_(o0)  # cleanup


def test_dsl_revert_of_stack_is_exact(harness):
    """dsl.revert restores the base even when two groups wrote one weight."""
    h = harness
    W = h.layer_weight(0, "mlp.down_proj")
    base = W.clone()
    groups = [
        {
            "tensor": "mlp.down_proj",
            "layers": [0],
            "columns": {0: [0, 1]},
            "deltas": {0: torch.ones(2, W.shape[0]) * 0.5},
            "directions": {0: torch.zeros(W.shape[0])},
            "alphas": {0: 1.0},
        },
        {
            "tensor": "mlp.down_proj",
            "layers": [0],
            "columns": {0: [0, 1]},
            "deltas": {0: torch.ones(2, W.shape[0]) * 0.25},
            "directions": {0: torch.zeros(W.shape[0])},
            "alphas": {0: 1.0},
        },
    ]
    applied = dsl.apply_groups(h, groups)
    dsl.revert(applied)
    assert torch.equal(W, base)


def test_untouched_tensors_identical_after_edit(harness):
    """An edit must not disturb tensors outside its columns/layers."""
    h = harness
    dirs = _dirs(h)
    cand = srch.resolve(_params("output_proj", layer_center=1.0,
                                layer_width=0.3), dirs, h)
    before = _state(h)
    applied = srch.apply_candidate(h, cand, dirs)
    try:
        after = harness.model.state_dict()
        touched_ptrs = {W.data_ptr() for W, _ in applied}
        for k, v in before.items():
            if after[k].data_ptr() in touched_ptrs:
                continue  # the edited tensor — checked below
            assert torch.equal(v, after[k]), f"untouched {k} differs"
        # and inside an edited tensor, untouched columns are identical
        for W, orig in applied:
            d = (W - orig).float()
            zero_cols = d.norm(dim=0) == 0
            assert torch.equal(W[:, zero_cols], orig[:, zero_cols])
    finally:
        srch.revert(applied)
    _assert_state(h, before)
