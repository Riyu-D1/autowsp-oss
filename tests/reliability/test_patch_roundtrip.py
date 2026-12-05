"""Patch provenance: a committed edit must serialise, reload, reproduce
identical outputs, and revert exactly — including the WOT group shape.

Also covers the *forced-apply diagnostic fixture*: bypassing the guarded
leaderboard veto in a TEST to prove apply->logit-change->revert works —
never a production flag.
"""

import pytest
import torch

from autowsp.core import diagnostics as dg
from autowsp.core import dsl, patchfile, search as srch, transport as tr

from .conftest import LOOP_SEQ, NEW_SEQ

NEUTRAL = ["some neutral text", "more of it"]


def _dirs(harness):
    return dg.find_direction(
        harness, [LOOP_SEQ, NEW_SEQ], ngram=8,
        kinds=("residual", "ffn_in", "o_in"),
    )


def _params(strategy="output_proj", **over):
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


def _group_from_candidate(harness, cand, applied):
    """The ``.wsp`` group shape a committed candidate serialises into —
    mirrors bench/methods._preflight's capture of the exact applied delta."""
    group = {
        "op": "search_candidate",
        "tensor": cand.tensor,
        "layers": list(cand.layers),
        "columns": {}, "deltas": {}, "directions": {}, "alphas": {},
    }
    for l, (W, orig) in zip(cand.layers, applied):
        d = (W.detach() - orig).float()
        nz = (d.norm(dim=0) > 0).nonzero().flatten().tolist()
        group["columns"][l] = nz or list(cand.columns[l])
        group["deltas"][l] = d[:, group["columns"][l]].T.cpu()
        group["directions"][l] = torch.zeros(harness.hidden_size)
        group["alphas"][l] = float(cand.params["alpha"])
    group["params"] = {"op": {"op": "project", "alpha": cand.params["alpha"]}}
    return group


def _fixed_prefix_logits(harness):
    return dg.sequence_logits(harness, [NEUTRAL[0]])[0]


# --- roundtrip: apply -> save -> load -> apply -> same outputs -> revert ------


def test_patch_roundtrip_reproduces_outputs_and_reverts(harness, tmp_path):
    h = harness
    dirs = _dirs(h)
    cand = srch.resolve(_params(), dirs, h)
    base_logits = _fixed_prefix_logits(h)
    applied = srch.apply_candidate(h, cand, dirs)
    try:
        edited_logits = _fixed_prefix_logits(h)
        assert not torch.allclose(edited_logits, base_logits)
        group = _group_from_candidate(h, cand, applied)
    finally:
        srch.revert(applied)
    assert torch.allclose(_fixed_prefix_logits(h), base_logits)

    path = str(tmp_path / "edit.wsp")
    manifest = patchfile.build_manifest(
        model_id="tiny/toy", base_sha256="", tensor=cand.tensor,
        params={"op": "project"},
    )
    patchfile.save_patch(path, groups=[group], manifest=manifest)
    patch = patchfile.load_patch(path)
    assert patch["manifest"]["format_version"] == patchfile.FORMAT_VERSION
    problems = patchfile.verify_patch(h, patch, check_base_sha=False)
    assert problems["ok"], problems

    patchfile.apply_patch(h, patch)
    try:
        reloaded_logits = _fixed_prefix_logits(h)
        assert torch.allclose(reloaded_logits, edited_logits, atol=1e-6)
    finally:
        patchfile.apply_patch(h, patch, sign=-1.0)
    # sign=-1 replay adds then subtracts the stored delta — IEEE (W+d)-d
    # can differ from W by ulps (see the bitwise-snapshot test below),
    # and the residue basin shifts with BLAS thread-count numerics, so
    # the revert check is a functional one at logit tolerance, never
    # bitwise.
    assert torch.allclose(_fixed_prefix_logits(h), base_logits, atol=1e-5)
    # and the stored deltas hash to the same artifact fingerprint
    assert (
        patchfile.groups_sha256(patch["groups"])
        == patchfile.groups_sha256([group])
    )


def test_wot_group_serialisation_roundtrip(harness, tmp_path):
    """A WOT group round-trips through .wsp and reapplies identically."""
    h = harness
    seqs = [[ord(c) for c in "L0"] + [1, 2, 3, 4, 5, 6, 7, 8] * 3,
            [ord(c) for c in "P0"] + list(range(10, 40))]
    g = tr.wot_groups(h, seqs, "mlp.down_proj", [0, 1], ngram=8, k=16)
    if "error" in g:
        pytest.skip(f"no loop/clean contrast in fixture: {g['error']}")
    W0 = h.layer_weight(g["layers"][0], "mlp.down_proj")
    orig = W0.clone()
    applied = tr.apply_wot(h, g)
    changed = (W0 - orig).clone()
    srch.revert(applied)

    path = str(tmp_path / "wot.wsp")
    patchfile.save_patch(
        path, groups=[g],
        manifest=patchfile.build_manifest(
            model_id="tiny/toy", base_sha256="", tensor=g["tensor"],
            params=g.get("params", {}),
        ),
    )
    patch = patchfile.load_patch(path)
    assert patch["manifest"]["format_version"] == patchfile.FORMAT_VERSION
    assert patch["manifest"]["groups"][0]["tensor"] == "mlp.down_proj"
    patchfile.apply_patch(h, patch)
    reapplied = (W0 - orig)
    assert torch.allclose(reapplied, changed, atol=1e-6)
    patchfile.apply_patch(h, patch, sign=-1.0)
    # sign=-1 replay is float-associative, not bitwise — the bitwise-exact
    # revert path is the (W, orig) snapshot list used by srch.revert.
    assert torch.allclose(W0, orig)


def test_snapshot_revert_is_bitwise_after_patch_apply(harness):
    """The (W, orig) snapshot path — not sign=-1 replay — is the exact
    revert contract: IEEE (W+d)-d can differ by ulps."""
    h = harness
    W = h.layer_weight(0, "mlp.down_proj")
    orig = W.clone()
    applied = tr.apply_wot(
        h,
        {
            "tensor": "mlp.down_proj",
            "layers": [0],
            "columns": {0: [0, 1, 2, 3]},
            "deltas": {0: torch.randn(4, W.shape[0]) * 0.01},
        },
    )
    srch.revert(applied)
    assert torch.equal(W, orig)  # bitwise, not allclose


def test_patch_dimension_mismatch_is_flagged(harness):
    """A patch for a different model geometry is reported, not silently
    applied (explicit UNSUPPORTED for cross-model transfer)."""
    h = harness
    W = h.layer_weight(0, "mlp.down_proj")
    patch = {
        "manifest": {},
        "groups": [{
            "tensor": "mlp.down_proj",
            "layers": [0],
            "columns": {0: [W.shape[1] + 5]},  # out of range column
            "deltas": {0: torch.ones(1, W.shape[0])},
            "directions": {0: torch.zeros(W.shape[0])},
            "alphas": {0: 1.0},
        }],
    }
    res = patchfile.verify_patch(h, patch, check_base_sha=False)
    assert not res["ok"] and res["problems"]


def test_wot_transfer_is_explicitly_unsupported(harness):
    from autowsp.core import transfer as tf

    g = {
        "tensor": "mlp.down_proj", "layers": [0],
        "columns": {0: [0, 1]}, "deltas": {0: torch.ones(2, 64)},
        "directions": {0: torch.zeros(64)}, "alphas": {0: 0.1},
        "params": {"op": {"op": "wot", "lam_rel": 0.1, "gamma": 1.0}},
    }
    with pytest.raises(ValueError, match="not transferable"):
        tf.transfer_groups([g], 3, harness, {"u": {"residual": {}}})


# --- deployment-dtype effects ---------------------------------------------------


def test_post_cast_delta_norm_reflects_dtype(harness):
    """Effective delta = W-orig *after* cast; fp16 storage can shrink (or
    zero) small deltas — the bench must report the stored norm."""
    W = harness.layer_weight(1, "mlp.down_proj")
    cols = [0, 3, 9]
    u = torch.randn(W.shape[0])
    d32 = srch.strategy_delta(W, "output_proj", cols, 0.4, u_out=u)

    Wh = W.half().clone()
    dh = srch.strategy_delta(Wh, "output_proj", cols, 0.4, u_out=u)
    assert dh.dtype == torch.float16
    # fp32 planning delta vs fp16 stored delta are not identical; the
    # effective (post-cast) norm is what instrumentation must measure
    eff = dh.float().norm().item()
    plan = d32.norm().item()
    assert 0 < eff <= plan * 1.01
    assert abs(eff - plan) / plan < 0.01  # fp16 rounding, not a math change


# --- forced-apply diagnostic (test-only) ---------------------------------------


def test_forced_apply_fixture_changes_logits_and_reverts(harness):
    """FORCED-APPLY DIAGNOSTIC (tests only): bypass the WOT veto and prove
    the apply -> fixed-prefix-logit-change -> exact-revert lifecycle.

    This exists to verify lifecycle plumbing when the strict-improvement
    veto has no feasible candidate — it is not a leaderboard path.
    """
    h = harness
    seqs = [[ord(c) for c in "L0"] + [1, 2, 3, 4, 5, 6, 7, 8] * 3,
            [ord(c) for c in "P0"] + list(range(10, 40))]
    g = tr.wot_groups(h, seqs, "mlp.down_proj", [0, 1], ngram=8, k=16)
    if "error" in g:
        pytest.skip(f"no loop/clean contrast in fixture: {g['error']}")
    base = _fixed_prefix_logits(h)
    applied = tr.apply_wot(h, g)  # forced: no veto consulted
    try:
        after = _fixed_prefix_logits(h)
        logit_delta = float((after - base).abs().max())
        stats = {
            "delta_fro": float(sum((W - o).norm() for W, o in applied)),
        }
        assert stats["delta_fro"] > 0
        assert logit_delta > 0, "applied WOT edit moved no logits"
    finally:
        srch.revert(applied)
    assert torch.allclose(_fixed_prefix_logits(h), base)
