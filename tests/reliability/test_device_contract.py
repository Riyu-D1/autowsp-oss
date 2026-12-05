"""Device-contract tests: CPU-produced direction vectors, deltas and
protection matrices must apply on whatever device the weights live on.

These tests are the regression for the v3 failure: ``strategy_delta`` /
``column_alphas_delta`` / ``dsl._edit_group`` matmulled CPU direction
vectors against device-resident weights, so every direction-using
strategy crashed with a cross-device ``mm`` error on CUDA and both
``autowsp_heuristic`` and ``autowsp_weak_supervisor`` errored.
"""

import pytest
import torch

from autowsp.core import diagnostics as dg
from autowsp.core import dsl, search as srch, surgery, transport as tr

from .conftest import LOOP_SEQ, NEW_SEQ, attach_scripted_decode

STRATEGIES = ("rank1", "null_proj", "damp", "output_proj")


def _dirs(harness):
    """Directions exactly as produced at bench time: CPU float32 tensors,
    whatever device the model is on."""
    return dg.find_direction(
        harness, [LOOP_SEQ, NEW_SEQ], ngram=8,
        kinds=("residual", "ffn_in", "o_in"),
    )


def _params(strategy, tensor="mlp.down_proj", **over):
    p = {
        "tensor": tensor,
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


# --- every strategy applies on every device ---------------------------------


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_applies_on_device(device_harness, strategy):
    h = device_harness
    dirs = _dirs(h)
    assert all(
        t.device.type == "cpu" for t in dirs["u"]["residual"].values()
    )  # capture output is CPU even on accel devices
    cand = srch.resolve(_params(strategy), dirs, h)
    assert cand.layers, "fixture should yield editable layers"
    origs = {
        l: h.layer_weight(l, cand.tensor).clone() for l in cand.layers
    }
    applied = srch.apply_candidate(h, cand, dirs)
    try:
        assert len(applied) == len(cand.layers)
        for l in cand.layers:
            assert not torch.equal(h.layer_weight(l, cand.tensor), origs[l])
    finally:
        srch.revert(applied)
    for l in cand.layers:
        assert torch.equal(h.layer_weight(l, cand.tensor), origs[l])


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_delta_math_parity_cpu_vs_device(device_harness, strategy):
    """The same inputs give the same delta on every device (fp32 math)."""
    h = device_harness
    if h._test_device == "cpu":
        pytest.skip("needs a non-CPU device for parity comparison")
    dirs = _dirs(h)
    kind = "mlp.down_proj"
    for l in range(h.num_layers):
        W_dev = h.layer_weight(l, kind)
        W_cpu = W_dev.detach().cpu().clone()
        cols = srch.columns_for(h, dirs, kind, l, strategy, 8)
        if not cols:
            continue
        d_dev = srch.strategy_delta(
            W_dev, strategy, cols, 0.9,
            v_in=dirs["u"]["ffn_in"].get(l),
            u_out=dirs["u"]["residual"].get(l),
        )
        d_cpu = srch.strategy_delta(
            W_cpu, strategy, cols, 0.9,
            v_in=dirs["u"]["ffn_in"].get(l),
            u_out=dirs["u"]["residual"].get(l),
        )
        assert torch.allclose(d_dev.cpu(), d_cpu, atol=1e-5), (strategy, l)


def test_column_alphas_apply_on_device(accel_harness):
    h = accel_harness
    dirs = _dirs(h)
    cand = srch.resolve(_params("output_proj"), dirs, h)
    alphas = {
        l: torch.full((len(cand.columns[l]),), 0.8)  # CPU alphas, as SPSA emits
        for l in cand.layers
    }
    origs = {l: h.layer_weight(l, cand.tensor).clone() for l in cand.layers}
    applied = srch.apply_column_alphas(h, cand, dirs, alphas)
    try:
        assert len(applied) == len(cand.layers)
    finally:
        srch.revert(applied)
    for l in cand.layers:
        assert torch.equal(h.layer_weight(l, cand.tensor), origs[l])


def test_column_alphas_delta_on_device(accel_harness):
    """column_alphas_delta aligns u_out and the alpha vector to W.device."""
    h = accel_harness
    W = h.layer_weight(1, "mlp.down_proj")
    cols = [0, 3, 9]
    u = torch.randn(64)  # CPU
    alphas = torch.full((3,), 0.7)  # CPU
    delta = srch.column_alphas_delta(W, "output_proj", cols, alphas, u_out=u)
    assert delta.device == W.device and delta.dtype == W.dtype
    scalar = srch.strategy_delta(W, "output_proj", cols, 0.7, u_out=u)
    assert torch.allclose(delta, scalar, atol=1e-5)


# --- deployment dtypes -------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_weights_accept_cpu_directions(accel_harness, dtype):
    """fp16/bf16 deployment weights + fp32 CPU directions must apply."""
    if dtype == torch.bfloat16 and accel_harness._test_device == "mps":
        pytest.skip("bf16 matmul unsupported on MPS for this torch build")
    h = accel_harness
    dev = h._test_device
    model = h.model.to(dtype)
    try:
        # directions are still CPU fp32 (capture casts to cpu/float32)
        W = h.layer_weight(1, "mlp.down_proj")
        assert W.dtype == dtype
        orig = W.clone()
        u = torch.randn(64)
        delta = srch.strategy_delta(W, "output_proj", [0, 3, 9], 1.0, u_out=u)
        assert delta.device == W.device and delta.dtype == dtype
        with torch.no_grad():
            W += delta
            assert not torch.equal(W, orig)
            W.copy_(orig)
            assert torch.equal(W, orig)
    finally:
        model.float()


# --- dsl / transport / patchfile paths ---------------------------------------


def test_dsl_project_and_damp_on_device(device_harness):
    h = device_harness
    dirs = _dirs(h)
    for op in ("project(u=diff_of_means, alpha=1.0)", "damp(beta=0.8)"):
        prog = dsl.parse(
            f"select(layers=1, tensor=mlp.down_proj) | rank(k=8) | {op}"
        )
        groups = dsl.compile_program(h, prog, lambda _s: dirs)
        orig = h.layer_weight(1, "mlp.down_proj").clone()
        applied = dsl.apply_groups(h, groups)
        try:
            assert not torch.equal(h.layer_weight(1, "mlp.down_proj"), orig)
        finally:
            dsl.revert(applied)
        assert torch.equal(h.layer_weight(1, "mlp.down_proj"), orig)


def test_wot_group_apply_on_device(device_harness):
    h = device_harness
    seqs = [[ord(c) for c in "L0"] + [1, 2, 3, 4, 5, 6, 7, 8] * 3,
            [ord(c) for c in "P0"] + list(range(10, 40))]
    g = tr.wot_groups(h, seqs, "mlp.down_proj", [0, 1], ngram=8, k=16)
    if "error" in g:
        pytest.skip(f"no loop/clean contrast in fixture: {g['error']}")
    origs = {l: h.layer_weight(l, "mlp.down_proj").clone() for l in g["layers"]}
    applied = tr.apply_wot(h, g)
    try:
        for l in g["layers"]:
            assert not torch.equal(h.layer_weight(l, "mlp.down_proj"), origs[l])
    finally:
        srch.revert(applied)
    for l in g["layers"]:
        assert torch.equal(h.layer_weight(l, "mlp.down_proj"), origs[l])


def test_null_projector_off_device(accel_harness):
    """A CPU K0 projector must apply inside null_protect on a device model."""
    h = accel_harness
    dirs = _dirs(h)
    K0 = dg.compute_input_covariance(
        h, ["some neutral text", "more of it"], kind="ffn_in", layers=[1]
    )[1]
    P = srch.null_projector_from_cov(K0)
    assert P.device.type == "cpu"  # projector is computed on CPU
    cand = srch.resolve(
        _params("output_proj", null_protect=True), dirs, h
    )
    W = h.layer_weight(1, "mlp.down_proj")
    orig = W.clone()
    applied = srch.apply_candidate(h, cand, dirs, k0_fn=lambda _t, _l: P)
    try:
        assert applied
    finally:
        srch.revert(applied)
    assert torch.equal(W, orig)


# --- the actual search adapter path (the v3 crash site) ----------------------


def test_edit_search_trials_on_accel(accel_harness):
    """EditSearch._objective end-to-end on a device model — CPU dirs,
    device weights — the exact call path that killed the v3 study."""
    h = accel_harness
    attach_scripted_decode(h)
    dirs = _dirs(h)
    neutral = ["some neutral text", "more of it"]
    base_logits = dg.sequence_logits(h, neutral)
    search = srch.EditSearch(
        h,
        prompts=["L0", "P0"],
        neutral_texts=neutral,
        base_logits=base_logits,
        directions_fn=lambda _s: dirs,
        baseline_loop_rate=0.5,
        rollout_tokens=16,
        storage_dir="/tmp/autowsp-reliability-search",
        study_name="accel_contract",
        n_startup_trials=2,
    )
    before = {k: v.detach().clone() for k, v in h.model.state_dict().items()}
    search.run(n_trials=4)
    after = h.model.state_dict()
    assert search.n_failed_trials == 0, [
        t for t in search.study.trials if t.state.name == "FAIL"
    ]
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_autowsp_prepares_on_accel(accel_harness, tmp_path):
    """AutowspHeuristic/AutowspWeak.prepare on a device model — the v3
    autowsp_* adapters — must not error and must produce a valid handle."""
    from autowsp.bench import methods as bm

    h = accel_harness
    attach_scripted_decode(h)
    neutral = ["some neutral text", "more of it"]
    seqs = [[ord(c) for c in "L0"] + [1, 2, 3, 4, 5, 6, 7, 8] * 3,
            [ord(c) for c in "P0"] + list(range(10, 40))]
    ctx = bm.MethodContext(
        harness=h, model_id="tiny/accel", benchmark="toy",
        train=[
            {"prompt": "L0", "answer": "x", "sample_id": 0},
            {"prompt": "P0", "answer": "x", "sample_id": 1},
        ],
        val=[{"prompt": "L1", "answer": "x", "sample_id": 2}],
        seed=0, trials=4, storage_dir=str(tmp_path),
        max_new_tokens=32, rollout_tokens=16, ngram=8,
        ppl_texts=neutral, neutral_texts=neutral,
        synthetic=False, steer_tokens=4,
        directions=dg.find_direction(h, seqs, ngram=8,
                                     kinds=("residual", "ffn_in", "o_in")),
        sequences=seqs,
        _test=[{"prompt": "L2", "answer": "x", "sample_id": 3}],
    )
    for adapter in (bm.AutowspHeuristic(), bm.AutowspWeak()):
        handle = adapter.prepare(ctx)
        assert handle.kind != "error", handle.meta.get("error")
        if handle.kind == "weights":
            W = h.layer_weight(1, "mlp.down_proj")
            snapshot = W.clone()
            applied = handle.apply()
            assert applied
            handle.revert(applied)
            # model weight restore is exact after the committed edit
            assert torch.equal(W, snapshot)


def test_weak_supervisor_gets_valid_handle(harness, tmp_path):
    """The scripted weak supervisor must reach a scored handle (not a
    prepare-time exception) — its intelligence is out of scope, its
    plumbing is not."""
    from autowsp.bench import methods as bm
    from autowsp.core import diagnostics as dg_

    attach_scripted_decode(harness)
    neutral = ["some neutral text", "more of it"]
    seqs = [[ord(c) for c in "L0"] + [1, 2, 3, 4, 5, 6, 7, 8] * 3,
            [ord(c) for c in "P0"] + list(range(10, 40))]
    ctx = bm.MethodContext(
        harness=harness, model_id="tiny/cpu", benchmark="toy",
        train=[
            {"prompt": "L0", "answer": "x", "sample_id": 0},
            {"prompt": "P0", "answer": "x", "sample_id": 1},
        ],
        val=[{"prompt": "L1", "answer": "x", "sample_id": 2}],
        seed=0, trials=4, storage_dir=str(tmp_path),
        max_new_tokens=32, rollout_tokens=16, ngram=8,
        ppl_texts=neutral, neutral_texts=neutral,
        synthetic=False, steer_tokens=4,
        directions=dg_.find_direction(harness, seqs, ngram=8,
                                      kinds=("residual", "ffn_in", "o_in")),
        sequences=seqs,
        _test=[{"prompt": "L2", "answer": "x", "sample_id": 3}],
    )
    handle = bm.AutowspWeak().prepare(ctx)
    assert handle.kind != "error", handle.meta.get("error")
    assert "trials" in handle.meta  # the search actually ran
    if handle.kind == "weights":
        applied = handle.apply()
        handle.revert(applied)
