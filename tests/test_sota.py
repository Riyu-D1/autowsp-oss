"""SOTA reproduction tests — GPTAQ (compress lane) + AlphaEdit (edit lane).

Covers the reproduction checks recorded in SOTA_PLAN.md:

- ``obc_quantize`` is a faithful GPTQ implementation: ``dXXT=None`` /
  ``alpha=0`` both collapse to the identical plain-GPTQ rounding, and a
  real ``dXXT`` (the asymmetric residual term) measurably reduces the
  asymmetric objective — the published mechanism.
- The packed schema roundtrips through ``dequantize_packed`` exactly,
  including the TurboQuant rotation (``rot``) and ``actorder`` paths.
- The sequential driver quantizes every linear layer transactionally on
  the tiny model and its captured inputs are reused by the repair path.
- AlphaEdit's null-space constraint: the solved deltas annihilate the
  preserved (clean-key) subspace, where the MEMIT-style ridge solve does
  not — the paper's theorem checked on the same data surface.
- Registry: the reproduced SOTA rows are required baselines; the
  autowsp_* variants register as distinct ablations.
"""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import autowsp.bench  # noqa: F401  (registers all adapter lanes)
from autowsp.bench import COMPRESS_METHODS
from autowsp.bench import compress as cb
from autowsp.bench import methods as bm
from autowsp.bench import registry as reg
from autowsp.core import alphaedit as ae
from autowsp.core import gptq as gq
from autowsp.core import patchfile, quant
from autowsp.core import search as srch
from autowsp.core import transport as tr
from autowsp.core.harness import ModelHarness

from tests.conftest import CharTokenizer


def _tiny(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=256, tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg).to(dtype)


def _harness(dtype=torch.float32):
    return ModelHarness(
        model=_tiny(dtype), tokenizer=CharTokenizer(), device="cpu"
    )


def _surface(n_in=64, n_loop=96, n_clean=160, d_out=32, seed=0):
    """A synthetic collect_cross accumulator: loop/clean input Grams and
    a residual cross term — the same keys the real surface produces."""
    g = torch.Generator().manual_seed(seed)
    # preserved keys concentrated in a low-dim subspace so the projector
    # has something real to null
    basis = torch.linalg.qr(torch.randn(n_in, 12, generator=g))[0][:, :8]
    Xc = torch.randn(n_clean, 8, generator=g) @ basis[:, :8].T
    Xl = torch.randn(n_loop, n_in, generator=g)
    R = torch.randn(n_loop, d_out, generator=g)
    return {
        "sq_g_l": (Xl.T @ Xl).double(),
        "sq_g_c": (Xc.T @ Xc).double(),
        "b": (Xl.T @ R).double(),
        "n_g_l": n_loop, "n_g_c": n_clean,
        "_Xc": Xc, "_basis": basis[:, :8],
    }


# --- obc_quantize: schema, identity, mechanism --------------------------------


@pytest.mark.parametrize("bits", [2, 4])
def test_obc_schema_and_packed_roundtrip(bits):
    torch.manual_seed(0)
    W = torch.randn(64, 128)
    X = torch.randn(200, 128)
    H = (2.0 / 200) * (X.T @ X)
    dX = torch.randn(200, 128) * 0.3
    dXXT = (2.0 / 200) * (dX.T @ X)
    q, dq = gq.obc_quantize(
        W, H, dXXT=dXXT, bits=bits, group_size=32, blocksize=64)
    assert q["scheme"] == "gptaq" and q["bits"] == bits
    assert q["codes"].shape == W.shape and q["codes"].dtype == torch.uint8
    ng = 128 // 32
    assert q["scales"].shape == (64, ng) and q["zeros"].shape == (64, ng)
    redq = quant.dequantize_packed(q, torch.float32)
    assert torch.allclose(redq, dq.float(), atol=1e-5)


def test_obc_gptq_identity_and_residual_effect():
    """The reproduction's core identity: with the residual term off the
    update is exactly GPTQ; with it on, the asymmetric loss improves —
    the published direction of the mechanism."""
    torch.manual_seed(0)
    W = torch.randn(64, 128)
    X = torch.randn(200, 128)
    H = (2.0 / 200) * (X.T @ X)
    dX = torch.randn(200, 128) * 0.3
    dXXT = (2.0 / 200) * (dX.T @ X)

    q_g, dq_g = gq.obc_quantize(W, H, dXXT=None, bits=4, group_size=32,
                                alpha=0.25, blocksize=64)
    q_a0, dq_a0 = gq.obc_quantize(W, H, dXXT=dXXT, bits=4, group_size=32,
                                  alpha=0.0, blocksize=64)
    q_a, dq_a = gq.obc_quantize(W, H, dXXT=dXXT, bits=4, group_size=32,
                                alpha=0.25, blocksize=64)
    assert q_g["scheme"] == "gptq" and q_a["scheme"] == "gptaq"
    # alpha=0 zeroes the correction -> bit-identical to plain GPTQ
    assert torch.equal(dq_g, dq_a0)
    # a real dXXT changes the rounding ...
    assert not torch.equal(dq_g, dq_a)
    # ... in the published direction: lower asymmetric objective
    e_g = float(((dq_g.float() - W) @ X.T - W @ dX.T).norm())
    e_a = float(((dq_a.float() - W) @ X.T - W @ dX.T).norm())
    assert e_a < e_g


def test_obc_rot_and_actorder_roundtrip():
    torch.manual_seed(0)
    W = torch.randn(64, 128)
    X = torch.randn(200, 128)
    H = (2.0 / 200) * (X.T @ X)
    q_rot, dq_rot = gq.obc_quantize(
        W, H, bits=4, group_size=32, blocksize=64, rot_seed=7)
    assert q_rot.get("rot") and q_rot["rot_seed"] == 7
    assert torch.allclose(
        quant.dequantize_packed(q_rot, torch.float32),
        dq_rot.float(), atol=1e-5)
    q_ord, dq_ord = gq.obc_quantize(
        W, H, bits=4, group_size=32, blocksize=64, actorder=True)
    assert "perm" in q_ord
    assert torch.allclose(
        quant.dequantize_packed(q_ord, torch.float32),
        dq_ord.float(), atol=1e-5)


def test_obc_dead_columns():
    """Columns never seen by the calibration get zeroed weights and a
    unit-Hessian slot — the reference's dead-column handling."""
    torch.manual_seed(0)
    W = torch.randn(32, 64)
    X = torch.randn(100, 64)
    X[:, 5] = 0.0  # column 5 never activates
    H = (2.0 / 100) * (X.T @ X)
    q, dq = gq.obc_quantize(W, H, bits=4, group_size=32, blocksize=64)
    assert torch.all(dq[:, 5] == 0)


# --- the sequential driver -----------------------------------------------------


def test_gptaq_driver_all_tensors_and_revert():
    h = _harness()
    fp0 = patchfile.model_sha256(h.model)
    prompts = ["calibration text one", "second calibration string"]
    fp_in = gq.capture_position_inputs(
        h, gq.POSITIONS, range(h.num_layers), prompts)
    applied, packed, captures = gq.gptaq_quantize_model(
        h, {"scheme": "gptaq", "bits": 4, "group_size": 32,
            "alpha": 0.25, "blocksize": 64, "calib_prompts": prompts},
        fp_inputs=fp_in)
    try:
        names = {k for k in packed if not k.startswith("_")}
        assert len(names) == 3 * len(quant.QUANT_TENSORS)
        acc = packed["_accounting"]
        assert acc["scheme"] == "gptaq" and acc["packed_bytes"] > 0
        # captured quantized-trajectory inputs for every position
        assert set(captures) == {p for p, _, _ in gq.POSITIONS}
        for pos, per in captures.items():
            assert set(per) == set(range(h.num_layers))
            X = next(iter(per.values()))
            assert X.shape[0] in (64, 128)  # d_in of the position
    finally:
        srch.revert(applied)
    assert patchfile.model_sha256(h.model) == fp0
    # replay-from-packed apply is identical and cheap
    applied2 = gq.apply_packed(h, packed)
    try:
        assert len(applied2) == len(applied)
    finally:
        srch.revert(applied2)
    assert patchfile.model_sha256(h.model) == fp0


def test_gptq_driver_matches_gptaq_when_dxxt_zero():
    """The 'gptq' scheme runs the same driver with no fp capture — and
    produces a different (plain-GPTQ) packed result than 'gptaq'."""
    h = _harness()
    prompts = ["calibration text one", "second calibration string"]
    applied_q, packed_q, _ = gq.gptaq_quantize_model(
        h, {"scheme": "gptq", "bits": 2, "group_size": 32,
            "blocksize": 64, "calib_prompts": prompts})
    srch.revert(applied_q)
    fp_in = gq.capture_position_inputs(
        h, gq.POSITIONS, range(h.num_layers), prompts)
    applied_a, packed_a, _ = gq.gptaq_quantize_model(
        h, {"scheme": "gptaq", "bits": 2, "group_size": 32,
            "alpha": 0.25, "blocksize": 64, "calib_prompts": prompts},
        fp_inputs=fp_in)
    srch.revert(applied_a)
    same = all(
        torch.equal(packed_q[n]["codes"], packed_a[n]["codes"])
        for n in packed_q if not n.startswith("_"))
    assert not same  # the residual term must actually fire


def test_capture_batched_equivalence_and_fallback(monkeypatch):
    """The batched capture must deliver the same per-prompt rows as the
    sequential path (up to batched-kernel numerics) and fall back
    cleanly when the model rejects the padded call."""
    h = _harness()
    prompts = ["Aa", "longer prompt here", "B"]
    layers = range(h.num_layers)
    batched = gq.capture_position_inputs(h, gq.POSITIONS, layers, prompts)

    # the capture forward runs the no-lm_head backbone
    # (model.model); patch it so only batched calls fail
    backbone = gq._backbone(h.model)
    orig = backbone.forward
    calls = {"n": 0}

    def fail_batched(ids, **kw):
        calls["n"] += 1
        if ids.shape[0] > 1:
            raise RuntimeError("no batched forwards")
        return orig(ids, **kw)

    monkeypatch.setattr(backbone, "forward", fail_batched)
    seq = gq.capture_position_inputs(h, gq.POSITIONS, layers, prompts)
    assert calls["n"] > 0  # the fallback really ran, not vacuous
    for pos in batched:
        for l in batched[pos]:
            for xb, xs in zip(batched[pos][l], seq[pos][l]):
                assert xb.shape == xs.shape
                assert torch.allclose(xb, xs, atol=1e-5, rtol=1e-5)


def test_gptq4_beats_rtn4_reconstruction():
    """The required reproduction check: GPTQ-4 beats plain RTN-4 on
    activation-weighted reconstruction error for a small layer.

    Correlated calibration features (a low-rank input mix) are the
    regime where the Hessian matters — RTN is input-blind, GPTQ routes
    error into the directions the data never uses.
    """
    torch.manual_seed(0)
    W = torch.randn(32, 96)
    mix = torch.randn(96, 24)
    X = torch.randn(400, 24) @ mix.T * 1.7 + torch.randn(400, 96) * 0.05
    X_test = torch.randn(200, 24) @ mix.T * 1.7
    H = (2.0 / X.shape[0]) * (X.T @ X)
    _q_g, dq_g = gq.obc_quantize(W, H, bits=4, group_size=32)
    _q_r = quant.affine_quantize(W, 4, 32)
    dq_r = quant.affine_dequantize(_q_r, torch.float32)
    err = lambda dq: float(((dq - W) @ X_test.T).norm())
    e_g, e_r = err(dq_g.float()), err(dq_r.float())
    assert e_g < e_r, f"GPTQ-4 ({e_g:.3f}) !< RTN-4 ({e_r:.3f})"


def test_static_groups_actorder_roundtrip_and_schema():
    """The published actorder pairing: static group params computed on
    the ORIGINAL weight columns, packed codes in original order (no
    ``perm`` field needed)."""
    torch.manual_seed(0)
    W = torch.randn(64, 128)
    X = torch.randn(200, 128)
    H = (2.0 / 200) * (X.T @ X)
    q, dq = gq.obc_quantize(
        W, H, bits=4, group_size=32, blocksize=64,
        actorder=True, static_groups=True, mse=True)
    assert q.get("static") and "perm" not in q
    redq = quant.dequantize_packed(q, torch.float32)
    assert torch.allclose(redq, dq.float(), atol=1e-5)
    # and the plain dynamic path is unchanged
    q2, dq2 = gq.obc_quantize(W, H, bits=4, group_size=32, blocksize=64)
    assert not q2.get("static")
    assert torch.allclose(
        quant.dequantize_packed(q2, torch.float32), dq2.float(),
        atol=1e-5)


def test_capture_token_id_prompts_and_truncation():
    """Packed LongTensor id rows (the _calib_ids pipeline output) drive
    the same capture as strings; truncate_at only runs the prefix."""
    h = _harness()
    pos = (("mlp_in", "mlp.up_proj", ()),)
    ids = h.encode("calibration text").reshape(-1).cpu()
    store = gq.capture_position_inputs(
        h, pos, [1], [ids], truncate_at=2)
    assert 1 in store["mlp_in"] and store["mlp_in"][1]
    X = torch.cat(store["mlp_in"][1], 0)
    assert X.shape[0] == int(ids.shape[-1])  # tokens captured 1:1


# --- adapter wiring + registry --------------------------------------------------


def test_new_compress_adapters_registered():
    new = {"quant_gptq_2bit", "quant_gptaq_2bit", "quant_gptaq_4bit",
           "autowsp_gptaq_plus_2bit", "autowsp_gptaq_plus_4bit",
           "autowsp_gptaq_rot_2bit", "autowsp_gptaq_wsp_2bit"}
    assert new <= set(COMPRESS_METHODS)
    assert new <= set(cb.COMPRESS_ADAPTERS)
    ents = reg.REGISTRY
    assert ents["quant_gptaq_2bit"].role == "baseline" and \
        ents["quant_gptaq_2bit"].required
    assert ents["quant_gptaq_4bit"].required
    assert ents["gptq"].adapter == "quant_gptq_2bit" and \
        not ents["gptq"].deferred
    for n in ("autowsp_gptaq_plus_2bit", "autowsp_gptaq_plus_4bit",
              "autowsp_gptaq_rot_2bit", "autowsp_gptaq_wsp_2bit"):
        assert ents[n].role == "autowsp"


def test_gptaq_ablations_are_distinct():
    """The four ablation rows must actually differ in mechanism — the
    table is meaningless if they're aliases."""
    rot = cb.AutowspGPTAQRot2().spec
    wsp = cb.AutowspGPTAQWsp2().spec
    plus = cb.AutowspGPTAQPlus2().spec
    sota = cb.QuantGPTAQ2().spec
    assert not rot.get("rot") is False and rot.get("rot")  # rot on
    assert not wsp.get("rot")                              # wsp: no rot
    assert plus.get("rot")                                 # plus: rot on
    assert not sota.get("rot")                             # sota: none
    # repair present only in wsp/plus (repair classes), not rot/sota
    assert issubclass(cb.AutowspGPTAQWsp2, cb._QuantRepair)
    assert issubclass(cb.AutowspGPTAQPlus2, cb._QuantRepair)
    assert not issubclass(cb.AutowspGPTAQRot2, cb._QuantRepair)
    assert not issubclass(cb.QuantGPTAQ2, cb._QuantRepair)


def test_alphaedit_adapters_registered():
    for n in ("alphaedit", "autowsp_alphaedit_plus",
              "autowsp_alphaedit_wot", "autowsp_alphaedit_tq"):
        assert n in bm.ADAPTERS
    ents = reg.REGISTRY
    assert ents["alphaedit"].role == "baseline" and \
        ents["alphaedit"].required and \
        ents["alphaedit"].lane == "weight_edit"
    for n in ("autowsp_alphaedit_plus", "autowsp_alphaedit_wot",
              "autowsp_alphaedit_tq"):
        assert ents[n].role == "autowsp" and \
            ents[n].lane == "weight_edit"


def test_errored_alphaedit_blocks_certification():
    """required=True on the reproduced SOTA: its failure must block the
    lane's certified flag, not silently downgrade the must-beat set."""
    manifest = reg.resolve_manifest(
        ["unedited", "alphaedit", "autowsp_alphaedit_plus"],
        {"unedited": {"n": 4},
         "alphaedit": {"error": "boom"},
         "autowsp_alphaedit_plus": {"n": 4}},
    )
    blockers = reg.certification_blockers(
        manifest, ["unedited", "alphaedit", "autowsp_alphaedit_plus"])
    assert any("alphaedit" in b for b in blockers)


# --- alphaedit: null-space property + ablation distinctness ---------------------


def test_alphaedit_null_space_property():
    """THE reproduction check: the solved delta annihilates the
    preserved-key subspace (ΔW·k_p ≈ 0) where the MEMIT ridge does not —
    on the *identical* surface."""
    acc = _surface()
    cols = list(range(64))
    d_ae = ae.alphaedit_delta(acc, cols=cols, lam_rel=0.01)
    d_mm = tr.solve_delta(acc, lam_rel=0.01, gamma=1.0, cols=cols)
    basis = acc["_basis"]  # [n_in, r] preserved subspace
    # rows of deltas are per-column updates; project them on the
    # preserved subspace: B^T @ delta ~ 0 for alphaedit only
    leak_ae = float((basis.T @ d_ae).norm() / d_ae.norm().clamp_min(1e-9))
    leak_mm = float((basis.T @ d_mm).norm() / d_mm.norm().clamp_min(1e-9))
    assert leak_ae < 0.02, leak_ae
    assert leak_mm > 5 * leak_ae
    # same surface, different update -> different deltas
    assert not torch.allclose(d_ae, d_mm, atol=1e-6)


def test_alphaedit_tq_patch_roundtrip():
    deltas = torch.randn(16, 64)
    patch = ae.tq_patch(deltas, bits=4, seed=0)
    assert patch["patch_bytes"] < patch["fp16_bytes"]
    assert patch["deltas"].shape == deltas.shape
    # 4-bit patch should be reasonably close to the fp16 original
    rel = (patch["deltas"] - deltas).norm() / deltas.norm()
    assert float(rel) < 0.35


def test_alphaedit_ablation_surfaces_differ():
    """alphaedit/_wot/_tq/_plus must differ in exactly one component."""
    a = bm.ADAPTERS["alphaedit"]()
    w = bm.ADAPTERS["autowsp_alphaedit_wot"]()
    t = bm.ADAPTERS["autowsp_alphaedit_tq"]()
    p = bm.ADAPTERS["autowsp_alphaedit_plus"]()
    # wot swaps the surface (transport target); tq swaps the patch
    assert type(a)._surface is not type(w)._surface
    assert type(t)._surface is type(a)._surface
    assert type(p)._surface is type(w)._surface
    assert getattr(t, "tq_bits") == 4 and getattr(p, "tq_bits") == 4
    assert getattr(a, "tq_bits", None) is None
    assert getattr(w, "tq_bits", None) is None
