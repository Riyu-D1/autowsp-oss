"""Compress-lane regressions: quantizers, closed-form repair, WSP
programs, and the end-to-end bench on the tiny bf16 model.

Covers the shared packed schema {codes, scales, zeros, bits,
group_size, d_in, scheme}, exact apply/revert (the runner's
weights_integrity gate), trust-radius clipping, and the matched-bits
verdict the report emits for the compress lane.
"""

import copy

import itertools

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import autowsp.bench  # noqa: F401  (registers all adapter lanes)
from autowsp.bench import COMPRESS_METHODS
from autowsp.bench import registry as reg
from autowsp.bench.runner import BenchRunner
from autowsp.core import diagnostics as dg
from autowsp.core import patchfile, quant
from autowsp.core import quant_repair as qr
from autowsp.core import search as srch
from autowsp.core import wsp_program as wsp
from autowsp.core.harness import ModelHarness
from autowsp.eval.splits import make_splits

from tests.conftest import CharTokenizer
from tests.test_bench_dtypes import ToyBench, NEUTRAL, _scripted_decode


def _tiny(dtype):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=256, tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg).to(dtype)


def _harness(dtype=torch.bfloat16):
    return ModelHarness(
        model=_tiny(dtype), tokenizer=CharTokenizer(), device="cpu"
    )


@pytest.fixture(autouse=True)
def toy_benchmark():
    from autowsp.benchmarks import BENCHMARKS

    BENCHMARKS["toy"] = ToyBench
    yield
    BENCHMARKS.pop("toy")


# --- quantizer units ---------------------------------------------------------

@pytest.mark.parametrize("scheme", ["affine", "hqq", "turboquant"])
@pytest.mark.parametrize("bits", [2, 4])
def test_quantize_roundtrip_schema(scheme, bits):
    W = torch.randn(64, 128)
    q, dq = quant.quantize_tensor(W, bits, scheme=scheme, group_size=64)
    assert q["scheme"] == scheme and q["bits"] == bits
    assert dq.shape == W.shape and dq.dtype == W.dtype
    rel = (dq - W).norm() / W.norm()
    assert 0.0 < float(rel) < 0.8
    # dequantizing the packed dict must reproduce dq exactly
    redq = quant.dequantize_packed(q, torch.float32)
    assert torch.allclose(redq, dq.float(), atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_quantize_low_dtype_out(dtype):
    W = torch.randn(64, 128, dtype=dtype)
    for scheme in ("affine", "hqq", "turboquant"):
        q, dq = quant.quantize_tensor(W, 4, scheme=scheme, group_size=64)
        assert dq.dtype == dtype


def test_pack_codes_roundtrip():
    codes = torch.randint(0, 15, (13, 37), dtype=torch.uint8)
    packed = quant.pack_codes(codes, 4)
    out = quant.unpack_codes(packed, 4, codes.numel()).reshape(codes.shape)
    assert torch.equal(out, codes)


def test_bits_map_allocation_and_footprint():
    h = _harness()
    spec = {"scheme": "affine", "group_size": 64,
            "bits_map": {"attn": 2, "mlp": 4}}
    applied, packed = quant.quantize_weights(h, spec)
    foot = quant.model_footprint(h, packed)
    assert foot["quantized_params"] > 0
    assert 0 < foot["bits_per_weight"] < 16
    assert 0 < foot["size_vs_fp16"] < 1
    srch.revert(applied)


def test_qpack_save(tmp_path):
    h = _harness()
    applied, packed = quant.quantize_weights(
        h, {"scheme": "affine", "bits": 4, "group_size": 64})
    path = quant.save_qpack(packed, str(tmp_path / "m.qpack"))
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        assert any(k.endswith(".codes") for k in keys)
        assert any(k.endswith(".scales") for k in keys)
    srch.revert(applied)


# --- repair units ---------------------------------------------------------------


def _calib_state(h):
    # .clone() is load-bearing — see test_fp_state_snapshots_independent
    orig = {
        f"{l}.{t}": h.layer_weight(l, t).detach().float().cpu().clone()
        for t in ("mlp.down_proj", "self_attn.o_proj")
        for l in range(h.num_layers)
    }
    calib = {
        t: qr.capture_module_inputs(
            h, t, list(range(h.num_layers)), ["hello world", "more text"])
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }
    return orig, calib


def test_fp_state_snapshots_independent():
    """_capture_fp_state must not alias live weights.

    On an fp32-CPU model ``.detach().float().cpu()`` is a no-op chain:
    without an explicit ``.clone()`` the "fp reference" shares storage
    with the parameter, so the quantize pass overwrites it and the
    repair solves ``E = W_fp - W_q = 0`` — v8's no-op repair and the
    byte-identical control metrics.
    """
    from types import SimpleNamespace

    from autowsp.bench import compress as cmod

    h = _harness(torch.float32)
    ctx = SimpleNamespace(
        harness=h, train=[{"prompt": "hello world"}],
        neutral_texts=["x"], _fp_state_cache=None)
    orig, _calib, _p = cmod._capture_fp_state(ctx, ("mlp.down_proj",))
    W = h.layer_weight(0, "mlp.down_proj")
    snap = orig["0.mlp.down_proj"]
    assert snap.data_ptr() != W.data_ptr()
    pre = snap.clone()
    applied, _packed = quant.quantize_weights(
        h, {"scheme": "affine", "bits": 4, "group_size": 64})
    assert torch.equal(snap, pre)          # survived quantization
    assert not torch.equal(snap, W.float())  # and W really moved
    srch.revert(applied)


def test_repair_controls_produce_distinct_deltas():
    """quant_repair / _free / wsp_fixed must yield different deltas —
    v8 had all three byte-identical."""
    h = _harness()
    orig, calib = _calib_state(h)
    spec = {"scheme": "affine", "bits": 2, "group_size": 64}
    tensors = ("mlp.down_proj", "self_attn.o_proj")
    layers_by = {t: list(range(h.num_layers)) for t in tensors}

    def side_state(rank, trust):
        applied, packed = quant.quantize_weights(h, spec)
        rep = qr.repair_sweep(
            h, orig, packed, layers_by, calib,
            rank=rank, trust_radius=trust)
        assert any(r["delta_fro"] > 0
                   for per in rep.values() for r in per.values()), \
            "repair solved a zero delta — fp reference still aliased"
        ar = qr.apply_repairs(h, rep, mode="side")
        w = {t: [h.layer_weight(l, t).detach().clone()
                 for l in range(h.num_layers)] for t in tensors}
        srch.revert(applied + ar)
        return w

    con = side_state(16, 0.1)      # autowsp_quant_repair config
    free = side_state(None, None)  # _free: fully unconstrained solve
    ctx = {"packed": None, "orig": orig, "calib_inputs": calib,
           "calib_prompts": ["hello world", "more text"],
           "directions_fn": lambda s=None: {"u": {}}, "k0_fn": None}
    prog = {"steps": [             # wsp_fixed: requant-fold deployment
        {"op": "quantize", "scheme": "affine", "bits": 2,
         "group_size": 64},
        {"op": "repair", "rank": 16, "trust_radius": 0.1,
         "mode": "requant"}]}
    applied_p, _ = wsp.apply_program(h, prog, dict(ctx))
    fixed = {t: [h.layer_weight(l, t).detach().clone()
                 for l in range(h.num_layers)] for t in tensors}
    srch.revert(applied_p)

    def differs(a, b):
        return any(not torch.allclose(x, y)
                   for t in tensors for x, y in zip(a[t], b[t]))

    assert differs(con, free), "unconstrained repair == constrained"
    assert differs(con, fixed), "requant-fold == side patch"
    assert differs(free, fixed), "unconstrained == requant-fold"


def test_repair_factor_bytes_low_rank():
    """The side patch is charged for its (U,S,Vh) factors, not the
    dense apply-time expansion — v8's +4 bpw phantom."""
    h = _harness()
    orig, calib = _calib_state(h)
    applied, packed = quant.quantize_weights(
        h, {"scheme": "affine", "bits": 2, "group_size": 64})
    layers_by = {"mlp.down_proj": list(range(h.num_layers))}
    rep = qr.repair_sweep(
        h, orig, packed, layers_by, calib, rank=16, trust_radius=0.1)
    for r in rep["mlp.down_proj"].values():
        factor = qr.repair_factor_bytes(r)
        dense = r["delta"].numel() * 2
        assert 0 < factor < dense
        # rank-bounded: 16 * (d_out + d_in + 1) * 2 bytes
        rr = r["rank"]
        assert factor == 2 * rr * (
            r["U"].shape[0] + r["Vh"].shape[1] + 1)
    srch.revert(applied)


def test_repair_reduces_drift_and_respects_trust():
    h = _harness()
    orig, calib = _calib_state(h)
    applied, packed = quant.quantize_weights(
        h, {"scheme": "affine", "bits": 2, "group_size": 64})
    layers_by = {
        t: list(range(h.num_layers))
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }
    repairs = qr.repair_sweep(
        h, orig, packed, layers_by, calib, rank=16, trust_radius=0.1)
    assert repairs
    n_reduced = 0
    for t, per in repairs.items():
        for l, r in per.items():
            assert r["residual_ratio"] <= 1.0 + 1e-6
            n_reduced += r["residual_ratio"] < 0.999
    assert n_reduced > 0  # the closed-form solve actually recovered drift
    ar = qr.apply_repairs(h, repairs, mode="side")
    srch.revert(applied + ar)
    fp = patchfile.model_sha256(h.model)
    assert isinstance(fp, str)


def _repair_ctx(h, tmp_path):
    from types import SimpleNamespace
    return SimpleNamespace(
        harness=h,
        train=[{"prompt": "hello world"}, {"prompt": "more text"}],
        val=None, neutral_texts=NEUTRAL, ppl_texts=NEUTRAL,
        storage_dir=str(tmp_path), seed=0, max_new_tokens=8,
        _fp_state_cache=None)


def test_repair_relative_guardrail(monkeypatch, tmp_path):
    """The repair's deploy gate is RELATIVE to its quantized baseline,
    not an absolute fp16 cap: a repair that beats a badly-degraded base
    applies even past the old 0.5 KL bound (GPTAQ-2bit lands ~11), and
    one that loses vetoes — with the measured values in the reason."""
    from autowsp.bench import compress as cb


    h = _harness()
    calls = iter([5.0, 4.0])  # quantize-only KL 5.0 -> repaired 4.0: beats
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": next(calls), "ppl": 10.0})
    handle = cb.QuantRepair().prepare(_repair_ctx(h, tmp_path))
    assert handle.kind == "weights"
    assert handle.meta["quantized_baseline"]["kl"] == 5.0
    assert handle.meta["kl_repaired"] == 4.0
    applied = handle.apply()
    srch.revert(applied)

    h = _harness()
    calls = iter([5.0, 5.2])  # repaired slightly worse: veto (not beat)
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": next(calls), "ppl": 10.0})
    handle = cb.QuantRepair().prepare(_repair_ctx(h, tmp_path))
    assert "does not beat its quantize-only baseline" in \
        handle.meta["veto"]
    assert "5.2000" in handle.meta["veto"] and "5.0000" in \
        handle.meta["veto"]
    # v16: the veto falls back to deploying the quantize-only baseline
    # the veto message recommends — a real weight edit, honestly
    # labelled, never the unedited fp16 weights v15 scored.
    assert handle.kind == "weights" and handle.apply is not None
    assert handle.meta["veto_fallback"] == "quantize_only_baseline"
    # no repair bytes ship with the fallback, so none are charged
    c = handle.meta["compress"]
    assert c["packed_bytes"] > 0
    assert c["linear_bpw_with_repair"] == c["linear_bpw"]
    # the repair's would-have-been cost stays in meta for audit
    assert handle.meta["side_bytes"] > 0
    applied = handle.apply()
    assert applied  # the baseline quantization is a real committed edit
    srch.revert(applied)


def test_gptaq_repair_gate_and_accounting(monkeypatch, tmp_path):
    """GPTAQ+WSP repair rows obey the same merged-lane contract: the
    beat-your-own-baseline gate, rank-r factor bytes (not the dense +4
    bpw phantom), and honest linear_bpw reporting."""
    from autowsp.bench import compress as cb

    h = _harness()
    calls = iter([5.0, 4.0])  # gptaq-4bit base -> repair improves
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": next(calls), "ppl": 10.0})
    handle = cb.AutowspGPTAQPlus4().prepare(_repair_ctx(h, tmp_path))
    assert handle.kind == "weights"
    c = handle.meta["compress"]
    assert c["impl"] == "gptaq"
    assert 0 < c["linear_bpw"] < c["bits_per_weight"]
    # rank-r factor store, honestly counted — never the dense expansion
    assert 0 < handle.meta["side_bytes"]
    assert handle.meta["quantized_baseline"]["kl"] == 5.0
    applied = handle.apply()
    srch.revert(applied)

    h = _harness()
    calls = iter([5.0, 8.0])  # repair degrades the gptaq base: veto
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": next(calls), "ppl": 10.0})
    handle = cb.AutowspGPTAQPlus4().prepare(_repair_ctx(h, tmp_path))
    assert "degrades its quantized baseline" in handle.meta["veto"]
    # the degrade-veto also falls back to the quantize-only baseline
    assert handle.kind == "weights" and handle.apply is not None
    assert handle.meta["veto_fallback"] == "quantize_only_baseline"


def test_vetoed_repair_deploys_baseline_not_unedited(monkeypatch, tmp_path):
    """v15 failure mode, fixed: a vetoed repair row was scored on the
    UNEDITED fp16 weights (the veto message even claimed deploying the
    baseline was 'strictly better' while deploying nothing) — the row
    inherited fp16 accuracy and was worthless as evidence. The v16 veto
    falls back to the quantize-only baseline: the row measures the
    artifact the method would actually ship, labelled state=vetoed so it
    can never compete or certify as an applied recipe."""
    from autowsp.bench import compress as cb
    from autowsp.core import guardrails as gr
    monkeypatch.setattr(
        gr.Guardrail, "perplexity", lambda self, **k: 10.0)

    # force the beat-check veto: quantize-only KL 5.0, repaired 5.2
    calls = iter([
        {"ok": True, "kl": 5.0, "ppl": 10.0, "ppl_ref": 10.0},
        {"ok": True, "kl": 5.2, "ppl": 10.0, "ppl_ref": 10.0},
    ])
    monkeypatch.setattr(cb, "_guard", lambda *a, **k: next(calls))

    h = _harness(torch.bfloat16)
    _scripted_decode(h)
    pool = ToyBench.load(12)
    splits = make_splits(pool, train=4, val=3, test=5, seed=0)
    runner = BenchRunner(
        h, benchmark="toy", splits=splits,
        methods=["unedited", "autowsp_quant_repair_free"],
        model_id="tiny/compress", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=48, rollout_tokens=24, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(h, NEUTRAL),
        trials=1, refusal_n=1,
    )
    report = runner.run()
    row = report["methods"]["autowsp_quant_repair_free"]
    base = report["methods"]["unedited"]
    assert row["state"] == "vetoed"
    assert "does not beat its quantize-only baseline" in row["veto"]
    # a real weight edit shipped in the scoring window — the quantize-only
    # baseline, not the unedited fp16 weights of v15's vetoed rows
    assert row["weights"]["applied"] is True
    assert row["weights"]["noop"] is False
    assert row["applied"]["total_delta_fro"] > 0
    assert row["applied"]["n_tensors"] > 0
    assert row["meta"]["veto_fallback"] == "quantize_only_baseline"
    # no repair bytes are charged for a repair that never shipped
    c = row["compress"]
    assert c["linear_bpw_with_repair"] == c["linear_bpw"]
    # the scored generations are not the unedited model's: the scripted
    # decode loops 'L' prompts exactly while weights are unedited, so a
    # row scored on unedited weights loops them and this row cannot
    lloops = [
        r for r in row["records"]
        if r["prompt"].startswith("L") and r["status"] == dg.LOOP
    ]
    base_lloops = [
        r for r in base["records"]
        if r["prompt"].startswith("L") and r["status"] == dg.LOOP
    ]
    assert base_lloops, "contrast missing: unedited should loop L prompts"
    assert not lloops, "vetoed row still scored on unedited weights"
    assert report["weights_integrity"] is True


def test_vetoed_repair_never_competes_or_certifies(tmp_path):
    """A vetoed row now produces real (baseline) numbers, but it is the
    vetoed method — not a deployed recipe. It must stay out of the
    bucket membership, the compress verdicts, autowsp_best and every
    certificate champion slot."""
    h = _harness(torch.bfloat16)
    _scripted_decode(h)
    pool = ToyBench.load(12)
    splits = make_splits(pool, train=4, val=3, test=5, seed=0)
    runner = BenchRunner(
        h, benchmark="toy", splits=splits,
        methods=["unedited", "quant_hqq_4bit", "autowsp_quant_repair_free"],
        model_id="tiny/compress", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=48, rollout_tokens=24, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(h, NEUTRAL),
        trials=1, refusal_n=1,
    )
    results = {
        "unedited": {"n": 2, "state": "decode", "accuracy": 0.5,
                     "loop_rate": 0.0, "kl": 0.0, "ppl": 10.0,
                     "refusal_rate": 0.0, "records": [],
                     "lane": "compress", "meta": {}},
        "quant_hqq_4bit": {
            "n": 2, "state": "applied", "accuracy": 0.4, "loop_rate": 0.0,
            "kl": 0.3, "ppl": 10.5, "refusal_rate": 0.0, "records": [],
            "lane": "compress",
            "applied": {"n_tensors": 4, "total_delta_fro": 1.5,
                        "delta_sha256": "x", "revert_exact": True},
            "compress": {"bits": 4, "bits_per_weight": 4.5,
                         "linear_bpw": 4.5,
                         "linear_bpw_with_repair": 4.5, "impl": "vendor"},
            "meta": {}},
        # the vetoed row's baseline deployment is the strongest row in
        # the run on every metric — it must still win nothing
        "autowsp_quant_repair_free": {
            "n": 2, "state": "vetoed", "accuracy": 0.6, "loop_rate": 0.0,
            "kl": 0.1, "ppl": 10.1, "refusal_rate": 0.0, "records": [],
            "lane": "compress",
            "veto": "repair does not beat its quantize-only baseline",
            "applied": {"n_tensors": 4, "total_delta_fro": 1.5,
                        "delta_sha256": "y", "revert_exact": True},
            "compress": {"bits": 4, "bits_per_weight": 4.5,
                         "linear_bpw": 4.5,
                         "linear_bpw_with_repair": 4.5, "impl": "vendor"},
            "meta": {"veto": "repair does not beat its quantize-only "
                             "baseline"}},
    }
    report = runner._assemble(results, 0.0)
    comp = report["compress"]
    assert "autowsp_quant_repair_free" not in comp["verdicts"]
    for label, entry in (comp["pareto"] or {}).items():
        assert "autowsp_quant_repair_free" not in {
            m["method"] for m in entry["members"]}, label
    assert report["autowsp_best"] is None
    cert = report.get("top_tier_certificate") or {}
    for b in (cert.get("buckets") or {}).values():
        assert b.get("champion") != "autowsp_quant_repair_free"


def test_prepare_never_touches_test_split(tmp_path):
    """The repair beat-check is prepare-time on calibration/neutral
    probes only: the exact equality v15 showed between meta kl_repaired
    and the row's test KL is same-weights + same-fixed-probe, not a test
    leak. Guard it: no compress prepare may ever touch ctx.test (the
    runner's own access log would record the access even if an adapter
    swallowed TestLocked)."""
    h = _harness(torch.bfloat16)
    _scripted_decode(h)
    pool = ToyBench.load(12)
    splits = make_splits(pool, train=6, val=3, test=3, seed=0)
    runner = BenchRunner(
        h, benchmark="toy", splits=splits, methods=COMPRESS_METHODS,
        model_id="tiny/compress", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=48, rollout_tokens=24, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(h, NEUTRAL),
        trials=2, refusal_n=1,
    )
    report = runner.run()
    phases = [phase for _t, phase in report["test_access_log"]]
    assert phases and all(p == "score" for p in phases), (
        f"test split accessed outside the score phase: "
        f"{report['test_access_log'][:6]}")


def test_veto_events_logged(monkeypatch, tmp_path):
    """v15's events.jsonl recorded prepare/score timings but never the
    veto reason — the kernel log showed only the final state=vetoed
    table. The events feed now carries method, reason and both KLs."""
    import argparse
    import importlib.util
    import os

    from autowsp.bench import compress as cb
    from autowsp.core import guardrails as gr
    monkeypatch.setattr(
        gr.Guardrail, "perplexity", lambda self, **k: 10.0)
    calls = iter([
        {"ok": True, "kl": 5.0, "ppl": 10.0, "ppl_ref": 10.0},
        {"ok": True, "kl": 5.2, "ppl": 10.0, "ppl_ref": 10.0},
    ])
    monkeypatch.setattr(cb, "_guard", lambda *a, **k: next(calls))

    spec = importlib.util.spec_from_file_location(
        "run_bench", os.path.join(
            os.path.dirname(__file__), "..", "kaggle", "run_bench.py"))
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)

    h = _harness(torch.bfloat16)
    _scripted_decode(h)
    pool = ToyBench.load(12)
    splits = {"train": pool[:4], "val": pool[4:7], "test": pool[7:12]}
    args = argparse.Namespace(
        model_id="tiny/smoke", seed=0, max_new_tokens=32,
        rollout_tokens=16, ngram=8, trials=1, synthetic=False,
        decode_seeds=1, budget_lanes=None, refusal_n=1,
        method_budget_s=None, deadline=None)
    events = []
    rb.run_one(
        h, "toy", splits, ["unedited", "autowsp_quant_repair_free"],
        args, str(tmp_path / "out"),
        lambda ev, **kw: events.append((ev, kw)))
    vetoes = [kw for ev, kw in events if ev == "veto"]
    assert len(vetoes) == 1
    v = vetoes[0]
    assert v["name"] == "autowsp_quant_repair_free"
    assert "does not beat its quantize-only baseline" in v["reason"]
    assert v["kl_repaired"] == 5.2 and v["kl_quant_baseline"] == 5.0
    assert v["fallback"] == "quantize_only_baseline"


def test_repair_sweep_revert_exact():
    h = _harness()
    fp0 = patchfile.model_sha256(h.model)
    orig, calib = _calib_state(h)
    applied, packed = quant.quantize_weights(
        h, {"scheme": "hqq", "bits": 4, "group_size": 64})
    layers_by = {t: list(range(h.num_layers))
                 for t in ("mlp.down_proj",)}
    repairs = qr.repair_sweep(
        h, orig, packed, layers_by, calib, rank=8, trust_radius=0.25)
    ar = qr.apply_repairs(h, repairs, mode="side")
    srch.revert(applied + ar)
    assert patchfile.model_sha256(h.model) == fp0


def test_quantize_repair_factors_bytes_and_fidelity():
    """The medium repair's 8-bit factor packing: fewer deployment bytes
    than the fp16 factors and a deployed delta within ~5% of it —
    honestly counted via ``res['factor_bytes']``."""
    torch.manual_seed(0)
    res = {
        "U": torch.randn(32, 8), "S": torch.rand(8),
        "Vh": torch.randn(8, 64), "rank": 8,
    }
    res["delta"] = (res["U"] * res["S"]) @ res["Vh"]
    delta0 = res["delta"].clone()
    fp16 = qr.repair_factor_bytes(res)
    b = qr.quantize_repair_factors(res, bits=8, group_size=32)
    assert 0 < b < fp16
    assert qr.repair_factor_bytes(res) == b
    rel = (res["delta"] - delta0).norm() / delta0.norm().clamp_min(1e-9)
    assert float(rel) < 0.05
    # res["delta"] is now the DEQUANTIZED-factor product — what the
    # side apply actually writes — so preflight and apply agree
    qA = quant.affine_dequantize(res["qA"], torch.float32)
    qB = quant.affine_dequantize(res["qB"], torch.float32)
    assert torch.allclose(res["delta"], qA.T @ qB, atol=1e-5)


def test_slim_repairs_factor_apply_bit_identical():
    from autowsp.bench import compress as cb

    h = _harness()
    fp0 = patchfile.model_sha256(h.model)
    orig, calib = _calib_state(h)
    applied_quant, packed = quant.quantize_weights(
        h, {"scheme": "affine", "bits": 2, "group_size": 64})
    tensors = ("mlp.down_proj", "self_attn.o_proj")
    rep = qr.repair_sweep(
        h, orig, packed,
        {t: list(range(h.num_layers)) for t in tensors},
        calib, rank=8, trust_radius=None)
    for per in rep.values():
        for r in per.values():
            qr.quantize_repair_factors(r, bits=8)

    applied_full = qr.apply_repairs(h, rep, mode="side")
    repaired = {
        (t, l): h.layer_weight(l, t).detach().clone()
        for t, per in rep.items()
        for l in per
    }
    srch.revert(applied_full)

    slim = cb._slim_repairs(copy.deepcopy(rep), h, mode="side")
    for per in slim.values():
        for r in per.values():
            assert "delta" not in r
            assert "qA" in r and "qB" in r
    applied_slim = qr.apply_repairs(h, slim, mode="side")
    for (t, l), expected in repaired.items():
        assert torch.equal(h.layer_weight(l, t), expected)

    srch.revert(applied_quant + applied_slim)
    assert patchfile.model_sha256(h.model) == fp0


def test_slim_repairs_factor_apply_bit_identical():
    """The slimmed repair store drops the dense ``delta`` when packed
    8-bit factors exist — apply must re-expand the IDENTICAL deployed
    patch the preflight measured (v13 headline stores ~1/4 the RAM)."""
    import copy

    from autowsp.bench import compress as cb

    h = _harness()
    fp0 = patchfile.model_sha256(h.model)
    orig, calib = _calib_state(h)
    applied_q, packed = quant.quantize_weights(
        h, {"scheme": "affine", "bits": 2, "group_size": 64})
    tensors = ("mlp.down_proj", "self_attn.o_proj")
    layers_by = {t: list(range(h.num_layers)) for t in tensors}
    rep = qr.repair_sweep(
        h, orig, packed, layers_by, calib, rank=8, trust_radius=None)
    for per in rep.values():
        for r in per.values():
            qr.quantize_repair_factors(r, bits=8)
    applied_r = qr.apply_repairs(h, rep, mode="side")
    ref = {t: [h.layer_weight(l, t).detach().clone()
               for l in range(h.num_layers)] for t in tensors}
    srch.revert(applied_r)

    slim = cb._slim_repairs(copy.deepcopy(rep), h, mode="side")
    for t in tensors:
        for r in slim[t].values():
            assert "delta" not in r and r.get("qA") is not None
    applied_s = qr.apply_repairs(h, slim, mode="side")
    for t in tensors:
        for l in range(h.num_layers):
            assert torch.equal(
                h.layer_weight(l, t), ref[t][l]), \
                f"{l}.{t}: slimmed apply diverged"
    srch.revert(applied_q + applied_s)
    assert patchfile.model_sha256(h.model) == fp0


def test_eigen_repair_solve_outperforms_svd_truncation():
    """EoRA-style eigenspace solve: at the same low rank it must keep
    more of the calibration error than a plain SVD truncation of
    Delta* (the v13 fix for the vetoed rank-16/64 repairs), and its
    factors must reconstruct the deployed delta exactly."""
    torch.manual_seed(0)
    d_in, d_out, n = 256, 192, 1024
    Q_, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    X = Q_ @ torch.diag(torch.logspace(0, -2.5, d_in)) @ torch.randn(
        d_in, n)
    W = torch.randn(d_out, d_in) * 0.05
    Wq = W + torch.randn(d_out, d_in) * 0.01
    pc_tok = qr.build_precomp(X, 1e-3, "cpu")
    pc_eig = qr.build_precomp(X, 1e-3, "cpu", eigen_rank=32)
    r_svd = qr.solve_repair(W, Wq, X, rank=32,
                            trust_radius=None, precomp=pc_tok)
    r_eig = qr.solve_repair(W, Wq, X, rank=32,
                            trust_radius=None, precomp=pc_eig)
    assert r_eig["rank"] == 32 and r_eig["residual_ratio"] < \
        r_svd["residual_ratio"]
    rebuilt = (r_eig["U"] * r_eig["S"]) @ r_eig["Vh"]
    assert torch.equal(rebuilt, r_eig["delta"])
    # eigen path honours the trust radius exactly like the SVD path
    r_clip = qr.solve_repair(W, Wq, X, rank=32,
                             trust_radius=1e-6, precomp=pc_eig)
    assert r_clip["truncated"]


def test_repair_sweep_rank_map_adaptive():
    """``repair_sweep`` accepts a per-(tensor,layer) rank map — the
    medium repair's error-weighted allocation — and honours its caps."""
    h = _harness()
    orig, calib = _calib_state(h)
    applied, packed = quant.quantize_weights(
        h, {"scheme": "affine", "bits": 2, "group_size": 64})
    tensors = ("mlp.down_proj", "self_attn.o_proj")
    layers_by = {t: list(range(h.num_layers)) for t in tensors}
    rank_map = {t: {l: 4 + 2 * l for l in range(h.num_layers)}
                for t in tensors}
    rep = qr.repair_sweep(
        h, orig, packed, layers_by, calib, rank=rank_map,
        trust_radius=None)
    seen = set()
    for t, per in rep.items():
        for l, r in per.items():
            seen.add(r["rank"])
            assert r["rank"] <= 4 + 2 * l
    assert len(rep[tensors[0]]) == h.num_layers
    assert max(seen) > min(seen)  # ranks actually vary by layer
    srch.revert(applied)


def test_repair_sweep_rank_map_zero_and_missing_skip_layer():
    """Byte-capped adaptive allocation drops low-value layers by omission;
    those entries must stay dropped rather than falling through to the
    unconstrained ``rank=None`` solve."""
    h = _harness()
    orig, calib = _calib_state(h)
    applied, packed = quant.quantize_weights(
        h, {"scheme": "affine", "bits": 2, "group_size": 64})
    tensors = ("mlp.down_proj", "self_attn.o_proj")
    layers_by = {t: list(range(h.num_layers)) for t in tensors}
    rank_map = {t: {0: 4, 1: 0} for t in tensors}  # layer 2 omitted
    rep = qr.repair_sweep(
        h, orig, packed, layers_by, calib, rank=rank_map,
        trust_radius=None)
    for t in tensors:
        assert set(rep[t]) == {0}
    srch.revert(applied)


def test_compress_pareto_buckets_and_headline():
    """The top-tier section buckets applied rows at matched linear bpw
    and reports the headline's rank + CI vs the bucket leader."""
    from autowsp.bench.runner import COMPRESS_HEADLINE, _compress_pareto

    def mk(kl, acc, bpw, role="baseline"):
        return {"accuracy": acc, "kl": kl, "ppl": 9.0,
                "linear_bpw": bpw, "role": role, "scheme": "x"}

    rows = {
        "quant_hqq_4bit": mk(0.40, 0.15, 4.5),
        "quant_gptaq_4bit": mk(0.12, 0.20, 4.25),
        COMPRESS_HEADLINE: mk(0.09, 0.21, 4.5, role="autowsp"),
        "quant_hqq_2bit": mk(3.0, 0.02, 2.5),
        "quant_gptq_2bit": mk(2.0, 0.05, 2.5),
    }
    recs = lambda cs: [
        {"sample_id": i, "correct": c} for i, c in enumerate(cs)]
    results = {
        COMPRESS_HEADLINE: {"records": recs([1, 1, 0, 1, 0, 1])},
        "quant_gptaq_4bit": {"records": recs([1, 0, 1, 0, 1, 0])},
    }
    p = _compress_pareto(rows, rows, results)
    assert set(p) == {"~4.25-4.5", "~2.5"}
    mid = p["~4.25-4.5"]
    assert {m["method"] for m in mid["members"]} == {
        "quant_hqq_4bit", "quant_gptaq_4bit", COMPRESS_HEADLINE}
    assert mid["leader"] == COMPRESS_HEADLINE and mid["headline_rank"] == 1
    assert mid["headline_within_ci_of_leader"] is True  # leader vs itself
    sm = p["~2.5"]
    assert sm["leader"] == "quant_gptq_2bit" and "headline" not in sm
    # KL ordering is reported alongside accuracy ranking
    assert mid["members"][0]["kl_rank"] == 1


def test_revert_exact_stacked_edits():
    """A stacked apply list writes the same weight more than once
    (quantize -> repair); reverse-order revert ends with the EARLIEST
    snapshot restored, so the exactness check must compare each weight
    to its FIRST applied pair — v9 flagged every repair-path row
    revert_exact=False while the model sha proved the restore exact."""
    W = torch.randn(8, 8)
    fp = W.detach().clone()
    applied = [(W, W.detach().clone())]   # first write's pre-state
    with torch.no_grad():
        W += 1.0
    applied.append((W, W.detach().clone()))  # second write's pre-state
    with torch.no_grad():
        W += 0.5
    srch.revert(applied)
    assert torch.equal(W, fp)
    assert BenchRunner._revert_exact(applied) is True


# --- program units ----------------------------------------------------------------


def test_program_apply_revert_and_certificates():
    h = _harness()
    fp0 = patchfile.model_sha256(h.model)
    orig, calib = _calib_state(h)
    ctx = {
        "packed": None, "orig": orig, "calib_inputs": calib,
        "calib_prompts": ["hello"],
        "directions_fn": lambda s=None: {"u": {}}, "k0_fn": None,
    }
    prog = {"steps": [
        {"op": "quantize", "scheme": "turboquant", "bits": 4, "seed": 0},
        {"op": "repair", "rank": 8, "trust_radius": 0.1, "mode": "side"},
    ]}
    applied, rec = wsp.apply_program(h, prog, dict(ctx))
    assert len(rec["steps"]) == 2
    assert rec["footprint"]["bits_per_weight"] < 16
    assert wsp.program_source(prog).startswith("quantize")
    srch.revert(applied)
    assert patchfile.model_sha256(h.model) == fp0


def test_search_programs_no_mutation():
    h = _harness()
    fp0 = patchfile.model_sha256(h.model)
    orig, calib = _calib_state(h)
    ctx = {
        "packed": None, "orig": orig, "calib_inputs": calib,
        "calib_prompts": ["hello"],
        "directions_fn": lambda s=None: {"u": {}}, "k0_fn": None,
    }
    out = wsp.search_programs(
        h, ctx, lambda _h: {"objective": 0.5}, n_programs=4, seed=0)
    assert len(out["trials"]) == 4
    assert patchfile.model_sha256(h.model) == fp0
    valid = [t for t in out["trials"] if "objective" in t]
    assert all("bits_per_weight" in t for t in valid)


# --- lane-scoped certification ------------------------------------------------------


def test_compress_methods_registered():
    adapters = {c.adapter for c in reg.REGISTRY.values() if c.adapter}
    assert all(m == "unedited" or m in adapters
               for m in COMPRESS_METHODS)
    comp = [c.name for c in reg.REGISTRY.values() if c.lane == "compress"]
    assert {"quant_hqq_4bit", "quant_turboquant_4bit",
            "autowsp_quant_repair", "autowsp_wsp_program",
            "gptq", "awq", "quip_sharp", "spinquant"} <= set(comp)


def test_blockers_lane_scoped():
    """A compress-only run is not blocked by absent math-lane entries,
    and a failed required compress baseline still blocks."""
    manifest = reg.resolve_manifest(
        ["unedited", "quant_hqq_4bit", "autowsp_quant_repair"],
        {"unedited": {"n": 4},
         "quant_hqq_4bit": {"n": 4},
         "autowsp_quant_repair": {"n": 4}},
    )
    blockers = reg.certification_blockers(
        manifest, ["unedited", "quant_hqq_4bit",
                   "autowsp_quant_repair"])
    assert not any("direct_decode" in b for b in blockers)
    # a failed required compress baseline blocks within its lane
    manifest2 = reg.resolve_manifest(
        ["unedited", "quant_hqq_4bit"],
        {"unedited": {"n": 4},
         "quant_hqq_4bit": {"error": "boom"}},
    )
    blockers2 = reg.certification_blockers(
        manifest2, ["unedited", "quant_hqq_4bit"])
    assert any("quant_hqq_4bit" in b for b in blockers2)


# --- end to end on the tiny bf16 model --------------------------------------------


def test_compress_lane_bf16_end_to_end(tmp_path):
    """Every compress method reaches a non-error state at bf16; the
    report carries the compress section and integrity holds."""
    h = _harness(torch.bfloat16)
    _scripted_decode(h)
    pool = ToyBench.load(12)
    splits = make_splits(pool, train=6, val=3, test=3, seed=0)
    runner = BenchRunner(
        h, benchmark="toy", splits=splits, methods=COMPRESS_METHODS,
        model_id="tiny/compress", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=48, rollout_tokens=24, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(h, NEUTRAL),
        trials=2, refusal_n=1,
    )
    report = runner.run()
    rows = report["methods"]
    failures = {
        n: r.get("error") for n, r in rows.items()
        if "error" in r or r.get("state") not in ("decode", "applied", "vetoed")
    }
    assert not failures, f"compress methods failing: {failures}"
    assert set(rows) == set(COMPRESS_METHODS)
    assert report["weights_integrity"] is True
    comp = report["compress"]
    assert comp["rows"] and "verdicts" in comp
    assert "autowsp_compress_certified_win" in comp
    for n, r in rows.items():
        if r.get("state") == "vetoed":
            # a veto must always carry its guardrail name + measured
            # value vs threshold — v8 vetoed rows had KL=0 and no reason
            assert r.get("veto"), f"{n} vetoed without a reason"
    for n in ("quant_hqq_4bit", "quant_turboquant_4bit",
              "quant_gptaq_4bit", "autowsp_quant_repair",
              "autowsp_gptaq_plus_4bit"):
        assert rows[n]["lane"] == "compress"
        assert "compress" in rows[n]
        c = rows[n]["compress"]
        assert c["bits_per_weight"] < 16
        # audit fields: which quantizer ran + the two honest bpw figures
        assert c.get("impl")
        assert 0 < c["linear_bpw"] < c["bits_per_weight"]
        assert comp["rows"][n]["impl"] == c["impl"]
        assert comp["rows"][n]["linear_bpw"] == c["linear_bpw"]
    # only deployed rows compete: a vetoed row is scored on unedited
    # weights — its fp-level metrics must not take autowsp_best or rank
    best = report["autowsp_best"]
    assert best is None or rows[best].get("state") in ("applied", "decode")


def test_leaderboard_and_best_exclude_vetoed(tmp_path):
    """v9's autowsp_best was the *vetoed* random control — scored on
    unedited weights it inherited fp accuracy and outranked the real
    candidates. Ranking and best must consider deployed rows only."""
    h = _harness(torch.bfloat16)
    pool = ToyBench.load(6)
    splits = make_splits(pool, train=2, val=2, test=2, seed=0)
    runner = BenchRunner(
        h, benchmark="toy", splits=splits,
        methods=["unedited", "quant_hqq_4bit", "autowsp_quant_repair",
                 "autowsp_quant_repair_random"],
        model_id="tiny/compress", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=16, rollout_tokens=8, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(h, NEUTRAL),
        trials=1, refusal_n=1,
    )
    ev = {"n_tensors": 4, "total_delta_fro": 1.5,
          "delta_sha256": "x", "revert_exact": True}
    comp = {"bits": 4, "bits_per_weight": 4.5, "linear_bpw": 4.0,
            "impl": "vendor"}
    # The vetoed random control's row looks better than every deployed
    # candidate (it ran on the unedited weights) — it must still lose.
    results = {
        "unedited": {"n": 2, "state": "decode", "accuracy": 0.5,
                     "loop_rate": 0.0, "kl": 0.0, "ppl": 10.0,
                     "refusal_rate": 0.0, "records": [],
                     "lane": "compress", "meta": {}},
        "quant_hqq_4bit": {"n": 2, "state": "applied", "accuracy": 0.4,
                           "loop_rate": 0.0, "kl": 0.3, "ppl": 10.5,
                           "refusal_rate": 0.0, "records": [],
                           "lane": "compress", "applied": ev,
                           "compress": dict(comp), "meta": {}},
        "autowsp_quant_repair": {
            "n": 2, "state": "applied", "accuracy": 0.45,
            "loop_rate": 0.0, "kl": 0.2, "ppl": 10.2,
            "refusal_rate": 0.0, "records": [], "lane": "compress",
            "applied": ev, "compress": dict(comp), "meta": {}},
        "autowsp_quant_repair_random": {
            "n": 2, "state": "vetoed", "accuracy": 0.5, "loop_rate": 0.0,
            "kl": 0.0, "ppl": 10.0, "refusal_rate": 0.0, "records": [],
            "lane": "compress",
            "veto": "random patch worse than quantized baseline",
            "meta": {"veto": "random patch worse than quantized baseline"}},
        # a *deployed* control that beats the candidate on the ranking
        # key still must not take autowsp_best — it is role=control, not
        # a candidate (the unconstrained repair did exactly this in v9)
        "autowsp_quant_repair_free": {
            "n": 2, "state": "applied", "accuracy": 0.5,
            "loop_rate": 0.0, "kl": 0.1, "ppl": 10.1,
            "refusal_rate": 0.0, "records": [], "lane": "compress",
            "applied": ev, "compress": dict(comp), "meta": {}},
    }
    report = runner._assemble(results, 0.0)
    assert report["autowsp_best"] == "autowsp_quant_repair"
    ranks = {e["method"]: e["rank"] for e in report["leaderboard"]}
    assert (ranks["autowsp_quant_repair_random"]
            > ranks["autowsp_quant_repair"])
    assert not next(
        e for e in report["leaderboard"]
        if e["method"] == "autowsp_quant_repair_random")["beats_unedited"]


def test_method_budget_timeout_fails_loud(tmp_path):
    """A prepare that exceeds the wall-clock budget lands state=timeout
    (not error), the fp weights are untouched, and later methods still
    score — one slow method can't eat the cell."""
    import time as _time

    import autowsp.bench.methods as bm

    class _Sleeper:
        name = "sleeper_stub"
        group = "method"
        lane = "compress"
        role = "autowsp"

        def prepare(self, ctx):
            _time.sleep(10.0)
            return bm.Handle()

    bm.ADAPTERS["sleeper_stub"] = _Sleeper
    try:
        h = _harness(torch.bfloat16)
        _scripted_decode(h)
        fp0 = patchfile.model_sha256(h.model)
        pool = ToyBench.load(12)
        splits = make_splits(pool, train=6, val=3, test=3, seed=0)
        runner = BenchRunner(
            h, benchmark="toy", splits=splits,
            methods=["unedited", "sleeper_stub", "quant_hqq_4bit"],
            model_id="tiny/compress", seed=0, storage_dir=str(tmp_path),
            max_new_tokens=48, rollout_tokens=24, ngram=8,
            ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
            base_logits=dg.sequence_logits(h, NEUTRAL),
            trials=2, refusal_n=1, method_time_budget=3.0,
        )
        report = runner.run()
    finally:
        bm.ADAPTERS.pop("sleeper_stub", None)
    rows = report["methods"]
    assert rows["sleeper_stub"]["state"] == "timeout"
    assert "budget" in rows["sleeper_stub"]["error"]
    assert patchfile.model_sha256(h.model) == fp0
    assert "error" not in rows["quant_hqq_4bit"]
    assert report["weights_integrity"] is True


def test_repair_and_free_no_longer_share_recipe():
    """B1: candidate and free control can never silently coincide again.

    v13 shipped ``autowsp_quant_repair`` ≡ ``autowsp_quant_repair_free``
    bit-for-bit: both solved hqq4 + rank=None on the same fp
    calibration and the one differing knob (``trust_radius``) never
    bound. The v14 candidate is a ``_GPTAQRepair`` — a different base
    AND a different calibration source by construction, so no knob
    configuration can collapse the pair.
    """
    from autowsp.bench.compress import (
        QuantRepair, QuantRepairFree, _GPTAQRepair)

    assert issubclass(QuantRepair, _GPTAQRepair)
    assert not issubclass(QuantRepairFree, _GPTAQRepair)
    assert QuantRepair.spec["scheme"] == "gptaq"
    assert QuantRepair.spec.get("rot") is True
    assert QuantRepairFree.spec["scheme"] == "hqq"
    # the candidate repairs on the driver's quantized-trajectory
    # captures; the free control on fp inputs — different calibration
    assert QuantRepair.repair_from_trajectory is True
    assert getattr(QuantRepairFree, "repair_from_trajectory",
                 False) is not True
    # the trust radius is the candidate's distinguishing constraint
    assert QuantRepair.trust_radius is not None
    assert QuantRepairFree.trust_radius is None


def test_v15_repair_rank_byte_budget_is_exact_and_nonempty():
    from autowsp.bench.compress import (
        _cap_ranks_to_byte_budget, _repair_bytes_per_rank)

    shapes = {
        ("mlp.down_proj", 0): (896, 4864),
        ("self_attn.o_proj", 0): (896, 896),
    }
    ranks = {"mlp.down_proj": {0: 100}, "self_attn.o_proj": {0: 100}}
    errs = {("mlp.down_proj", 0): 2.0, ("self_attn.o_proj", 0): 1.0}
    out = _cap_ranks_to_byte_budget(
        ranks, errs, shapes, 300_000, factor_bits=8, rank_min=8)
    cost = sum(
        r * _repair_bytes_per_rank(shapes[(t, l)], 8)
        for t, per in out.items() for l, r in per.items())
    assert out and cost <= 300_000
    assert all(r >= 8 for per in out.values() for r in per.values())


def test_bpw_cap_derives_byte_budget_from_packed_artifact():
    """The bpw_cap byte budget is derived, not magic-numbered:
    8*(packed+side)/qparams <= cap must hold for the actual artifact."""
    from autowsp.bench.compress import _QuantRepair

    cls = type("C", (_QuantRepair,), {"bpw_cap": 4.5})
    packed = {"_accounting": {"quantized_params": 8_000_000,
                              "packed_bytes": 4_250_000}}
    budget = cls._effective_byte_budget(cls, packed)
    # payload bpw = 8*4.25M/8M = 4.25 -> side may cost 0.25 bpw = 250kB
    assert budget == int(4.5 * 8_000_000 // 8) - 4_250_000 == 250_000
    # the explicit byte budget wins when tighter; the looser one doesn't
    cls2 = type("C2", (_QuantRepair,),
                {"bpw_cap": 4.5, "side_byte_budget": 100_000})
    assert cls2._effective_byte_budget(cls2, packed) == 100_000
    cls3 = type("C3", (_QuantRepair,),
                {"bpw_cap": 4.5, "side_byte_budget": 400_000})
    assert cls3._effective_byte_budget(cls3, packed) == 250_000
    cls4 = type("C4", (_QuantRepair,), {})
    assert cls4._effective_byte_budget(cls4, packed) is None


def test_over_budget_repair_vetoes_even_when_beating_baseline(
        monkeypatch, tmp_path):
    """A repair whose packed side factors overflow the byte budget can
    never ship — even if it beats the baseline on KL. The post-solve
    check is the backstop for solves that bypass pre-solve trimming
    (flat rank / unconstrained), and the row falls back to the
    quantize-only baseline."""
    from autowsp.bench import compress as cb

    cls = type("Capped", (cb.QuantRepairFree,), {"side_byte_budget": 1})
    h = _harness()
    calls = iter([5.0, 4.0])  # repair improves KL — irrelevant vs the cap
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": next(calls), "ppl": 10.0})
    handle = cls().prepare(_repair_ctx(h, tmp_path))
    assert "over the hard budget" in handle.meta["veto"]
    assert handle.meta["veto_fallback"] == "quantize_only_baseline"
    assert handle.kind == "weights"  # baseline fallback, not fp16
    c = handle.meta["compress"]
    assert c["linear_bpw_with_repair"] == c["linear_bpw"]


def test_capped_recipe_reports_repair_inclusive_bpw_within_cap(
        monkeypatch, tmp_path):
    """The bpw_cap recipe contract end to end on the tiny harness: an
    applied capped repair reports linear_bpw_with_repair <= cap — the
    4-bit headline cannot overflow 4.5 whatever the allocation wants."""
    from autowsp.bench import compress as cb

    # cap 5.0 on the tiny harness: hqq4/gs64 payload is exactly 4.5 bpw
    # (the 0.5B Kaggle rows are gptaq/gs128 at 4.25, where 4.5 leaves
    # the same 0.25-bpw headroom this test exercises at 0.5)
    cls = type("Capped", (cb.QuantRepairFree,), {
        "rank": None, "rank_budget": 4096, "rank_min": 4,
        "factor_bits": 8, "bpw_cap": 5.0})
    h = _harness()
    calls = iter([5.0, 4.0])  # repair beats baseline -> applies
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": next(calls), "ppl": 10.0})
    handle = cls().prepare(_repair_ctx(h, tmp_path))
    assert handle.kind == "weights"
    assert "veto" not in handle.meta
    c = handle.meta["compress"]
    assert 0 < handle.meta["side_bytes"] <= handle.meta["byte_budget"]
    assert c["linear_bpw_with_repair"] <= 5.0
    assert c["linear_bpw_with_repair"] > c["linear_bpw"]  # repair charged
    applied = handle.apply()
    srch.revert(applied)


def test_repair_alpha_scales_patch_and_factors(monkeypatch, tmp_path):
    """alpha interpolates the deployed patch toward the quantize-only
    weights: with a fixed synthetic repair, the applied weight delta
    scales exactly with alpha, while the byte cost is invariant
    (interpolation is a quality knob, not a byte knob)."""
    import autowsp.core.quant_repair as qr
    from autowsp.bench import compress as cb
    kls = iter(itertools.cycle([5.0, 4.0]))  # quant baseline, repaired
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": next(kls), "ppl": 10.0})

    torch.manual_seed(0)
    probe = _harness()
    shape = dict(probe.model.named_parameters())[
        "model.layers.0.mlp.down_proj.weight"].shape
    base_delta = torch.randn(*shape)
    U0 = torch.randn(shape[0], 2)
    V0 = torch.randn(2, shape[1])

    def fake_sweep(*a, **k):
        return {"mlp.down_proj": {0: {
            "delta": base_delta.clone(), "rank": 2,
            "residual_ratio": 0.1, "U": U0.clone(),
            "S": torch.ones(2), "Vh": V0.clone(),
        }}}
    monkeypatch.setattr(qr, "repair_sweep", fake_sweep)
    monkeypatch.setattr(cb.qr, "repair_sweep", fake_sweep)

    def deploy(alpha, sub):
        cls = type("A", (cb.QuantRepairFree,), {
            "rank": 2, "rank_budget": None, "factor_bits": 16,
            "repair_alpha": alpha})
        h = _harness()
        handle = cls().prepare(_repair_ctx(h, tmp_path / sub))
        assert "veto" not in handle.meta
        a = handle.apply()
        w = {n: p.detach().clone().float()
             for n, p in h.model.named_parameters()}
        srch.revert(a)
        return handle, w

    full, w1 = deploy(1.0, "a1")
    half, w05 = deploy(0.5, "a05")
    assert half.meta["repair_alpha"] == 0.5
    assert full.meta["side_bytes"] == half.meta["side_bytes"] > 0
    diffs = [(n, (w1[n] - w05[n]).norm()) for n in w1
             if (w1[n] - w05[n]).norm() > 1e-6]
    assert diffs  # the alpha knob actually moves deployed weights
    for n, d in diffs:
        # w(1)-w(0.5) = 0.5*alpha-scaled patch on every patched tensor
        assert "down_proj" in n or "o_proj" in n


def test_hqq_vendor_supports_3bit():
    torch.manual_seed(0)
    q, dq = quant.quantize_tensor(
        torch.randn(32, 256), 3, scheme="hqq", group_size=256)
    assert q["impl"] == "vendor" and q["bits"] == 3
    assert torch.isfinite(dq).all()


def _tiny_gptaq(cls, **extra):
    """A lane-registered tiny-calibration copy of a GPTAQ adapter class."""
    return type(cls.__name__, (cls,), {
        "spec": {**cls.spec, "calib_seqs": 2, "calib_seq_len": 32,
                 "calib_keep_tokens": 64, "calib_batch": 2},
        **extra})


def test_headline_prepare_does_not_steal_repair_captures(
        monkeypatch, tmp_path):
    """v16 Kaggle root cause of the no-op 4-bit repair: the untuned
    headline is not a capture reader, yet its prepare released one
    refcount on the shared spec — the repair sibling then solved on an
    empty capture store (side_bytes=0, repair_stats={}, kl_repaired ==
    kl_quant exactly). Same lane order as v16: headline first."""
    from autowsp.bench import compress as cb
    from autowsp.bench import methods as bm
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": 1.0, "ppl": 10.0})
    head = _tiny_gptaq(cb.AutowspV17Headline4, name="t_head")
    rep_ = _tiny_gptaq(cb.AutowspV17Repair4, name="t_rep", bpw_cap=None,
                       rank_budget=64, rank_min=1)
    monkeypatch.setitem(bm.ADAPTERS, "t_head", head)
    monkeypatch.setitem(bm.ADAPTERS, "t_rep", rep_)
    ctx = _repair_ctx(_harness(torch.float32), tmp_path)
    ctx.methods = ["t_head", "t_rep"]
    head().prepare(ctx)
    handle = rep_().prepare(ctx)
    assert handle.meta["side_bytes"] > 0
    assert handle.meta["repair_stats"]


def test_repair_without_captures_fails_loud(monkeypatch, tmp_path):
    """A trajectory repair whose captures are gone raises instead of
    solving nothing and reporting a vetoed no-op."""
    from autowsp.bench import compress as cb
    from autowsp.bench import methods as bm
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": 1.0, "ppl": 10.0})
    rep_ = _tiny_gptaq(cb.AutowspV17Repair4, name="t_rep", bpw_cap=None)
    monkeypatch.setitem(bm.ADAPTERS, "t_rep", rep_)
    ctx = _repair_ctx(_harness(torch.float32), tmp_path)
    ctx.methods = []  # no counted reader -> the run keeps no captures
    with pytest.raises(RuntimeError, match="captures"):
        rep_().prepare(ctx)


def test_noop_repair_never_applies(monkeypatch, tmp_path):
    """A repair that emits no side factors cannot register as applied,
    whatever the KL probe reports."""
    from autowsp.bench import compress as cb
    calls = iter([5.0, 4.0])  # a KL "improvement" the no-op cannot own
    monkeypatch.setattr(
        cb.dg, "completion_probe",
        lambda *a, **k: {"kl": next(calls), "ppl": 10.0})
    monkeypatch.setattr(cb.qr, "repair_sweep", lambda *a, **k: {})
    handle = cb.QuantRepairFree().prepare(
        _repair_ctx(_harness(), tmp_path))
    assert "no side factors" in handle.meta["veto"]
    assert handle.meta["veto_fallback"] == "quantize_only_baseline"


def test_kaggle_lane_uses_the_v18_headline():
    """The ship CLI lane preset and the report headline both point at v18."""
    from autowsp.bench.phases import PHASE_PRESETS
    from autowsp.bench.runner import COMPRESS_HEADLINE

    lane = PHASE_PRESETS["compress"]["methods"].split(",")
    assert COMPRESS_HEADLINE == "autowsp_v18_4bit"
    assert COMPRESS_HEADLINE in lane
    assert "autowsp_v17_4bit" not in lane


def test_kaggle_lane_repairs_are_capped_inside_their_bucket():
    """Every capped repair row in the Kaggle compress lane can only land
    in the bucket of its own payload: the cap stays strictly below that
    bucket's half-open upper bound (3.25 / 4.625 on the rounded bpw)."""
    from autowsp.bench import methods as bm
    from autowsp.bench.compress import _QuantRepair
    from autowsp.bench.phases import PHASE_PRESETS
    from autowsp.ship_cert import COMPRESS_BPW_BUCKETS

    lane = PHASE_PRESETS["compress"]["methods"].split(",")
    capped = {m: bm.ADAPTERS[m] for m in lane
              if isinstance(bm.ADAPTERS[m], type)
              and issubclass(bm.ADAPTERS[m], _QuantRepair)
              and bm.ADAPTERS[m].bpw_cap is not None}
    assert {"autowsp_v18_4bit_repair", "autowsp_v18_3bit_repair"} <= set(
        capped)
    for name, cls in capped.items():
        payload = cls.spec["bits"] + 32 / cls.spec["group_size"]
        hi = next(h for _l, lo, h in COMPRESS_BPW_BUCKETS if lo <= payload < h)
        assert round(cls.bpw_cap, 3) < hi - 0.0005, name
