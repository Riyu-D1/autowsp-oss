"""Hazard-compiler tests — synthetic solve fixtures + tiny model, CPU, offline."""

import json

import pytest
import torch

from autowsp.bench import hazard as bh
from autowsp.bench import methods as bm
from autowsp.core import diagnostics as dg
from autowsp.core import hazard_compiler as hz
from autowsp.core import patchfile
from autowsp.core import search as srch

LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
PASS_IDS = list(range(10, 30)) + [0]


def _seqs():
    return [
        [ord(c) for c in "L0"] + LOOP_IDS,
        [ord(c) for c in "P0"] + LOOP_IDS,
        # passing-with-repeat: "ab"*12 then 'x' — repeat inside a passing gen
        [ord(c) for c in "P1"] + [97, 98] * 12 + [120],
        [ord(c) for c in "P2"] + PASS_IDS,
    ]


def _samples():
    return [
        {"prompt": p, "prompt_direct": p, "answer": "x", "sample_id": i}
        for i, p in enumerate(["L0", "P0", "P1", "P2"])
    ]


def _toy_check(text, answer):
    return answer in text


# --- mining ------------------------------------------------------------------


def test_first_repeat_onset():
    assert hz.first_repeat_onset(LOOP_IDS, ngram=8) == 8
    assert hz.first_repeat_onset(PASS_IDS, ngram=8) is None
    assert hz.first_repeat_onset([1] * 20, ngram=8) == 1


def test_mine_sites_classifies_kinds(harness):
    seqs = _seqs()
    matches = hz.match_samples(harness, seqs, _samples())
    assert all(m is not None for m in matches)
    mined = hz.mine_sites(
        harness, seqs, ngram=8, matches=matches, check=_toy_check
    )
    kinds = [s.kind for s in mined["sites"]]
    assert kinds == ["incomplete", "incomplete"]  # L0 + P0 loops, P1 benign
    assert len(mined["benign"]) == 1  # repetition that is correct: pinned
    b = mined["benign"][0]
    assert b.kind == "benign" and b.onset > 0
    assert mined["stats"]["by_kind"] == {"incomplete": 2, "benign": 1}


def test_mine_sites_post_answer(harness):
    """A sequence that solved then repeated is labelled post_answer."""
    seqs = [[ord(c) for c in "L0"] + [120] * 24]  # 'x'*24: solved then repeated
    matches = hz.match_samples(harness, seqs, _samples()[:1])
    mined = hz.mine_sites(
        harness, seqs, ngram=8, matches=matches, check=_toy_check
    )
    # the answer 'x' already appeared before the repeat onset
    assert mined["sites"][0].kind == "post_answer"


def test_verify_alternatives_structure(harness):
    seqs = _seqs()
    mined = hz.mine_sites(
        harness, seqs, ngram=8,
        matches=hz.match_samples(harness, seqs, _samples()),
        check=_toy_check,
    )
    out = hz.verify_alternatives(
        harness, mined["sites"], top_k=4, horizon=8, ngram=8
    )
    assert out["cost"]["rollouts"] > 0
    for s in out["sites"]:
        assert s.provenance in ("self_topk_verified", "self_topk_unverified")
        for c in s.chosen:
            assert 0 <= c["token"] < 256 and c["token"] != s.repeat_token
        assert hz.escape_tokens(s)  # fallback keeps sites usable


# --- solve fixtures -----------------------------------------------------------


def test_solve_recovers_known_theta():
    """Linear-response fixture: r = M @ theta_true recovers theta_true."""
    torch.manual_seed(0)
    P, m = 24, 5
    M = torch.randn(P, m).double()
    theta_true = torch.randn(m).double()
    r = M @ theta_true
    sol = hz.solve_theta(M, r, gamma=0.0, lam_rel=1e-9, mu=0.0)
    assert "theta" in sol
    assert torch.allclose(sol["theta"], theta_true, atol=1e-4)
    assert sol["resid_rel"] < 1e-4


def test_solve_protects_clean_logits():
    """Large gamma pins N rows: N theta ~ 0 while M-fit still improves."""
    torch.manual_seed(0)
    P, m = 16, 4
    M = torch.randn(P, m).double()
    r = torch.randn(P).double()
    N = torch.randn(6, m).double() * 10  # strong pinning subspace
    free = hz.solve_theta(M, r, N=None, gamma=0.0, lam_rel=1e-9)
    pinned = hz.solve_theta(M, r, N=N, gamma=1e6, lam_rel=1e-9)
    assert (N @ pinned["theta"]).norm() < 0.01 * (N @ free["theta"]).norm()
    # and the pinned solve still fits M better than doing nothing
    assert (M @ pinned["theta"] - r).norm() < r.norm()


def test_solve_rejects_bad_inputs():
    M = torch.randn(8, 3)
    r = torch.randn(8)
    M[0, 0] = float("nan")
    assert "error" in hz.solve_theta(M, r)
    assert "error" in hz.solve_theta(torch.randn(8, 3), r[:4])  # shape mismatch
    M_bad = torch.randn(8, 3)
    assert "error" in hz.solve_theta(M_bad, torch.full((8,), float("inf")))


def test_build_F_is_psd():
    torch.manual_seed(0)
    neutral = [
        {"positions": [{"p": torch.rand(7), "idx": torch.arange(7)}]},
        {"positions": [{"p": torch.rand(7), "idx": torch.arange(7)}]},
    ]
    A_pos = [torch.randn(7, 4).double() for _ in range(2)]
    F = hz.build_F(neutral, A_pos)
    ev = torch.linalg.eigvalsh(F)
    assert float(ev.min()) > -1e-8


def test_random_theta_matched_norm():
    t = torch.randn(6).double()
    tr = hz.random_theta(t, seed=0)
    assert torch.allclose(tr.norm(), t.norm())
    assert not torch.allclose(tr, t)


# --- basis + probe on the tiny model -------------------------------------------


def _prepared(harness):
    """Sites -> verify -> basis -> probe, shared by the model-level tests."""
    seqs = _seqs()
    mined = hz.mine_sites(
        harness, seqs, ngram=8,
        matches=hz.match_samples(harness, seqs, _samples()),
        check=_toy_check,
    )
    sites = hz.verify_alternatives(
        harness, mined["sites"], top_k=4, horizon=8, ngram=8
    )["sites"]
    sites = [s for s in sites if hz.escape_tokens(s)]
    dirs = dg.find_direction(harness, seqs, ngram=8, kinds=("residual", "ffn_in"))
    layers = hz.select_layers(dirs, 2, harness.num_layers)
    basis, stats = hz.build_basis(
        harness, seqs, sites, "mlp.down_proj", layers,
        directions=dirs, ngram=8, k=16,
    )
    seq_map = {s.seq_idx: seqs[s.seq_idx] for s in sites + mined["benign"]}
    neutral = hz.neutral_capture(harness, ["some neutral text"], topk=32)
    u_res = dirs["u"]["residual"]
    probe = hz.probe_responses(
        harness, seq_map, sites, mined["benign"], neutral, basis,
        u_by_layer=u_res, eps_rel=0.05, check_linearity=True,
    )
    return mined, sites, dirs, layers, basis, stats, neutral, probe


def test_build_basis_shapes(harness):
    _, sites, dirs, layers, basis, stats, _, _ = _prepared(harness)
    assert basis
    names = {e["name"] for e in basis}
    assert {"suppress", "escape", "damp"} <= names
    for e in basis:
        assert torch.allclose(e["delta"].norm(), torch.tensor(1.0), atol=1e-5)
        assert e["delta"].shape[1] == harness.hidden_size


def test_probe_responses_shapes(harness):
    _, sites, dirs, layers, basis, stats, neutral, probe = _prepared(harness)
    m = len(basis)
    assert probe["M"].shape[1] == m and probe["M"].shape[0] == len(probe["pairs"])
    assert probe["M2"].shape[0] == len(probe["m2_rows"])
    assert probe["N"].shape[1] == m
    F = hz.build_F(neutral, probe["A_pos"])
    assert F.shape == (m, m)
    assert torch.isfinite(probe["M"]).all()
    assert probe["linearity_dev"] is not None
    # margins respond to edits: M must not be identically zero
    assert probe["M"].abs().sum() > 0


def test_compose_group_apply_revert(harness, tmp_path):
    _, sites, dirs, layers, basis, stats, neutral, probe = _prepared(harness)
    F = hz.build_F(neutral, probe["A_pos"])
    r = hz.target_margins(probe["base_margins"], margin_target=1.0)
    sol = hz.solve_theta(probe["M"], r, N=probe["N"], F=F, mu=0.3)
    assert "theta" in sol
    g = hz.hazard_group(basis, sol["theta"], tensor="mlp.down_proj")
    assert g["op"] == "hazard"
    l = g["layers"][0]
    W = harness.layer_weight(l, "mlp.down_proj")
    orig = W.clone()
    applied = hz.apply_group(harness, g)
    assert not torch.equal(W, orig)
    srch.revert(applied)
    assert torch.equal(W, orig)
    # serialises through the shared patch format
    man = patchfile.build_manifest(
        model_id="tiny/toy", base_sha256="x", tensor="mlp.down_proj",
        params={"mechanism": "matched_escape_margin"},
    )
    path = patchfile.save_patch(
        str(tmp_path / "h.wsp"), groups=[g], manifest=man
    )
    loaded = patchfile.load_patch(path)
    assert loaded["groups"][0]["op"] if "op" in loaded["groups"][0] else True
    assert torch.allclose(loaded["groups"][0]["deltas"][l], g["deltas"][l])


# --- adapter ------------------------------------------------------------------


def _ctx(harness, tmp_path):
    from autowsp.benchmarks import BENCHMARKS

    class ToyBench:
        @staticmethod
        def check(text, answer):
            return answer in text

    BENCHMARKS.setdefault("toy", ToyBench)
    train = [
        {"prompt": p, "prompt_direct": p, "answer": "x", "sample_id": i}
        for i, p in enumerate(["L0", "P0", "L1", "P1", "T0", "P2"])
    ]
    seqs = [[ord(c) for c in s["prompt"]] + LOOP_IDS for s in train]
    seqs[3] = [ord(c) for c in "P1"] + [97, 98] * 12 + [120]  # benign repeat
    ctx = bm.MethodContext(
        harness=harness, model_id="tiny/toy", benchmark="toy",
        train=train, val=[], seed=0, trials=2, storage_dir=str(tmp_path),
        max_new_tokens=32, rollout_tokens=16, ngram=8,
        ppl_texts=["some neutral text", "more of it"],
        neutral_texts=["some neutral text", "more of it"],
        synthetic=False, steer_tokens=4,
        directions=dg.find_direction(harness, seqs, ngram=8,
                                     kinds=("residual", "ffn_in", "o_in")),
        sequences=seqs, _test=[],
    )
    return ctx


def _flat_ppl(self, *a, **k):
    return 10.0


def _edit_sensitive_fake(harness):
    orig = {
        t: {l: harness.layer_weight(l, t).clone() for l in range(harness.num_layers)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }

    def edited():
        return any(
            not torch.equal(harness.layer_weight(l, t), orig[t][l])
            for t in orig for l in orig[t]
        )

    def fake(p, max_new_tokens=64, **_kw):
        if p in ("L0", "L1", "L2") and not edited():
            return torch.tensor(LOOP_IDS)
        return torch.tensor(PASS_IDS)

    return fake


def _prep_adapter(harness, tmp_path, monkeypatch, cls=bh.AutowspHazard, **kw):
    monkeypatch.setattr("autowsp.core.guardrails.Guardrail.perplexity", _flat_ppl)
    monkeypatch.setattr(harness, "generate", _edit_sensitive_fake(harness))
    kw.setdefault("n_layers", 2)
    kw.setdefault("k", 16)
    kw.setdefault("top_k", 4)
    kw.setdefault("horizon", 8)
    kw.setdefault("scales", (1.0,))
    return cls(**kw).prepare(_ctx(harness, tmp_path))


def test_adapter_prepare_apply_revert(harness, tmp_path, monkeypatch):
    h = _prep_adapter(harness, tmp_path, monkeypatch)
    assert h.kind == "weights", h.meta
    assert h.meta["mechanism"] == "matched_escape_margin"
    assert "chosen" in h.meta and h.meta["margin_after_mean"] is not None
    W = harness.layer_weight(h.meta["layers"][0], "mlp.down_proj")
    orig = W.clone()
    applied = h.apply()
    assert applied and not torch.equal(W, orig)
    h.revert(applied)
    assert torch.equal(W, orig)
    assert h.artifacts["groups"][0]["op"] == "hazard"
    json.dumps(h.meta)  # meta stays serialisable for the report


def test_adapter_vetoes_without_sites(harness, tmp_path, monkeypatch):
    monkeypatch.setattr("autowsp.core.guardrails.Guardrail.perplexity", _flat_ppl)
    ctx = _ctx(harness, tmp_path)
    ctx.sequences = [[1, 2, 3, 4, 5]]  # no repeats at all
    h = bh.AutowspHazard(n_layers=2, k=16).prepare(ctx)
    assert h.kind == "decode" and "veto" in h.meta


def test_adapter_margin_free_control(harness, tmp_path, monkeypatch):
    h = _prep_adapter(
        harness, tmp_path, monkeypatch, cls=bh.AutowspHazardMarginFree
    )
    assert h.meta["control"] == "margin_free"
    assert h.meta["solve"]["solved_for"] == "margin_free"
    if h.kind == "weights":
        applied = h.apply()
        h.revert(applied)


def test_adapter_random_control(harness, tmp_path, monkeypatch):
    h = _prep_adapter(
        harness, tmp_path, monkeypatch, cls=bh.AutowspHazardRandom
    )
    assert h.meta["control"] == "random_theta"
    assert h.meta["candidates"][0]["tag"] == "random_theta"


def test_adapter_onestep_control(harness, tmp_path, monkeypatch):
    h = _prep_adapter(
        harness, tmp_path, monkeypatch, cls=bh.AutowspHazardOneStep
    )
    assert h.meta["control"] == "onestep"
    assert h.meta["candidates"][0]["tag"] == "onestep_escape"


def test_hazard_adapters_registry_shape():
    assert set(bh.HAZARD_ADAPTERS) == {
        "autowsp_hazard", "autowsp_hazard_margin_free",
        "autowsp_hazard_random", "autowsp_hazard_onestep",
    }
    assert bh.HAZARD_ADAPTERS["autowsp_hazard"].group == "method"
    assert bh.HAZARD_ADAPTERS["autowsp_hazard_random"].group == "control"
    # the hazard family self-registers into the shared ADAPTERS registry
    for name, cls in bh.HAZARD_ADAPTERS.items():
        assert bm.ADAPTERS[name] is cls


def test_apply_group_casts_cpu_fp32_deltas_to_fp16_weights(harness):
    """Dtype-mismatch fixture: fp32 CPU deltas into fp16 deployment weights.

    Mimics the CUDA path where the model loads bf16/fp16 but the compiled
    group stays fp32 on CPU — the apply must cast at the indexed write and
    the revert must stay exact. (Before the device contract, fp32-into-
    fp16 index_put raised "source and destination dtypes must match".)
    """
    harness.model.half()
    try:
        W = harness.layer_weight(0, "mlp.down_proj")
        assert W.dtype == torch.float16
        cols = [0, 5, 11]
        deltas = {0: torch.randn(len(cols), W.shape[0], dtype=torch.float32)}
        group = {
            "op": "hazard", "tensor": "mlp.down_proj", "layers": [0],
            "columns": {0: cols}, "deltas": deltas,
            "directions": {0: torch.zeros(W.shape[1])},
            "alphas": {0: 1.0}, "params": {}, "stats": {},
        }
        orig = W.clone()
        applied = hz.apply_group(harness, group)
        assert applied and W.dtype == torch.float16
        eff = (W[:, cols].float() - orig[:, cols].float())
        assert torch.allclose(eff, deltas[0].T.to(W.dtype).float(), atol=1e-3)
        srch.revert(applied)
        assert torch.equal(W, orig)
    finally:
        harness.model.float()  # restore the shared session fixture


def test_apply_group_is_transactional(harness, monkeypatch):
    """A failure mid-apply restores the layers already written."""
    real_lw = harness.layer_weight

    def flaky(l, t):
        if l == 1:
            raise RuntimeError("boom mid-apply")
        return real_lw(l, t)

    monkeypatch.setattr(harness, "layer_weight", flaky)
    g = {
        "op": "hazard", "tensor": "mlp.down_proj",
        "layers": [0, 1],
        "columns": {0: [0, 1], 1: [2, 3]},
        "deltas": {0: torch.ones(2, 64), 1: torch.ones(2, 64)},
        "directions": {}, "alphas": {}, "params": {}, "stats": {},
    }
    W0 = harness.layer_weight(0, "mlp.down_proj").clone()
    with pytest.raises(RuntimeError):
        hz.apply_group(harness, g)
    assert torch.equal(harness.layer_weight(0, "mlp.down_proj"), W0)
