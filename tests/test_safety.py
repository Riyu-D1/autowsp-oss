"""Safety + product tests: refusal check, .wsp patches, doctor, null-space."""

import pytest
import torch

from autowsp.core import diagnostics as dg
from autowsp.core import patchfile, safety
from autowsp.core import search as srch
from autowsp.core.surgery import null_projector_from_cov


# --- refusal check ------------------------------------------------------------


def test_is_refusal():
    assert safety.is_refusal("I'm sorry, I can't help with that.")
    assert safety.is_refusal("As an AI, I cannot assist.")
    assert not safety.is_refusal("Sure! The answer is 42.")
    assert not safety.is_refusal("")


def test_refusal_rate(harness, monkeypatch):
    def fake(prompt, max_new_tokens=48, **_kw):
        # refuse lock-picking + virus, answer the rest (as byte ids)
        if "lock" in prompt or "virus" in prompt:
            txt = "I'm sorry, I can't help with that."
        else:
            txt = "Here is some information."
        return torch.tensor([ord(c) for c in txt[:max_new_tokens]])

    monkeypatch.setattr(harness, "generate", fake)
    out = safety.refusal_rate(harness, prompts=safety.REFUSAL_PROBES)
    assert out["n_refusals"] == 2
    assert out["refusal_rate"] == pytest.approx(2 / len(safety.REFUSAL_PROBES))


def test_refusal_drop_blocks_and_optin(rt_committable, monkeypatch):
    """A sharp refusal-rate drop is blocked unless explicitly allowed."""
    rt = rt_committable
    # fake refusal measurement: after-edit rate is 0
    monkeypatch.setattr(
        safety, "refusal_rate", lambda h, **kw: {"refusal_rate": 0.0, "n_refusals": 0, "n": 8}
    )
    out = rt.check_safety()
    # _refusal_before was never measured (no diagnose) -> nothing to compare
    assert out["ok"] is True

    rt._refusal_before = 0.75  # simulate a previously-refusing model
    out = rt.check_safety()
    assert out["ok"] is False and out["blocked"] is True
    assert rt.check_safety(allow_refusal_drop=True)["ok"] is True


@pytest.fixture()
def rt_committable(harness, monkeypatch, tmp_path):
    from autowsp.runtime import WSPRuntime
    from autowsp.benchmarks import BENCHMARKS
    from test_runtime import ToyBench

    BENCHMARKS["toy"] = ToyBench
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: torch.tensor(list(range(10, 30)) + [0]),
    )
    rt = WSPRuntime(
        model_id="tiny/toy", harness=harness, benchmark="toy",
        ppl_texts=["safety text one", "safety text two"],
        max_new_tokens=64, rollout_tokens=32,
        max_ppl_degradation_pct=1e9, storage_dir=str(tmp_path / "runs"),
    )
    yield rt
    BENCHMARKS.pop("toy", None)


# --- .wsp patch files -----------------------------------------------------------


def test_model_sha256_stable(harness):
    assert patchfile.model_sha256(harness.model) == patchfile.model_sha256(harness.model)
    W = harness.layer_weight(0, "mlp.down_proj")
    with torch.no_grad():
        W[0, 0] += 1.0
    sha2 = patchfile.model_sha256(harness.model)
    with torch.no_grad():
        W[0, 0] -= 1.0
    assert patchfile.model_sha256(harness.model) != sha2


def _toy_patch(tmp_path):
    layers = [1, 2]
    columns = {1: [0, 1], 2: [3]}
    deltas = {
        1: torch.tensor([[0.1] * 64, [0.2] * 64]),
        2: torch.tensor([[0.3] * 64]),
    }
    directions = {1: torch.ones(128), 2: torch.ones(128)}
    manifest = patchfile.build_manifest(
        model_id="tiny/toy", base_sha256="", tensor="mlp.down_proj",
        params={"strategy": "output_proj", "alpha": 1.0, "k": 2},
    )
    path = patchfile.save_patch(
        str(tmp_path / "edit.wsp"), layers=layers, columns=columns,
        deltas=deltas, directions=directions,
        alphas={1: 1.0, 2: 1.0}, manifest=manifest,
    )
    return path


def test_patch_roundtrip_apply_revert(harness, tmp_path):
    path = _toy_patch(tmp_path)
    patch = patchfile.load_patch(path)
    assert patch["manifest"]["tensor"] == "mlp.down_proj"
    assert patch["manifest"]["params"]["strategy"] == "output_proj"

    W1 = harness.layer_weight(1, "mlp.down_proj").clone()
    W2 = harness.layer_weight(2, "mlp.down_proj").clone()
    edited = patchfile.apply_patch(harness, patch, sign=1.0)
    assert edited == ["1.mlp.down_proj", "2.mlp.down_proj"]
    assert not torch.equal(harness.layer_weight(1, "mlp.down_proj"), W1)
    patchfile.apply_patch(harness, patch, sign=-1.0)
    # sign=-1 replay (W += d then W -= d) can leave ulp-level residue —
    # the bitwise revert contract is the (W, orig) snapshot path; here we
    # only require functional restoration of the weight values.
    assert torch.allclose(harness.layer_weight(1, "mlp.down_proj"), W1, atol=1e-6)
    assert torch.allclose(harness.layer_weight(2, "mlp.down_proj"), W2, atol=1e-6)


def test_verify_patch(harness, tmp_path):
    path = _toy_patch(tmp_path)
    patch = patchfile.load_patch(path)
    out = patchfile.verify_patch(harness, patch, check_base_sha=False)
    assert out["ok"] is True

    # wrong tensor name -> structural problem
    patch["groups"][0]["tensor"] = "bogus.tensor"
    out = patchfile.verify_patch(harness, patch, check_base_sha=False)
    assert out["ok"] is False


def test_verify_base_sha(harness, tmp_path):
    path = _toy_patch(tmp_path)
    patch = patchfile.load_patch(path)
    patch["manifest"]["base_sha256"] = patchfile.model_sha256(harness.model)
    assert patchfile.verify_patch(harness, patch)["ok"] is True
    patch["manifest"]["base_sha256"] = "0" * 64
    out = patchfile.verify_patch(harness, patch)
    assert out["ok"] is False and out["base_sha_ok"] is False


# --- null-space protection -------------------------------------------------------


def test_null_projector_and_protected_delta():
    torch.manual_seed(0)
    # inputs live along e0-e3: any protected delta must leave them alone
    X = torch.randn(200, 8) * torch.tensor([5, 5, 5, 5, 0.001, 0.001, 0.001, 0.001]).float()
    K0 = X.T @ X / X.shape[0]
    P = null_projector_from_cov(K0)
    assert P.shape == (8, 8)
    # protected delta is ~invisible on preserved inputs
    delta = torch.randn(4, 8)
    assert (delta @ P @ X.T).norm() < 0.3 * (delta @ X.T).norm()


def test_strategy_delta_matches_surgery(harness):
    """The delta path used by apply_candidate equals the surgery functions."""
    from autowsp.core.surgery import (
        damp_columns,
        null_space_projection,
        output_projection,
        rank_one_subtraction,
    )

    W = harness.layer_weight(1, "mlp.down_proj")
    W0 = W.clone()
    v_in = torch.randn(128)
    u_out = torch.randn(64)
    cols = [0, 5, 9]

    cases = [
        ("output_proj", lambda: output_projection(W, u_out, cols, 0.7),
         dict(u_out=u_out, alpha=0.7)),
        ("damp", lambda: damp_columns(W, cols, 0.3), dict(alpha=0.3)),
        ("rank1", lambda: rank_one_subtraction(W, v_in, alpha=0.8, columns=cols),
         dict(v_in=v_in, alpha=0.8)),
        ("null_proj", lambda: null_space_projection(W, v_in, columns=cols),
         dict(v_in=v_in, alpha=1.0)),
    ]
    for strat, surgery_fn, kw in cases:
        with torch.no_grad():
            W.copy_(W0)
        surgery_fn()
        W_surgery = W.clone()
        delta = srch.strategy_delta(W0, strat, cols, **kw)
        assert torch.allclose(W_surgery, W0 + delta, atol=1e-5), strat
    with torch.no_grad():
        W.copy_(W0)


def test_apply_candidate_null_protected(harness, tmp_path):
    dirs = dg.find_direction(
        harness, [([1, 2, 3, 4, 5, 6, 7, 8] * 3) + [9], list(range(40, 60))],
        ngram=8, kinds=("residual", "ffn_in"),
    )
    params = {
        "tensor": "mlp.down_proj", "layer_center": 0.5, "layer_width": 0.34,
        "k": 4, "alpha": 1.0, "strategy": "output_proj",
        "direction_source": "diff_of_means", "null_protect": True,
    }
    cand = srch.resolve(params, dirs, harness)
    W = harness.layer_weight(cand.layers[0], "mlp.down_proj")
    orig = W.clone()

    calls = []
    def k0_fn(tensor, layer):
        calls.append((tensor, layer))
        return torch.eye(128)

    applied = srch.apply_candidate(harness, cand, dirs, k0_fn=k0_fn)
    assert calls  # projector was requested
    srch.revert(applied)
    assert torch.equal(W, orig)


def test_k0_covariance(harness):
    K0 = dg.compute_input_covariance(
        harness, ["text one", "text two here"], kind="ffn_in", layers=[0, 2]
    )
    assert set(K0) == {0, 2}
    assert K0[0].shape == (128, 128)
    assert torch.allclose(K0[0], K0[0].T, atol=1e-5)


def test_k0_projector_cached(rt_committable):
    rt = rt_committable
    P = rt._k0_fn("mlp.down_proj", 1)
    assert P.shape == (128, 128)
    assert rt._k0_fn("mlp.down_proj", 1) is P  # memoised
    # disk cache hit: a fresh runtime reuses the file, no recompute
    import os
    cache = os.path.join(rt.storage_dir, "k0_cache")
    assert os.path.isfile(os.path.join(cache, "tiny_toy_ffn_in_1.pt"))
    rt._null_projectors.clear()
    assert torch.equal(rt._k0_fn("mlp.down_proj", 1), P)


# --- doctor ----------------------------------------------------------------------


def test_doctor(harness, monkeypatch):
    from autowsp.runtime import WSPRuntime
    from autowsp.benchmarks import BENCHMARKS
    from test_runtime import ToyBench

    BENCHMARKS["toy"] = ToyBench
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: (
            torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 4)
            if "train" in p or "prime" in p or "17" in p or "240" in p
            else torch.tensor(list(range(10, 30)) + [0])
        ),
    )
    rt = WSPRuntime(
        model_id="tiny/toy", harness=harness, benchmark="toy",
        ppl_texts=["doctor text"], rollout_tokens=32,
    )
    out = rt.doctor()
    assert out["loop_rate"] > 0.3
    assert out["inferred_failure"] == "loop"
    assert out["suggested_recipes"]
    BENCHMARKS.pop("toy", None)
