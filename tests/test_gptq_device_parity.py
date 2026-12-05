"""GPTQ/GPTAQ device-parity + packed-artifact regressions (v13).

v12 Kaggle (T4, bf16 deploy, fp32-calib spec) scored the non-rotated
GPTQ/GPTAQ 4-bit rows at KL ~= 0.90 while the rotated variant of the
same spec measured 0.08 through the identical packed-replay path — a
suspicion that the device-side factorisation produced a bad packed
artifact. These tests pin the contract:

* ``obc_quantize`` must produce the same packed quantization on every
  available device for a fixed (W, H, dXXT) — the inverse-square-root
  factor is host-side fp64 so the only device-dependent math is the
  deterministic fp32 block loop.
* the Kaggle spec path end-to-end (bf16 model, ``calib_dtype=fp32``
  shadow, packed replay) must yield a sane KL — the deployed artifact
  cannot diverge wildly from the fp teacher.
* driver fake-quant and ``apply_packed`` replay must agree — preflight
  and apply measure the same weights.
"""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from autowsp.core import diagnostics as dg
from autowsp.core import gptq as gq
from autowsp.core import quant
from autowsp.core import search as srch
from autowsp.core.harness import ModelHarness

from tests.conftest import CharTokenizer
from tests.test_bench_dtypes import NEUTRAL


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


def _ill_conditioned_gram(d_in, n=1024, device="cpu"):
    """A Gram with heavy outlier channels — the regime the fp64 host
    factorisation exists for (CUDA potrf has a documented silent-garbage
    mode on exactly these inputs)."""
    g = torch.Generator().manual_seed(0)
    X = torch.randn(n, d_in, generator=g)
    # a few outlier input dims (activations), one near-dead dim
    X[:, 0] *= 1e3
    X[:, 1] *= 1e2
    X[:, 2] = 0.0
    Xf = X + 0.01 * torch.randn(n, d_in, generator=g)
    H, D, n_tok = gq._gram_stats([X], [Xf], torch.device(device))
    return X, Xf, H, D


def test_invsqrt_factor_recovers_inverse():
    """UᵀU must approximate (H+τI)⁻¹ — on the ill-conditioned Gram a
    bad/silent factorisation fails this check by orders of magnitude."""
    _X, _Xf, H, _D = _ill_conditioned_gram(96)
    damp = 0.01 * torch.diagonal(H).mean()
    H_d = H.clone()
    idx = torch.arange(H.shape[0])
    H_d[idx, idx] += damp
    U = gq._invsqrt_factor(H_d, float(damp), torch.device("cpu"),
                           torch.float32)
    recon = U.T @ U
    inv = torch.linalg.inv(H_d.to(torch.float64)).to(torch.float32)
    rel = (recon - inv).norm() / inv.norm().clamp_min(1e-9)
    assert float(rel) < 1e-2


@pytest.mark.parametrize("asymmetric", [False, True])
def test_obc_quantize_matches_across_devices(asymmetric):
    """The packed artifact must not depend on which device ran the
    blocked loop: same inputs -> matching codes on cpu and cuda (when
    available), and always a sane relative error — never the 0.9-KL
    class of garbage."""
    d_in, d_out = 96, 48
    torch.manual_seed(0)
    _X, _Xf, H, D = _ill_conditioned_gram(d_in)
    W = torch.randn(d_out, d_in)
    dxxt = D if asymmetric else None

    def run(dev):
        Hd = H.to(dev)
        Dd = dxxt.to(dev) if dxxt is not None else None
        q, dq = gq.obc_quantize(
            W.to(dev), Hd, Dd, bits=4, group_size=32,
            actorder=True, static_groups=True, mse=True)
        assert torch.isfinite(dq).all()
        rel = float((dq.float().cpu() - W).norm() / W.norm())
        # a correct 4-bit OBC quantization loses <20% of the weight norm
        assert rel < 0.2, f"{dev}: rel quant error {rel:.3f}"
        return q["codes"].cpu(), dq.float().cpu()

    codes_cpu, dq_cpu = run("cpu")
    if torch.cuda.is_available():
        codes_gpu, dq_gpu = run("cuda")
        # identical inputs must round identically, save for borderline
        # codes at the rounding threshold — allow a small flip rate only
        flips = (codes_gpu != codes_cpu).float().mean()
        assert float(flips) < 0.02, f"cuda/cpu code flips {flips}"
        rel = float((dq_gpu - dq_cpu).norm() / dq_cpu.norm().clamp_min(1e-9))
        assert rel < 0.05


def _kaggle_spec(tensors=None):
    return {
        "scheme": "gptaq", "bits": 4, "group_size": 32,
        "alpha": 0.25, "percdamp": 0.01, "seed": 0,
        "actorder": True, "static_groups": True, "mse": True,
        "norm": 2.4, "grid": 100, "maxshrink": 0.8,
        "calib_dtype": "fp32", "calib_batch": 8,
        "tensors": tensors,
    }


def test_kaggle_spec_fp32_calib_tiny_kl():
    """The exact v12 deployment path on a bf16 model: fp32-calib driver
    pass -> packed codes -> replay onto bf16 weights. The deployed KL
    must stay sane (the 0.9 class of artifact garbage cannot hide in the
    packed dict) and preflight vs replay must agree."""
    h = _harness()
    base_logits = dg.sequence_logits(h, NEUTRAL)
    spec = _kaggle_spec()
    rows = [torch.randint(0, 256, (96,), generator=torch.Generator()
                          .manual_seed(i)) for i in range(6)]
    applied, packed, _cap = gq.gptaq_quantize_model(
        h, dict(spec, calib_prompts=rows))
    kl_driver = dg.kl_to_base(h, NEUTRAL, base_logits)
    srch.revert(applied)
    applied2 = gq.apply_packed(h, packed)
    kl_replay = dg.kl_to_base(h, NEUTRAL, base_logits)
    srch.revert(applied2)
    # tiny-model sanity bound — well below the 0.9 collapse signature
    assert kl_driver < 1.0
    assert kl_replay == pytest.approx(kl_driver, abs=0.05)


def test_driver_packed_roundtrip_exact():
    """The packed dict must dequantize back to the weights the driver
    wrote — a perm/rot/static-groups indexing bug shows up here."""
    h = _harness()
    spec = _kaggle_spec()
    rows = [torch.randint(0, 256, (96,), generator=torch.Generator()
                          .manual_seed(i)) for i in range(6)]
    applied, packed, _cap = gq.gptaq_quantize_model(
        h, dict(spec, calib_prompts=rows))
    live = {}
    for name in packed:
        if name.startswith("_"):
            continue
        l, t = name.split(".", 1)
        live[name] = h.layer_weight(int(l), t).detach().clone().float()
    srch.revert(applied)
    for name, W in live.items():
        q = quant.packed_to(packed[name], "cpu")
        dq = quant.dequantize_packed(q, torch.float32)
        rel = float((dq - W).norm() / W.norm().clamp_min(1e-9))
        # bf16 deployment: replay must match the fake-quant write to
        # ~half-ulp of bf16 — not the orders-of-magnitude gap a wrong
        # perm/group index produces
        assert rel < 0.01, f"{name}: packed replay diverged rel={rel:.4f}"


@pytest.mark.parametrize("scheme", ["gptq", "gptaq"])
def test_taped_driver_matches_prefix_recompute(monkeypatch, scheme):
    """v18: the O(L) taped trajectory is an exact replay of the O(L²)
    prefix recompute — identical packed codes/scales and captures, on
    mixed-length (padded) calibration rows."""
    prompts = [torch.randint(0, 256, (n,)) for n in (40, 33, 40, 21)]
    spec = {"scheme": scheme, "bits": 3, "group_size": 32,
            "calib_prompts": prompts, "calib_batch": 3, "mse": True,
            "actorder": True, "static_groups": True, "rot": True,
            "rot_kind": "hadamard", "calib_dtype": "fp32"}

    def run():
        h = _harness(torch.bfloat16)
        _applied, packed, caps = gq.gptaq_quantize_model(h, dict(spec))
        return packed, caps

    calls = []
    fwd = gq._TapeReplay.forward
    monkeypatch.setattr(gq._TapeReplay, "forward",
                        lambda self, *a, **k: calls.append(1) or fwd(
                            self, *a, **k))
    taped, caps_t = run()
    assert calls  # the taped run replayed instead of recomputing
    monkeypatch.setattr(gq, "LayerTape", lambda: None)
    legacy, caps_l = run()
    names = [n for n in legacy if not n.startswith("_")]
    assert names and sorted(names) == sorted(
        n for n in taped if not n.startswith("_"))
    for n in names:
        for k in ("codes", "scales", "zeros"):
            assert torch.equal(taped[n][k], legacy[n][k]), (n, k)
    for pos, d in caps_l.items():
        for l, X in d.items():
            assert torch.equal(caps_t[pos][l], X), (pos, l)


def test_prerotated_grams_match_inner_rotation():
    """v18: the driver rotates each shared position's Grams once; the
    member solve must equal rotating them inside ``obc_quantize``."""
    X, Xf, H, D = _ill_conditioned_gram(64)
    W = torch.randn(48, 64, generator=torch.Generator().manual_seed(1))
    kw = dict(bits=3, group_size=32, actorder=True, static_groups=True,
              mse=True, rot_seed=0, rot_kind="hadamard")
    q_in, dq_in = gq.obc_quantize(W, H, D, **kw)
    R = quant.rotation_matrix(64, seed=0, kind="hadamard")
    Hr, Dr = gq._rotate_grams(H, D, R, torch.device("cpu"), torch.float32)
    q_pre, dq_pre = gq.obc_quantize(W, Hr, Dr, grams_rotated=True, **kw)
    for k in ("codes", "scales", "zeros"):
        assert torch.equal(q_in[k], q_pre[k]), k
    assert torch.equal(dq_in, dq_pre)
