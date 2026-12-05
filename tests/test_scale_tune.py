import torch

from autowsp.core import quant
from autowsp.core.scale_tune import tune_affine_scales, tune_packed_entry


def test_scale_tune_reduces_weighted_error():
    torch.manual_seed(0)
    rows, d, gs = 6, 32, 8
    W = torch.randn(rows, d)
    X = torch.randn(d, 80)
    q = quant.affine_quantize(W, 2, gs)
    H = X @ X.T / X.shape[1]
    res = tune_affine_scales(
        q["codes"], q["scales"], q["zeros"], H, W, bits=2, group_size=gs)

    def err(scales, zeros):
        qq = dict(q, scales=scales, zeros=zeros)
        dq = quant.affine_dequantize(qq, torch.float32)
        return float(((W - dq) @ X).norm() ** 2)

    assert err(res["scales"], res["zeros"]) < err(q["scales"], q["zeros"])
    assert res["weighted_error_ratio"] < 1.0
    assert res["n_changed"] > 0


def test_tune_packed_entry_rotation_roundtrip():
    torch.manual_seed(1)
    W = torch.randn(5, 16)
    X = torch.randn(16, 40)
    q = quant.affine_quantize(W, 4, 8)
    q["scheme"] = "gptq"
    q["rot"] = True
    q["rot_seed"] = 0
    out, stats = tune_packed_entry(q, W, X)
    assert out["scale_tuned"] is True
    assert out["codes"].shape == q["codes"].shape
    assert stats["weighted_error_after"] <= stats["weighted_error_before"] + 1e-8


def test_tune_packed_entry_rejects_permuted_dynamic_groups():
    q = {"scheme": "gptq", "perm": torch.arange(4), "d_in": 4,
         "codes": torch.zeros(2, 4), "scales": torch.ones(2, 1),
         "zeros": torch.zeros(2, 1), "bits": 4, "group_size": 4}
    try:
        tune_packed_entry(q, torch.randn(2, 4), torch.randn(4, 8))
    except ValueError as e:
        assert "static groups" in str(e)
    else:
        raise AssertionError("permuted packed entry was not rejected")


def test_block_hadamard_rotation_is_orthogonal_rectangular_width():
    R = quant.rotation_matrix(24, seed=3, kind="hadamard")
    assert R.shape == (24, 24)
    assert torch.allclose(R.T @ R, torch.eye(24), atol=2e-5)
    R2 = quant.rotation_matrix(24, seed=3, kind="hadamard")
    assert torch.equal(R, R2)
    assert float(R.abs().max()) < 0.5  # no dense-QR-like near-unit rows
