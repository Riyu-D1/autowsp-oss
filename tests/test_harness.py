"""Harness tests on a tiny randomly-initialised model (CPU, offline)."""

import torch


def test_capture_all_hook_kinds(harness):
    ids = harness.encode("hello world")
    cap = harness.capture(ids)

    for layer in range(harness.num_layers):
        for kind in ("residual", "attn_out", "o_in", "down_proj"):
            key = f"{layer}.{kind}"
            assert key in cap, key
            assert cap[key].shape == (1, ids.shape[1], 64)
        gate = cap[f"{layer}.gate_proj"]
        assert gate.shape == (1, ids.shape[1], 128)
        ffn_in = cap[f"{layer}.ffn_in"]  # down_proj *input*, d_ff wide
        assert ffn_in.shape == (1, ids.shape[1], 128)


def test_capture_layer_range(harness):
    ids = harness.encode("ab")
    cap = harness.capture(ids, layer_range=range(1, 2))
    assert set(cap) == {
        f"1.{k}"
        for k in ("residual", "attn_out", "o_in", "gate_proj", "ffn_in", "down_proj")
    }


def test_layer_weight_lookup(harness):
    W = harness.layer_weight(0, "mlp.down_proj")
    assert W.shape == (64, 128)
    W2 = harness.layer_weight(2, "self_attn.q_proj")
    assert W2.ndim == 2


def test_generate_returns_new_ids(harness):
    new = harness.generate("abc", max_new_tokens=8)
    assert new.ndim == 1
    assert 0 < new.numel() <= 8


def test_generate_batch_falls_back_on_cpu(harness, monkeypatch):
    """On CPU generate_batch must call self.generate per prompt — identical
    behaviour (and monkeypatched generators keep working)."""
    seen = []

    def spy(p, max_new_tokens=8, **kw):
        seen.append(p)
        return torch.tensor([1, 2])

    monkeypatch.setattr(harness, "generate", spy)
    out = harness.generate_batch(["a", "bb", "ccc"], max_new_tokens=4)
    assert seen == ["a", "bb", "ccc"]
    assert [t.tolist() for t in out] == [[1, 2]] * 3


def test_pick_device_and_dtype():
    from autowsp.core.harness import pick_device, pick_dtype

    assert pick_device() in ("cuda", "mps", "cpu")
    assert pick_dtype("cpu") == torch.float32
    assert pick_dtype("mps") == torch.float32
    assert pick_dtype("cuda") in (torch.float16, torch.bfloat16)


def test_unembedding_shape(harness):
    assert harness.unembedding.shape == (256, 64)
