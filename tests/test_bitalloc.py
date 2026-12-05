import torch

from autowsp.core.bitalloc import greedy_bit_allocation, error_masses


def test_greedy_allocation_respects_budget_and_rewards_sensitivity():
    masses = {
        "sensitive": {2: 100.0, 3: 20.0, 4: 5.0},
        "flat": {2: 10.0, 3: 9.5, 4: 9.0},
    }
    sizes = {"sensitive": 100, "flat": 100}
    out = greedy_bit_allocation(
        masses, sizes, 3.0, min_bits=2, allowed=(2, 3, 4))
    assert out["mean_bits"] <= 3.0 + 1e-9
    assert out["bits_map"]["sensitive"] > out["bits_map"]["flat"]
    assert out["n_upgrades"] > 0


def test_error_masses_decrease_with_bits():
    torch.manual_seed(0)
    W = torch.randn(8, 64)
    diag = torch.rand(64) + 0.1
    m = error_masses(W, diag, (2, 4), group_size=16, max_cols=32)
    assert m[4] < m[2]


def test_capture_channel_moments_ignores_right_padding(harness):
    from autowsp.core.bitalloc import capture_channel_moments

    h = harness
    prompts = ["a", "a much longer prompt"]
    batched = capture_channel_moments(h, prompts, batch_seqs=2)
    serial = capture_channel_moments(h, prompts, batch_seqs=1)
    for pos in batched:
        for layer, diag in batched[pos].items():
            assert torch.allclose(diag, serial[pos][layer], atol=1e-6)


def _tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from autowsp.core.harness import ModelHarness
    from tests.conftest import CharTokenizer

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=128, tie_word_embeddings=False)
    return ModelHarness(model=Qwen2ForCausalLM(cfg), tokenizer=CharTokenizer(),
                        device="cpu", dtype=torch.float32)


def test_fisher_allocation_stays_in_budget_and_restores_grad_flags():
    """v18: Fisher masses are the loss-curvature-weighted deployed error;
    the allocator stays inside the mean-bit budget and leaves
    every weight's grad flag as it found it."""
    from autowsp.core import bitalloc, quant

    h = _tiny_qwen()
    prompts = [torch.randint(0, 256, (32,)) for _ in range(4)]
    F = bitalloc.capture_fisher(h, prompts, batch_seqs=2)
    names = [n for n, _ in quant.iter_quantizable(h)]
    assert sorted(F) == sorted(names)
    W = h.layer_weight(0, "mlp.down_proj")
    m = bitalloc.fisher_masses(W, F["0.mlp.down_proj"], (3, 4),
                               group_size=32, rot_kind="hadamard")
    assert m[4] < m[3]
    out = bitalloc.fisher_bits_map(h, prompts, 3.2, bits=(3, 4),
                                   group_size=32, rot_kind="hadamard")
    assert set(out["bits_map"].values()) <= {3, 4}
    assert 3.0 < out["mean_bits"] <= 3.2 + 1e-9
    assert all(W.requires_grad for _n, W in quant.iter_quantizable(h))
