"""Shared fixtures: a tiny randomly-initialised Qwen2 + char tokenizer.

Everything runs on CPU with no network access.
"""

import pytest
import torch


class CharTokenizer:
    """Minimal byte-level tokenizer with the HF surface we need."""

    eos_token_id = 0
    pad_token_id = 0
    vocab_size = 256

    def __call__(self, text, return_tensors="pt"):
        ids = torch.tensor(
            [[min(ord(c), 255) for c in text] or [0]], dtype=torch.long
        )
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids):
        return "".join(chr(int(i)) for i in ids if int(i) > 0)


@pytest.fixture(scope="session")
def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg)


@pytest.fixture(scope="session")
def tokenizer():
    return CharTokenizer()


@pytest.fixture(scope="session")
def harness(tiny_model, tokenizer):
    from autowsp.core.harness import ModelHarness

    return ModelHarness(model=tiny_model, tokenizer=tokenizer, device="cpu")


@pytest.fixture(autouse=True)
def _session_harness_guard(request):
    """Contain weight leaks on the session-shared tiny model.

    Tests that apply in-place edits and revert with ``sign=-1`` patch
    replay leave ulp-level weight residue (``x + d - d != x`` in fp32);
    the residue pattern accumulates across test files and flips
    ``torch.allclose`` asserts in later tests — the same leak the
    reliability conftest already guards against there. Snapshot the
    session model's tensors before every test and restore them after, so
    every test sees identical starting weights.
    """
    if "harness" not in request.fixturenames:
        yield
        return
    harness = request.getfixturevalue("harness")
    snap = {
        n: t.detach().clone()
        for n, t in list(harness.model.named_parameters())
        + list(harness.model.named_buffers())
    }
    yield
    with torch.no_grad():
        for n, t in list(harness.model.named_parameters()) + list(
            harness.model.named_buffers()
        ):
            t.copy_(snap[n])
