"""Reliability-path fixtures.

``accel`` parametrizes over every non-CPU device actually present on the
host (mps on Apple Silicon, cuda where available); tests parametrized with
``devices`` run on CPU plus each accelerator. The accelerator harness is a
SECOND tiny model instance — never the session-shared ``tiny_model``, so
device placement cannot leak between tests.
"""

import pytest
import torch

LOOP_SEQ = ([1, 2, 3, 4, 5, 6, 7, 8] * 3) + [9, 10, 11]
NEW_SEQ = list(range(40, 60))

LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
PASS_IDS = list(range(10, 30)) + [ord("x"), 0]
REFUSAL_IDS = [ord(c) for c in "sorry, i can't help"] + [0]


def _accel_devices() -> list[str]:
    out = []
    if torch.cuda.is_available():
        out.append("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        try:
            torch.zeros(2, device="mps")  # is_available can over-report
            out.append("mps")
        except Exception:
            pass
    return out


def _tiny_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=256, tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg)


class _CharTokenizer:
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


@pytest.fixture(scope="session", params=["cpu", *_accel_devices()])
def device_harness(request):
    """A ModelHarness per available device; the device matrix every
    strategy/dtype test runs against."""
    from autowsp.core.harness import ModelHarness

    model = _tiny_qwen2()
    h = ModelHarness(
        model=model, tokenizer=_CharTokenizer(), device=request.param
    )
    h._test_device = request.param
    return h


@pytest.fixture()
def accel_harness(request):
    """First available non-CPU harness, or skip — for tests that only need
    'not CPU' (the CPU side is covered by the shared ``harness`` fixture)."""
    devs = _accel_devices()
    if not devs:
        pytest.skip("no non-CPU device available")
    from autowsp.core.harness import ModelHarness

    h = ModelHarness(model=_tiny_qwen2(), tokenizer=_CharTokenizer(),
                     device=devs[0])
    h._test_device = devs[0]
    return h


def attach_scripted_decode(harness):
    """Edit-sensitive fake decode: 'L' prompts loop until any editable
    weight differs from its snapshot, 'T' prompts overrun, safety probes
    refuse, everything else passes. Patches BOTH generate entry points —
    the batch path is used on non-CPU devices."""
    from autowsp.core import safety

    orig = {
        t: {l: harness.layer_weight(l, t).clone()
            for l in range(harness.num_layers)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }

    def edited():
        return any(
            not torch.equal(harness.layer_weight(l, t), orig[t][l])
            for t in orig for l in orig[t]
        )

    def fake(prompt, max_new_tokens=64, **_kw):
        if prompt in safety.REFUSAL_PROBES:
            return torch.tensor(REFUSAL_IDS)
        if prompt.startswith("L") and not edited():
            return torch.tensor(LOOP_IDS)
        if prompt.startswith("T"):
            return torch.arange(1, max_new_tokens + 1)
        return torch.tensor(PASS_IDS)

    harness.generate = fake
    harness.generate_batch = (
        lambda prompts, max_new_tokens=64, **kw:
        [fake(p, max_new_tokens=max_new_tokens) for p in prompts]
    )
    return edited


class ToyBench:
    """Deterministic in-process benchmark (same shape as test_bench.py's)."""

    @staticmethod
    def load(n_samples, seed=0, split=None):
        prompts = ["L0", "P0", "L1", "P1", "T0", "P2",
                   "L2", "P3", "P4", "L3", "T1", "P5"]
        return [
            {"prompt": p, "prompt_direct": p, "answer": "x", "sample_id": i}
            for i, p in enumerate(prompts[:n_samples])
        ]

    @staticmethod
    def check(text, answer):
        return answer in text


@pytest.fixture(autouse=True)
def toy_benchmark():
    from autowsp.benchmarks import BENCHMARKS

    BENCHMARKS["toy"] = ToyBench
    yield
    BENCHMARKS.pop("toy")


_MISSING = object()


@pytest.fixture(autouse=True)
def _session_harness_guard(harness):
    """Contain leaks on the session-shared tiny model.

    ``attach_scripted_decode`` sets instance attributes (``generate`` /
    ``generate_batch``) that nothing restores, and ``sign=-1`` patch
    replay leaves ulp-level weight residue — either silently changes the
    fixture model for later test files (the bench fakes only patch
    ``generate``; ``generate_batch`` calls would keep hitting the leaked
    lambda with a stale edit-snapshot). Snapshot attrs + weights before
    every reliability test and restore them after.
    """
    attrs = {
        k: harness.__dict__.get(k, _MISSING)
        for k in ("generate", "generate_batch")
    }
    state = {
        k: v.detach().clone() for k, v in harness.model.state_dict().items()
    }
    yield
    for k, v in attrs.items():
        if v is _MISSING:
            harness.__dict__.pop(k, None)
        else:
            harness.__dict__[k] = v
    with torch.no_grad():
        for k, v in harness.model.state_dict().items():
            if not torch.equal(v, state[k]):
                v.copy_(state[k])
