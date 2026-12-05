"""bf16/fp16 dtype regression: every registered method, end to end.

Kaggle run v4 failed with ``TypeError: Got unsupported ScalarType
BFloat16`` for *every* method (``model_sha256`` hit ``.numpy()`` on
bf16 weights), ``expected scalar type BFloat16 but found Float`` on
``affine_act`` (an fp32 direction matmul'd against bf16 hidden states),
and ``'int' object has no attribute 'get'`` on ``memit_like`` (the
synthetic JSON verifier crashed on a parseable non-object generation).

These tests replay all of it on the tiny randomly-initialised Qwen2 —
the same scripted decode as ``test_bench`` — loaded in bfloat16 and
float16 on CPU: any dtype hazard shows up exactly where it did on GPU.
"""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import autowsp.bench  # noqa: F401  (registers competitors + hazard family)
from autowsp.bench import ALL_METHODS, BaselineError
from autowsp.bench import methods as bm
from autowsp.bench import registry as reg
from autowsp.bench.runner import BenchRunner
from autowsp.core import diagnostics as dg
from autowsp.core import patchfile, safety, steer
from autowsp.core.harness import ModelHarness
from autowsp.eval import synthetic as synth
from autowsp.eval.splits import make_splits

from tests.conftest import CharTokenizer

LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
PASS_IDS = list(range(10, 30)) + [ord("x"), 0]
REFUSAL_IDS = [ord(c) for c in "sorry, i can't help"] + [0]
NEUTRAL = ["some neutral text", "more of it"]

#: dtypes the regression net must survive: bf16 was the Kaggle failure,
#: fp16 is exercised when the CPU supports it (torch >= 2.1 does).
LOW_DTYPES = [torch.bfloat16, torch.float16]


def _tiny(dtype):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=256, tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg).to(dtype)


def _harness(dtype):
    return ModelHarness(
        model=_tiny(dtype), tokenizer=CharTokenizer(), device="cpu"
    )


def _scripted_decode(harness):
    """Same edit-sensitive fake decode as run_bench.attach_scripted_decode."""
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
            # modulo keeps ids in-vocab at long budgets (the v18
            # calibration samples hundreds of tokens); short budgets are
            # unchanged
            return torch.arange(1, max_new_tokens + 1) % 250 + 1
        return torch.tensor(PASS_IDS)

    harness.generate = fake


class ToyBench:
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


def _runner(harness, methods, tmp_path, trials=3):
    pool = ToyBench.load(12)
    splits = make_splits(pool, train=6, val=3, test=3, seed=0)
    return BenchRunner(
        harness, benchmark="toy", splits=splits, methods=methods,
        model_id="tiny/dtype", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=48, rollout_tokens=24, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(harness, NEUTRAL),
        trials=trials, refusal_n=2,
    )


def _ok(row):
    return "error" not in row and row.get("state") in (
        "decode", "applied", "vetoed")


# --- the Kaggle v4 bug repros, fixed ----------------------------------------


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_model_sha256_low_dtype(dtype):
    """model_sha256 must hash raw bytes on any dtype — it runs before
    every method's scoring window, so it is the single universal gate."""
    model = _tiny(dtype)
    sha = patchfile.model_sha256(model)
    assert isinstance(sha, str) and len(sha) == 64


def test_model_sha256_distinguishes_dtypes():
    shas = {
        dt: patchfile.model_sha256(_tiny(dt))
        for dt in (torch.float32, torch.bfloat16, torch.float16)
    }
    assert len(set(shas.values())) == 3


def test_synth_json_verifier_nonobject():
    """A parseable non-object JSON reply is wrong, not a crash."""
    spec = {"task": "json_format", "value": {"answer": 5}}
    assert synth.check('{"answer": 5}', spec) is True
    assert synth.check("5", spec) is False  # was: 'int' has no 'get'
    assert synth.check("[1, 2]", spec) is False
    assert synth.check("not json at all", spec) is False


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_affine_and_steer_hooks_low_dtype(dtype):
    """The exact fp32-direction vs bf16-activation mix that killed v4."""
    harness = _harness(dtype)
    u = torch.randn(harness.hidden_size)
    ids = harness.encode("hello world")

    with steer.residual_steering(harness, u, 0, alpha=1.0, n_tokens=1):
        harness.model(ids)

    from autowsp.bench.competitors import AffineAct

    u_hat = (u.float() / (u.norm() + 1e-12)).to(harness.device)
    hd = harness.layers[0].register_forward_hook(
        AffineAct()._hook(harness, u_hat, 1.0, 0.5))
    try:
        harness.model(ids)
    finally:
        hd.remove()


# --- every registered method, end to end, at low precision --------------------


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_all_methods_low_dtype(dtype, tmp_path):
    """ALL_METHODS at tiny settings on a low-precision model: every
    method must reach a non-error state and weights must verify."""
    harness = _harness(dtype)
    _scripted_decode(harness)
    runner = _runner(harness, ALL_METHODS, tmp_path)
    report = runner.run()
    rows = report["methods"]
    failures = {
        n: r.get("error") for n, r in rows.items() if not _ok(r)
    }
    assert not failures, f"methods failing on {dtype}: {failures}"
    assert set(rows) == set(ALL_METHODS)
    assert report["weights_integrity"] is True


#: per-method isolation: one bench run each so a regression names its method
@pytest.mark.parametrize("method", ALL_METHODS)
def test_each_method_bf16(method, tmp_path):
    harness = _harness(torch.bfloat16)
    _scripted_decode(harness)
    methods = ["unedited"] if method == "unedited" else ["unedited", method]
    runner = _runner(harness, methods, tmp_path)
    report = runner.run()
    rows = report["methods"]
    for n in ("unedited", method):
        assert _ok(rows[n]), f"{n}: {rows[n].get('error')}"
    assert report["weights_integrity"] is True


# --- fail fast when the unedited baseline dies ---------------------------------


class _BrokenBaseline:
    name = "unedited"
    group = "baseline"

    def prepare(self, ctx):
        return bm.Handle(kind="error", meta={"error": "forced failure"})


class _CrashBaseline:
    name = "unedited"
    group = "baseline"

    def prepare(self, ctx):
        return bm.Handle(
            generate=lambda p, max_new_tokens=64: 1 / 0)


def test_unedited_prepare_error_aborts(tmp_path, monkeypatch):
    harness = _harness(torch.bfloat16)
    _scripted_decode(harness)
    monkeypatch.setitem(bm.ADAPTERS, "unedited", _BrokenBaseline)
    runner = _runner(harness, ALL_METHODS[:3], tmp_path)
    seen = []
    with pytest.raises(BaselineError, match="unedited"):
        runner.run(on_method=lambda n, ph: seen.append((n, ph)))
    # nothing downstream of unedited may have prepared either
    assert [s for s in seen if s[1] == "prepared"] == [
        ("unedited", "prepared")]


def test_unedited_score_error_aborts(tmp_path, monkeypatch):
    harness = _harness(torch.bfloat16)
    _scripted_decode(harness)
    monkeypatch.setitem(bm.ADAPTERS, "unedited", _CrashBaseline)
    runner = _runner(harness, ALL_METHODS[:3], tmp_path)
    scored = []
    with pytest.raises(BaselineError, match="unedited"):
        runner.run(
            on_method=lambda n, ph: scored.append(n)
            if ph == "scored" else None)
    assert scored == ["unedited"]  # no GPU time spent on the rest


# --- the win flags ------------------------------------------------------------


def _row(acc, loop, n=3, state="decode"):
    return {
        "accuracy": acc, "loop_rate": loop, "n": n, "state": state,
        "records": [], "meta": {}, "ppl": 10.0, "refusal_rate": 0.0,
    }


_REQUIRED = [
    n for n, c in reg.REGISTRY.items()
    if c.role != "autowsp" and c.required
]


def _report_for(results, methods, tmp_path):
    harness = _harness(torch.float32)
    splits = {"train": [], "val": [], "test": []}
    runner = BenchRunner(
        harness, benchmark="toy", splits=splits, methods=methods,
        model_id="t", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=8, rollout_tokens=8, ppl_texts=NEUTRAL,
        neutral_texts=NEUTRAL, trials=1,
    )
    return runner._assemble(results, 0.0)


def test_win_flag_blocked_by_errored_baseline(tmp_path):
    """memit_like errored -> the flag cannot be True even if autowsp won."""
    methods = _REQUIRED + ["autowsp_heuristic"]
    results = {n: _row(0.5, 0.5) for n in _REQUIRED}
    results["memit_like"] = {"error": "boom", "state": "error", "meta": {}}
    results["autowsp_heuristic"] = _row(1.0, 0.0, state="applied")
    rep_ = _report_for(results, methods, tmp_path)
    assert rep_["autowsp_beats_all_baselines"] is False
    assert rep_["autowsp_certified_win"] is False


def test_win_flag_blocked_by_errored_unedited(tmp_path):
    methods = _REQUIRED + ["autowsp_heuristic"]
    results = {n: _row(0.5, 0.5) for n in _REQUIRED}
    results["unedited"] = {"error": "TypeError: bf16", "state": "error"}
    results["autowsp_heuristic"] = _row(1.0, 0.0, state="applied")
    rep_ = _report_for(results, methods, tmp_path)
    assert rep_["autowsp_beats_all_baselines"] is False
    assert rep_["autowsp_certified_win"] is False
    lb = {e["method"]: e for e in rep_["leaderboard"]}
    assert not any(e["beats_unedited"] for e in lb.values())


def test_win_flag_false_on_trivial_tie(tmp_path):
    """Every method tied (the v4 all-errored shape) is never a win."""
    methods = _REQUIRED + ["autowsp_heuristic"]
    results = {n: _row(0.0, 1.0) for n in methods}
    rep_ = _report_for(results, methods, tmp_path)
    assert rep_["autowsp_beats_all_baselines"] is False
    assert rep_["autowsp_certified_win"] is False


def test_win_flag_true_on_clean_strict_win(tmp_path):
    methods = _REQUIRED + ["autowsp_heuristic"]
    results = {n: _row(0.5, 0.5) for n in _REQUIRED}
    results["autowsp_heuristic"] = _row(1.0, 0.0, state="applied")
    rep_ = _report_for(results, methods, tmp_path)
    assert rep_["autowsp_best"] == "autowsp_heuristic"
    assert rep_["autowsp_beats_all_baselines"] is True
