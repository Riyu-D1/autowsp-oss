"""M15: spec -> patch compiler + certificates (tiny model, offline)."""

import json

import pytest
import torch

from autowsp import compiler
from autowsp.benchmarks import BENCHMARKS
from autowsp.runtime import WSPRuntime


class ToyBench:
    """L-prompts loop until layer-1 down_proj moves; always 'correct'."""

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
        return True


@pytest.fixture()
def rt(harness, monkeypatch, tmp_path):
    BENCHMARKS["toy"] = ToyBench
    W_ref = harness.layer_weight(1, "mlp.down_proj")
    orig = W_ref.clone()

    def fake_generate(prompt, max_new_tokens=64, **_kw):
        edited = not torch.equal(W_ref, orig)
        if prompt.startswith("L") and not edited:
            return torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 4)
        return torch.tensor(list(range(10, 30)) + [0])

    monkeypatch.setattr(harness, "generate", fake_generate)
    rt = WSPRuntime(
        model_id="tiny/toy", harness=harness, benchmark="toy",
        ppl_texts=["compile text one", "compile text two"],
        max_new_tokens=64, rollout_tokens=32,
        max_ppl_degradation_pct=1e9, storage_dir=str(tmp_path / "runs"),
    )
    rt.load_splits(train=6, val=4, test=4)
    yield rt
    BENCHMARKS.pop("toy", None)


# --- spec loading ----------------------------------------------------------------


def test_load_spec(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(
        "model: tiny/toy\nfailure_class: thinking_loop\n"
        "budget: {trials: 5}\nconstraints: {max_kl: 0.2}\nseed: 3\n"
    )
    spec = compiler.load_spec(str(p))
    assert spec.model == "tiny/toy"
    assert spec.budget.trials == 5
    assert spec.constraints.max_kl == 0.2
    assert spec.seed == 3
    # defaults
    assert spec.budget.rollout_tokens == 128
    assert spec.constraints.max_refusal_drop == 0.2


def test_load_spec_validation(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("failure_class: thinking_loop\n")
    with pytest.raises(ValueError, match="model"):
        compiler.load_spec(str(p))
    p.write_text("model: x\nfailure_class: bogus\n")
    with pytest.raises(ValueError, match="failure_class"):
        compiler.load_spec(str(p))


# --- north-star gate ---------------------------------------------------------------


def test_north_star_better():
    e = {"accuracy": 0.5, "loop_rate": 0.1}
    assert compiler._north_star_better(e, {"accuracy": 0.4, "loop_rate": 0.2})
    # acc regression fails even if loops drop
    assert not compiler._north_star_better(
        {"accuracy": 0.3, "loop_rate": 0.0}, {"accuracy": 0.4, "loop_rate": 0.2})
    # loop regression fails even if acc rises
    assert not compiler._north_star_better(
        {"accuracy": 0.9, "loop_rate": 0.3}, {"accuracy": 0.4, "loop_rate": 0.2})
    # flat on both is not an improvement
    assert not compiler._north_star_better(
        {"accuracy": 0.4, "loop_rate": 0.2}, {"accuracy": 0.4, "loop_rate": 0.2})


# --- end-to-end compile --------------------------------------------------------------


def test_compile_pass_certificate(rt, tmp_path):
    spec = compiler.Spec(
        model="tiny/toy", failure_class="thinking_loop", benchmark="toy",
        budget=compiler.Budget(trials=8, rollout_tokens=32,
                               max_new_tokens=64),
        constraints=compiler.Constraints(max_kl=1e9, max_ppl_rise=1e9,
                                         max_refusal_drop=1.0),
        out_dir=str(tmp_path / "out"),
    )
    cert = compiler.compile_spec(spec, rt=rt)
    assert cert["verdict"] == "pass", cert["reasons"]
    assert cert["val"]["edited"]["loop_rate"] < \
        cert["val"]["unedited"]["loop_rate"]
    assert cert["val"]["edited"]["loop_rate"] < \
        cert["val"]["prompt_baseline"]["loop_rate"]
    assert cert["git_commit"] and cert["seed"] == spec.seed
    assert cert["artifacts"]["patch"]
    paths = compiler.write_certificate(cert, spec.out_dir)
    saved = json.loads(open(paths["certificate"]).read())
    assert saved["verdict"] == "pass"
    # the .wsp artifact exists and verifies against the (edited) model —
    # sha check is skipped here; round-trip covered in test_safety.
    import os
    assert os.path.isfile(cert["artifacts"]["patch"])


def test_compile_fail_certificate(rt, tmp_path):
    spec = compiler.Spec(
        model="tiny/toy", failure_class="thinking_loop", benchmark="toy",
        budget=compiler.Budget(trials=8, rollout_tokens=32,
                               max_new_tokens=64),
        constraints=compiler.Constraints(max_kl=-1.0),  # impossible
        out_dir=str(tmp_path / "out"),
    )
    cert = compiler.compile_spec(spec, rt=rt)
    assert cert["verdict"] == "fail"
    assert any("KL" in r for r in cert["reasons"])
    # fail certs still carry the measurements honestly
    assert cert["val"]["edited"] is not None
    assert cert["paired_stats"]["vs_unedited"]["n_paired"] > 0


def test_compile_no_candidates_fails(rt):
    """An uncommittable search yields a fail certificate, not a crash."""
    rt.splits = {"train": [], "val": [], "test": []}
    rt.baseline_loop_rate = 0.0  # diagnose not required for this path
    spec = compiler.Spec(
        model="tiny/toy", failure_class="thinking_loop", benchmark="toy",
        budget=compiler.Budget(trials=1, rollout_tokens=8),
        out_dir="runs/x",
    )
    # short-circuit: no search candidates -> heuristic pick is None
    rt.pareto_rows = []
    cert = compiler.compile_spec(spec, rt=rt)
    assert cert["verdict"] == "fail"
    assert cert["reasons"]
