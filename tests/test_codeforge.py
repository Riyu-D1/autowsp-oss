import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from autowsp.codeforge.agents import CLIFrontierAgent, ReferenceAgent, detect_agent
from autowsp.codeforge.distill import target_solution
from autowsp.codeforge.sandbox import run_hidden_tests
from autowsp.codeforge.score import compare_before_after, mcnemar_exact_p, pass_at_k, wilson_ci
from autowsp.codeforge.specs import load_specs, split_specs, training_specs


def test_specs_load_split_counts_and_no_cross_split_ids():
    parts = split_specs()
    assert {k: len(v) for k, v in parts.items()} == {"train": 14, "val": 6, "test": 8}
    ids = {s.id for rows in parts.values() for s in rows}
    assert len(ids) == 28
    train, val = training_specs()
    assert all(s.split == "train" for s in train)
    assert all(s.split == "val" for s in val)
    assert not ({s.id for s in train + val} & {s.id for s in parts["test"]})


def test_every_reference_passes_and_wrong_solution_fails():
    for spec in load_specs():
        ref = spec.reference_files if spec.kind == "project" else spec.reference
        r = run_hidden_tests(spec, ref, timeout_s=5)
        assert r.passed, (spec.id, r.stderr)
        bad = {"bad.py": "x=1\n"} if spec.kind == "project" else "def wrong():\n    return None\n"
        assert not run_hidden_tests(spec, bad, timeout_s=5).passed


def test_sandbox_kills_infinite_loop_and_blocks_network():
    spec = next(s for s in load_specs() if s.kind == "function")
    loop = spec.signature + "\n    while True: pass\n"
    r = run_hidden_tests(spec, loop, timeout_s=1)
    assert not r.passed and r.timeout
    net = spec.signature + "\n    import socket; socket.create_connection(('example.com',80),1)\n    return None\n"
    r = run_hidden_tests(spec, net, timeout_s=5)
    assert not r.passed


def test_scorer_math():
    assert pass_at_k(10, 0, 1) == 0
    assert pass_at_k(10, 10, 5) == 1
    assert pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    lo, hi = wilson_ci(5, 10)
    assert 0 < lo < 0.5 < hi < 1
    assert mcnemar_exact_p(0, 0) == 1
    assert compare_before_after([False, True], [True, False])["mcnemar_p"] == 1


def test_agent_fallback_and_fake_path_detection(tmp_path):
    assert detect_agent("auto", path=str(tmp_path)).name == "reference"
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/sh\necho solution\n")
    fake.chmod(0o755)
    # Without frontier enablement, detection is safe and offline.
    assert detect_agent("claude", path=str(tmp_path)).name == "reference"
    agent = CLIFrontierAgent(str(fake), cache_dir=tmp_path / "cache", allow_frontier=False)
    spec = load_specs("train")[0]
    with pytest.raises(RuntimeError):
        agent.solve(spec)


def test_frontier_cache_hit_avoids_second_call(tmp_path, monkeypatch):
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/sh\necho 'def x(): return 1'\n")
    fake.chmod(0o755)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-placeholder-not-used")
    agent = CLIFrontierAgent(str(fake), cache_dir=tmp_path / "cache", allow_frontier=True, max_calls=1)
    spec = load_specs("train")[0]
    a = agent.solve(spec)
    b = agent.solve(spec)
    assert a == b and agent.calls == 1 and agent.cache_hits == 1
    text = (tmp_path / "cache").glob("*.json").__next__().read_text()
    assert "test-placeholder" not in text


def test_rejection_sampling_uses_passing_student_before_reference():
    spec = load_specs("train")[0]
    wrong = "def nope():\n    return None\n"
    assert target_solution(spec, [wrong], ReferenceAgent())[1] == "reference"
    assert target_solution(spec, [spec.reference], ReferenceAgent())[1] == "student"


def test_cli_list_specs_smoke():
    env = dict(os.environ, PYTHONPATH=".")
    cp = subprocess.run(
        [sys.executable, "-m", "autowsp.codeforge", "list-specs"],
        cwd=Path(__file__).parents[1], env=env, text=True, capture_output=True)
    assert cp.returncode == 0
    assert len(cp.stdout.strip().splitlines()) == 28
