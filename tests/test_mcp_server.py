"""MCP server tool surface tests (tools called directly, stdio not exercised)."""

import json

import pytest
import torch

import autowsp.mcp_server as srv
from autowsp.benchmarks import BENCHMARKS

from test_runtime import ToyBench


@pytest.fixture()
def server_rt(harness, monkeypatch, tmp_path):
    BENCHMARKS["toy"] = ToyBench
    W_ref = harness.layer_weight(1, "mlp.down_proj")
    orig = W_ref.clone()

    def fake(prompt, max_new_tokens=64, **_kw):
        edited = not torch.equal(W_ref, orig)
        if prompt.startswith("L") and not edited:
            return torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 4)
        if prompt.startswith("T"):
            return torch.arange(1, max_new_tokens + 1)
        return torch.tensor(list(range(10, 30)) + [0])

    monkeypatch.setattr(harness, "generate", fake)
    rt = srv.init_runtime(harness=harness, benchmark="toy", max_new_tokens=64)
    rt.model_id = "tiny/toy"
    rt.guard._ppl_texts = ["perplexity text one", "perplexity text two"]
    rt.guard.max_ppl_degradation_pct = 1e9
    rt.rollout_tokens = 32
    rt.storage_dir = str(tmp_path / "runs")
    yield rt
    BENCHMARKS.pop("toy", None)


def test_main_configures_runtime_lazily(monkeypatch):
    ran = []
    old_config = dict(srv._runtime_config)
    monkeypatch.setattr(srv.mcp, "run", lambda: ran.append(True))

    def forbidden_init(*args, **kwargs):
        raise AssertionError("runtime model loaded during MCP startup")

    monkeypatch.setattr(srv, "init_runtime", forbidden_init)
    try:
        srv.main([])
        assert ran == [True]
        assert srv._runtime_config["model_id"]
    finally:
        srv._runtime_config = old_config


def test_tools_registered():
    names = {t.name for t in srv.mcp._tool_manager.list_tools()}
    assert {
        "autowsp_diagnose",
        "autowsp_run_search",
        "autowsp_apply_candidate",
        "autowsp_run_evaluation",
        "autowsp_doctor",
        "autowsp_final_report",
        "taskpack_validate",
        "taskpack_evaluate",
        "taskpack_edit",
        "taskpack_status",
        "taskpack_report",
    } == names


def test_tool_flow(server_rt, tmp_path):
    diag = srv.autowsp_diagnose(num_samples=6, val_samples=3, test_samples=3)
    assert diag["n"] == 6 and diag["base_ppl"] > 1.0

    report_raw = srv.autowsp_run_search(n_trials=3)
    parsed = json.loads(report_raw)
    assert len(report_raw) <= 1024
    assert "candidates" in parsed

    res = srv.autowsp_apply_candidate(0)
    assert res["committed"] is True or "verify" in res

    ev = srv.autowsp_run_evaluation("val")
    assert ev["n"] == 3

    doc = srv.autowsp_doctor()
    assert "loop_rate" in doc and "suggested_recipes" in doc

    out = srv.autowsp_final_report(path=str(tmp_path / "report.json"))
    assert "stats" in out
