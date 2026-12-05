"""Local API tests using stubbed heavy operations (no model downloads)."""

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from autowsp.api.app import create_app


def _result_fixture(path: Path):
    path.mkdir()
    (path / "certified.json").write_text(json.dumps({
        "autowsp_certified_win": False}))
    (path / "top_tier_certificate.json").write_text(json.dumps({
        "model": "tiny/model", "benchmark": "toy", "splits": {"test": 1},
        "fp16_reference": {"accuracy": 1.0, "kl": 0.0, "ppl": 1.0},
        "buckets": {},
    }))
    (path / "bench_table.md").write_text("")


def _client(tmp_path, monkeypatch=None, **fns):
    results = tmp_path / "results"
    _result_fixture(results)
    defaults = {
        "compress_fn": lambda **kw: {"ok": True, "kwargs": kw},
        "eval_fn": lambda **kw: {"accuracy": 0.5, "kwargs": kw},
    }
    defaults.update(fns)
    app = create_app(
        results_dir=str(results), work_dir=str(tmp_path / "work"), **defaults)
    return TestClient(app)


def _wait_job(client, job_id):
    for _ in range(100):
        row = client.get(f"/jobs/{job_id}")
        assert row.status_code == 200
        if row.json()["status"] in ("succeeded", "failed"):
            return row.json()
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_health_methods_results_and_openapi(tmp_path):
    client = _client(tmp_path)
    assert client.get("/health").json()["status"] == "ok"
    methods = client.get("/methods")
    assert methods.status_code == 200
    assert any(m["name"] == "hqq" for m in methods.json()["quantize_methods"])
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "/jobs/compress" in openapi.json()["paths"]
    results = client.get("/results")
    assert results.status_code == 200
    assert results.json()["autowsp_certified_win"] is False


def test_compress_job_success_uses_unique_default_output(tmp_path):
    client = _client(tmp_path)
    r1 = client.post("/jobs/compress", json={"model": "tiny/model", "method": "hqq"})
    r2 = client.post("/jobs/compress", json={"model": "tiny/model", "method": "hqq"})
    assert r1.status_code == 202 and r2.status_code == 202
    j1, j2 = _wait_job(client, r1.json()["id"]), _wait_job(client, r2.json()["id"])
    assert j1["status"] == "succeeded"
    assert j2["status"] == "succeeded"
    assert j1["result"]["kwargs"]["out"] != j2["result"]["kwargs"]["out"]
    assert j1["result"]["kwargs"]["method"] == "hqq"


def test_eval_job_success(tmp_path):
    client = _client(tmp_path)
    r = client.post("/jobs/eval", json={"model": "tiny/model", "n": 1})
    assert r.status_code == 202
    job = _wait_job(client, r.json()["id"])
    assert job["status"] == "succeeded"
    assert job["result"]["accuracy"] == 0.5
    assert job["result"]["kwargs"]["n"] == 1


def test_job_failure_is_reported(tmp_path):
    def broken(**_kw):
        raise ValueError("bad method")

    client = _client(tmp_path, compress_fn=broken)
    r = client.post("/jobs/compress", json={"model": "tiny/model", "method": "bad"})
    job = _wait_job(client, r.json()["id"])
    assert job["status"] == "failed"
    assert "bad method" in job["error"]


def test_missing_job_and_missing_results(tmp_path):
    client = _client(tmp_path)
    assert client.get("/jobs/nope").status_code == 404
    app = create_app(
        results_dir=str(tmp_path / "absent"), work_dir=str(tmp_path / "w2"),
        compress_fn=lambda **kw: {}, eval_fn=lambda **kw: {})
    assert TestClient(app).get("/results").status_code == 404


def test_api_key_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOWSP_API_KEY", "test-secret")
    client = _client(tmp_path)
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get(
        "/health", headers={"X-API-Key": "test-secret"}).status_code == 200
