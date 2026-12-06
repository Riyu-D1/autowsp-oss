"""CLI packaging tests — no model downloads or heavyweight benchmark runs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autowsp import cli
from autowsp import operations


def test_cli_import_does_not_load_torch():
    code = (
        "import sys; import autowsp.cli; "
        "print('yes' if 'torch' in sys.modules else 'no')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True, check=False)
    assert proc.returncode == 0
    assert proc.stdout.strip() == "no"


def test_cli_help_lists_required_subcommands(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for name in ("quantize", "eval", "bench", "show-results", "serve", "methods"):
        assert name in out


def test_methods_command_lightweight(capsys):
    assert cli.main(["methods"]) == 0
    out = capsys.readouterr().out
    assert "Quantization methods" in out
    assert "autowsp_v18_4bit" in out
    assert "quant_hqq_4bit" in out


def test_quantize_command_calls_operation(monkeypatch, capsys, tmp_path):
    seen = {}

    def fake(model, **kwargs):
        seen.update({"model": model, **kwargs})
        return {"output_dir": kwargs["out"], "method": kwargs["method"]}

    monkeypatch.setattr(operations, "quantize_model", fake)
    rc = cli.main([
        "quantize", "tiny/model", "--method", "hqq", "--bits", "4",
        "--out", str(tmp_path / "q"), "--device", "cpu",
    ])
    assert rc == 0
    assert seen["model"] == "tiny/model"
    assert seen["method"] == "hqq"
    assert seen["bits"] == 4
    assert "quantize" in capsys.readouterr().out


def test_eval_command_calls_operation(monkeypatch, capsys, tmp_path):
    seen = {}

    def fake(model, **kwargs):
        seen.update({"model": model, **kwargs})
        return {"accuracy": 0.5, "records": [{"sample_id": 0}]}

    monkeypatch.setattr(operations, "evaluate_model", fake)
    out = tmp_path / "eval.json"
    rc = cli.main([
        "eval", "tiny/model", "--benchmark", "math500", "--n", "1",
        "--out", str(out),
    ])
    assert rc == 0
    assert seen["model"] == "tiny/model"
    assert seen["n"] == 1
    assert "n_records" in capsys.readouterr().out


def test_cli_operation_error_is_clean(monkeypatch, capsys, tmp_path):
    def fake(*_a, **_kw):
        raise FileNotFoundError("model not found")

    monkeypatch.setattr(operations, "quantize_model", fake)
    rc = cli.main([
        "quantize", "missing/model", "--method", "hqq", "--out",
        str(tmp_path / "q"),
    ])
    err = capsys.readouterr().err
    assert rc == 2
    assert "model not found" in err
    assert "Traceback" not in err


def _result_fixture(path: Path):
    path.mkdir()
    (path / "certified.json").write_text(json.dumps({
        "autowsp_certified_win": False}))
    (path / "top_tier_certificate.json").write_text(json.dumps({
        "model": "tiny/model", "benchmark": "toy", "splits": {"test": 1},
        "fp16_reference": {"accuracy": 1.0, "kl": 0.0, "ppl": 1.0},
        "buckets": {},
    }))
    (path / "bench_table.md").write_text(
        "| rank | method | state | acc | strict | loop | sem | eos | timeout | KL | ΔPPL% | refusal | overref | McNemar p |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        "| 1 | unedited | decode | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.0 | 0.000 | 0.000 | — |\n")


def test_show_results_command(tmp_path, capsys):
    bench = tmp_path / "bench"
    _result_fixture(bench)
    assert cli.main(["show-results", str(bench), "--label", "fixture"]) == 0
    out = capsys.readouterr().out
    assert "`autowsp_certified_win`: **false**" in out
    assert "tiny/model" in out


def test_show_results_missing_dir_errors(tmp_path, capsys):
    rc = cli.main(["show-results", str(tmp_path / "missing")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "does not exist" in err


def test_bench_command_passes_refusal_n(monkeypatch, tmp_path):
    seen = {}

    class FakeBenchmark:
        @staticmethod
        def load(n, seed=0):
            return [{"prompt": "1?", "answer": "1", "sample_id": i}
                    for i in range(n)]

    class FakeRunner:
        def __init__(self, harness, **kwargs):
            seen.update(kwargs)

        def run(self, on_method=None):
            return {
                "leaderboard": [],
                "autowsp_best": None,
                "autowsp_beats_all_baselines": False,
            }

    import autowsp.bench as bench_mod
    import autowsp.benchmarks as benchmarks_mod
    import autowsp.core.diagnostics as diagnostics_mod
    import autowsp.core.harness as harness_mod
    import autowsp.eval.splits as splits_mod

    monkeypatch.setattr(benchmarks_mod, "get_benchmark", lambda name: FakeBenchmark)
    monkeypatch.setattr(
        splits_mod, "make_splits",
        lambda pool, **kwargs: {"train": pool[:2], "val": pool[:1], "test": pool[:2]})
    monkeypatch.setattr(harness_mod, "ModelHarness", lambda *a, **k: object())
    monkeypatch.setattr(diagnostics_mod, "sequence_logits", lambda *a, **k: None)
    monkeypatch.setattr(bench_mod, "BenchRunner", FakeRunner)
    monkeypatch.setattr(bench_mod, "to_markdown", lambda report: "")
    monkeypatch.setattr(
        bench_mod, "write_bench",
        lambda report, out: {"report": "report", "table": "table"})

    rc = cli.main([
        "bench", "--model", "tiny/model", "--lane", "compress",
        "--methods", "unedited,quant_hqq_4bit", "--train", "2",
        "--val", "1", "--test", "2", "--trials", "1",
        "--max-new-tokens", "8", "--rollout-tokens", "8",
        "--decode-seeds", "1", "--refusal-n", "2",
        "--out", str(tmp_path / "bench"),
    ])
    assert rc == 0
    assert seen["refusal_n"] == 2


def test_bench_rejects_nonpositive_refusal_n(capsys):
    rc = cli.main(["bench", "--refusal-n", "0"])
    assert rc == 2
    assert "--refusal-n must be a positive integer" in capsys.readouterr().err
