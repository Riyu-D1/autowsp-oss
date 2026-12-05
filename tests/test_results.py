"""Tests for regenerable benchmark-result documentation."""

import json
import subprocess
import sys
from pathlib import Path

from autowsp.results import (
    RESULTS_BEGIN,
    RESULTS_END,
    derive_compress_flag,
    load_result_summary,
    render_results_markdown,
    replace_marked_region,
)


def _fixture(path: Path, *, with_report: bool = False) -> Path:
    path.mkdir()
    (path / "certified.json").write_text(json.dumps({
        "autowsp_certified_win": False,
        "gates": {"superiority": {"ok": False}},
    }))
    (path / "bench_table.md").write_text("""| rank | method | state | acc | strict | loop | sem | eos | timeout | KL | ΔPPL% | refusal | overref | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | unedited | decode | 0.500 | 0.400 | 0.100 | 0.100 | 0.900 | 0.000 | 0.001 | 0.0 | 0.000 | 0.000 | — |
| 2 | auto4 | applied | 0.300 | 0.200 | 0.200 | 0.200 | 0.800 | 0.000 | 0.050 | 10.0 | 0.000 | 0.000 | 0.100 |
| 3 | ext4 | applied | 0.250 | 0.150 | 0.300 | 0.300 | 0.700 | 0.000 | 0.500 | 20.0 | 0.000 | 0.000 | 0.200 |

autowsp_certified_win (hard gate): **False**

## compress top tier (applied rows at matched linear bpw)

**~4.25-4.5 bpw** — leader `auto4`
| # | method | acc | KL | ppl | lin bpw | role |
|---|---|---|---|---|---|---|
| 1 | auto4 | 0.300 | 0.050 | 20.000 | 4.250 | autowsp |
| 2 | ext4 | 0.250 | 0.500 | 19.000 | 4.250 | baseline |
""")
    (path / "top_tier_certificate.json").write_text(json.dumps({
        "model": "tiny/model",
        "benchmark": "toy",
        "seed": 0,
        "splits": {"train": 2, "val": 1, "test": 2},
        "headline": "auto4",
        "fp16_reference": {"accuracy": 0.5, "kl": 0.001, "ppl": 10.0},
        "buckets": {
            "~4.25-4.5": {
                "champion": "auto4",
                "n_applied": 2,
                "n_external": 1,
                "autowsp_rank_overall": 1,
                "autowsp_rank_vs_external": 1,
                "significant_vs": [],
                "significantly_worse_than": [],
                "members": [
                    {"method": "auto4", "role": "autowsp", "accuracy": 0.3,
                     "kl": 0.05, "ppl": 20.0, "linear_bpw_with_repair": 4.25},
                    {"method": "ext4", "role": "baseline", "accuracy": 0.25,
                     "kl": 0.5, "ppl": 19.0, "linear_bpw_with_repair": 4.25},
                ],
            }
        },
    }))
    if with_report:
        (path / "bench_report.json").write_text(json.dumps({
            "model": "tiny/model",
            "benchmark": "toy",
            "seed": 0,
            "splits": {"train": 2, "val": 1, "test": 2},
            "autowsp_certified_win": False,
            "autowsp_compress_certified_win": False,
        }))
    return path


def test_derive_compress_flag_from_bucket_table(tmp_path):
    bench = _fixture(tmp_path / "bench")
    text = (bench / "bench_table.md").read_text()
    assert derive_compress_flag(text) is True


def test_summary_and_markdown_report_flags_separately(tmp_path):
    bench = _fixture(tmp_path / "bench")
    summary = load_result_summary(bench)
    assert summary["autowsp_certified_win"] is False
    assert summary["autowsp_compress_certified_win"] is True
    assert "derived" in summary["autowsp_compress_certified_win_source"]
    assert summary["quality_rows"][1]["method"] == "auto4"

    md = render_results_markdown(summary, "fixture")
    assert "`autowsp_certified_win`: **false**" in md
    assert "`autowsp_compress_certified_win`: **true**" in md
    assert "| ~4.25-4.5 | auto4 | autowsp | 0.300 |" in md
    assert "| auto4 | applied | 0.300 | 0.200 | 0.200 |" in md


def test_serialized_report_flag_wins_over_derivation(tmp_path):
    bench = _fixture(tmp_path / "bench", with_report=True)
    summary = load_result_summary(bench)
    assert summary["autowsp_compress_certified_win"] is False
    assert summary["autowsp_compress_certified_win_source"] == "bench_report.json"


def test_markdown_redacts_home_directory_in_source_path(monkeypatch, tmp_path):
    bench = _fixture(tmp_path / "bench")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    summary = load_result_summary(bench)
    assert summary["source_dir"] == str(bench)
    assert "Generated from `~/bench`" in render_results_markdown(summary, "fixture")


def test_replace_marked_region():
    original = f"before\n{RESULTS_BEGIN}\nold\n{RESULTS_END}\nafter\n"
    out = replace_marked_region(original, "new\ncontent")
    assert "old" not in out
    assert f"{RESULTS_BEGIN}\nnew\ncontent\n{RESULTS_END}" in out
    assert out.startswith("before") and out.endswith("after\n")


def test_make_results_table_cli(tmp_path):
    bench = _fixture(tmp_path / "bench")
    out = tmp_path / "results.md"
    proc = subprocess.run(
        [sys.executable, "scripts/make_results_table.py", str(bench),
         "--out", str(out), "--label", "fixture"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "`autowsp_compress_certified_win`: **true**" in out.read_text()


def test_make_results_table_missing_dir_errors(tmp_path):
    out = tmp_path / "results.md"
    proc = subprocess.run(
        [sys.executable, "scripts/make_results_table.py", str(tmp_path / "nope"),
         "--out", str(out)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "does not exist" in proc.stderr
