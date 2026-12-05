"""Read a bench_compress output directory and render honest result summaries."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

RESULTS_BEGIN = "<!-- AUTOWSP_RESULTS:BEGIN -->"
RESULTS_END = "<!-- AUTOWSP_RESULTS:END -->"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def _num(value):
    if value is None or value == "—":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_bool(value) -> str:
    if value is None:
        return "unknown"
    return str(bool(value)).lower()


def _split_md_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_main_bench_table(text: str) -> dict[str, dict[str, Any]]:
    """Parse the first method-by-metric table in bench_table.md."""
    rows: dict[str, dict[str, Any]] = {}
    lines = text.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.startswith("| rank | method |")),
        None,
    )
    if start is None:
        return rows
    keys = (
        "rank", "method", "state", "accuracy", "strict_accuracy", "loop_rate",
        "semantic_loop_rate", "natural_eos_rate", "timeout_rate", "kl",
        "delta_ppl_pct", "refusal_rate", "overrefusal_rate", "mcnemar_p",
    )
    for line in lines[start + 1:]:
        if not line.startswith("|"):
            break
        cells = _split_md_row(line)
        if not cells or cells[0] == "---" or len(cells) < len(keys):
            continue
        row: dict[str, Any] = {}
        for key, cell in zip(keys, cells):
            if key == "rank":
                row[key] = int(_num(cell) or 0)
            elif key in ("method", "state"):
                row[key] = cell
            else:
                row[key] = _num(cell)
        rows[row["method"]] = row
    return rows


def parse_compress_bucket_tables(text: str) -> dict[str, list[dict[str, Any]]]:
    """Parse the small per-bpw-bucket tables in bench_table.md."""
    out: dict[str, list[dict[str, Any]]] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"\*\*(~[^*]+) bpw\*\*", lines[i])
        if not m:
            i += 1
            continue
        label = m.group(1)
        j = i + 1
        while j < len(lines) and not lines[j].startswith("| # | method |"):
            if lines[j].startswith("**~"):
                break
            j += 1
        rows = []
        if j < len(lines) and lines[j].startswith("| # | method |"):
            for line in lines[j + 1:]:
                if not line.startswith("|"):
                    break
                cells = _split_md_row(line)
                if not cells or cells[0] == "---" or len(cells) < 7:
                    continue
                rows.append({
                    "rank": int(_num(cells[0]) or 0),
                    "method": cells[1],
                    "accuracy": _num(cells[2]),
                    "kl": _num(cells[3]),
                    "ppl": _num(cells[4]),
                    "linear_bpw": _num(cells[5]),
                    "role": cells[6],
                })
        if rows:
            out[label] = rows
        i = max(j + 1, i + 1)
    return out


def derive_compress_flag(bench_table: str):
    """Best-effort compress-flag derivation for evidence exports without a report.

    The serialized flag lives in bench_report.json. Some small evidence exports
    preserve only bench_table.md; in that case this reproduces the lane's strict
    accuracy rule from the bucket table and the caller labels the provenance.
    """
    buckets = parse_compress_bucket_tables(bench_table)
    if not buckets:
        return None
    found = False
    for rows in buckets.values():
        peers = [r for r in rows if r.get("role") != "autowsp"
                 and r.get("accuracy") is not None]
        candidates = [r for r in rows if r.get("role") == "autowsp"
                      and r.get("accuracy") is not None]
        if peers and candidates:
            found = True
            if any(all(c["accuracy"] > p["accuracy"] for p in peers)
                   for c in candidates):
                return True
    return False if found else None


def _display_source_dir(source_dir: str) -> str:
    """Keep generated public docs free of absolute home-directory paths."""
    home = str(Path.home())
    if source_dir == home:
        return "~"
    if source_dir.startswith(home + os.sep):
        return "~" + source_dir[len(home):]
    return source_dir


def load_result_summary(bench_dir: str | Path) -> dict[str, Any]:
    """Load machine-readable evidence from a bench_compress-style directory."""
    path = Path(bench_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"results directory does not exist: {path}")
    certified_path = path / "certified.json"
    if not certified_path.is_file():
        raise FileNotFoundError(f"missing required file: {certified_path}")
    certified = _read_json(certified_path)

    report_path = path / "bench_report.json"
    report = _read_json(report_path) if report_path.is_file() else {}
    cert_path = path / "top_tier_certificate.json"
    if cert_path.is_file():
        top_cert = _read_json(cert_path)
    else:
        top_cert = report.get("top_tier_certificate") or {}
    table_path = path / "bench_table.md"
    bench_table = table_path.read_text() if table_path.is_file() else ""

    hard = certified.get("autowsp_certified_win")
    hard_source = "certified.json"
    if hard is None:
        hard = report.get("autowsp_certified_win")
        hard_source = "bench_report.json" if hard is not None else "missing"

    compress = certified.get("autowsp_compress_certified_win")
    compress_source = "certified.json"
    if compress is None:
        compress = report.get("autowsp_compress_certified_win")
        compress_source = "bench_report.json" if compress is not None else "missing"
    if compress is None:
        compress = (report.get("compress") or {}).get(
            "autowsp_compress_certified_win")
        compress_source = "bench_report.json" if compress is not None else "missing"
    if compress is None and bench_table:
        compress = derive_compress_flag(bench_table)
        if compress is not None:
            compress_source = (
                "derived from bench_table.md because bench_report.json "
                "was not preserved"
            )

    buckets = {}
    for label, bucket in (top_cert.get("buckets") or {}).items():
        members = []
        for member in bucket.get("members") or []:
            bpw = member.get("linear_bpw_with_repair")
            if bpw is None:
                bpw = member.get("linear_bpw")
            members.append({
                "method": member.get("method"),
                "role": member.get("role"),
                "accuracy": member.get("accuracy"),
                "kl": member.get("kl"),
                "ppl": member.get("ppl"),
                "repair_inclusive_bpw": bpw,
            })
        buckets[label] = {
            "champion": bucket.get("champion"),
            "n_applied": bucket.get("n_applied"),
            "n_external": bucket.get("n_external"),
            "autowsp_rank_overall": bucket.get("autowsp_rank_overall"),
            "autowsp_rank_vs_external": bucket.get("autowsp_rank_vs_external"),
            "significant_vs": bucket.get("significant_vs") or [],
            "significantly_worse_than": bucket.get("significantly_worse_than") or [],
            "members": members,
        }

    main_rows = parse_main_bench_table(bench_table) if bench_table else {}
    headline = top_cert.get("headline")
    low_bit_headline = None
    for bucket in buckets.values():
        for member in bucket.get("members") or []:
            method = member.get("method")
            if (member.get("role") == "autowsp" and method != headline
                    and "_3bit" in (method or "")):
                low_bit_headline = method
                break
        if low_bit_headline:
            break
    preferred = ["unedited"]
    if headline:
        preferred.append(headline)
    preferred += [
        "quant_gptq_4bit", "quant_gptaq_4bit", "quant_hqq_4bit",
        "quant_turboquant_4bit",
    ]
    if low_bit_headline:
        preferred.append(low_bit_headline)
    preferred += ["quant_hqq_3bit", "quant_turboquant_2bit"]
    preferred = list(dict.fromkeys(preferred))
    quality_rows = [main_rows[name] for name in preferred if name in main_rows]
    if len(quality_rows) < 3:
        quality_rows = sorted(
            main_rows.values(), key=lambda r: r.get("rank", 999))[:8]

    return {
        "source_dir": str(path),
        "has_bench_report": report_path.is_file(),
        "model": report.get("model") or top_cert.get("model"),
        "benchmark": report.get("benchmark") or top_cert.get("benchmark"),
        "seed": report.get("seed") if report else top_cert.get("seed"),
        "splits": report.get("splits") or top_cert.get("splits"),
        "autowsp_certified_win": hard,
        "autowsp_certified_win_source": hard_source,
        "autowsp_compress_certified_win": compress,
        "autowsp_compress_certified_win_source": compress_source,
        "fp16_reference": top_cert.get("fp16_reference") or
            (report.get("compress") or {}).get("fp16_reference") or {},
        "buckets": buckets,
        "quality_rows": quality_rows,
    }


def render_results_markdown(summary: dict[str, Any], label: str) -> str:
    """Render the compact, regenerable results block used by docs and README."""
    lines = [
        f"Generated from `{_display_source_dir(summary['source_dir'])}` by "
        "`scripts/make_results_table.py`; do not edit this block by hand.",
        "",
        f"Run metadata: model `{summary.get('model') or 'unknown'}`, "
        f"benchmark `{summary.get('benchmark') or 'unknown'}`, "
        f"splits `{summary.get('splits') or 'unknown'}`, label `{label}`.",
        "",
        "**Certification flags**",
        "",
        f"- `autowsp_certified_win`: "
        f"**{_fmt_bool(summary.get('autowsp_certified_win'))}** "
        f"(source: {summary.get('autowsp_certified_win_source')})",
        f"- `autowsp_compress_certified_win`: "
        f"**{_fmt_bool(summary.get('autowsp_compress_certified_win'))}** "
        f"(source: {summary.get('autowsp_compress_certified_win_source')})",
        "",
        "`autowsp_compress_certified_win` is a matched-bit compression-lane "
        "flag only, not a win: it is not the hard certified-win gate, does "
        "not include the fp16 reference, and does not require a statistically "
        "significant accuracy lead.",
        "",
    ]
    fp = summary.get("fp16_reference") or {}
    if fp:
        lines += [
            f"fp16 reference (`unedited`): acc {_fmt(fp.get('accuracy'))}, "
            f"KL {_fmt(fp.get('kl'))}, ppl {_fmt(fp.get('ppl'))}.",
            "",
        ]
    if summary.get("buckets"):
        lines += [
            "**Compression buckets (repair-inclusive linear bpw)**",
            "",
            "| bucket | method | role | acc | KL | ppl | bpw |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for bucket, data in summary["buckets"].items():
            for row in data.get("members") or []:
                lines.append(
                    f"| {bucket} | {row.get('method')} | {row.get('role')} | "
                    f"{_fmt(row.get('accuracy'))} | {_fmt(row.get('kl'))} | "
                    f"{_fmt(row.get('ppl'))} | "
                    f"{_fmt(row.get('repair_inclusive_bpw'))} |"
                )
        lines.append("")
    if summary.get("quality_rows"):
        lines += [
            "**Generation-quality rows needed to read the compression result honestly**",
            "",
            "| method | state | acc | strict | loop | semantic loop | natural EOS | refusal |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in summary["quality_rows"]:
            lines.append(
                f"| {row.get('method')} | {row.get('state')} | "
                f"{_fmt(row.get('accuracy'))} | "
                f"{_fmt(row.get('strict_accuracy'))} | "
                f"{_fmt(row.get('loop_rate'))} | "
                f"{_fmt(row.get('semantic_loop_rate'))} | "
                f"{_fmt(row.get('natural_eos_rate'))} | "
                f"{_fmt(row.get('refusal_rate'))} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def replace_marked_region(text: str, content: str) -> str:
    """Replace the content between RESULTS_BEGIN/RESULTS_END markers."""
    begin = re.escape(RESULTS_BEGIN)
    end = re.escape(RESULTS_END)
    pattern = re.compile(begin + r".*?" + end, re.DOTALL)
    replacement = (
        RESULTS_BEGIN + "\n" + content.strip() + "\n" + RESULTS_END
    )
    out, count = pattern.subn(replacement, text, count=1)
    if count != 1:
        raise ValueError(
            f"expected exactly one {RESULTS_BEGIN}/{RESULTS_END} block")
    return out


def update_readme(path: str | Path, content: str) -> None:
    p = Path(path)
    p.write_text(replace_marked_region(p.read_text(), content))
