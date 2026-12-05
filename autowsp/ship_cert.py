"""Honest top-tier certificate for the compress lane.

Separate from — and never a substitute for — the hard
``autowsp_certified_win`` gate: per linear-bpw bucket of the compress
lane, where does the best AutoWSP method rank among all applied
methods and among *external* quantizers (non-AutoWSP, non-control) on
accuracy, KL and perplexity, and is the lead statistically meaningful
under the harness's own paired stats (clustered bootstrap CIs + exact
McNemar). ``unedited`` and matched controls are reported but never
counted as competitors.

Emitted automatically on every bench run: ``BenchRunner._assemble``
embeds it as ``report["top_tier_certificate"]``, ``write_bench`` writes
``top_tier_certificate.json`` / ``top_tier_certificate.md`` and
``to_markdown`` prints the section. Regenerate from a saved report:

    python -m autowsp.ship_cert <bench_dir>

``duplicate_edit_groups`` is the report-level guard against two
applied methods silently committing byte-identical weight deltas
(v13's ``autowsp_quant_repair`` ≡ ``autowsp_quant_repair_free``).
"""
import argparse
import json
import os
import sys
import time

from .core import diagnostics as dg
from .eval.stats import clustered_bootstrap_ci, mcnemar_pvalue

CERT_SCHEMA = "top_tier_certificate/v1"

#: Matched linear-bpw buckets — the single source of truth shared with
#: ``runner._compress_pareto`` (kept as ``_COMPRESS_BPW_BUCKETS`` there).
COMPRESS_BPW_BUCKETS = (
    ("~2.5", 2.0, 3.25),
    ("~4.25-4.5", 3.25, 4.625),
    ("~4.75-5.0", 4.625, 5.375),
)

#: Roles that never count as external competitors. ``unedited`` is the
#: fp16 reference decode; ``control`` rows are our own ablations.
NON_COMPETITOR_ROLES = {"autowsp", "control"}


def repair_inclusive_bpw(row: dict):
    """The honestly-deployed linear bpw: payload + packed repair factors.

    Bucket membership, ranking and certificate claims key on this — a
    row whose repair side-factors cost 7 extra bpw is not a 4-bit
    artifact (v15 ranked ``autowsp_quant_repair`` a ~4.25-4.5 champion
    on its 4.25 payload bpw while deploying 11.5). Falls back to the
    payload figure for legacy rows that predate the field (a row with
    no repair deploys exactly its payload bpw either way).
    """
    bpw = row.get("linear_bpw_with_repair")
    if bpw is None:
        bpw = row.get("linear_bpw")
    return bpw


def bpw_bucket_label(bpw) -> str | None:
    """The COMPRESS_BPW_BUCKETS label containing ``bpw``, or None when
    the row lands outside every bucket (an out-of-bucket control — it
    is reported in the lane tables but can claim no bucket win)."""
    if bpw is None:
        return None
    for label, lo, hi in COMPRESS_BPW_BUCKETS:
        if lo <= bpw < hi:
            return label
    return None

#: Footer on every emitted certificate and its markdown section.
CERT_NOTE = (
    "rank claims only — significance and the hard autowsp_certified_win "
    "gate are separate; 'external' excludes AutoWSP methods, matched "
    "controls and the unedited fp16 reference")

_ALPHA = 0.05


def _is_external(row: dict) -> bool:
    return row.get("role") not in NON_COMPETITOR_ROLES


def paired_compare(base_records, meth_records, light: bool = False):
    """Paired stats aligned on (problem_id, seed); CIs clustered by problem.

    ``light`` skips the clustered bootstraps (the expensive part) — the
    per-checkpoint partial reports get point estimates only. Returns the
    runner's ``_paired`` shape with compact ``acc_*`` keys.
    """
    def key(r):
        return (r.get("problem_id") or r.get("sample_id"), r.get("seed", 0))

    by_id = {key(r): r for r in meth_records}
    a_corr, b_corr, a_loop, b_loop = [], [], [], []
    cl_corr, cl_loop = [], []
    for r in base_records:
        o = by_id.get(key(r))
        if o is None:
            continue
        pid = r.get("problem_id") or r.get("sample_id")
        if r.get("correct") is not None and o.get("correct") is not None:
            a_corr.append(float(r["correct"]))
            b_corr.append(float(o["correct"]))
            cl_corr.append(pid)
        a_loop.append(float(r.get("status") == dg.LOOP))
        b_loop.append(float(o.get("status") == dg.LOOP))
        cl_loop.append(pid)
    b = sum(1 for x, y in zip(a_corr, b_corr) if x and not y)
    c = sum(1 for x, y in zip(a_corr, b_corr) if not x and y)
    if light:
        n = len(a_corr) or 1
        nl = len(a_loop) or 1
        acc = (sum(d2 - d1 for d1, d2 in zip(a_corr, b_corr)) / n,
               None, None)
        lp = (sum(d2 - d1 for d1, d2 in zip(a_loop, b_loop)) / nl,
              None, None)
    else:
        acc = clustered_bootstrap_ci(a_corr, b_corr, clusters=cl_corr)
        lp = clustered_bootstrap_ci(a_loop, b_loop, clusters=cl_loop)
    return {
        "n_paired": len(a_corr),
        "acc_diff": acc[0], "acc_diff_ci95": [acc[1], acc[2]],
        "loop_rate_diff": lp[0], "loop_rate_diff_ci95": [lp[1], lp[2]],
        "mcnemar": {"b": b, "c": c, "p": mcnemar_pvalue(b, c)},
    }


def duplicate_edit_groups(methods: dict) -> list:
    """Groups of applied methods sharing one ``applied.delta_sha256``.

    Two deployed methods with byte-identical weight deltas are not
    independent recipes — the report must say so, loudly. Returns a
    sorted list of groups (each a sorted name list); empty when clean.

    Scoped to ``state == "applied"`` rows: a vetoed row falls back to
    its quantize-only baseline, which can legitimately coincide with
    another row's artifact (e.g. its own no-repair control) — the veto
    label already says the row ships no recipe of its own, so the
    collision is not the silent-recipe-duplication failure this guard
    exists to catch (v13's two *applied* byte-identical rows still are).
    """
    by_delta = {}
    for name, row in (methods or {}).items():
        if row.get("state") != "applied":
            continue
        sha = ((row.get("applied") or {}).get("delta_sha256"))
        if sha:
            by_delta.setdefault(sha, []).append(name)
    return sorted(
        (sorted(ns) for ns in by_delta.values() if len(ns) > 1),
        key=lambda g: (-len(g), g))


def _metric_order(members, rows, metric):
    """Members sorted best-first on ``metric`` (acc desc; kl/ppl asc)."""
    if metric == "accuracy":
        return sorted(members,
                      key=lambda n: (-(rows[n].get("accuracy") or 0.0), n))
    return sorted(
        members,
        key=lambda n: (rows[n].get(metric)
                       if rows[n].get(metric) is not None else 1e18, n))


def _metric_entry(members, rows, metric, autowsp, external):
    order = _metric_order(members, rows, metric)
    aw_members = [n for n in order if n in autowsp]
    ext_members = [n for n in order if n in external]
    if not aw_members:
        return None
    best_aw = aw_members[0]
    better = (lambda n: (rows[n].get(metric) or 0.0)
              > (rows[best_aw].get(metric) or 0.0)) \
        if metric == "accuracy" else \
        (lambda n: (rows[n].get(metric) if rows[n].get(metric) is not None
                    else 1e18)
         < (rows[best_aw].get(metric)
            if rows[best_aw].get(metric) is not None else 1e18))
    return {
        "best_autowsp": best_aw,
        "value": rows[best_aw].get(metric),
        "autowsp_rank_overall": order.index(best_aw) + 1,
        "autowsp_rank_vs_external": (
            1 + sum(1 for n in ext_members if better(n))
            if ext_members else None),
        "autowsp_number1_vs_external": bool(
            ext_members and not any(better(n) for n in ext_members)),
        "best_external": ext_members[0] if ext_members else None,
        "best_external_value": (rows[ext_members[0]].get(metric)
                                if ext_members else None),
        "n_external": len(ext_members),
    }


def _fmt_ranks(entry):
    if entry is None:
        return None, None
    return entry["autowsp_rank_overall"], entry["autowsp_rank_vs_external"]


def _claim(label, champ, metrics, n_applied, external, comparisons,
           significant, sig_worse, fp16, rows, members):
    s = [
        f"at {label} repair-inclusive linear bpw, {n_applied} applied "
        f"methods ({len(external)} external):"
    ]
    acc = metrics["accuracy"]
    line = (f"  AutoWSP accuracy leader `{champ}` acc "
            f"{acc['value']:.3f} ranks #{acc['autowsp_rank_overall']} "
            f"of {n_applied} applied")
    if external:
        line += (f" and #{acc['autowsp_rank_vs_external']} vs the "
                 f"{len(external)} external quantizers (best external "
                 f"`{acc['best_external']}` "
                 f"{acc['best_external_value']:.3f})")
    if significant:
        line += ("; significant acc advantage over "
                 + ", ".join(f"`{n}`" for n in significant)
                 + " (paired McNemar p < 0.05)")
        if sig_worse:
            line += ("; significantly WORSE than "
                     + ", ".join(f"`{n}`" for n in sig_worse))
    elif sig_worse:
        line += ("; significantly WORSE than "
                 + ", ".join(f"`{n}`" for n in sig_worse)
                 + " (paired McNemar p < 0.05)")
    elif external:
        line += ("; NO acc advantage over any external method reaches "
                 "significance (all paired McNemar p > 0.05)")
    s.append(line + ".")
    kl = metrics["kl"]
    if kl and kl.get("value") is not None:
        line = (f"  on KL the best AutoWSP row `{kl['best_autowsp']}` "
                f"{kl['value']:.4f} ranks "
                f"#{kl['autowsp_rank_overall']} overall")
        if external:
            line += (f" / #{kl['autowsp_rank_vs_external']} vs external "
                     f"(best external `{kl['best_external']}` "
                     f"{kl['best_external_value']:.4f})")
        s.append(line + ".")
    ppl = metrics["ppl"]
    if ppl and ppl.get("value") is not None:
        line = (f"  on perplexity the best AutoWSP row "
                f"`{ppl['best_autowsp']}` {ppl['value']:.3f} ranks "
                f"#{ppl['autowsp_rank_overall']} overall")
        if external:
            line += (f" / #{ppl['autowsp_rank_vs_external']} vs external "
                     f"(best external `{ppl['best_external']}` "
                     f"{ppl['best_external_value']:.3f})")
        s.append(line + ".")
    if fp16.get("accuracy") is not None:
        scored = [rows[n] for n in members
                  if rows[n].get("accuracy") is not None]
        n_below = sum(1 for r in scored
                      if r["accuracy"] < fp16["accuracy"])
        if scored and n_below == len(scored):
            s.append(
                f"  every compressed row remains BELOW the unedited fp16 "
                f"reference (acc {fp16['accuracy']:.3f}, KL "
                f"{fp16['kl']:.4f}) — no compressed-tier rank is a claim "
                f"of fp16 parity.")
        else:
            s.append(
                f"  {len(scored) - n_below} compressed row(s) meet or "
                f"exceed the unedited fp16 reference (acc "
                f"{fp16['accuracy']:.3f}, KL {fp16['kl']:.4f}) — "
                f"compressed-tier ranks still do not imply fp16 parity.")
    return "\n".join(s)


def _bucket_certificate(label, lo, hi, members, rows, results, light,
                        fp16):
    autowsp = {n for n in members if rows[n].get("role") == "autowsp"}
    external = sorted(n for n in members if _is_external(rows[n]))
    controls = sorted(n for n in members
                      if rows[n].get("role") == "control")
    member_rows = [{
        "method": n,
        "role": rows[n].get("role"),
        "accuracy": rows[n].get("accuracy"),
        "kl": rows[n].get("kl"),
        "ppl": rows[n].get("ppl"),
        "linear_bpw": rows[n].get("linear_bpw"),
        "linear_bpw_with_repair": rows[n].get("linear_bpw_with_repair"),
    } for n in members]
    metrics = {
        m: _metric_entry(members, rows, m, autowsp, external)
        for m in ("accuracy", "kl", "ppl")
    }
    champ = metrics["accuracy"]["best_autowsp"]
    comparisons = {}
    significant = []
    sig_worse = []
    champ_records = (results.get(champ) or {}).get("records") or []
    for n in external:
        ext_records = (results.get(n) or {}).get("records") or []
        if not champ_records or not ext_records:
            continue
        p = paired_compare(ext_records, champ_records, light=light)
        comparisons[n] = {
            "acc_diff": p["acc_diff"],
            "acc_diff_ci95": p["acc_diff_ci95"],
            "n_paired": p["n_paired"],
            "mcnemar": p["mcnemar"],
        }
        if p["mcnemar"]["p"] < _ALPHA:
            if p["acc_diff"] > 0:
                significant.append(n)
            elif p["acc_diff"] < 0:
                sig_worse.append(n)
    best_kl_aw = metrics["kl"]["best_autowsp"]
    entry = {
        "bucket": label,
        "bpw_range": [lo, hi],
        "n_applied": len(members),
        "n_external": len(external),
        "members": member_rows,
        "external_methods": external,
        "control_methods": controls,
        "champion": champ,
        "autowsp_rank_overall": metrics["accuracy"]["autowsp_rank_overall"],
        "autowsp_rank_vs_external":
            metrics["accuracy"]["autowsp_rank_vs_external"],
        "autowsp_top3": metrics["accuracy"]["autowsp_rank_overall"] <= 3,
        "autowsp_number1_vs_external": {
            m: metrics[m]["autowsp_number1_vs_external"]
            for m in ("accuracy", "kl", "ppl")
        },
        "beats_all_external_on_kl": bool(
            best_kl_aw and external
            and all((rows[n].get("kl") is not None
                     and rows[best_kl_aw]["kl"] < rows[n]["kl"])
                    for n in external)),
        "metrics": metrics,
        "comparisons": comparisons,
        "significant_vs": significant,
        "significantly_worse_than": sig_worse,
        "claim": _claim(
            label, champ, metrics, len(members), external,
            comparisons, significant, sig_worse, fp16, rows, members),
    }
    return entry


def build_certificate(report: dict, light: bool = False) -> dict:
    """Compute the honest top-tier certificate from a bench report.

    Buckets every applied compress row by repair-inclusive linear bpw
    (``linear_bpw_with_repair`` — payload bpw is still reported per
    member, but no row may claim a bucket its deployed bytes do not fit)
    and, per bucket, ranks the best AutoWSP method against all applied
    members and against external quantizers only on accuracy / KL /
    perplexity; pairs the accuracy champion against each external
    method with the harness's clustered bootstrap CI + exact McNemar.
    ``light`` skips the bootstrap resamples (checkpoint reports).
    """
    rows = (report.get("compress") or {}).get("rows") or {}
    results = report.get("methods") or {}
    fp16 = (report.get("compress") or {}).get("fp16_reference") or {}
    buckets = {}
    for label, lo, hi in COMPRESS_BPW_BUCKETS:
        members = sorted(
            (n for n in rows
             if rows[n].get("state") == "applied"
             and repair_inclusive_bpw(rows[n]) is not None
             and lo <= repair_inclusive_bpw(rows[n]) < hi),
            key=lambda n: (-(rows[n].get("accuracy") or 0.0), n))
        if not members:
            continue
        n_external = sum(1 for n in members if _is_external(rows[n]))
        if not any(rows[n].get("role") == "autowsp" for n in members):
            buckets[label] = {
                "bucket": label,
                "bpw_range": [lo, hi],
                "n_applied": len(members),
                "n_external": n_external,
                "champion": None,
                "autowsp_present": False,
                "claim": f"at {label} repair-inclusive linear bpw: no "
                         "applied AutoWSP method — nothing to claim.",
            }
            continue
        buckets[label] = _bucket_certificate(
            label, lo, hi, members, rows, results, light, fp16)
    n1 = any(
        (b.get("metrics") or {}).get("accuracy", {}).get(
            "autowsp_number1_vs_external")
        for b in buckets.values())
    return {
        "schema": CERT_SCHEMA,
        "generated_by": "autowsp.ship_cert",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": report.get("model"),
        "benchmark": report.get("benchmark"),
        "seed": report.get("seed"),
        "splits": report.get("splits"),
        "fp16_reference": fp16 or None,
        "buckets": buckets,
        "headline": report.get("compress_headline"),
        "verdict": {
            "autowsp_number1_vs_external_on_accuracy": bool(n1),
            "note": CERT_NOTE,
        },
    }


def _f3(v):
    return "—" if v is None else f"{v:.3f}"


def certificate_markdown(cert: dict) -> str:
    """Markdown section for ``top_tier_certificate`` (bench_table.md)."""
    lines = ["## top-tier certificate (honest ship claims — NOT the "
             "certified-win gate)", ""]
    for label, b in (cert.get("buckets") or {}).items():
        if not b.get("autowsp_present", True):
            lines += [f"**{label} bpw** — {b.get('claim', 'no AutoWSP row')}",
                      ""]
            continue
        metrics = b.get("metrics") or {}
        n1 = [m for m in ("accuracy", "kl", "ppl")
              if (metrics.get(m) or {}).get("autowsp_number1_vs_external")]
        lines.append(
            f"**{label} bpw** — champion `{b['champion']}`: "
            f"acc rank #{b['autowsp_rank_overall']} of {b['n_applied']} "
            f"applied, #{b['autowsp_rank_vs_external']} vs "
            f"{b['n_external']} external; #1-vs-external on "
            f"{', '.join(n1) if n1 else 'none'}; "
            f"beats_all_external_on_kl={b['beats_all_external_on_kl']}")
        lines.append("| metric | best autowsp | value | rank overall | "
                     "rank vs external | best external | ext value |")
        lines.append("|---|---|---|---|---|---|---|")
        for m in ("accuracy", "kl", "ppl"):
            e = metrics.get(m)
            if not e:
                continue
            lines.append(
                f"| {m} | {e['best_autowsp']} | {_f3(e['value'])} | "
                f"{e['autowsp_rank_overall']} | "
                f"{e['autowsp_rank_vs_external']} | "
                f"{e['best_external'] or '—'} | "
                f"{_f3(e['best_external_value'])} |")
        lines.append("")
        wins = ", ".join(b.get("significant_vs") or []) or "none"
        losses = ", ".join(
            b.get("significantly_worse_than") or []) or "none"
        lines.append(f"significant acc wins vs external "
                     f"(McNemar p<.05): {wins}")
        lines.append(f"significant acc losses vs external: {losses}")
        lines.append("")
        lines += ["```", b.get("claim", ""), "```", ""]
    lines.append(f"note: {CERT_NOTE}")
    return "\n".join(lines)


def regenerate(bench_dir: str, table: bool = True) -> dict:
    """Rebuild the certificate (and bench_table.md) from a saved report.

    Refreshes ``duplicate_edit_groups`` on the loaded report first so
    the regenerated table also surfaces any byte-identical edit pair
    the original run shipped.
    """
    rp = os.path.join(bench_dir, "bench_report.json")
    with open(rp) as f:
        report = json.load(f)
    report["duplicate_edit_groups"] = duplicate_edit_groups(
        report.get("methods") or {})
    cert = build_certificate(report)
    report["top_tier_certificate"] = cert
    jp = os.path.join(bench_dir, "top_tier_certificate.json")
    with open(jp, "w") as f:
        json.dump(cert, f, indent=2, default=str)
    mp = os.path.join(bench_dir, "top_tier_certificate.md")
    with open(mp, "w") as f:
        f.write(certificate_markdown(cert) + "\n")
    if table:
        from .bench.runner import to_markdown
        tp = os.path.join(bench_dir, "bench_table.md")
        with open(tp, "w") as f:
            f.write(to_markdown(report) + "\n")
    return cert


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m autowsp.ship_cert",
        description="Regenerate the top-tier certificate (and "
                    "bench_table.md) from a bench_dir's "
                    "bench_report.json.")
    ap.add_argument("bench_dir")
    ap.add_argument("--no-table", action="store_true",
                    help="only write top_tier_certificate.{json,md}")
    args = ap.parse_args(argv)
    regenerate(args.bench_dir, table=not args.no_table)
    print(f"top_tier_certificate regenerated in {args.bench_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
