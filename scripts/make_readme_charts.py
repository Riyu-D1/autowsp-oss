#!/usr/bin/env python3
"""Build the README compression-results chart from preserved v18 evidence.

The numbers are read from docs/results/v18/top_tier_certificate.json, not
hard-coded here.  The chart deliberately shows each row's repair-inclusive
linear bpw because bucket peers are matched by bucket, not bit-identical
external budgets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DISPLAY_NAMES = {
    "autowsp_v18_4bit": "AutoWSP v18 4-bit",
    "autowsp_v18_3bit": "AutoWSP v18 3-bit",
    "quant_gptq_4bit": "GPTQ 4-bit",
    "quant_gptaq_4bit": "GPTAQ 4-bit",
    "quant_hqq_4bit": "HQQ 4-bit",
    "quant_turboquant_4bit": "TurboQuant 4-bit",
    "quant_hqq_2bit": "HQQ 2-bit",
    "quant_gptq_2bit": "GPTQ 2-bit",
    "quant_gptaq_2bit": "GPTAQ 2-bit",
    "quant_hqq_3bit": "HQQ 3-bit",
    "quant_turboquant_2bit": "TurboQuant 2-bit",
}

PANELS = [
    ("~4.25-4.5", "AutoWSP 4.250 bpw — high-tier bucket"),
    ("~2.5", "AutoWSP 3.138 bpw — low-bit bucket"),
]


def _bpw(member: dict) -> float | None:
    value = member.get("linear_bpw_with_repair")
    if value is None:
        value = member.get("linear_bpw")
    return value


def _display_name(method: str) -> str:
    return DISPLAY_NAMES.get(method, method.replace("quant_", "").replace("_", " "))


def _bucket_rows(cert: dict, label: str) -> list[dict]:
    bucket = (cert.get("buckets") or {}).get(label) or {}
    significant = set(bucket.get("significant_vs") or [])
    rows = []
    for member in bucket.get("members") or []:
        if member.get("role") not in {"autowsp", "baseline"}:
            continue
        method = member.get("method")
        rows.append(
            {
                "method": method,
                "name": _display_name(method),
                "role": member.get("role"),
                "accuracy": float(member.get("accuracy")),
                "kl": float(member.get("kl")),
                "ppl": float(member.get("ppl")),
                "bpw": float(_bpw(member)),
                "significant": method in significant,
            }
        )
    rows.sort(key=lambda row: (-row["accuracy"], row["bpw"], row["name"]))
    return rows


def make_chart(cert_path: Path, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # docs utility only; not a package dependency
        raise SystemExit(
            "matplotlib is required to rebuild this chart; install it in your "
            "documentation environment and re-run scripts/make_readme_charts.py"
        ) from exc

    cert = json.loads(cert_path.read_text())
    fp16 = cert.get("fp16_reference") or {}
    fp_acc = fp16.get("accuracy")
    n_test = int((cert.get("splits") or {}).get("test") or 96)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.6, 7.2),
        gridspec_kw={"width_ratios": [5, 6], "wspace": 0.48},
    )
    autowsp_color = "#d55e00"  # colorblind-safe vermillion
    external_color = "#0072b2"  # colorblind-safe blue
    fp_color = "#444444"

    for ax, (bucket_label, title) in zip(axes, PANELS):
        rows = _bucket_rows(cert, bucket_label)
        if not rows:
            ax.axis("off")
            continue
        y = list(range(len(rows)))
        labels = []
        for row in rows:
            marker = " *" if row["significant"] else ""
            labels.append(f"{row['name']}{marker}")
        colors = [
            autowsp_color if row["role"] == "autowsp" else external_color
            for row in rows
        ]
        values = [row["accuracy"] for row in rows]
        ax.barh(y, values, color=colors, height=0.62, alpha=0.92)
        ax.set_yticks(y, labels=labels, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, max(0.32, (fp_acc or 0) + 0.035))
        ax.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
        ax.grid(axis="x", color="#dddddd", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("MATH-500 test accuracy")
        if fp_acc is not None:
            ax.axvline(
                fp_acc,
                color=fp_color,
                linestyle="--",
                linewidth=1.4,
                alpha=0.9,
            )
        for yi, row in zip(y, rows):
            correct = int(round(row["accuracy"] * n_test))
            exact_count = abs((correct / n_test) - row["accuracy"]) < 1e-8
            acc_text = f"{correct}/{n_test}" if exact_count else f"{row['accuracy']:.4f}"
            ax.text(
                row["accuracy"] + 0.004,
                yi,
                f"{acc_text} · {row['bpw']:.3f} bpw",
                va="center",
                fontsize=9,
                color="#222222",
            )
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)

    fig.suptitle(
        "AutoWSP v18 compression accuracy in matched bpw buckets",
        fontsize=16,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    fig.text(
        0.02,
        0.915,
        f"{cert.get('model')} · MATH-500 test split · n={n_test} · "
        "bar labels show correct answers and exact repair-inclusive bpw",
        fontsize=10,
        color="#444444",
    )
    fig.text(
        0.02,
        0.022,
        "Externals sit in the same certified bucket, not always at a bit-identical budget. "
        "* marks external rows over which AutoWSP's accuracy lead reaches paired McNemar p<0.05.\n"
        "Dashed line: fp16 unedited reference (0.292). autowsp_certified_win is false: "
        "no compressed row reaches fp16, and most accuracy leads are not statistically significant.",
        fontsize=9.2,
        color="#333333",
    )
    fig.subplots_adjust(left=0.18, right=0.985, top=0.84, bottom=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cert",
        type=Path,
        default=Path("docs/results/v18/top_tier_certificate.json"),
        help="top-tier certificate JSON used as the numeric source",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/img/results-v18-compression.png"),
        help="PNG output path",
    )
    args = parser.parse_args()
    make_chart(args.cert, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
