#!/usr/bin/env python3
"""Generate a compact results document from a bench_compress directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autowsp.results import (  # noqa: E402
    load_result_summary,
    render_results_markdown,
    update_readme,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate a Markdown results table from a bench_compress "
                    "directory (or a small evidence export containing "
                    "certified.json, bench_table.md and "
                    "top_tier_certificate.json).")
    ap.add_argument("bench_compress_dir")
    ap.add_argument("--out", required=True, help="Markdown file to write")
    ap.add_argument("--label", default=None,
                    help="result label (default: directory name)")
    ap.add_argument("--update-readme", default=None,
                    help="optional README path whose marked results block is "
                         "replaced with the same generated content")
    args = ap.parse_args(argv)
    label = args.label or Path(args.bench_compress_dir).name
    try:
        summary = load_result_summary(args.bench_compress_dir)
        content = render_results_markdown(summary, label)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content)
        if args.update_readme:
            update_readme(args.update_readme, content)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {out}")
    if args.update_readme:
        print(f"updated {args.update_readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
