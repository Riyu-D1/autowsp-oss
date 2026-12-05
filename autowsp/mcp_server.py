"""FastMCP server exposing the AutoWSP runtime as MCP tools (stdio).

The tool surface matches the choice protocol: the runtime diagnoses,
searches, and reports candidates; the connected client calls
``autowsp_apply_candidate`` with its choice. Free-form weight editing is
gone — the search owns the edit.
"""

from __future__ import annotations

import argparse

from mcp.server.fastmcp import FastMCP

from .core.harness import DEFAULT_MODEL_ID, ModelHarness
from .runtime import WSPRuntime

mcp = FastMCP("autowsp")
_runtime: WSPRuntime | None = None


def init_runtime(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    harness: ModelHarness | None = None,
    benchmark: str = "math500",
    device: str | None = None,
    max_new_tokens: int = 256,
) -> WSPRuntime:
    """(Re)create the global runtime. ``harness`` allows an in-memory model."""
    global _runtime
    _runtime = WSPRuntime(
        model_id,
        harness=harness,
        benchmark=benchmark,
        device=device,
        max_new_tokens=max_new_tokens,
    )
    return _runtime


def _rt() -> WSPRuntime:
    global _runtime
    if _runtime is None:
        init_runtime()
    return _runtime


# --- MCP tools -------------------------------------------------------------


def autowsp_diagnose(
    num_samples: int = 24, val_samples: int = 8, test_samples: int = 16
) -> dict:
    """Load fixed-seed splits and diagnose the unedited model on train.

    Returns accuracy, loop/timeout rates, base perplexity, and direction
    separation — the failure stats the rest of the flow builds on.
    """
    rt = _rt()
    if rt.splits is None:
        rt.load_splits(train=num_samples, val=val_samples, test=test_samples)
    return rt.diagnose()


def autowsp_run_search(n_trials: int = 20, space_override: dict | None = None) -> str:
    """Run the TPE edit search and return the <=1 KB candidate report.

    Calling again with ``space_override`` continues the same study with a
    narrowed space (the supervisor's "search_more" path).
    """
    rt = _rt()
    rt.run_search(n_trials, space_override=space_override)
    return rt.candidates_report()


def autowsp_apply_candidate(
    choice_idx: int, allow_refusal_drop: bool = False
) -> dict:
    """Commit candidate ``choice_idx``: apply, then guardrail + safety check."""
    return _rt().commit_choice(choice_idx, allow_refusal_drop=allow_refusal_drop)


def autowsp_run_evaluation(split: str = "val", num_samples: int | None = None) -> dict:
    """Evaluate the current weights on a split (train/val/test)."""
    return _rt().evaluate_split(split, num_samples)


def autowsp_doctor() -> dict:
    """No-LLM health check: loop/timeout/termination rates, ppl, recipes."""
    return _rt().doctor()


def autowsp_final_report(path: str = "report.json") -> dict:
    """Run the once-only test-split eval and write the full report."""
    rt = _rt()
    rep = rt.final_report(path=path)
    return {
        "path": path,
        "edited": rep["edited"] and {
            k: v for k, v in rep["edited"].items() if k != "records"
        },
        "stats": rep["paired_stats_vs_unedited"],
    }


for _fn in (
    autowsp_diagnose,
    autowsp_run_search,
    autowsp_apply_candidate,
    autowsp_run_evaluation,
    autowsp_doctor,
    autowsp_final_report,
):
    mcp.add_tool(_fn)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="autowsp serve")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--benchmark", default="math500")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args(argv)
    init_runtime(
        args.model,
        benchmark=args.benchmark,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
    mcp.run()  # stdio


if __name__ == "__main__":
    main()
