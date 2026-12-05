"""Evaluation protocol: fixed-seed splits, paired statistics, baselines.

The runtime owns evaluation end to end. Test data is touched exactly once,
at the end of a run, and every report carries the baselines so an edit is
never credited for what a decode setting would have done anyway.
"""

from .report import (
    BASELINE_CONFIGS,
    assemble_report,
    evaluate,
    paired_stats,
    run_baselines,
    run_side_checks,
    write_report,
)
from .splits import make_splits
from .stats import (
    clustered_bootstrap_ci,
    holm_adjust,
    mcnemar_power_exact,
    mcnemar_pvalue,
    mcnemar_required_n,
    paired_bootstrap_ci,
    spearman,
    wilson_ci,
)

__all__ = [
    "BASELINE_CONFIGS",
    "assemble_report",
    "clustered_bootstrap_ci",
    "evaluate",
    "holm_adjust",
    "mcnemar_power_exact",
    "mcnemar_pvalue",
    "mcnemar_required_n",
    "paired_bootstrap_ci",
    "paired_stats",
    "run_baselines",
    "run_side_checks",
    "spearman",
    "wilson_ci",
    "write_report",
    "make_splits",
]
