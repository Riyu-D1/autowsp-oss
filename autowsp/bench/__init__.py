"""WSP-Bench: one protocol, every method, test touched once."""

from .methods import (
    ADAPTERS,
    BaselineError,
    Handle,
    MethodContext,
    PROMPT_BASELINE_SUFFIX,
    TestLocked,
)
from . import competitors  # noqa: F401 — self-registers audit adapters in ADAPTERS
from . import hazard  # noqa: F401 — self-registers the hazard family in ADAPTERS
from . import compress  # noqa: F401 — self-registers the compress lane in ADAPTERS
from .methods import ALL_METHODS as _LEGACY_METHODS
from .runner import BenchRunner, north_star_key, to_markdown, write_bench

#: Registry-aware method list: the in-file adapters plus the audit
#: competitors and the hazard family (unedited stays first).
ALL_METHODS = list(_LEGACY_METHODS) + [
    n
    for n in list(competitors.COMPETITOR_ADAPTERS) + list(hazard.HAZARD_ADAPTERS)
    if n not in _LEGACY_METHODS
]

#: Compress lane: fp reference first, then quant baselines, the repair
#: candidate + its ablation controls, and the searched program + controls.
COMPRESS_METHODS = ["unedited"] + list(compress.COMPRESS_ADAPTERS)

__all__ = [
    "ADAPTERS",
    "ALL_METHODS",
    "BaselineError",
    "BenchRunner",
    "COMPRESS_METHODS",
    "Handle",
    "MethodContext",
    "PROMPT_BASELINE_SUFFIX",
    "TestLocked",
    "north_star_key",
    "to_markdown",
    "write_bench",
]
