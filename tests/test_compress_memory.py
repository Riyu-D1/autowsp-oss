"""GPU-memory lifecycle regressions for the compress lane (Kaggle v10 fix).

The v10 T4 run lost 8/15 compress methods to ``OutOfMemoryError``:
per-method state that survived its window (the runner's device-side
weight snapshot, device-resident repair solves in the shared precomp
cache, packed manifests, trajectory captures and apply/revert
snapshots) accumulated ~14 GiB before the first repair row even ran.
Two contracts keep that class of bug out on CPU-only CI:

- **host-residency**: under the meta-device contract, every tensor the
  lane stashes across the prepare->score boundary — the run cache, the
  handle's apply/revert closures, meta, artifacts — must be a real host
  tensor, never a device-resident one. ``.cpu()`` materialises
  deterministic values under the contract, so anything still
  ``is_meta`` would have been VRAM on the T4.
- **window lifecycle**: the runner resets ``max_memory_allocated`` at
  the start of every prepare/score window and runs
  ``gc.collect()`` + ``torch.cuda.empty_cache()`` when it ends, so the
  events feed can log an honest per-window peak and a returning
  baseline — and a crashed/OOMed method leaves nothing behind for the
  next one.
"""

from __future__ import annotations

import inspect

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import autowsp.bench  # noqa: F401  (registers all adapter lanes)
from autowsp.bench import methods as bm
from autowsp.bench.compress import COMPRESS_ADAPTERS
from autowsp.bench.runner import BenchRunner
from autowsp.core import diagnostics as dg, patchfile
from autowsp.core.harness import ModelHarness
from autowsp.eval.splits import make_splits

from tests.conftest import CharTokenizer
from tests.test_bench_dtypes import ToyBench, NEUTRAL, _scripted_decode
from tests.test_compress_device_contract import (
    DeviceContract, _ctx, _meta_harness,
)


def _tiny(dtype):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    return Qwen2ForCausalLM(cfg).to(dtype)


def _harness(dtype=torch.bfloat16):
    return ModelHarness(
        model=_tiny(dtype), tokenizer=CharTokenizer(), device="cpu")


@pytest.fixture(autouse=True)
def toy_benchmark():
    from autowsp.benchmarks import BENCHMARKS

    BENCHMARKS["toy"] = ToyBench
    yield
    BENCHMARKS.pop("toy")


def _handle_freevars(handle):
    """Every value reachable through the handle's apply/revert closures."""
    found = {}
    for fn in (getattr(handle, "apply", None),
               getattr(handle, "revert", None)):
        if callable(fn):
            found.update(inspect.getclosurevars(fn).nonlocals)
    return found


#: Adapters covering every stateful surface: packed-only baselines, the
#: fp-capture + precomp repair path, the gptaq run-cache + trajectory
#: captures, and the program-search pool.
_RESIDENCY_ADAPTERS = (
    "quant_hqq_4bit",
    "quant_gptaq_4bit",
    "autowsp_quant_repair",
    "autowsp_quant_repair_med",
    "autowsp_gptaq_med_4bit",
    "autowsp_gptaq_plus_4bit",
    "autowsp_wsp_program",
)


@pytest.mark.parametrize("name", _RESIDENCY_ADAPTERS)
def test_no_device_state_survives_prepare(name, tmp_path):
    """Every tensor held past prepare is host-resident — never device.

    On the T4 each ``is_meta`` tensor here is VRAM held for the rest of
    the run; on meta it materialises deterministically, so a bare
    ``is_meta`` check is an exact stand-in for "pinned on the
    accelerator".
    """
    with DeviceContract():
        h = _meta_harness()
        ctx = _ctx(h, tmp_path)
        handle = COMPRESS_ADAPTERS[name]().prepare(ctx)

        leaks = []

        def walk(x, where):
            if isinstance(x, torch.Tensor):
                if x.is_meta:
                    leaks.append(
                        f"{where}: meta tensor {tuple(x.shape)} {x.dtype}")
                return
            if isinstance(x, dict):
                for k, v in x.items():
                    walk(v, f"{where}[{k!r}]")
            elif isinstance(x, (list, tuple, set)):
                for i, v in enumerate(x):
                    walk(v, f"{where}[{i}]")

        walk(getattr(ctx, "_fp_state_cache", {}), "ctx._fp_state_cache")
        walk(handle.meta, "handle.meta")
        walk(handle.artifacts, "handle.artifacts")
        walk(_handle_freevars(handle), "handle.closure")
        assert not leaks, (
            f"{name} pins device-resident tensors past prepare:\n  "
            + "\n  ".join(leaks[:20]))


def test_method_windows_reset_peak_and_collect(monkeypatch, tmp_path):
    """reset_peak + empty_cache + gc bracket every method window — and a
    crashed prepare cannot poison the next method's memory or row."""
    calls = {"reset": 0, "empty": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats",
        lambda *a, **k: calls.__setitem__("reset", calls["reset"] + 1))
    monkeypatch.setattr(
        torch.cuda, "empty_cache",
        lambda *a, **k: calls.__setitem__("empty", calls["empty"] + 1))
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda *a, **k: 1234.5e6)

    class _Crasher:
        name = "crasher_stub"
        group = "method"
        lane = "compress"
        role = "autowsp"

        def prepare(self, ctx):
            raise RuntimeError("simulated OOM mid-prepare")

    bm.ADAPTERS["crasher_stub"] = _Crasher
    try:
        h = _harness(torch.bfloat16)
        _scripted_decode(h)
        fp0 = patchfile.model_sha256(h.model)
        pool = ToyBench.load(12)
        splits = make_splits(pool, train=6, val=3, test=3, seed=0)
        runner = BenchRunner(
            h, benchmark="toy", splits=splits,
            methods=["unedited", "crasher_stub", "quant_hqq_4bit"],
            model_id="tiny/mem", seed=0, storage_dir=str(tmp_path),
            max_new_tokens=48, rollout_tokens=24, ngram=8,
            ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
            base_logits=dg.sequence_logits(h, NEUTRAL),
            trials=1, refusal_n=1, method_time_budget=60.0,
        )
        report = runner.run()
    finally:
        bm.ADAPTERS.pop("crasher_stub", None)

    rows = report["methods"]
    # the crashed prepare produced an error row, and the method after it
    # still prepared + scored cleanly — the exact v10 failure mode
    assert "simulated OOM" in rows["crasher_stub"]["error"]
    assert "error" not in rows["quant_hqq_4bit"]
    assert report["weights_integrity"] is True
    assert patchfile.model_sha256(h.model) == fp0
    # every method that reached a window (all 3, no phase exhaustion)
    # got a peak reset at window start and a collect at window end —
    # 3 prepare windows + 3 score windows
    assert calls["reset"] >= 6
    assert calls["empty"] >= 6
    # per-window peak lands on the score row (honest demand, not a
    # monotonically rising cumulative number)
    assert rows["quant_hqq_4bit"]["vram_mb"] == 1234.5


def test_weight_snapshot_host_side(tmp_path):
    """The runner's mid-write-restore snapshot is a host tensor dict —
    the previous device clone held ~1 GiB of VRAM through every method
    window."""
    h = _harness(torch.bfloat16)
    pool = ToyBench.load(6)
    splits = make_splits(pool, train=2, val=2, test=2, seed=0)
    runner = BenchRunner(
        h, benchmark="toy", splits=splits,
        methods=["unedited", "quant_hqq_4bit"],
        model_id="tiny/mem", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=16, rollout_tokens=8, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(h, NEUTRAL),
        trials=1, refusal_n=1, method_time_budget=60.0,
    )
    snap = runner._weight_snapshot()
    assert snap and all(v.device.type == "cpu" for v in snap.values())
    assert runner._weights_match(snap)


# --- host-RAM lifecycle (the v12 fix: v11's host-side caches OOMed the lane) ----


def _tensor_bytes(x, seen=None):
    """Sum the bytes of every distinct tensor reachable through
    dict/list/tuple/set structure (object attributes are intentionally
    not walked — the lane cache and handle closures are dict-shaped)."""
    seen = set() if seen is None else seen
    total = 0
    if isinstance(x, torch.Tensor):
        if id(x) not in seen:
            seen.add(id(x))
            total += x.numel() * x.element_size()
    elif isinstance(x, dict):
        for v in x.values():
            total += _tensor_bytes(v, seen)
    elif isinstance(x, (list, tuple, set)):
        for v in x:
            total += _tensor_bytes(v, seen)
    return total


#: The exact Kaggle compress-phase method list — every stateful surface
#: in the lane (packed gptaq runs + trajectory captures, repair solves,
#: fp calibration, ordinary packed baselines).
def _kaggle_lane():
    from autowsp.bench.phases import PHASE_PRESETS

    return PHASE_PRESETS["compress"]["methods"].split(",")


def test_host_state_returns_to_baseline_across_lane(tmp_path):
    """v12 contract: host state returns to baseline between methods.

    The v11 compress lane was SIGKILLed on a ~29 GB host because
    per-method state accumulated across the 15-method list: trajectory
    captures + packed codes per gptaq spec (~2.5 GiB each, ~6 specs),
    lane-shared repair-precomp Q factors (~GiB-scale per calibration
    source), fp32 solve outputs retained in apply closures, and one
    fp calibration store per signature.

    On the tiny model the same objects are MB-scale, so the check is
    *reachable tensor bytes* in the lane cache + handle closures at
    every method boundary — a leaked store shows up exactly here even
    where allocator arenas hide it from RSS itself.
    """
    h = _harness(torch.bfloat16)
    _scripted_decode(h)
    pool = ToyBench.load(12)
    splits = make_splits(pool, train=6, val=3, test=3, seed=0)
    methods = _kaggle_lane()
    runner = BenchRunner(
        h, benchmark="toy", splits=splits, methods=methods,
        model_id="tiny/mem", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=32, rollout_tokens=16, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(h, NEUTRAL),
        trials=1, refusal_n=1,
    )
    timeline = []

    def probe(name, ph):
        cache = getattr(runner.ctx, "_fp_state_cache", {}) or {}
        runs = {
            k: v for k, v in cache.items()
            if isinstance(k, tuple) and k[0] == "gptaq_run"
        }
        timeline.append({
            "name": name, "ph": ph,
            "cache_bytes": _tensor_bytes(cache),
            "handle_bytes": _tensor_bytes({
                n: _handle_freevars(hd)
                for n, hd in (runner.handles or {}).items()}),
            "capture_specs": sorted(
                k for k, v in runs.items() if v.get("captures")),
            "n_fp_calib": sum(
                1 for k in cache
                if isinstance(k, tuple) and k[0] == "fp_calib"),
            "n_fp_orig": sum(
                1 for k in cache
                if isinstance(k, tuple) and k[0] == "fp_orig"),
        })

    report = runner.run(on_method=probe)
    rows = report["methods"]
    errored = {n: r.get("error") for n, r in rows.items()
               if "error" in r}
    assert not errored, f"lane errored on the tiny model: {errored}"
    assert report["weights_integrity"] is True

    # v14: a spec's trajectory captures may legitimately cross a
    # prepare boundary — but only while a LATER trajectory-consuming
    # repair still needs them (``autowsp_quant_repair`` is the second
    # reader of the headline's rotated-GPTAQ captures). The last
    # consumer drops the store inside its own prepare, so captures
    # must be gone from its "prepared" event onward.
    from autowsp.bench.compress import _GPTAQRepair
    traj_consumers = [
        i for i, n in enumerate(methods)
        if isinstance(bm.ADAPTERS.get(n), type)
        and issubclass(bm.ADAPTERS[n], _GPTAQRepair)
        and getattr(bm.ADAPTERS[n], "repair_from_trajectory", False)]
    last_consumer = max(traj_consumers, default=-1)

    for e in timeline:
        idx = methods.index(e["name"])
        captures_allowed = idx < last_consumer or (
            idx == last_consumer and e["ph"] != "prepared")
        if not captures_allowed:
            assert not e["capture_specs"], (
                f"{e['name']} {e['ph']}: trajectory captures retained "
                f"for {e['capture_specs']} past the last consumer "
                f"({methods[last_consumer]})")
        assert e["n_fp_calib"] <= 1, (e["name"], e["ph"])
        assert e["n_fp_orig"] <= 1, (e["name"], e["ph"])
        if e["ph"] == "scored":
            hd = (runner.handles or {}).get(e["name"])
            assert hd is None or hd.apply is None, (
                f"{e['name']}: apply closure still held after scoring")

    # every handle released post-score: no closure tensors at lane end
    assert timeline[-1]["handle_bytes"] == 0
    # the lane's retained store stays bounded end-to-end — under v11 the
    # same probe grew monotonically past ~150 MB on this tiny model
    # (5 specs x ~9 MB captures + ~18 MB Q factors per repair sweep)
    peak = max(e["cache_bytes"] for e in timeline)
    final = timeline[-1]["cache_bytes"]
    assert peak <= 32 * 1024 * 1024, f"lane cache peaked at {peak} B"
    assert final <= 32 * 1024 * 1024, f"lane cache ended at {final} B"


def test_run_one_writes_report_incrementally(monkeypatch, tmp_path):
    """run_one checkpoints bench_report/table + certified.json after
    every scored method and logs rss_mb/rss_peak_mb on every method
    event — the v11 SIGKILL left zero artifacts because the report was
    written only at the end."""
    import argparse
    import importlib.util
    import json
    import os

    import autowsp.bench

    spec = importlib.util.spec_from_file_location(
        "run_bench", os.path.join(
            os.path.dirname(__file__), "..", "kaggle", "run_bench.py"))
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)

    writes = []
    orig_write = autowsp.bench.write_bench
    monkeypatch.setattr(
        autowsp.bench, "write_bench",
        lambda report, out: writes.append(out) or orig_write(report, out))

    h = _harness(torch.bfloat16)
    _scripted_decode(h)
    pool = ToyBench.load(12)
    splits = {"train": pool[:6], "val": pool[6:9], "test": pool[9:12]}
    methods = ["unedited", "quant_hqq_4bit", "autowsp_quant_repair"]
    args = argparse.Namespace(
        model_id="tiny/smoke", seed=0, max_new_tokens=32,
        rollout_tokens=16, ngram=8, trials=1, synthetic=False,
        decode_seeds=1, budget_lanes=None, refusal_n=1,
        method_budget_s=None, deadline=None)
    events = []
    out = str(tmp_path / "out")
    rb.run_one(
        h, "toy", splits, methods, args, out,
        lambda ev, **kw: events.append((ev, kw)))

    # one checkpoint per scored method + the final write
    assert len(writes) >= 1 + len(methods)
    for fname in ("bench_report.json", "bench_table.md",
                  "certified.json"):
        assert os.path.exists(os.path.join(out, fname)), fname
    method_events = [kw for ev, kw in events if ev == "method"]
    assert any(e["phase"] == "scored" for e in method_events)
    # rss fields ride on every method event — peak via getrusage works
    # on Linux and macOS; current VmRSS requires /proc (Kaggle/Linux)
    for e in method_events:
        assert "rss_peak_mb" in e
    if os.path.exists("/proc/self/status"):
        assert all("rss_mb" in e for e in method_events)
    report = json.loads(
        open(os.path.join(out, "bench_report.json")).read())
    assert report["methods"]["autowsp_quant_repair"]["n"] == 3
