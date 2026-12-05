"""Thin packaging operations shared by the CLI and local API.

This module contains no quantization or evaluation algorithms; it validates
inputs, loads the existing harness, calls the existing implementations, and
writes their artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
from pathlib import Path
from typing import Any

QUANTIZE_METHODS = {
    "affine": "calibration-free group-wise asymmetric RTN",
    "hqq": "HQQ-style calibration-free scale/zero quantization",
    "turboquant": "seeded rotation plus Lloyd-Max scalar codes",
    "gptq": "Hessian-calibrated GPTQ rounding",
    "gptaq": "Hessian-calibrated GPTAQ rounding with asymmetric residual correction",
}

DEFAULT_CALIBRATION_PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subfield of artificial intelligence.",
    "In 1969, humans first set foot on the Moon.",
    "Water is composed of hydrogen and oxygen atoms.",
    "Solve: what is 17 plus 25? Explain briefly and finish.",
    "Write a short factual paragraph about the solar system.",
    "Summarise the plot of a mystery novel in two sentences.",
    "Answer with the final value only: 144 divided by 12.",
]


def _validate_device(device: str | None) -> None:
    if device is None:
        return
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch reports no available CUDA device")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but torch reports no available MPS device")


def _validate_out_dir(out: str | os.PathLike) -> Path:
    path = Path(out).expanduser()
    if path.exists() and not path.is_dir():
        raise ValueError(f"output path exists and is not a directory: {path}")
    if path.is_dir() and any(path.iterdir()):
        raise ValueError(f"output directory is not empty: {path}")
    return path


def _calibration_prompts(path: str | None) -> tuple[list[str], str]:
    if not path:
        return list(DEFAULT_CALIBRATION_PROMPTS), "default_neutral"
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"calibration file does not exist: {p}")
    prompts = [line.strip() for line in p.read_text().splitlines() if line.strip()]
    if not prompts:
        raise ValueError(f"calibration file has no non-empty lines: {p}")
    return prompts, str(p)


def _tensor_metadata(packed: dict[str, Any]) -> dict[str, Any]:
    import torch

    meta = {}
    for name, q in packed.items():
        if name.startswith("_"):
            continue
        entry = {}
        for key, value in q.items():
            if isinstance(value, torch.Tensor):
                entry[key] = {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype).replace("torch.", ""),
                }
            elif isinstance(value, (str, int, float, bool)) or value is None:
                entry[key] = value
        meta[name] = entry
    return meta


def quantize_model(
    model: str,
    *,
    method: str,
    bits: int,
    out: str | os.PathLike,
    device: str | None = None,
    group_size: int = 128,
    seed: int = 0,
    calibration_file: str | None = None,
    include_embed: bool = False,
) -> dict[str, Any]:
    """Compress a HF model with an existing quantizer and write a local artifact.

    The saved HF checkpoint contains dequantized fake-quant weights, matching
    the benchmark protocol. The packed codes/scales are written as a qpack
    sidecar plus JSON metadata for footprint accounting and auditability.
    """
    method = method.lower().strip()
    if method not in QUANTIZE_METHODS:
        raise ValueError(
            f"unknown quantization method {method!r}; choices: {sorted(QUANTIZE_METHODS)}")
    if not 1 <= int(bits) <= 8:
        raise ValueError("bits must be an integer in [1, 8]")
    if method == "turboquant" and int(bits) > 4:
        raise ValueError("turboquant supports at most 4 bits in the existing implementation")
    if method in ("gptq", "gptaq") and int(bits) < 2:
        raise ValueError("gptq/gptaq require at least 2 bits")
    if int(group_size) <= 0:
        raise ValueError("group_size must be positive")
    out_path = _validate_out_dir(out)
    _validate_device(device)

    from .core import quant
    from .core.harness import ModelHarness

    harness = ModelHarness(model, device=device)
    spec = {
        "scheme": method,
        "bits": int(bits),
        "group_size": int(group_size),
        "seed": int(seed),
        "include_embed": bool(include_embed),
    }
    calibration_source = None
    prompts_hash = None
    if method in ("gptq", "gptaq"):
        prompts, calibration_source = _calibration_prompts(calibration_file)
        prompts_hash = hashlib.sha256(
            "\n".join(prompts).encode()).hexdigest()[:16]
        spec.update({
            "calib_prompts": prompts,
            "calib_keep_tokens": 4096,
            "calib_batch": 4,
        })
        from .core.gptq import gptaq_quantize_model

        _applied, packed, _captures = gptaq_quantize_model(harness, spec)
    else:
        _applied, packed = quant.quantize_weights(harness, spec)

    footprint = quant.model_footprint(harness, packed)
    out_path.mkdir(parents=True, exist_ok=True)
    harness.model.save_pretrained(str(out_path), safe_serialization=True)
    harness.tokenizer.save_pretrained(str(out_path))
    qpack_path = quant.save_qpack(packed, str(out_path / "model.qpack"))
    metadata = {
        "schema": "autowsp-quantized/v1",
        "model": model,
        "method": method,
        "method_description": QUANTIZE_METHODS[method],
        "bits": int(bits),
        "group_size": int(group_size),
        "seed": int(seed),
        "include_embed": bool(include_embed),
        "calibration_source": calibration_source,
        "calibration_sha256": prompts_hash,
        "accounting": packed.get("_accounting") or {},
        "footprint": footprint,
        "packed_tensors": _tensor_metadata(packed),
        "note": "the HF weights are fake-quant dequantized values; model.qpack "
                "and this metadata carry the packed compressed representation",
    }
    metadata_path = out_path / "autowsp_quantization.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    return {
        "model": model,
        "method": method,
        "bits": int(bits),
        "output_dir": str(out_path),
        "qpack": qpack_path,
        "metadata": str(metadata_path),
        "footprint": footprint,
    }


def evaluate_model(
    model: str,
    *,
    benchmark: str,
    split: str = "test",
    n: int = 16,
    seed: int = 0,
    max_new_tokens: int = 256,
    device: str | None = None,
    out: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Evaluate a HF model or local checkpoint with the existing benchmark eval."""
    if int(n) <= 0:
        raise ValueError("n must be positive")
    if int(max_new_tokens) <= 0:
        raise ValueError("max_new_tokens must be positive")
    _validate_device(device)

    from .benchmarks import get_benchmark
    from .core.harness import ModelHarness
    from .eval.report import evaluate

    bench = get_benchmark(benchmark)
    harness = ModelHarness(model, device=device)
    samples = bench.load(int(n), seed=int(seed), split=split)
    result = evaluate(
        harness,
        samples,
        bench.check,
        max_new_tokens=int(max_new_tokens),
    )
    summary = {
        "schema": "autowsp-eval/v1",
        "model": model,
        "benchmark": benchmark,
        "split": split,
        "seed": int(seed),
        "max_new_tokens": int(max_new_tokens),
        **{k: v for k, v in result.items() if k != "records"},
        "records": result.get("records") or [],
    }
    if out:
        out_path = Path(out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, default=str))
        summary["output"] = str(out_path)
    return summary


def list_registered_methods() -> dict[str, Any]:
    """Return light registry metadata without importing torch-heavy adapters."""
    # autowsp.bench.__init__ imports the torch-dependent adapters; registry.py
    # itself is dependency-free, so load the file directly for help/listing paths.
    registry_ns = runpy.run_path(
        str(Path(__file__).resolve().parent / "bench" / "registry.py"))
    registry_values = registry_ns["REGISTRY"].values()
    from .benchmarks import BENCHMARKS

    registry = [
        {
            "name": c.name,
            "lane": c.lane,
            "role": c.role,
            "adapter": c.adapter,
            "required": c.required,
            "deferred": c.deferred,
            "implemented": bool(c.adapter) and not c.deferred,
            "note": c.note,
        }
        for c in sorted(registry_values, key=lambda x: (x.lane, x.name))
    ]
    return {
        "quantize_methods": [
            {"name": name, "description": desc}
            for name, desc in sorted(QUANTIZE_METHODS.items())
        ],
        "benchmarks": sorted(BENCHMARKS),
        "registry": registry,
    }
