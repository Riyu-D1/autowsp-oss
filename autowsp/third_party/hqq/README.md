# Vendored: HQQ (Half-Quadratic Quantization)

Upstream: https://github.com/dropbox/hqq (formerly mobiusml/hqq)
License: Apache-2.0 — see `LICENSE` in this directory.
Pinned commit: `d88a488ec8aa2d58362ef2038a52bca862db2e74` (2026-02-26)
Author: Dr. Hicham Badri @Mobius Labs GmbH

## What this is

An extracted subset of `hqq/core/` — the weight-quantization algorithm
only. Files `optimize.py`, `bitpack.py`, and `utils.py` are verbatim.
`quantize.py` is truncated to the `Quantizer` class
(`quantize`/`dequantize`/`to_inplace`/`to_ooplace`/`cpu`/`cuda`):
`HQQLinear`, `HQQBackend`, the hqq_aten/CUDA glue, `patch_linear`, and
the `termcolor` + safetensor-type imports were removed because the bench
only needs the tensor-level quantize/dequantize math.

HQQ performs calibration-free weight quantization: asymmetric affine
quantization on a fixed integer grid plus a few iterations of a
half-quadratic proximal solver that re-fits (scale, zero) to minimise
the Lp (p≈0.7) reconstruction error — no gradients, no data.

## Modifications vs upstream

- `quantize.py`: truncated after `Quantizer.cpu()`; removed the
  `termcolor` and `encode/decode_safetensor_type` imports (only used by
  the omitted classes). No algorithmic changes.
- `optimize.py`, `bitpack.py`, `utils.py`: unmodified.
- `__init__.py`: new; re-exports `Quantizer`.

Used by `autowsp.core.quant` (`scheme="hqq"`) for the
`quant_hqq_4bit`/`quant_hqq_2bit` bench baselines.
