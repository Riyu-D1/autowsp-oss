# SURVEY.md — quantization base for the compress lane (STEP 1)

Goal: pick a permissively-licensed, vendorable quantizer that real papers
report at 2-4 bits, to serve as the benchmark's quant baseline and the
substrate `autowsp_quant_repair` must beat at matched bits.

## License check (the hard filter)

| candidate | license | vendorable into this MIT repo? |
|---|---|---|
| HQQ (mobiuslabs/hqq) | Apache-2.0 | yes |
| AWQ (mit-han-lab/llm-awq) | MIT | code yes, but needs its CUDA kernels for a fair size/VRAM claim — deferred |
| GPTQ (IST-DASLab/gptq) | Apache-2.0 | yes, but calibration-data dependent + kernel glue for real packing — deferred |
| QuIP# (Cornell) | **GPL-3.0** | **no — licence-incompatible** |
| SpinQuant (Meta) | **CC-BY-NC** | **no — non-commercial** |
| bitsandbytes 4bit | MIT | runtime quantizer, not a packed-artifact compressor — deferred |
| TurboQuant (ICLR 2026 family) | no canonical permissive impl | clean-room reimplementation only |

## Published 2-4bit numbers (what the papers report, wikitext2 ppl,
Llama-family fp16 reference ~5-7)

- HQQ 4-bit g128: within ~0.1-0.3 ppl of GPTQ on Llama2-7B
  (HQQ paper, Table 2) — near-lossless at 4-bit without calibration.
- HQQ 2-bit g64: large but finite ppl hit (~15-25 range reported on 7B
  with optimized settings) — the regime where closed-form repair has
  room to show something.
- TurboQuant (rotation + Lloyd-Max scalar codes): reported competitive
  with vector-quant baselines at 2-4bit on KV-cache/weights; the
  rotation makes coordinates near-Gaussian so scalar codes approach
  vector-codebook quality.
- GPTQ/AWQ 4-bit g128: the reference operating point (~0.1-0.5 ppl hit);
  both need calibration data our protocol would have to declare.

## Choice

**HQQ (vendored `Quantizer` subset, Apache-2.0)** as the headline
baseline: zero-calibration (keeps the lane honest — no calib split
arguments), pure PyTorch (runs CPU bf16 in tests and Kaggle GPU),
≈GPTQ-class at 4-bit, and a real 2-bit regime for repair.

**TurboQuant (clean-room)** as the second baseline: seeded rotation +
Lloyd-Max codebook — covers the rotation-quantizer family without
touching SpinQuant/QuIP#'s licences.

The deferred registry entries (gptq, awq, quip_sharp, spinquant,
bitsandbytes) stay in `competitor_manifest` so the coverage field states
exactly which published baselines were NOT run and why.
