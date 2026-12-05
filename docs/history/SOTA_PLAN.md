# SOTA plan — reproduce, then beat (branch `path-sota`)

Goal: faithfully reproduce the strongest *reproducible* method on each of
the bench's two lanes (compression: accuracy/KL at matched bits on
Qwen2.5-0.5B; edit/math: MATH-500 accuracy gain from a weight edit), then
improve each with WSP ops + TurboQuant, on a bits budget, on a Kaggle
T4/P100 in <4h. This file records the picks, the evidence, and the
reproduction criteria.

## Compression lane — pick: GPTAQ (+ GPTQ control)

**GPTAQ** (Li et al., "GPTAQ: Efficient Finetuning-Free Quantization via
Asymmetric Calibration", ICML 2025 — arXiv:2504.02692) is the strongest
finetuning-free weight quantizer that is honestly reproducible in this
bench:

- **Mechanism**: GPTQ's per-column rounding with error feedback, plus a
  second correction term for *asymmetric calibration*: it measures the
  input drift `ΔX = X_fp − X_quant` accumulated by already-quantized
  layers and adds a residual correction to the quantizer's error
  propagation, `P = α · triu(ΔXXᵀ Uᵀ, 1) U` where `U` is the upper
  Cholesky factor of the damped Hessian inverse `H⁻¹` and `H = 2XXᵀ/n`
  is built on the quantized-trajectory inputs. When `ΔX = 0` it reduces
  exactly to GPTQ — so GPTQ comes for free as the same code path with
  `dXXT = None`.
- **Published numbers** (paper/abstract + reference results): on W4A4
  Llama-3-8B WikiText-2 PPL 7.37 vs GPTQ 7.80; Llama-3-70B 6.93 vs GPTQ
  9.44 (both +QuaRot). On W3 weight-only Llama-3-8B-Instruct, 63.8% avg
  accuracy — +2.4% over AWQ, +1.3% over GPTQ. At W2A4 the gap to GPTQ
  is largest (20–90% PPL reductions on Llama-2/3 families).
- **Reference code**: `github.com/Intelligent-Computing-Lab-Panda/GPTAQ`.
  The repo has **no LICENSE file** (GitHub API `"license": null`) → we do
  **not** vendor it. The implementation in `autowsp/core/gptq.py` is a
  clean-room reimplementation from the paper's equations (§3.2,
  Algorithm 1), with the public source used only to double-check
  conventions (Cholesky orientation, damping, the residual term's sign).
- **Feasibility**: closed-form, calibration-only. For the 0.5B: ~1 fp
  capture pass + 4 forwards/layer (24 layers × 4 input positions) of
  calibration forwards + per-tensor Cholesky solves — seconds on a T4,
  ~10–15 min on CPU for the smoke. Fits the 4h cap easily.

### Reproduction criteria (compress)

1. **Identity**: `dXXT = None` and `alpha = 0` must produce the
   GPTQ update exactly — the same code path quantizes both.
2. **Direction**: at 2-bit on Qwen2.5-0.5B, `quant_gptaq_2bit` must
   out-accuracy `quant_gptq_2bit` on the bench (the paper's consistent
   sign of effect; the 2-bit regime is where asymmetric drift dominates).
3. **Near-lossless at 4-bit**: `quant_gptaq_4bit` should land within a
   small PPL gap of the fp16 reference on the neutral corpus (published
   W4 gaps are ~0.1–0.5 PPL).
4. Report what actually happens; if 2–3 fail we say so in SOTA_REPORT.md.

### Improvement: `autowsp_gptaq_plus`

- **+TurboQuant** (`autowsp_gptaq_rot_*`): quantize `W·R` instead of `W`
  with a seeded orthogonal `R` (the TurboQuant rotation) and un-rotate
  after dequantize. This is incoherence processing — literally the
  QuaRot-style combination the GPTAQ paper itself evaluates in Appendix B.
- **+WSP** (`autowsp_gptaq_wsp_*`): the existing closed-form low-rank
  repair `Δ* = (EX)Xᵀ(XXᵀ + λI)⁻¹` on the GPTAQ-dequantized weights,
  calibrated on the GPTAQ driver's own quantized-trajectory inputs
  (better fidelity than fp inputs), trust radius + KL/PPL veto.
- **All three** (`autowsp_gptaq_plus_{2,4}bit`): rotation + GPTAQ +
  repair. Ablation table at 2-bit: `{quant_gptaq_2bit (SOTA),
  autowsp_gptaq_rot_2bit (+TQ), autowsp_gptaq_wsp_2bit (+WSP),
  autowsp_gptaq_plus_2bit (all)}`; at 4-bit: `{quant_gptaq_4bit,
  autowsp_gptaq_plus_4bit}`.
- **Bits budget**: nominal bit width is the leaderboard bucket (the
  lane's matched-bits rule); the repair side-patch bytes are counted in
  `bits_per_weight`/`size_vs_fp16` exactly like the existing repair
  methods — honestly reported, never hidden.

### What was *not* picked, and why

- **QTIP** — trellis-coded quantization needs the Viterbi/triton decode
  machinery for a faithful reproduction; a pure-PyTorch re-do inside the
  4h budget would be a caricature, not a reproduction.
- **AQLM** — additive codebook training + beam search per layer; the
  published numbers come from long optimization + PV-tuning. Not a
  closed-form reproduction under the time cap.
- **EfficientQAT / PV-tuning** — gradient training, not finetuning-free
  calibration; the lane's protocol is fake-quant + closed-form.
- **QuIP#** — GPL-3.0 (incompatible with this MIT repo; already declared
  in the registry).
- **SpinQuant / QuaRot** — CC-BY-NC; the TurboQuant rotation covers the
  rotation family permissively.
- **AWQ** — MIT-licensed but needs its custom CUDA kernels for a fair
  packed comparison; its mechanism is partially covered by GPTAQ's
  activation-aware framing. Stays deferred in the registry.
- **HQQ** — already vendored; the closest-permissible zero-calibration
  baseline, retained as a must-beat row.

## Edit/math lane — pick: AlphaEdit

**AlphaEdit** (Fang et al., "AlphaEdit: Null-Space Constrained Knowledge
Editing for Language Models", ICLR 2025 **Outstanding Paper** —
arXiv:2410.02355) is the current state of the locate-then-edit art:

- **Mechanism**: MEMIT's closed-form key→value update, but the update is
  constrained to the *null space* of the preserved-key subspace. With
  `P` = projector onto `span(preserved keys)⊥`, `K` = edit keys,
  `R` = target residuals, `C_e` = covariance of previously-inserted keys
  (0 for a one-shot edit), `L2` a small ridge:

  ```
  upd = (P (K Kᵀ + C_e) + L2·I)⁻¹ (P K Rᵀ)
  ```

  Because `P` projects the right-hand side, every update direction lies
  in the preserved keys' null space → the edit provably cannot move the
  preserved outputs (`ΔW·k_p = 0`), which is the published explanation
  for its lower side-effect profile.
- **Published numbers**: +36.7% average improvement over prior
  locate-then-edit editors across editing metrics/models (paper
  abstract); ICLR 2025 oral.
- **Reference code**: `github.com/jianghoucheng/AlphaEdit`, **MIT
  license** — vendorable. The upstream codebase is a large multi-model
  editing framework that assumes ≥A40-48GB; the portable artifact is the
  update rule itself, so we do a clean-room reimplementation of the
  update equation (verified line-by-line against `AlphaEdit_main.py`)
  on our lane's data surface rather than vendoring the framework.
- **Feasibility**: the update is a `K×K` linear solve on the same Gram
  matrices `memit_like`/`autowsp_wot` already collect — identical data
  passes, ~seconds per candidate. Fully inside the 4h cap.

### Adaptation mapping (our lane → AlphaEdit's terms)

| AlphaEdit (factual edits)      | Our lane (loop→clean edit)                     |
|--------------------------------|-------------------------------------------------|
| preserved keys (wiki corpus)   | clean-state inputs `X_c` (non-loop positions)   |
| edit keys `K`                  | loop-state inputs `X_l` (repeated n-grams)      |
| target residuals `R`           | `μ_c − y` per loop position (same mean-match as `memit_like`) |
| preserved covariance `C_p`     | `G_c = X_cᵀX_c` from the shared cross surface   |
| inserted-keys covariance `C_e` | 0 (single-round edit)                           |

The solve happens on the edited-column subspace (top-k contrast columns,
same selection as WOT/memit): `P_C` is the projector of `G_c` restricted
to those columns, `deltas = solve(P_C·G_l + L2·I, P_C·B)`.

### Reproduction criteria (math lane)

1. **Null-space property** (the paper's theorem, checkable exactly):
   `‖ΔW·X_c‖` restricted to the preserved subspace ≈ 0 for `alphaedit`,
   measurably >0 for `memit_like` on the same data.
2. **Direction**: `alphaedit` should preserve the clean state better
   than `memit_like` at matched target (the published mechanism) — the
   test asserts the projector math, the bench measures the outcome.
3. If `alphaedit` does not beat `memit_like` on MATH-500 we record it
   honestly — the certification gate still makes it a must-beat
   baseline, which is the task's point: our *plus* must beat the real
   thing, not a strawman.

### Improvement: `autowsp_alphaedit_plus`

- **+WSP** (`autowsp_alphaedit_wot`): replace the mean-match target
  `μ_c − y` with the WOT transport residual `T(y) − y` inside the
  AlphaEdit solve — null-space protection on a better target.
- **+TurboQuant** (`autowsp_alphaedit_tq`): the deployed edit patch is
  the column deltas `[K, d_out]`; store them TurboQuant-4bit (rotation +
  Lloyd-Max), apply the decompressed patch — a ~4× smaller edit artifact
  at honestly-reported patch bytes.
- **All three** (`autowsp_alphaedit_plus`): transport target +
  null-space solve + compressed patch.
- Ablation table: `{alphaedit (SOTA), autowsp_alphaedit_wot (+WSP),
  autowsp_alphaedit_tq (+TQ), autowsp_alphaedit_plus (all)}` — same
  surface, same columns, same gates; only the named component differs.

### What was *not* picked, and why

- **MEMIT** — strictly older; already represented by `memit_like` on the
  identical surface. AlphaEdit subsumes it.
- **ROME** — single-edit, strictly weaker than MEMIT-class methods.
- **Task vectors / TIES / DARE** — require a fine-tuned donor checkpoint
  to merge *from*; none exists for Qwen2.5-0.5B-math, so there's no
  honest baseline to reproduce.
- **ReFT / LoFiT** — activation interventions / trained low-rank
  adapters, not a closed-form weight edit; outside the lane's protocol
  (and LoFiT needs per-task trained heads).
- **UltraEdit** — already declared in the registry via the
  `autowsp_hazard_onestep` control (same one-step family).

## Lane wiring

- `quant_gptaq_2bit`, `quant_gptaq_4bit`, `alphaedit` — registry
  `role="baseline"`, `required=True`: the must-beat SOTA. If one errors
  on Kaggle the lane's certified flag is *blocked*, not silently
  downgraded.
- `quant_gptq_2bit` — the GPTQ control (the existing deferred `gptq`
  registry entry now maps to a real adapter; `required=False` — a failure
  must not block, but when it completes the plus rows must beat it too).
- All `autowsp_gptaq_*` / `autowsp_alphaedit_*` rows — `role="autowsp"`.
- New phase preset `sota_math` (0.5B, test=96, trials=24, 4h): the
  edit-lane SOTA session — alphaedit family + the core competitor set —
  sized under the cap the way `compress` already is. The existing
  `math`/`compress`/`transfer` presets are untouched for comparability.

## Known adaptations from upstream (honesty section)

- GPTAQ upstream quantizes on CUDA with per-layer sequential capture;
  we reproduce the same capture semantics (fp inputs once, then
  quantized-trajectory inputs per input position per layer) in pure
  PyTorch on whatever device the harness lives on.
- Upstream GPTAQ uses QuaRot's `WeightQuantizer` minmax grid; ours uses
  the same asymmetric minmax rule on dynamically-updated group weights
  — equivalent grids, our packed-schema output.
- AlphaEdit upstream edits fact-association MLP layers in GPT/Llama with
  100k-key preserved statistics; we use the lane's own loop/clean
  surface (the preserved = clean population) and the same update
  equation restricted to the edited-column subspace. A mechanism-faithful
  reproduction, not a port of the request-format pipeline.
