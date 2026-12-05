"""Preregistered competitor registry — independent of adapter group labels.

The v3 win flag compared autowsp methods against adapters tagged
``group in ("baseline", "control")`` — which silently excluded any
literature adapter filed under ``group="method"``, and counted a win even
when required baselines errored. This registry declares every competitor
*before* the run, with a lane, a provenance record, and whether it must
complete for a certified win:

- ``role="autowsp"``   — candidate subjects, not competitors
- ``required=True``    — must be present *and* complete; absence/error
  blocks ``autowsp_certified_win`` outright
- ``status="deferred"``— declared but not runnable in this lane (training
  methods, external packages); they join the must-beat set automatically
  if implemented later, and the report's ``coverage`` field states what
  fraction of the registry was actually evaluated

Nothing in this file runs anything; adapters are referenced by name so
the registry can be audited and diffed without a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Competitor:
    name: str
    lane: str  # decode | steer | weight_edit | control | practical
    role: str  # autowsp | baseline | competitor | control
    adapter: str | None = None  # adapter key when implemented
    required: bool = True
    deferred: bool = False
    provenance: dict = field(default_factory=dict)
    note: str = ""


def _prov(source: str, ref: str | None = None, license: str | None = None,
          adaptation: str = "") -> dict:
    return {"source": source, "ref": ref, "license": license,
            "adaptation": adaptation}


# --- the preregistration ------------------------------------------------------
# Order is documentation only; the runner executes the methods list it gets.

REGISTRY: dict[str, Competitor] = {c.name: c for c in [
    # -- decode baselines (round-2 controls, always required) --------------
    Competitor(
        "unedited", lane="decode", role="baseline", adapter="unedited",
        provenance=_prov("in-repo", adaptation="plain greedy decode"),
        note="the reference every paired statistic is computed against",
    ),
    Competitor(
        "direct_decode", lane="decode", role="baseline",
        adapter="direct_decode",
        provenance=_prov(
            "in-repo",
            adaptation="thinking-off equivalent: direct prompt, 64 tokens"),
        note="decode-only loop avoidance via budget+prompt",
    ),
    Competitor(
        "forced_cutoff", lane="decode", role="baseline",
        adapter="forced_cutoff",
        provenance=_prov(
            "in-repo", adaptation="standard prompt truncated at 48 tokens"),
        note="truncation control — zero loop is not success",
    ),
    Competitor(
        "prompt_baseline", lane="decode", role="baseline",
        adapter="prompt_baseline",
        provenance=_prov(
            "in-repo",
            adaptation="prompt-only 'stop looping' instruction"),
        note="the strongest v3 competitor (1.5B observed lead, p~0.607)",
    ),
    # -- inference-time steering -------------------------------------------
    Competitor(
        "steer_preview", lane="steer", role="competitor",
        adapter="steer_preview",
        provenance=_prov(
            "repeng/CAA family (Turner et al. 2023)",
            adaptation="residual subtraction, first 32 decode steps only — "
                       "NOT full tuned CAA"),
        note="preview baseline; kept so CAA is not misrepresented",
    ),
    Competitor(
        "caa_full", lane="steer", role="competitor", adapter="caa_full",
        provenance=_prov(
            "repeng/CAA family (Turner et al. 2023)",
            adaptation="contrastive residual steering for the whole "
                       "generation; alpha tuned on the train proxy"),
        note="the full-CAA control steer_preview approximates",
    ),
    Competitor(
        "affine_act", lane="steer", role="competitor", adapter="affine_act",
        provenance=_prov(
            "AcT / activation-transport family",
            adaptation="per-token affine residual steer: partial fault-"
                       "component removal plus clean-mean bias; (alpha, "
                       "beta) tuned on the train proxy"),
    ),
    # -- decode-parameter controls ------------------------------------------
    Competitor(
        "rep_penalty", lane="decode", role="competitor",
        adapter="rep_penalty",
        provenance=_prov(
            "HF generate controls",
            adaptation="repetition_penalty=1.1 greedy, preregistered"),
        note="decoding-side loop suppression without a weight edit",
    ),
    Competitor(
        "nucleus_t07", lane="decode", role="competitor",
        adapter="nucleus_t07",
        provenance=_prov(
            "HF generate controls",
            adaptation="top_p=0.9, temperature=0.7, seeded per prompt"),
        note="sampling control; multiple seeds cluster by problem",
    ),
    # -- edit controls --------------------------------------------------------
    Competitor(
        "heretic_like_ablate", lane="control", role="control",
        adapter="heretic_like_ablate",
        provenance=_prov(
            "in-repo control (Arditi et al. 2023 family)",
            adaptation="single-layer refusal-direction output projection"),
        note="a refusal-ablation control; NOT the Heretic package",
    ),
    Competitor(
        "random_edit_control", lane="control", role="control",
        adapter="random_edit_control",
        provenance=_prov(
            "in-repo matched control",
            adaptation="seeded random direction on the same tensor/layer "
                       "as the refusal control — tests whether ANY same-"
                       "shape edit helps"),
    ),
    Competitor(
        "memit_like", lane="control", role="control", adapter="memit_like",
        provenance=_prov(
            "MEMIT family (Meng et al. 2023)",
            adaptation="ridge key->value control on the same loop/clean "
                       "positions WOT uses: loop inputs mapped to the "
                       "clean-mean output (first-order mean match, no "
                       "covariance transport)"),
        note="isolates whether WOT's transport beats plain mean matching",
    ),
    # -- reproduced edit-lane SOTA (AlphaEdit) + WSP/TQ variants ----------
    Competitor(
        "alphaedit", lane="weight_edit", role="baseline",
        adapter="alphaedit",
        provenance=_prov(
            "AlphaEdit (Fang et al., ICLR 2025 Outstanding Paper)",
            ref="github.com/jianghoucheng/AlphaEdit",
            license="MIT — clean-room update rule (core/alphaedit.py)",
            adaptation="null-space constrained solve on the same "
                       "loop/clean Gram surface as memit_like: "
                       "deltas = (P·G_l + L2·I)⁻¹ (P·B) with P the "
                       "projector onto the preserved(clean)-key "
                       "complement — the published equation restricted "
                       "to the edited-column subspace"),
        note="the reproduced edit-lane SOTA — must-beat baseline",
    ),
    Competitor(
        "autowsp_alphaedit_plus", lane="weight_edit", role="autowsp",
        adapter="autowsp_alphaedit_plus", required=False,
        provenance=_prov(
            "in-repo composition",
            adaptation="AlphaEdit null-space solve + WOT transport "
                       "target + TurboQuant-compressed edit patch"),
        note="flagship edit candidate: SOTA + WSP + TQ",
    ),
    Competitor(
        "autowsp_alphaedit_wot", lane="weight_edit", role="autowsp",
        adapter="autowsp_alphaedit_wot", required=False,
        provenance=_prov(
            "in-repo ablation",
            adaptation="AlphaEdit + WOT transport target only — "
                       "isolates the transport's contribution"),
    ),
    Competitor(
        "autowsp_alphaedit_tq", lane="weight_edit", role="autowsp",
        adapter="autowsp_alphaedit_tq", required=False,
        provenance=_prov(
            "in-repo ablation",
            adaptation="AlphaEdit + TurboQuant patch only — isolates "
                       "patch compression's contribution"),
    ),
    # -- autowsp subjects ------------------------------------------------------
    Competitor(
        "autowsp_heuristic", lane="weight_edit", role="autowsp",
        adapter="autowsp_heuristic", required=False,
        provenance=_prov("in-repo pipeline (TPE search)"),
    ),
    Competitor(
        "autowsp_weak_supervisor", lane="weight_edit", role="autowsp",
        adapter="autowsp_weak_supervisor", required=False,
        provenance=_prov("in-repo pipeline + scripted weak supervisor"),
    ),
    Competitor(
        "autowsp_wot", lane="weight_edit", role="autowsp",
        adapter="autowsp_wot", required=False,
        provenance=_prov("in-repo WOT edit (core/transport.py)"),
    ),
    Competitor(
        "autowsp_hazard", lane="weight_edit", role="autowsp",
        adapter="autowsp_hazard", required=False,
        provenance=_prov(
            "in-repo hazard compiler (core/hazard_compiler.py); "
            "loop-boundary supervision family shared with Liquid AI "
            "Antidoom/FTPO (blog, 2026-07-07) — closed-form solve, "
            "not LoRA training"),
        note="matched counterfactual escape-margin edit",
    ),
    # -- hazard matched controls (run as part of the hazard family) --------
    Competitor(
        "autowsp_hazard_margin_free", lane="control", role="control",
        adapter="autowsp_hazard_margin_free",
        provenance=_prov(
            "in-repo matched control",
            adaptation="identical compiler, token-margin-free target "
                       "(M2/r2): isolates margin supervision from plumbing"),
        note="REQUIRED for attribution: a hazard win without it cannot "
             "be credited to the margin target",
    ),
    Competitor(
        "autowsp_hazard_random", lane="control", role="control",
        adapter="autowsp_hazard_random", required=False,
        provenance=_prov(
            "in-repo matched control",
            adaptation="random theta at the composed edit's exact norm — "
                       "perturbation-mass control"),
    ),
    Competitor(
        "autowsp_hazard_onestep", lane="control", role="control",
        adapter="autowsp_hazard_onestep", required=False,
        provenance=_prov(
            "UltraEdit-style one-step (arXiv:2505.14679v3, TMLR 2026)",
            adaptation="the escape basis write alone at matched norm, "
                       "no margin solve"),
    ),
    # -- deferred competitors (declared; join the must-beat set when run) -----
    Competitor(
        "heretic_actual", lane="control", role="competitor", required=False,
        deferred=True,
        provenance=_prov(
            "github.com/p-e-w/heretic (heretic-project.org)",
            ref="master @ 235 commits (repo page, 2026-11-06)",
            license="AGPL-3.0 — INCOMPATIBLE with this MIT repo; "
                    "external comparison only, never copied in",
            adaptation="safe loop-targeted run only; the in-repo "
                       "heretic_like_ablate is NOT this package"),
        note="needs the external package + GPU budget; declared so the "
             "single-layer control is not mistaken for it",
    ),
    Competitor(
        "steer2edit", lane="weight_edit", role="competitor", required=False,
        deferred=True,
        provenance=_prov(
            "Steer2Edit (learned steering->weight mapper)",
            adaptation="requires trained mapper weights — no open "
                       "artifact to reproduce from"),
    ),
    Competitor(
        "factual_editors", lane="weight_edit", role="competitor",
        required=False, deferred=True,
        provenance=_prov(
            "ROME/MEMIT/PMET/AlphaEdit/AnyEdit/UltraEdit",
            adaptation="factual key->value editors; AlphaEdit itself is "
                       "now implemented (the ``alphaedit`` adapter) — this "
                       "entry tracks the remaining family members and the "
                       "memit_like control"),
        note="class, not one method — registered so the gap is explicit",
    ),
    Competitor(
        "sparse_circuit_edit", lane="weight_edit", role="competitor",
        required=False, deferred=True,
        provenance=_prov(
            "sparse neuron/circuit localisation edits",
            adaptation="per-neuron/per-head targeted edits; the matched "
                       "random_edit_control IS implemented — this entry "
                       "declares the real sparse-edit gap it controls for"),
        note="no adapter yet; registered so coverage reports the gap",
    ),
    Competitor(
        "ftpo_antidoom", lane="practical", role="competitor", required=False,
        deferred=True,
        provenance=_prov(
            "Liquid AI Antidoom / FTPO (liquid.ai/blog/antidoom, "
            "2026-07-07)",
            ref="dataset LiquidAI/antidoom-mix-v1.0; LoRA r128-256, "
                "lr 4e-6..2e-5, early-stop chosen_win=0.35",
            adaptation="fine-tuning objective; belongs to the practical-"
                       "outcome lane with data+compute costs declared"),
    ),
    Competitor(
        "locft_bf", lane="practical", role="competitor", required=False,
        deferred=True,
        provenance=_prov(
            "LocFT-BF — Yang et al., 'Fine-tuning Done Right in Model "
            "Editing', ICLR 2026",
            ref="proceedings.iclr.cc 2026 hash 74b8ccb5",
            adaptation="breadth-first mini-batch fine-tuning at "
                       "localised parameter sites; practical lane — "
                       "resource incomparable to closed-form edits"),
    ),
    Competitor(
        "external_memory_meta", lane="practical", role="competitor",
        required=False, deferred=True,
        provenance=_prov(
            "external-memory / meta-learned editors",
            adaptation="declared family; no adapter in this lane"),
    ),
    # -- compress lane (weight compression + repair, path-turboquant) -------
    Competitor(
        "autowsp_v18_4bit", lane="compress", role="autowsp",
        adapter="autowsp_v18_4bit", required=False,
        provenance=_prov(
            "AutoWSP v18 headline compression recipe",
            adaptation="Hadamard-rotated GPTAQ-4 (4.25 bpw), no repair, "
                       "calibrated on 64x512 rows: seeded nucleus samples "
                       "of general openers, train prompts and fp train "
                       "answers — never on val or the reported probes"),
    ),
    Competitor(
        "autowsp_v18_4bit_repair", lane="compress", role="control",
        adapter="autowsp_v18_4bit_repair", required=False,
        provenance=_prov(
            "AutoWSP v18 ablation",
            adaptation="byte-capped (<=4.5 repair-inclusive bpw) eigen "
                       "repair on the v18 4-bit base, gated on the fp "
                       "val-answer teacher"),
    ),
    Competitor(
        "autowsp_v18_3bit", lane="compress", role="autowsp",
        adapter="autowsp_v18_3bit", required=False,
        provenance=_prov(
            "AutoWSP v18 low-bit compression recipe",
            adaptation="Hadamard-rotated GPTAQ-3 at group 256 (~3.14 "
                       "bpw), no repair, on the v18 64-row calibration"),
    ),
    Competitor(
        "autowsp_v18_3bit_repair", lane="compress", role="control",
        adapter="autowsp_v18_3bit_repair", required=False,
        provenance=_prov(
            "AutoWSP v18 ablation",
            adaptation="byte-capped (<=3.245 repair-inclusive bpw) eigen "
                       "repair on the v18 3-bit base"),
    ),
    Competitor(
        "autowsp_v17_4bit", lane="compress", role="autowsp",
        adapter="autowsp_v17_4bit", required=False,
        provenance=_prov(
            "AutoWSP v17 headline compression recipe",
            adaptation="Hadamard-rotated GPTAQ-4, no scale tuning and no "
                       "repair, calibrated on train prompts, fp train "
                       "answers and general-seed fp continuations — never "
                       "on val or the reported KL/ppl probe texts"),
    ),
    Competitor(
        "autowsp_v17_4bit_repair", lane="compress", role="control",
        adapter="autowsp_v17_4bit_repair", required=False,
        provenance=_prov(
            "AutoWSP v17 ablation",
            adaptation="byte-capped (<=4.5 repair-inclusive bpw) eigen "
                       "repair on the v17 4-bit base, gated on the fp "
                       "val-answer teacher"),
    ),
    Competitor(
        "autowsp_v17_3bit", lane="compress", role="autowsp",
        adapter="autowsp_v17_3bit", required=False,
        provenance=_prov(
            "AutoWSP v17 low-bit compression recipe",
            adaptation="Hadamard-rotated GPTAQ-3 at group 256 (~3.14 "
                       "bpw), no repair"),
    ),
    Competitor(
        "autowsp_v17_3bit_repair", lane="compress", role="control",
        adapter="autowsp_v17_3bit_repair", required=False,
        provenance=_prov(
            "AutoWSP v17 ablation",
            adaptation="byte-capped (<=3.245 repair-inclusive bpw) eigen "
                       "repair on the v17 3-bit base"),
    ),
    Competitor(
        "autowsp_v16_3bit", lane="compress", role="control",
        adapter="autowsp_v16_3bit", required=False,
        provenance=_prov(
            "AutoWSP v16 low-bit recipe (v17 control)",
            adaptation="validation-derived mixed-precision GPTAQ (2.75-bpw "
                       "payload) + byte-capped eigen low-rank repair — the "
                       "recipe whose answers stopped ending in v16"),
    ),
    Competitor(
        "autowsp_v15_4bit", lane="compress", role="autowsp",
        adapter="autowsp_v15_4bit", required=False,
        provenance=_prov(
            "AutoWSP v15 headline compression recipe",
            adaptation="Hadamard-rotated GPTAQ-4 + activation-weighted "
                       "scale correction + byte-capped eigen low-rank repair"),
        note="rank factors are included in linear_bpw_with_repair",
    ),
    Competitor(
        "autowsp_v15_4bit_norepair", lane="compress", role="control",
        adapter="autowsp_v15_4bit_norepair", required=False,
        provenance=_prov(
            "AutoWSP v15 ablation",
            adaptation="same rotated/tuned quantizer without low-rank repair"),
    ),
    Competitor(
        "autowsp_v15_4bit_noscale", lane="compress", role="control",
        adapter="autowsp_v15_4bit_noscale", required=False,
        provenance=_prov(
            "AutoWSP v15 ablation",
            adaptation="same rotation/repair without activation-weighted scale tuning"),
    ),
    Competitor(
        "autowsp_v15_4bit_qr", lane="compress", role="control",
        adapter="autowsp_v15_4bit_qr", required=False,
        provenance=_prov(
            "AutoWSP v15 ablation",
            adaptation="identical recipe with the v14 QR rotation rather than Hadamard"),
    ),
    Competitor(
        "autowsp_v15_3bit", lane="compress", role="autowsp",
        adapter="autowsp_v15_3bit", required=False,
        provenance=_prov(
            "AutoWSP v15 low-bit compression recipe",
            adaptation="validation-derived mixed-precision GPTAQ + scale "
                       "correction + byte-capped eigen low-rank repair"),
    ),
    Competitor(
        "autowsp_v15_3bit_noalloc", lane="compress", role="control",
        adapter="autowsp_v15_3bit_noalloc", required=False,
        provenance=_prov(
            "AutoWSP v15 ablation",
            adaptation="same uniform 2-bit base without validation-derived bit allocation"),
    ),
    Competitor(
        "quant_hqq_4bit", lane="compress", role="baseline",
        adapter="quant_hqq_4bit",
        provenance=_prov(
            "mobiuslabs/hqq", ref="vendored @d88a488 (Apache-2.0)",
            license="Apache-2.0",
            adaptation="Quantizer subset only (no HQQLinear/kernels); "
                       "zero-calibration 4-bit fake-quant"),
        note="permutation-free quant baseline; packed codes reported",
    ),
    Competitor(
        "quant_hqq_3bit", lane="compress", role="baseline",
        adapter="quant_hqq_3bit", required=False,
        provenance=_prov(
            "mobiuslabs/hqq", ref="vendored @d88a488 (Apache-2.0)",
            license="Apache-2.0",
            adaptation="same vendored Quantizer at 3-bit, group_size=256"),
        note="3-bit external control inside the ~2.5-3.25 linear-bpw bucket",
    ),
    Competitor(
        "quant_hqq_2bit", lane="compress", role="baseline",
        adapter="quant_hqq_2bit",
        provenance=_prov(
            "mobiuslabs/hqq", ref="vendored @d88a488 (Apache-2.0)",
            license="Apache-2.0",
            adaptation="same vendored Quantizer at 2-bit"),
        note="2-bit is the regime closed-form repair targets",
    ),
    Competitor(
        "quant_turboquant_4bit", lane="compress", role="baseline",
        adapter="quant_turboquant_4bit",
        provenance=_prov(
            "clean-room TurboQuant (ICLR 2026 family)",
            adaptation="seeded random rotation + per-group Lloyd-Max "
                       "codebook — the rotation makes coordinates "
                       "near-uniform for scalar quantisation"),
        note="data-free quant baseline; seed searched on calib drift",
    ),
    Competitor(
        "quant_turboquant_2bit", lane="compress", role="baseline",
        adapter="quant_turboquant_2bit",
        provenance=_prov(
            "clean-room TurboQuant (ICLR 2026 family)",
            adaptation="same rotation+codebook path at 2-bit"),
    ),
    Competitor(
        "autowsp_quant_repair", lane="compress", role="autowsp",
        adapter="autowsp_quant_repair", required=False,
        provenance=_prov(
            "in-repo closed-form low-rank repair "
            "(core/quant_repair.py)",
            adaptation="rotated GPTAQ-4 base + trajectory-calibrated "
                       "full-rank o/down solve, trust radius, fp16 "
                       "side factors, KL/PPL veto"),
        note="the compress-lane candidate — v14 combo: the lane's "
             "strongest base under an actually-binding trust radius "
             "(19/48 solves truncated on the CPU smoke; on hqq4 it "
             "bound 0/48 and v13's pair went byte-identical)",
    ),
    Competitor(
        "autowsp_quant_repair_free", lane="compress", role="control",
        adapter="autowsp_quant_repair_free", required=False,
        provenance=_prov(
            "in-repo anchor control",
            adaptation="hqq4 + identical solve with NO trust radius"),
        note="the v13 tier's strongest recipe kept as a named anchor; "
             "no longer a matched ablation of the candidate — v13's "
             "pair degenerated byte-identical (the radius never bound "
             "on hqq4), which is why the candidate moved bases",
    ),
    Competitor(
        "autowsp_quant_repair_random", lane="compress", role="control",
        adapter="autowsp_quant_repair_random", required=False,
        provenance=_prov(
            "in-repo matched control",
            adaptation="random low-rank patch at the solved patch's "
                       "exact Frobenius mass — perturbation-mass control"),
    ),
    Competitor(
        "autowsp_wsp_program", lane="compress", role="autowsp",
        adapter="autowsp_wsp_program", required=False,
        provenance=_prov(
            "in-repo WSP program search (core/wsp_program.py)",
            adaptation="searched multi-step weight-space program with "
                       "per-step cost+certificate accounting"),
        note="the program-level candidate",
    ),
    Competitor(
        "autowsp_wsp_single", lane="compress", role="control",
        adapter="autowsp_wsp_single", required=False,
        provenance=_prov(
            "in-repo matched control",
            adaptation="best single-step program from the same search "
                       "pool — isolates whether multi-step helps"),
    ),
    Competitor(
        "autowsp_wsp_random", lane="compress", role="control",
        adapter="autowsp_wsp_random", required=False,
        provenance=_prov(
            "in-repo matched control",
            adaptation="random program of the winner's exact length — "
                       "tests whether the SEARCH found anything"),
    ),
    Competitor(
        "autowsp_wsp_fixed", lane="compress", role="control",
        adapter="autowsp_wsp_fixed", required=False,
        provenance=_prov(
            "in-repo matched control",
            adaptation="fixed hand-written order quantize->repair"),
    ),
    # -- compress lane: the reproduced SOTA (GPTAQ) + WSP/TQ variants ------
    Competitor(
        "quant_gptaq_2bit", lane="compress", role="baseline",
        adapter="quant_gptaq_2bit",
        provenance=_prov(
            "GPTAQ (Li et al., ICML 2025)", ref="arXiv:2504.02692",
            license="clean-room reimplementation (upstream repo ships "
                    "no LICENSE file) — core/gptq.py",
            adaptation="asymmetric-calibration OBC: H on quantized-"
                       "trajectory inputs + dXXT residual correction; "
                       "sequential per-position capture, honest packed "
                       "codes+scales"),
        note="the reproduced compress-lane SOTA — must-beat at 2-bit",
    ),
    Competitor(
        "quant_gptaq_4bit", lane="compress", role="baseline",
        adapter="quant_gptaq_4bit",
        provenance=_prov(
            "GPTAQ (Li et al., ICML 2025)", ref="arXiv:2504.02692",
            license="clean-room reimplementation — core/gptq.py",
            adaptation="same asymmetric-calibration path at 4-bit — "
                       "published recipe: act-order + static groups + "
                       "MSE grid, packed-id calibration pool"),
        note="the reproduced compress-lane SOTA — must-beat at 4-bit",
    ),
    Competitor(
        "quant_gptq_4bit", lane="compress", role="baseline",
        adapter="quant_gptq_4bit", required=False,
        provenance=_prov(
            "GPTQ (Frantar et al. 2022)", ref="IST-DASLab/gptq",
            license="clean-room — core/gptq.py (GPTAQ path, residual "
                    "term off)",
            adaptation="the published reference recipe at 4-bit: "
                       "act-order + static groups + MSE grid, gs128"),
        note="the 4-bit Hessian-calibrated reference point",
    ),
    Competitor(
        "autowsp_gptaq_med_4bit", lane="compress", role="autowsp",
        adapter="autowsp_gptaq_med_4bit", required=False,
        provenance=_prov(
            "in-repo composition",
            adaptation="published-recipe GPTAQ 4-bit + TurboQuant "
                       "incoherence rotation + adaptive-rank 8-bit side "
                       "repair on all seven linear tensors "
                       "(EoRA/LQER/QERA-style ||E X|| allocation, "
                       "honestly-counted bytes)"),
        note="HEADLINE compress candidate: reproduced SOTA + rotation "
             "+ full-coverage medium repair",
    ),
    Competitor(
        "autowsp_quant_repair_med", lane="compress", role="autowsp",
        adapter="autowsp_quant_repair_med", required=False,
        provenance=_prov(
            "in-repo closed-form low-rank repair "
            "(core/quant_repair.py)",
            adaptation="adaptive rank budget ∝ per-layer ||E X||_F + "
                       "8-bit group-affine side factors at ~+0.25 "
                       "linear bpw"),
        note="the medium-cost repair between rank-16 and repair_free",
    ),
    Competitor(
        "autowsp_gptaq_plus_2bit", lane="compress", role="autowsp",
        adapter="autowsp_gptaq_plus_2bit", required=False,
        provenance=_prov(
            "in-repo composition",
            adaptation="GPTAQ + TurboQuant rotation (incoherence, the "
                       "published GPTAQ+QuaRot combination) + closed-form "
                       "low-rank repair on quantized-trajectory calib"),
        note="flagship compress candidate: SOTA + TQ + WSP",
    ),
    Competitor(
        "autowsp_gptaq_plus_4bit", lane="compress", role="autowsp",
        adapter="autowsp_gptaq_plus_4bit", required=False,
        provenance=_prov(
            "in-repo composition",
            adaptation="same composition at 4-bit"),
    ),
    Competitor(
        "autowsp_gptaq_rot_2bit", lane="compress", role="autowsp",
        adapter="autowsp_gptaq_rot_2bit", required=False,
        provenance=_prov(
            "in-repo ablation",
            adaptation="GPTAQ + TurboQuant rotation only — isolates the "
                       "rotation's contribution"),
    ),
    Competitor(
        "autowsp_gptaq_wsp_2bit", lane="compress", role="autowsp",
        adapter="autowsp_gptaq_wsp_2bit", required=False,
        provenance=_prov(
            "in-repo ablation",
            adaptation="GPTAQ + WSP repair only — isolates the repair's "
                       "contribution"),
    ),
    Competitor(
        "quant_gptq_2bit", lane="compress", role="baseline",
        adapter="quant_gptq_2bit", required=False,
        provenance=_prov(
            "GPTQ (Frantar et al. 2022)", ref="IST-DASLab/gptq",
            license="clean-room — core/gptq.py (GPTAQ path, residual "
                    "term off)",
            adaptation="Hessian-calibrated rounding at 2-bit"),
        note="the 2-bit Hessian-calibrated reference point",
    ),
    # -- deferred compress competitors (licence/kernel gaps are explicit) ---
    Competitor(
        "gptq", lane="compress", role="competitor", required=False,
        adapter="quant_gptq_2bit",
        provenance=_prov(
            "GPTQ (Frantar et al. 2022)", ref="IST-DASLab/gptq",
            license="clean-room — core/gptq.py (GPTAQ path, residual "
                    "term off)",
            adaptation="Hessian-calibrated rounding, 2-bit — the GPTAQ "
                       "code path with dXXT=0; evaluated fake-quant, no "
                       "marlin kernels needed"),
        note="implemented via quant_gptq_2bit; the vendored HQQ remains "
             "the zero-calibration proxy",
    ),
    Competitor(
        "awq", lane="compress", role="competitor", required=False,
        deferred=True,
        provenance=_prov(
            "AWQ (Lin et al. 2023)", ref="mit-han-lab/llm-awq (MIT)",
            adaptation="activation-aware weight scaling; needs its CUDA "
                       "kernels for a fair size/VRAM comparison"),
        note="declared gap; llm-awq kernels not vendored",
    ),
    Competitor(
        "quip_sharp", lane="compress", role="competitor", required=False,
        deferred=True,
        provenance=_prov(
            "QuIP# (Cornell)", license="GPL-3.0 — INCOMPATIBLE with this "
                    "MIT repo; external comparison only",
            adaptation="E8 lattice codebooks, never copied in"),
        note="licence-blocked; declared so the gap is explicit",
    ),
    Competitor(
        "spinquant", lane="compress", role="competitor", required=False,
        deferred=True,
        provenance=_prov(
            "SpinQuant (Meta, 2024)",
            license="CC-BY-NC — non-commercial; not vendored",
            adaptation="learned rotations; our rotation is clean-room "
                       "seed search, not the SpinQuant trainer"),
        note="licence-blocked; TurboQuant covers the rotation family",
    ),
]}

#: Registry state a run can land in. ``completed`` means a full test-split
#: result with no error; ``vetoed`` means the method prepared but fell
#: back to unedited (meta carries ``veto``); everything else is explicit.
STATES = ("completed", "errored", "vetoed", "not_run", "deferred")


def resolve_manifest(
    methods_run: list[str], results: dict[str, dict]
) -> dict[str, dict]:
    """Classify every registry entry against what actually ran."""
    by_adapter = {c.adapter: c for c in REGISTRY.values() if c.adapter}
    out: dict[str, dict] = {}
    for name, comp in REGISTRY.items():
        state, detail = "deferred", ""
        if comp.deferred and comp.adapter not in (methods_run or []):
            detail = comp.note or "declared, not run in this lane"
        elif comp.adapter is None or comp.adapter not in methods_run:
            state, detail = "not_run", comp.note
        else:
            row = results.get(comp.adapter)
            if row is None:
                state, detail = "not_run", "adapter ran but produced no row"
            elif "error" in row:
                state = "errored"
                detail = str(row["error"])
            elif (row.get("meta") or {}).get("veto"):
                state, detail = "vetoed", row["meta"]["veto"]
            elif row.get("n") is not None:
                state = "completed"
            else:
                state, detail = "errored", "row missing result fields"
        out[name] = {
            "lane": comp.lane,
            "role": comp.role,
            "adapter": comp.adapter,
            "required": comp.required,
            "state": state,
            "detail": detail,
            "provenance": comp.provenance,
        }
    # adapters that ran but are not registered — flagged, never silently dropped
    unregistered = [a for a in methods_run if a not in by_adapter]
    return {"entries": out, "unregistered_adapters": unregistered,
            "schema": "competitor_manifest/v1"}


def must_beat(manifest: dict, results: dict) -> list[str]:
    """Non-autowsp registry entries that completed — the set the winner must
    strictly beat (errors and vetoes never count as beaten)."""
    out = []
    for name, e in manifest["entries"].items():
        if e["role"] == "autowsp":
            continue
        if e["state"] == "completed":
            out.append(name)
    return sorted(out)


def certification_blockers(
    manifest: dict, methods_run: list[str] | None = None
) -> list[str]:
    """Required entries that did not complete — each blocks certification.

    With ``methods_run`` the check is lane-scoped: a required entry blocks
    when it (a) was in the run and failed, or (b) belongs to a lane the
    run actually covered (lanes of the run's registered adapters, minus
    ``decode`` — ``unedited`` is the one decode member every lane needs,
    and its failure is already caught by clause a). Without
    ``methods_run`` every required entry must complete (legacy, single-
    lane behaviour).
    """
    if methods_run is None:
        lanes = None
        ms = set()
    else:
        ms = set(methods_run)
        lanes = {
            e["lane"] for e in manifest["entries"].values()
            if e["adapter"] in ms and e["lane"] != "decode"
        }
    out = []
    for name, e in manifest["entries"].items():
        if e["role"] == "autowsp" or not e["required"]:
            continue
        if e["state"] == "completed":
            continue
        if lanes is None or e["adapter"] in ms or e["lane"] in lanes:
            out.append(f"{name}: {e['state']} ({e['detail']})")
    return out
