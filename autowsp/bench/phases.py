"""Kaggle session phase presets — the PHASES dispatch table.

One Kaggle session runs ONE phase; ``kaggle/wsp_bench.ipynb`` dispatches
on the PHASES env var and calls ``run_bench.py --phase <p>``. Budgets are
calibrated on v5's measured T4 timing (~1,800s per phase-1 method at
test=208, 19 methods, ~9.7h total) — every phase keeps >=1h of margin
under the 12h session cap and enforces its own deadline: unreached
methods land ``state="timeout"`` rows and ``bench_report.json`` is always
written with partial results.
"""

PHASE_PRESETS = {
    # Full edit-loop bench on the 0.5B — the v5 phase-1 protocol.
    # ~1,842s/method x 19 ~= 9.7h measured; budget 11h => ~1h margin.
    "math": {
        "model": "Qwen/Qwen2.5-0.5B", "benchmark": "math500",
        "train": 32, "val": 16, "test": 208, "trials": 80,
        "rollout_tokens": 256, "max_new_tokens": 512,
        "synthetic": True, "decode_seeds": 2,
        "lane": None, "method_budget_s": 3600.0,
        "time_budget_h": 11.0, "out": "/kaggle/working/bench_math",
    },
    # Weight-compression lane on the 0.5B — the headline stack first
    # (rotated GPTAQ-4 + adaptive-rank 8-bit o/down repair), then the
    # v14 combo candidate (same rotated base + full-rank fp16 o/down
    # repair — second consumer of the shared trajectory captures, so
    # they free right after its solve), its own baselines, then the
    # rest of the lane. Dropped for the deadline:
    # the 4 wsp_program controls and the three 2-bit gptaq ablations
    # (collapsed rows, vetoed controls — the cheap repair controls and
    # every required baseline stay). The rotated gptaq-4 packed run is
    # shared between the headline, the combo and
    # autowsp_gptaq_plus_4bit via the run cache.
    "compress": {
        "model": "Qwen/Qwen2.5-0.5B", "benchmark": "math500",
        "train": 32, "val": 16, "test": 96, "trials": 24,
        "rollout_tokens": 256, "max_new_tokens": 512,
        "synthetic": True, "decode_seeds": 2,
        "lane": "compress",
        # v18: the v17 rows are replaced one-for-one by the v18 recipes
        # (same lane shape: seven packed runs alive at end of prepare).
        # v17: each repair row runs right after the quantize-only row it
        # shares a packed run with, so that run's trajectory captures
        # free as soon as its single repair consumer is solved. The v16
        # 3-bit rows leave the lane: their collapse is measured (v16
        # Kaggle test + the v17 val diagnosis), and the v17 3-bit packed
        # run takes their slot, keeping the lane at v16's seven packed
        # runs alive at the end of prepare — the host-RSS peak window.
        # quant_repair/_free stay as clearly out-of-bucket high-bpw
        # controls.
        "methods": ("unedited,autowsp_v18_4bit,autowsp_v18_4bit_repair,"
                    "autowsp_v18_3bit,autowsp_v18_3bit_repair,"
                    "quant_hqq_3bit,"
                    "autowsp_gptaq_med_4bit,autowsp_quant_repair,"
                    "quant_gptaq_4bit,quant_gptq_4bit,quant_hqq_4bit,"
                    "quant_hqq_2bit,"
                    "quant_turboquant_4bit,quant_turboquant_2bit,"
                    "autowsp_quant_repair_free,"
                    "quant_gptq_2bit,quant_gptaq_2bit"),
        "method_budget_s": 1800.0,
        "time_budget_h": 4.0, "out": "/kaggle/working/bench_compress",
    },
    # Edit-lane SOTA session: the reproduced AlphaEdit baseline + the
    # autowsp AlphaEdit variants (WOT target / TurboQuant patch / both)
    # against the core competitor field, at test=96 — sized under the 4h
    # cap like the compress phase. The full `math` preset is unchanged
    # for v5 comparability.
    "sota_math": {
        "model": "Qwen/Qwen2.5-0.5B", "benchmark": "math500",
        "train": 32, "val": 16, "test": 96, "trials": 24,
        "rollout_tokens": 256, "max_new_tokens": 512,
        "synthetic": True, "decode_seeds": 2,
        "lane": None,
        "methods": ("unedited,direct_decode,forced_cutoff,prompt_baseline,"
                    "caa_full,rep_penalty,memit_like,alphaedit,"
                    "autowsp_wot,autowsp_heuristic,"
                    "autowsp_alphaedit_plus,autowsp_alphaedit_wot,"
                    "autowsp_alphaedit_tq"),
        "method_budget_s": 3600.0,
        "time_budget_h": 4.0, "out": "/kaggle/working/bench_sota_math",
    },
    # Scale/transfer check on the 1.5B: a curated method set (baselines +
    # the .wsp-producing autowsp methods + memit_like) — the full
    # 19-method bench at ~3x the 0.5B cost cannot fit a session. Plus the
    # 0.5B -> 1.5B patch-transfer comparison vs a <=20% native search.
    "transfer": {
        "model": "Qwen/Qwen2.5-1.5B", "benchmark": "math500",
        "train": 32, "val": 16, "test": 96, "trials": 60,
        "rollout_tokens": 256, "max_new_tokens": 512,
        "synthetic": True, "decode_seeds": 2,
        "lane": None,
        "methods": ("unedited,direct_decode,forced_cutoff,prompt_baseline,"
                    "steer_preview,autowsp_heuristic,autowsp_weak_supervisor,"
                    "autowsp_wot,memit_like,autowsp_hazard"),
        "transfer": True,
        "method_budget_s": 5400.0,
        "time_budget_h": 8.0, "out": "/kaggle/working/bench_transfer",
    },
}
