# AutoWSP v18 — notes

Scope: quantization / calibration / eval code only. No win is claimed
anywhere in this file; `autowsp_certified_win` (hard gate, includes fp16)
is distinct from `autowsp_compress_certified_win` (no fp16, not a win).

## A. Diagnosis: 4-bit ppl 22.8 (v16) -> 26.8 (v17)

All CPU numbers: fp32, Qwen2.5-0.5B, full depth, **Kaggle calibration
size (24x512)**, the **Kaggle train/val partition** (test rows dropped
before anything runs). "ppl probe" = the reported 8 `PPL_TEXTS` (87
scored tokens), "neutral KL" = the reported 4 `NEUTRAL` sentences: both
read for diagnosis only, never for selection.

| cause | verdict | evidence |
|---|---|---|
| (v) Kaggle vs CPU numerics | **ruled out** | CPU fp32 reproduces Kaggle: v17_4bit ppl probe 26.91 (Kaggle bf16 26.79). |
| (i) removal of contaminated calibration | **main cause of the jump** | v16 packed val + `PPL_TEXTS` + `NEUTRAL` into every GPTAQ calibration. Same-recipe external rows moved like the headline when v17 removed them (Kaggle, test): gptaq4 20.84 -> 25.94, gptq4 25.42 -> 27.80, headline 22.83 -> 26.79, data-free hqq4 21.78 -> 21.78 (unchanged — same eval path). v16's 22.8 was a probe-fit number. |
| (ii) calibration size/diversity | **root cause of the honest gap** | The 24x512 = 12,288-token calibration contains only ~610 distinct token ids and 22-36% distinct 8-grams: 32 train prompts duplicated across rows, fp answers that loop, and 2 "general" rows that are greedy fp continuations which collapse into repetition ("It made books very cheap." x N). The Hessian never sees general English. |
| (iii) v16 -> v17 recipe change (answer rows) | minor / mixed | CPU, clean calibration: v16 recipe (no answer rows) ppl probe 24.37 vs v17 26.91 (one draw) / 25.76 (re-draw), but held-out general KL and val-answer KL are better with answer rows. |
| (iv) scale / clip search | not the cause | scale tuning was already dropped in v16; the MSE clip grid is identical in every GPTAQ row, including the external ones. |

The v17 CPU smoke's 23.0 came from a reduced 8x256 calibration on the
train-prompt spec, **and** from a split bug in `scripts/cpu_smoke.py`: it
built its pool from train+val only, so the split shuffle differed from
Kaggle's and 9/16 of its "val" items and 20/32 of its "train"
(calibration) items were Kaggle **test** items. Fixed in v18 (the smoke
reproduces the Kaggle partition and drops test).

The ppl probe is 87 tokens and dominated by a few: one token
(`"dog.Machine"`) carries fp NLL 18.8 of the 269 total. Two GPTAQ
draws of the **same** v17 spec differ by 26.91 vs 25.76 ppl and 0.156 vs
0.090 neutral KL (GPTQ rounding is chaotic under thread-count changes).
Selection therefore reads larger probes: the val teacher (16 fp val
answers, ~6k tokens) and a 64-sentence held-out general-English set
written for v18 (`GENVAL2`, disjoint from every reported probe and seed).

## B. 4-bit fix: diverse calibration (kept)

Root-cause fix for (ii): the calibration now has 64 rows of 512 tokens.
40 rows are seeded nucleus samples (T=0.8, top-p 0.95) that continue the
16 general openers; 16 rows are fp train answers; 8 rows are train
prompts. Rounds of samples are cached and shared between specs. The
global RNG is untouched. Sampled rows have 1,251 distinct ids and 58%
distinct 8-grams, against 610 ids and 36% for v17. Payload is unchanged
at 4.25 bpw (gs128), and the repair control stays capped at 4.5.

CPU fp32, Kaggle train/val partition. Selection read only the val-answer
KL and GENVAL2. Values marked * are reported probes, shown for
diagnosis only. Each row is one GPTAQ draw.

| 4-bit row | rows | ppl probe* | neutral KL* | GENVAL2 ppl | GENVAL2 KL | val-answer KL | val EOS NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp | — | 22.11 | 0 | 12.99 | 0 | 0 | 0.123 |
| v16 recipe, clean | 24 | 24.37 | 0.189 | — | — | 0.0373 | 0.098 |
| v17_4bit, draw 1 | 24 | 26.91 | 0.156 | — | — | 0.0295 | 0.136 |
| v17_4bit, draw 2 | 24 | 25.76 | 0.090 | 13.57 | 0.106 | 0.0300 | 0.120 |
| + 8 sampled general rows | 24 | 24.83 | 0.071 | 13.11 | 0.094 | **0.0241** | 0.188 |
| 48 rows (24 general) | 48 | 24.24 | 0.066 | 12.85 | 0.084 | 0.0283 | 0.163 |
| **v18_4bit (64 rows, 40 general)** | 64 | 21.84 | 0.070 | **12.61** | **0.078** | 0.0252 | 0.142 |

The 64-row recipe is best on GENVAL2 KL, the selection metric, and
second-best on val-answer KL. More general rows improved general KL
monotonically (0.106 → 0.094 → 0.084 → 0.078). Diagnosis only: on the
ppl probe, this draw's 21.84 is below CPU fp (22.11), and its sum of
token NLL deltas is 8 nats, against 13–17 nats for v17.

**Not measured:** v18_4bit val accuracy, EOS rate and loop rate under
free-running decode. The time-box stopped the decode before it ran.

**Not selected (code kept, unmeasured):**
- 4.5-bpw variants: gs64, and Fisher 4/5-bit allocation.
- Fisher-sensitivity bit allocation (`bitalloc_score="fisher"`, in
  `core/bitalloc.py`, unit-tested). No recipe uses it.

## C. 3-bit: calibration helps fidelity; looping is still open

`autowsp_v18_3bit` is the v17 3-bit base (gs256, 3.138 bpw) on the same
64-row calibration, without answer rows. Val decode used 16 val items
at 512 tokens.

| 3-bit row | ppl probe* | neutral KL* | GENVAL2 ppl / KL | val-answer KL | val EOS NLL | val acc | strict | natural EOS | loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp | 22.11 | 0 | 12.99 / 0 | 0 | 0.123 | 4/16 | 1/16 | 9/16 | 10/16 |
| v17_3bit | 48.64 | 0.822 | 21.28 / 0.547 | 0.201 | 0.202 | 1/16 | 0/16 | 11/16 | 12/16 |
| **v18_3bit** | 28.32 | 0.483 | 15.35 / 0.334 | **0.146** | **0.117** | 1/16 | 0/16 | 10/16 | 12/16 |

Teacher-forced fidelity improves on every probe. Val EOS NLL now
matches fp.

**Free-running looping is NOT fixed.** Val loop rate is 12/16 for both
v17 and v18, and strict accuracy is 0/16. On the Kaggle test split v17
looped 0.906 with natural EOS 0.302. On CPU fp32 val, v17 reached
natural EOS 11/16. That gap is unexplained. A bf16-deployment check was
planned but not run (time-box), so bf16 is a hypothesis, not a finding.

The Fisher 3/4-bit allocation run (3.24 bpw) was killed before it
produced numbers. Expect 3-bit loop and strict accuracy on Kaggle to
stay poor.

## D. Mid row / fp16 parity

Not attempted (time-box). No row is claimed to match fp16. At n=16 no
val accuracy resolves the gap anyway.

## Code changes (all tested)

- `core/gptq.py`:
  - Taped O(L) trajectory captures. A test shows them bit-identical to
    the O(L²) prefix recompute, including codes, scales and captures on
    padded rows.
  - Grams are rotated once per shared position (test: equal to the
    inner rotation).
  - On CPU, wide-input solves run with all threads.
- `bench/compress.py`:
  - Sampled general rows (`calib_general_temp`) and cached calibration
    generations.
  - Fisher option in `_expand_bitalloc_spec`.
  - v18 adapters.
- `core/harness.py`: `_generate_chunk` passes sampling kwargs through.
- `scripts/cpu_smoke.py`: reproduces the Kaggle partition. Before this,
  its "val" overlapped Kaggle test.
- Lane: the v17 rows are swapped one-for-one for `autowsp_v18_4bit`,
  `_4bit_repair`, `_3bit` and `_3bit_repair`. That keeps 17 rows and
  seven packed runs. `COMPRESS_HEADLINE = autowsp_v18_4bit`.
  Gates, buckets, caps and the eval code are unchanged.

## Expected Kaggle effect and risks (no claims)

- 4-bit: expect lower neutral KL and ppl than v17's 0.077 / 26.8. On
  ppl, beating hqq4's 21.78 is **not** expected reliably. The probe is
  87 tokens, and same-spec draws differ by about ±1 ppl. Accuracy
  effect: unknown.
- 3-bit: expect better KL and ppl than v17. Loop, EOS and strict
  accuracy probably stay poor.
- External GPTQ/GPTAQ baselines keep their prompt-only calibration,
  unchanged since v11. Part of our KL/ppl lead is calibration that the
  baselines could also use.
- No end-to-end CPU smoke of the v18 lane was run (time-box). The new
  driver and calibration paths ran on the real model through
  `_gptaq_run` during diagnosis, and the lane plumbing is covered by
  unit tests.
