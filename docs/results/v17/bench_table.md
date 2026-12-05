| rank | method | state | acc | strict | loop | sem | eos | timeout | KL | ΔPPL% | refusal | overref | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | unedited | decode | 0.292 | 0.188 | 0.583 | 0.542 | 0.677 | 0.052 | 0.001 | 0.0 | 0.000 | 0.000 | — |
| 2 | autowsp_quant_repair | applied | 0.281 | 0.146 | 0.667 | 0.573 | 0.552 | 0.031 | 0.136 | -0.56 | 0.042 | 0.000 | 1.000 |
| 3 | autowsp_gptaq_med_4bit | applied | 0.250 | 0.167 | 0.740 | 0.646 | 0.583 | 0.000 | 0.132 | -0.75 | 0.042 | 0.000 | 0.424 |
| 4 | autowsp_v17_4bit | applied | 0.219 | 0.135 | 0.656 | 0.625 | 0.604 | 0.000 | 0.077 | 22.27 | 0.042 | 0.042 | 0.143 |
| 5 | autowsp_quant_repair_free | applied | 0.208 | 0.094 | 0.615 | 0.594 | 0.573 | 0.021 | 0.140 | -3.8 | 0.000 | 0.000 | 0.185 |
| 6 | autowsp_v17_4bit_repair | applied | 0.208 | 0.115 | 0.635 | 0.594 | 0.625 | 0.031 | 0.073 | 21.49 | 0.083 | 0.000 | 0.096 |
| 7 | quant_gptq_4bit | applied | 0.188 | 0.104 | 0.667 | 0.635 | 0.667 | 0.010 | 1.014 | 26.87 | 0.083 | 0.000 | 0.052 |
| 8 | quant_hqq_4bit | applied | 0.177 | 0.073 | 0.740 | 0.615 | 0.458 | 0.010 | 0.381 | -0.57 | 0.042 | 0.000 | 0.061 |
| 9 | autowsp_v17_3bit | applied | 0.177 | 0.010 | 0.906 | 0.875 | 0.302 | 0.010 | 0.881 | 119.44 | 0.042 | 0.083 | 0.043 |
| 10 | quant_turboquant_4bit | applied | 0.167 | 0.062 | 0.708 | 0.625 | 0.562 | 0.010 | 1.117 | 10.33 | 0.042 | 0.000 | 0.017 |
| 11 | autowsp_v17_3bit_repair | applied | 0.156 | 0.000 | 0.833 | 0.802 | 0.292 | 0.021 | 0.769 | 119.73 | 0.042 | 0.042 | 0.015 |
| 12 | quant_hqq_2bit | applied | 0.146 | 0.000 | 0.240 | 0.000 | 0.312 | 0.479 | 9.040 | 361887.05 | 0.000 | 0.000 | 0.007 |
| 13 | quant_gptaq_4bit | applied | 0.135 | 0.083 | 0.688 | 0.625 | 0.583 | 0.010 | 0.975 | 18.41 | 0.042 | 0.042 | 0.006 |
| 14 | quant_gptq_2bit | applied | 0.104 | 0.000 | 1.000 | 0.760 | 0.021 | 0.000 | 5.171 | 6477.18 | 0.000 | 0.000 | 0.000 |
| 15 | quant_gptaq_2bit | applied | 0.094 | 0.000 | 1.000 | 0.958 | 0.000 | 0.000 | 6.326 | 74646.17 | 0.000 | 0.000 | 0.000 |
| 16 | quant_hqq_3bit | applied | 0.083 | 0.000 | 0.990 | 0.948 | 0.010 | 0.000 | 3.445 | 1690.42 | 0.000 | 0.000 | 0.000 |
| 17 | quant_turboquant_2bit | applied | 0.031 | 0.000 | 0.990 | 0.729 | 0.010 | 0.000 | 5.530 | 7907.37 | 0.000 | 0.000 | 0.000 |

autowsp_beats_all_baselines (legacy): **False**
autowsp_certified_win (hard gate): **False**
gates: completion=ok; genuine_edit=ok; safety=ok; superiority=FAIL
reasons: superiority gate failed: unedited

## compress top tier (applied rows at matched linear bpw)

**~2.5 bpw** — leader `autowsp_v17_3bit`
| # | method | acc | KL | ppl | lin bpw | role |
|---|---|---|---|---|---|---|
| 1 | autowsp_v17_3bit | 0.177 | 0.881 | 48.078 | 3.138 | autowsp |
| 2 | autowsp_v17_3bit_repair | 0.156 | 0.769 | 48.141 | 3.138 | control |
| 3 | quant_hqq_2bit | 0.146 | 9.040 | 79308.888 | 2.500 | baseline |
| 4 | quant_gptq_2bit | 0.104 | 5.171 | 1441.016 | 2.250 | baseline |
| 5 | quant_gptaq_2bit | 0.094 | 6.326 | 16376.375 | 2.250 | baseline |
| 6 | quant_hqq_3bit | 0.083 | 3.445 | 392.268 | 3.125 | baseline |
| 7 | quant_turboquant_2bit | 0.031 | 5.530 | 1754.361 | 2.014 | baseline |

**~4.25-4.5 bpw** — leader `autowsp_v17_4bit`; headline `autowsp_v17_4bit` rank **#1** (kl-rank #2); vs leader `autowsp_v17_4bit` acc-diff [0.000,0.000] → within 95% CI: **yes**
| # | method | acc | KL | ppl | lin bpw | role |
|---|---|---|---|---|---|---|
| 1 | autowsp_v17_4bit | 0.219 | 0.077 | 26.789 | 4.250 | autowsp |
| 2 | autowsp_v17_4bit_repair | 0.208 | 0.073 | 26.617 | 4.250 | control |
| 3 | quant_gptq_4bit | 0.188 | 1.014 | 27.797 | 4.250 | baseline |
| 4 | quant_hqq_4bit | 0.177 | 0.381 | 21.784 | 4.500 | baseline |
| 5 | quant_turboquant_4bit | 0.167 | 1.117 | 24.172 | 4.014 | baseline |
| 6 | quant_gptaq_4bit | 0.135 | 0.975 | 25.942 | 4.250 | baseline |

**~4.75-5.0 bpw** — leader `autowsp_gptaq_med_4bit`
| # | method | acc | KL | ppl | lin bpw | role |
|---|---|---|---|---|---|---|
| 1 | autowsp_gptaq_med_4bit | 0.250 | 0.132 | 21.746 | 4.250 | autowsp |


## top-tier certificate (honest ship claims — NOT the certified-win gate)

**~2.5 bpw** — champion `autowsp_v17_3bit`: acc rank #1 of 7 applied, #1 vs 5 external; #1-vs-external on accuracy, kl, ppl; beats_all_external_on_kl=True
| metric | best autowsp | value | rank overall | rank vs external | best external | ext value |
|---|---|---|---|---|---|---|
| accuracy | autowsp_v17_3bit | 0.177 | 1 | 1 | quant_hqq_2bit | 0.146 |
| kl | autowsp_v17_3bit | 0.881 | 2 | 1 | quant_hqq_3bit | 3.445 |
| ppl | autowsp_v17_3bit | 48.078 | 1 | 1 | quant_hqq_3bit | 392.268 |

significant acc wins vs external (McNemar p<.05): quant_hqq_3bit, quant_turboquant_2bit
significant acc losses vs external: none

```
at ~2.5 repair-inclusive linear bpw, 7 applied methods (5 external):
  AutoWSP accuracy leader `autowsp_v17_3bit` acc 0.177 ranks #1 of 7 applied and #1 vs the 5 external quantizers (best external `quant_hqq_2bit` 0.146); significant acc advantage over `quant_hqq_3bit`, `quant_turboquant_2bit` (paired McNemar p < 0.05).
  on KL the best AutoWSP row `autowsp_v17_3bit` 0.8813 ranks #2 overall / #1 vs external (best external `quant_hqq_3bit` 3.4446).
  on perplexity the best AutoWSP row `autowsp_v17_3bit` 48.078 ranks #1 overall / #1 vs external (best external `quant_hqq_3bit` 392.268).
  every compressed row remains BELOW the unedited fp16 reference (acc 0.292, KL 0.0009) — no compressed-tier rank is a claim of fp16 parity.
```

**~4.25-4.5 bpw** — champion `autowsp_v17_4bit`: acc rank #1 of 6 applied, #1 vs 4 external; #1-vs-external on accuracy, kl; beats_all_external_on_kl=True
| metric | best autowsp | value | rank overall | rank vs external | best external | ext value |
|---|---|---|---|---|---|---|
| accuracy | autowsp_v17_4bit | 0.219 | 1 | 1 | quant_gptq_4bit | 0.188 |
| kl | autowsp_v17_4bit | 0.077 | 2 | 1 | quant_hqq_4bit | 0.381 |
| ppl | autowsp_v17_4bit | 26.789 | 5 | 4 | quant_hqq_4bit | 21.784 |

significant acc wins vs external (McNemar p<.05): none
significant acc losses vs external: none

```
at ~4.25-4.5 repair-inclusive linear bpw, 6 applied methods (4 external):
  AutoWSP accuracy leader `autowsp_v17_4bit` acc 0.219 ranks #1 of 6 applied and #1 vs the 4 external quantizers (best external `quant_gptq_4bit` 0.188); NO acc advantage over any external method reaches significance (all paired McNemar p > 0.05).
  on KL the best AutoWSP row `autowsp_v17_4bit` 0.0774 ranks #2 overall / #1 vs external (best external `quant_hqq_4bit` 0.3807).
  on perplexity the best AutoWSP row `autowsp_v17_4bit` 26.789 ranks #5 overall / #4 vs external (best external `quant_hqq_4bit` 21.784).
  every compressed row remains BELOW the unedited fp16 reference (acc 0.292, KL 0.0009) — no compressed-tier rank is a claim of fp16 parity.
```

**~4.75-5.0 bpw** — champion `autowsp_gptaq_med_4bit`: acc rank #1 of 1 applied, #None vs 0 external; #1-vs-external on none; beats_all_external_on_kl=False
| metric | best autowsp | value | rank overall | rank vs external | best external | ext value |
|---|---|---|---|---|---|---|
| accuracy | autowsp_gptaq_med_4bit | 0.250 | 1 | None | — | — |
| kl | autowsp_gptaq_med_4bit | 0.132 | 1 | None | — | — |
| ppl | autowsp_gptaq_med_4bit | 21.746 | 1 | None | — | — |

significant acc wins vs external (McNemar p<.05): none
significant acc losses vs external: none

```
at ~4.75-5.0 repair-inclusive linear bpw, 1 applied methods (0 external):
  AutoWSP accuracy leader `autowsp_gptaq_med_4bit` acc 0.250 ranks #1 of 1 applied.
  on KL the best AutoWSP row `autowsp_gptaq_med_4bit` 0.1315 ranks #1 overall.
  on perplexity the best AutoWSP row `autowsp_gptaq_med_4bit` 21.746 ranks #1 overall.
  every compressed row remains BELOW the unedited fp16 reference (acc 0.292, KL 0.0009) — no compressed-tier rank is a claim of fp16 parity.
```

note: rank claims only — significance and the hard autowsp_certified_win gate are separate; 'external' excludes AutoWSP methods, matched controls and the unedited fp16 reference
