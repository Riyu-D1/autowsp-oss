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
