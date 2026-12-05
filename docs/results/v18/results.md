Generated from `<v18_kaggle_evidence>/bench_compress` by `scripts/make_results_table.py`; do not edit this block by hand.

Run metadata: model `Qwen/Qwen2.5-0.5B`, benchmark `math500`, splits `{'train': 32, 'val': 16, 'test': 96}`, label `v18`.

**Certification flags**

- `autowsp_certified_win`: **false** (source: certified.json)
- `autowsp_compress_certified_win`: **true** (source: bench_report.json)

`autowsp_compress_certified_win` is a matched-bit compression-lane flag only, not a win: it is not the hard certified-win gate, does not include the fp16 reference, and does not require a statistically significant accuracy lead.

fp16 reference (`unedited`): acc 0.292, KL 0.001, ppl 21.909.

**Compression buckets (repair-inclusive linear bpw)**

| bucket | method | role | acc | KL | ppl | bpw |
|---|---|---|---:|---:|---:|---:|
| ~2.5 | autowsp_v18_3bit | autowsp | 0.167 | 0.545 | 27.960 | 3.138 |
| ~2.5 | quant_hqq_2bit | baseline | 0.146 | 9.040 | 79308.888 | 2.500 |
| ~2.5 | autowsp_v18_3bit_repair | control | 0.104 | 0.488 | 27.547 | 3.242 |
| ~2.5 | quant_gptq_2bit | baseline | 0.104 | 5.171 | 1441.016 | 2.250 |
| ~2.5 | quant_gptaq_2bit | baseline | 0.094 | 6.326 | 16376.375 | 2.250 |
| ~2.5 | quant_hqq_3bit | baseline | 0.083 | 3.445 | 392.268 | 3.125 |
| ~2.5 | quant_turboquant_2bit | baseline | 0.031 | 5.530 | 1754.361 | 2.014 |
| ~4.25-4.5 | autowsp_v18_4bit | autowsp | 0.260 | 0.064 | 20.313 | 4.250 |
| ~4.25-4.5 | autowsp_v18_4bit_repair | control | 0.219 | 0.061 | 20.447 | 4.499 |
| ~4.25-4.5 | quant_gptq_4bit | baseline | 0.188 | 1.014 | 27.797 | 4.250 |
| ~4.25-4.5 | quant_hqq_4bit | baseline | 0.177 | 0.381 | 21.784 | 4.500 |
| ~4.25-4.5 | quant_turboquant_4bit | baseline | 0.167 | 1.117 | 24.172 | 4.014 |
| ~4.25-4.5 | quant_gptaq_4bit | baseline | 0.135 | 0.975 | 25.942 | 4.250 |
| ~4.75-5.0 | autowsp_gptaq_med_4bit | autowsp | 0.250 | 0.132 | 21.746 | 5.333 |

**Generation-quality rows needed to read the compression result honestly**

| method | state | acc | strict | loop | semantic loop | natural EOS | refusal |
|---|---|---:|---:|---:|---:|---:|---:|
| unedited | decode | 0.292 | 0.188 | 0.583 | 0.542 | 0.677 | 0.000 |
| autowsp_v18_4bit | applied | 0.260 | 0.167 | 0.688 | 0.583 | 0.656 | 0.042 |
| quant_gptq_4bit | applied | 0.188 | 0.104 | 0.667 | 0.635 | 0.667 | 0.083 |
| quant_gptaq_4bit | applied | 0.135 | 0.083 | 0.688 | 0.625 | 0.583 | 0.042 |
| quant_hqq_4bit | applied | 0.177 | 0.073 | 0.740 | 0.615 | 0.458 | 0.042 |
| quant_turboquant_4bit | applied | 0.167 | 0.062 | 0.708 | 0.625 | 0.562 | 0.042 |
| autowsp_v18_3bit | applied | 0.167 | 0.052 | 0.771 | 0.729 | 0.490 | 0.083 |
| quant_hqq_3bit | applied | 0.083 | 0.000 | 0.990 | 0.948 | 0.010 | 0.000 |
| quant_turboquant_2bit | applied | 0.031 | 0.000 | 0.990 | 0.729 | 0.010 | 0.000 |
