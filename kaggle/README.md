# Running WSP-Bench on a free Kaggle GPU

One private dataset (source tarball) + one private notebook (GPU, internet
on). A single 12h session on a T4 or P100 is plenty for the configured
budget — the script prints an ETA early and streams `events.jsonl`.

## One-time setup

```bash
pip install kaggle
# put your API token at ~/.kaggle/kaggle.json  (Kaggle -> Settings -> API)
chmod 600 ~/.kaggle/kaggle.json
```

## 1. Build + upload the source dataset

```bash
./kaggle/build_dataset.sh
# edit YOUR_KAGGLE_USERNAME in:
#   kaggle/dataset/dataset-metadata.json
#   kaggle/kernel-metadata.json
kaggle datasets create -p kaggle/dataset     # private by default
```

`build_dataset.sh` writes `dist/autowsp-src.tar.gz` (a `git archive` of
HEAD — commit first, only tracked files ship) and stages it with the
metadata in `kaggle/dataset/`.

## 2. Push + run the kernel

```bash
kaggle kernels push -p kaggle
kaggle kernels status YOUR_KAGGLE_USERNAME/autowsp-wsp-bench
```

The kernel (a) untars+installs the dataset, (b) checks the GPU and
prefetches `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B` and
`HuggingFaceH4/MATH-500` (internet is on), (c) runs

```
run_bench.py --model Qwen/Qwen2.5-0.5B --eval math500 \
    --train 32 --val 16 --test 48 --trials 80 \
    --rollout-tokens 256 --max-new-tokens 512 --synthetic \
    --out /kaggle/working/bench --time-budget-h 11
```

and (d) — optional cell — the identical bench on `Qwen/Qwen2.5-1.5B` plus
the 0.5B→1.5B patch-transfer comparison (`--transfer`).

## 3. Collect outputs

```bash
kaggle kernels output YOUR_KAGGLE_USERNAME/autowsp-wsp-bench -p runs/kaggle
```

Artifacts under `runs/kaggle/bench/`: `bench_report.json`,
`bench_table.md`, `events.jsonl`, `*.wsp` patches; `bench_15b/` for the
second model incl. `transfer_report.json`.

## Local test (no Kaggle, no network, <2 min)

```bash
python kaggle/run_bench.py --smoke --out runs/smoke
```

Runs the identical script path on the tiny random model with a scripted
decode — every method's prepare/score/artifact path is exercised.

## Notes

- GPU is enabled via `enable_gpu: true` in `kernel-metadata.json`; the
  harness auto-selects `cuda > mps > cpu` and runs bf16 (fp16 fallback)
  on CUDA.
- The dataset stays private; `is_private: true` keeps the kernel private.
- Costs nothing: Kaggle gives ~30h GPU/week free; this uses <12h once.
