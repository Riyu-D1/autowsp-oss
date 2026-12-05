# Kaggle next steps — auth required

The Mac Kaggle CLI could not authenticate on 2026-11-07:

```
$ kaggle kernels list --mine
Authentication required to call the Kaggle API.
```

`~/.kaggle/kaggle.json` exists with `username`+`key` set but the API
rejects it (both `kernels list --mine` and `datasets status` fail;
anonymous endpoints like `datasets list` still answer). Per task rules
no credential fix was attempted. Re-auth with `kaggle auth login` (OAuth)
or a fresh API token, then run the following — everything is already
configured in this branch:

- `kaggle/dataset-metadata.json` → `riyanshd1/autowsp-src` (private)
- `kaggle/kernel-metadata.json` → `riyanshd1/autowsp-wsp-bench-gpu`,
  `enable_gpu: true`, `enable_internet: true`, `is_private: true`,
  `dataset_sources: ["riyanshd1/autowsp-src"]`
- `kaggle/wsp_bench.ipynb` → phase 1: Qwen2.5-0.5B,
  `--train 32 --val 16 --test 208 --trials 80 --rollout-tokens 256
  --max-new-tokens 512 --synthetic --decode-seeds 2 --time-budget-h 8`;
  phase 2: Qwen2.5-1.5B same protocol at `--test 96`, `--transfer`,
  `--time-budget-h 4`. All 19 registered methods incl. `autowsp_hazard`
  + 3 matched controls run under `--methods all`.

```bash
cd <worktree>/integrate-hazard

# 1. build the source tarball from this branch's HEAD and stage it
./kaggle/build_dataset.sh          # -> dist/autowsp-src.tar.gz + kaggle/dataset/

# 2. upload as a NEW VERSION of the existing private dataset
kaggle datasets version -p kaggle/dataset \
    -m "integrate-hazard: paths 1+6+2 (device contract + eval-audit v2 + hazard compiler)"

# 3. push a new version of the private GPU kernel (starts running)
kaggle kernels push -p kaggle

# 4. confirm it is queued/running (poll until RUNNING/COMPLETE)
kaggle kernels status riyanshd1/autowsp-wsp-bench-gpu

# 5. afterwards, collect outputs
kaggle kernels output riyanshd1/autowsp-wsp-bench-gpu -p runs/kaggle-integrate
```

Keep both resources **private**. Do not push to or merge into `master`
or `kaggle` branches. A win may only be claimed from
`report["autowsp_beats_all_baselines"]` / `autowsp_certified_win` in the
completed run's `bench_report.json`.
