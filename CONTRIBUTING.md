# Contributing to AutoWSP

AutoWSP is a research benchmarking repository. Contributions are welcome, but the honesty of the measurement harness matters more than making any row look better.

## Local setup

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,api]"
PYTHONPATH=. pytest -q
```

The test suite is CPU-only and uses tiny local models/fixtures. It must not download Hugging Face models or datasets. The current validation environment is Python 3.11.

## Branch and pull-request flow

1. Create a topic branch from the intended base branch.
2. Keep changes focused; do not mix packaging/documentation work with quantization, evaluation, or certification algorithm changes.
3. Run `PYTHONPATH=. pytest -q` before opening a PR.
4. In the PR description, separate packaging changes from measurement changes and include exact test counts.
5. Do not commit secrets, API keys, tokens, local credentials, or large run artifacts. Small machine-readable evidence belongs under `docs/results/<label>/`; ordinary outputs stay under ignored `runs/` directories.

## Benchmark honesty rules

These are non-negotiable:

- Do not weaken certification gates, paired tests, completion requirements, safety checks, or artifact accounting to make a result pass.
- Do not tune methods, prompts, calibration rows, hyperparameters, or stopping rules on the test split. Test is touched only for the final benchmark readout.
- Do not claim a certified win unless the corresponding completed run reports `autowsp_certified_win: true`.
- Keep `autowsp_certified_win` and `autowsp_compress_certified_win` separate. The compression flag is not the hard gate, excludes fp16, and does not prove statistical significance.
- Negative, vetoed, timed-out, contaminated, or statistically insignificant results must be reported as such.
- If evidence is incomplete, say what is missing rather than reconstructing it silently.

## Code style

- Prefer small, direct wrappers around existing implementations.
- Heavy dependencies and model work must remain lazy-imported so `autowsp --help` is fast and does not import torch.
- Do not introduce speculative abstractions or dead code.
- Follow the existing test style: CPU-only tiny fixtures, monkeypatched heavyweight operations, no network access.

## API and packaging

The local API is optional and configured only through `AUTOWSP_*` environment variables or CLI flags. Never commit an API key. Docker/PyPI/Hugging Face publication steps are owner-approved release actions, not normal PR work.
