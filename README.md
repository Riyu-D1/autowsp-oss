# AutoWSP

**Open-weight LLM surgery with receipts:** diagnose failure modes, apply revertible weight edits or compression, and publish only what survives held-out evaluation.

[![tests](https://github.com/Riyu-D1/autowsp-oss/actions/workflows/tests.yml/badge.svg)](https://github.com/Riyu-D1/autowsp-oss/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](pyproject.toml)

<p align="center">
  <img src="docs/img/ui-brain.png" alt="AutoWSP UI brain replay showing model layers and weight edits" width="920" />
</p>

<p align="center"><em>The local UI replaying a bounded, synthetic weight-editing run. Replay frames are visualization fixtures, not benchmark evidence.</em></p>

## Contents

- [Quickstart](#quickstart)
- [Architecture at a glance](#architecture-at-a-glance)
- [Pipeline and certification](#pipeline-and-certification)
- [MCP task packs](#mcp-task-packs)
- [Results](#results-kaggle-v18-compression-lane)
- [Local UI](#local-ui)
- [Documentation and development](#documentation-and-development)
- [License](#license)

## Quickstart

### Prerequisites and downloads

- **Python:** 3.10+ is supported (`requires-python = ">=3.10"` in `pyproject.toml`); Python 3.11 is used for the project's validation runs.
- **Tools:** `git` (for cloning or installing from GitHub). A GPU is optional for the smoke path and recommended for real-model compression benchmarks.
- **Network / downloads:**
  - The test suite uses tiny local fixtures and does **not** download models or datasets.
  - `python -m autowsp.tiny_model` is completely offline and writes a small random fixture (~115k parameters).
  - First use of `autowsp eval` or `autowsp bench` with `--benchmark math500` / `--eval math500` downloads the small MATH-500 dataset from Hugging Face.
  - Real-model commands below use `Qwen/Qwen2.5-0.5B` (the smallest real validation model), which downloads a full checkpoint from Hugging Face (much larger than the tiny fixture).
- **Extras:** `autowsp serve` requires the `[api]` extra (`fastapi`, `uvicorn`, `httpx`).

Install the CLI, MCP server, and local REST API:

```bash
pip install "autowsp[api] @ git+https://github.com/Riyu-D1/autowsp-oss"
```

For a package-only install without the REST API dependencies, use `pip install git+https://github.com/Riyu-D1/autowsp-oss` instead. For development:

```bash
git clone https://github.com/Riyu-D1/autowsp-oss.git
cd autowsp-oss
python3.11 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,api]"
```

### CPU-only smoke path

These commands use a deterministic, randomly-initialised two-layer checkpoint (about 115k parameters) written locally by `python -m autowsp.tiny_model`. They exercise the CLI, quantization artifact format, benchmark plumbing, and result renderer without downloading model weights. The checkpoint's generations and scores are meaningless by construction; the smoke bench also omits most required competitors, so its certification gates are expected to fail. This is a plumbing check, not model-quality evidence. Benchmark evaluation downloads the small MATH-500 dataset on first use.

Each `--out` directory (`runs/tiny-qwen`, `runs/tiny-hqq4`) must not exist or must be empty before you run the command.

```bash
# 1. Write the tiny random fixture.
#    Expected output: JSON metadata on stdout; config.json, model.safetensors,
#    tokenizer files, and autowsp_tiny_model.json under runs/tiny-qwen/.
python -m autowsp.tiny_model runs/tiny-qwen

# 2. Verify CLI wiring and inspect registered methods.
#    Expected output: subcommand help and the quantization/benchmark method list.
autowsp --help
autowsp methods

# 3. Compress the tiny fixture into a local output directory.
#    Expected output: fake-quantized HF checkpoint, model.qpack, and
#    autowsp_quantization.json under runs/tiny-hqq4/.
autowsp quantize runs/tiny-qwen --method hqq --bits 4 \
  --out runs/tiny-hqq4 --device cpu

# 4. Evaluate the fake-quantized artifact at a tiny CPU budget.
#    Expected output: metrics written to runs/tiny-hqq4-eval.json.
autowsp eval runs/tiny-hqq4 --benchmark math500 --split test \
  --n 1 --max-new-tokens 8 --device cpu \
  --out runs/tiny-hqq4-eval.json

# 5. Run a deliberately reduced compression-lane plumbing check.
#    Expected output: bench_report.json and bench_table.md under runs/bench-smoke/.
autowsp bench --lane compress --model runs/tiny-qwen \
  --eval math500 --methods unedited,quant_hqq_4bit \
  --train 2 --val 1 --test 2 --trials 1 \
  --max-new-tokens 8 --rollout-tokens 8 --decode-seeds 1 \
  --refusal-n 2 --device cpu --out runs/bench-smoke

# 6. Print the certified flags and result tables from the smoke bench.
#    Expected output: formatted summary read from runs/bench-smoke/bench_report.json.
autowsp show-results runs/bench-smoke

# 7. Optional (requires [api] extra): serve the smoke results locally.
#    Expected output: FastAPI server listening on http://127.0.0.1:8765.
AUTOWSP_RESULTS_DIR=runs/bench-smoke autowsp serve
```

### Real-model commands

`Qwen/Qwen2.5-0.5B` is the smallest real model used in this repository's validation runs; downloading it requires network access and is much larger than the smoke path above. The full compression lane is heavy and a GPU is recommended.

```bash
# Compress a model into a local output directory
# (writes HF checkpoint, model.qpack, and autowsp_quantization.json).
autowsp quantize Qwen/Qwen2.5-0.5B --method hqq --bits 4 \
  --out runs/qwen25-0p5-hqq4

# Evaluate a base model or local checkpoint
# (writes JSON metrics to runs/qwen25-0p5-hqq4-eval.json).
autowsp eval runs/qwen25-0p5-hqq4 --benchmark math500 --split test \
  --n 16 --out runs/qwen25-0p5-hqq4-eval.json

# Run the compression benchmark lane (heavy; GPU recommended;
# writes bench_report.json and bench_table.md under runs/bench_compress/).
autowsp bench --lane compress --model Qwen/Qwen2.5-0.5B \
  --eval math500 --out runs/bench_compress

# Print the certified flags and result tables from runs/bench_compress/bench_report.json.
autowsp show-results runs/bench_compress

# Run the local REST API (requires [api] extra; default: http://127.0.0.1:8765).
autowsp serve
```

For the compile-to-patch flow, see `specs/loop_0.5b.yaml` and `autowsp compile --help`. For HTTP examples, see [docs/API.md](docs/API.md).

## Architecture at a glance

AutoWSP is a Python package with four entry surfaces — CLI, MCP stdio server, local REST API, and UI — over shared evaluation code and artifact formats. Weight editing and WSP-Bench use the main model harness; task-pack distillation uses a lightweight HF student wrapper.

```mermaid
flowchart LR
  subgraph IF["Interfaces"]
    CLI["autowsp CLI"]
    MCP["MCP stdio server"]
    API["local FastAPI"]
    UI["React/Vite UI"]
  end

  subgraph RT["Runtime and weight-editing core"]
    Runtime["WSPRuntime: diagnose, search, choose, commit"]
    Harness["ModelHarness: HF model + activation hooks"]
    Diag["diagnostics + causal probes"]
    Search["EditSearch: Optuna TPE, revertible trials"]
    Surgery["surgery + patchfile + Guardrail"]
    Ops["operations.py: quantize/evaluate packaging"]
    Quant["compression: affine/HQQ/TurboQuant/GPTQ/GPTAQ"]
    Repair["closed-form low-rank repair"]
  end

  subgraph EV["Evaluation and evidence"]
    BenchData["math500/gsm8k + fixed train/val/test splits"]
    Eval["eval/report + paired statistics"]
    Bench["WSP-Bench BenchRunner"]
    Compress["compress-lane adapters"]
    Cert["certify hard gates + ship_cert buckets"]
    Results["result artifacts + generated tables"]
  end

  subgraph TP["Codeforge task packs"]
    Pack["pack loader + deterministic hash splits"]
    Sandbox["sandboxed graders"]
    Distill["low-rank SFT editor"]
    Student["HFStudent: transformers model inference"]
  end

  CLI --> Runtime
  CLI --> Bench
  CLI --> Ops
  MCP --> Runtime
  MCP --> Pack
  API --> Ops
  UI -->|"REST: health, methods, jobs, results"| API
  Log["event log: bundled synthetic replay or user JSON"] --> Replay["client-side replay clock"]
  Replay --> Store["UI event reducer/store"]
  Store --> UI

  Runtime --> Harness
  Runtime --> Diag
  Runtime --> Search
  Search --> Surgery
  Surgery --> Harness
  Ops --> Quant
  Quant --> Harness
  BenchData --> Runtime
  BenchData --> Bench
  Bench --> Harness
  Bench --> Compress
  Compress --> Quant
  Compress --> Repair
  Bench --> Eval
  Bench --> Cert
  Bench --> Results

  Pack --> Sandbox
  Pack --> Distill
  Distill --> Student
  Distill --> Sandbox
```

The public backend does **not** stream live pipeline events. The UI's event stream is the documented client-side replay format in [ui/EVENTS.md](ui/EVENTS.md); live integration uses the REST API exposed by `autowsp serve`.

## Pipeline and certification

The important boundary is simple: methods prepare on train/validation only; the benchmark runner opens the test split once for scoring. AutoWSP's hard win flag is computed from artifacts and gates, never set by hand.

```mermaid
flowchart TD
  Model["open-weight model"] --> Splits["fixed-seed benchmark splits"]
  Splits --> Train["train: baseline, diagnosis, calibration"]
  Splits --> Val["validation: candidate comparison and checkpointing"]
  Splits -.->|"test locked until scoring"| Test["test split"]

  Train --> Diagnose["diagnose: accuracy, loop/timeout, perplexity, directions"]
  Diagnose --> EditPath["edit path: causal probes → TPE search → Pareto candidates"]
  Diagnose --> CompressPath["compression path: calibration/recipe → quantize → optional repair"]
  EditPath --> Prepare["prepare/preflight on train/validation only"]
  CompressPath --> Prepare

  Prepare --> PreGate{"pre-test guards"}
  PreGate -->|"ppl/refusal, val-teacher, or byte-cap failure"| Veto["revert or veto; row remains visible"]
  PreGate -->|"pass"| Prepared["prepared handle ready"]
  Prepared --> TestOpen["after every method has prepared, test opens once"]
  Test -.-> TestOpen
  TestOpen --> Apply["apply edit or compressed artifact in its scoring window"]
  Apply --> Score["gated evaluation: accuracy, loops, KL, perplexity, safety, exact revert"]
  Score --> Report["bench report + paired statistics + artifacts"]
  Report --> HardGate{"autowsp_certified_win hard gates"}

  HardGate --> Completion["1. completion: required competitors finished"]
  HardGate --> Genuine["2. genuine edit: nonzero applied weight delta"]
  HardGate --> Safety["3. safety: refusal and over-refusal bounds"]
  HardGate --> Superiority["4. superiority: strict north-star ordering"]
  MustBeat["must_beat: every completed non-AutoWSP registry entry, including unedited"] --> Superiority

  HardGate -->|"all pass"| Win["certified report: autowsp_certified_win=true"]
  HardGate -->|"any fail"| NoWin["certified report: false, with explicit reasons"]
```

Two smaller certificates are easy to confuse with that hard gate:

- `autowsp compile` writes a patch certificate from validation-only comparisons against unedited and prompt-baseline decodes; the bench owns test.
- `autowsp_compress_certified_win` is a matched-bit compression-lane flag. It excludes fp16 and does not require statistically significant accuracy leads, so it is **not** a win claim.

## MCP task packs

A coding agent can use AutoWSP over MCP to validate a project-specific task pack, measure a model, edit it using train tasks only, and open test once for a paired report. The full format, security limits, and client setup are in [docs/mcp.md](docs/mcp.md); the underlying code-distillation experiment is documented in [docs/codeforge.md](docs/codeforge.md).

```mermaid
flowchart TD
  Agent["coding agent: Cursor / Claude Code"] --> Validate["taskpack_validate(path)"]
  Validate --> Pack["parse pack + sandbox every reference solution"]
  Pack --> Split{"deterministic SHA-256 hash split"}
  Split --> Train["train: optimization data"]
  Split --> Val["validation: checkpoint selection"]
  Split --> Test["test: sealed until report"]

  Val --> Evaluate["taskpack_evaluate(path, model, split='val')"]
  Evaluate --> Edit["taskpack_edit(path, model, ...)"]
  Train --> Samples["sample train tasks; passing samples or reference targets"]
  Samples --> LowRank["low-rank output-side SFT on o_proj/down_proj"]
  LowRank --> RoundEval["round eval: validation pass@1 + general perplexity"]
  Val --> RoundEval
  RoundEval --> PPL{"general perplexity ≤ base × 1.15?"}
  PPL -->|"no"| Rollback["reject round / restore best state"]
  PPL -->|"yes"| Checkpoint["update best checkpoint if validation pass@1 improved"]
  Checkpoint --> Save["save editor state + edit manifest"]
  Save --> Status["taskpack_status(run_id)"]
  Status --> Report["taskpack_report(run_id)"]
  Test -.->|"first touched here"| Report
  Report --> Paired["paired before/after report; repeat calls are cached"]
```

Splits are assigned by AutoWSP's hash ordering, not by pack metadata. The original 28-task builtin suite is exactly 14 train / 6 validation / 8 test; other pack sizes use the proportional fallback. Editing requires at least one train and one validation task, and reporting requires at least one test task.

<details>
<summary><strong>Sequence diagram: one agent-driven MCP run</strong></summary>

```mermaid
sequenceDiagram
  autonumber
  participant A as "Coding agent (Cursor/Claude Code)"
  participant M as "AutoWSP MCP server (stdio)"
  participant P as "Task pack + sandbox"
  participant S as "HF student + low-rank editor"
  participant R as "Run artifacts"

  A->>M: taskpack_validate(path)
  M->>P: load pack, hash-split task ids, run reference solutions
  P-->>M: pass/fail rows and schema errors
  M-->>A: split sizes, reference results, validation status

  A->>M: taskpack_evaluate(path, model, split="val")
  M->>S: load model and generate validation solutions
  S->>P: submissions for sandboxed grading
  M->>R: write eval.json
  M-->>A: pass@1, Wilson interval, rows, eval run id

  A->>M: taskpack_edit(path, model, rounds, samples, max_steps)
  M-->>A: edit run id, status running
  Note over M,S: Background edit. Train tasks only for optimization, validation tasks only for checkpoint selection. The perplexity guard can reject degraded rounds.

  loop until completed or failed
    A->>M: taskpack_status(run_id)
    M-->>A: running, completed, or failed
  end

  A->>M: taskpack_report(run_id)
  Note over M,S: Test tasks are loaded here, once, after editing.
  M->>S: evaluate after, then before, on the same test tasks
  M->>R: write test_report.json and report.md
  M-->>A: paired pass@1 intervals, exact McNemar statistics, caveats

  A->>M: taskpack_report(run_id) again
  M-->>A: cached report, test is not re-opened
```

</details>

<details>
<summary><strong>Client setup and CLI equivalent</strong></summary>

Cursor, in `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "autowsp": {
      "command": "python",
      "args": ["-m", "autowsp.mcp_server"]
    }
  }
}
```

Claude Code:

```bash
claude mcp add autowsp -- python -m autowsp.mcp_server
```

Without MCP:

```bash
python -m autowsp.codeforge taskpack-validate examples/packs/static-site
python -m autowsp.codeforge taskpack-evaluate examples/packs/static-site \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct --split val --samples 1
python -m autowsp.codeforge taskpack-edit examples/packs/static-site \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct --rounds 2 --samples 2 --max-steps 24
python -m autowsp.codeforge taskpack-status <run-id>
python -m autowsp.codeforge taskpack-report <run-id>
```

</details>

## Results: Kaggle v18 compression lane

Context: Qwen2.5-0.5B, MATH-500, test split n=96, compression lane, v18 method set (`COMPRESS_HEADLINE = autowsp_v18_4bit`). The preserved evidence export is in [docs/results/v18/](docs/results/v18/). The chart is generated from `top_tier_certificate.json` by [scripts/make_readme_charts.py](scripts/make_readme_charts.py).

![Bar chart comparing AutoWSP v18 compression accuracy with GPTQ, GPTAQ, HQQ, and TurboQuant in matched bpw buckets](docs/img/results-v18-compression.png)

fp16 reference (`unedited`): accuracy **0.292**, KL **0.001**, perplexity **21.909**.

| certified bucket | method | acc | KL | ppl | repair-inclusive bpw |
|---|---|---:|---:|---:|---:|
| ~4.25-4.5 | **AutoWSP v18 4-bit** | **0.260** | **0.064** | **20.313** | 4.250 |
| ~4.25-4.5 | GPTQ 4-bit | 0.188 | 1.014 | 27.797 | 4.250 |
| ~4.25-4.5 | HQQ 4-bit | 0.177 | 0.381 | 21.784 | 4.500 |
| ~4.25-4.5 | TurboQuant 4-bit | 0.167 | 1.117 | 24.172 | 4.014 |
| ~4.25-4.5 | GPTAQ 4-bit * | 0.135 | 0.975 | 25.942 | 4.250 |
| ~2.5 | **AutoWSP v18 3-bit** | **0.167** | **0.545** | **27.960** | 3.138 |
| ~2.5 | HQQ 2-bit | 0.146 | 9.040 | 79308.888 | 2.500 |
| ~2.5 | GPTQ 2-bit | 0.104 | 5.171 | 1441.016 | 2.250 |
| ~2.5 | GPTAQ 2-bit | 0.094 | 6.326 | 16376.375 | 2.250 |
| ~2.5 | HQQ 3-bit | 0.083 | 3.445 | 392.268 | 3.125 |
| ~2.5 | TurboQuant 2-bit * | 0.031 | 5.530 | 1754.361 | 2.014 |

\* AutoWSP's accuracy lead over this external row reaches the certificate's paired McNemar threshold in this run. These are the only such in-bucket rows; most accuracy leads are **not** statistically significant at n=96.

Read this result carefully:

- `autowsp_certified_win` is **false**. The superiority gate fails against the unedited fp16 row; no compressed row beats fp16 accuracy.
- `autowsp_compress_certified_win` is **true** in this run, but it is not a win: it excludes fp16 and does not require statistical significance.
- “Matched” means the certificate's repair-inclusive bpw bucket, not bit-identical external budgets; the exact bpw is shown for every row.
- AutoWSP's KL/perplexity leads are large, but generation quality remains imperfect: v18 4-bit has loop rate 0.688, natural EOS 0.656, and strict accuracy 0.167; v18 3-bit has loop rate 0.771, natural EOS 0.490, and strict accuracy 0.052.
- The v18 notes also warn that external GPTQ/GPTAQ baselines keep their older prompt-only calibration; part of the KL/perplexity lead is calibration those baselines could also use.
- A “win” means `autowsp_certified_win` only — never a bucket rank, compression-only flag, or top-tier certificate by itself.

Rebuild the chart with:

```bash
python scripts/make_readme_charts.py
```

The script requires matplotlib in the documentation environment and writes `docs/img/results-v18-compression.png`.

<details>
<summary><strong>Full generated v18 evidence table</strong></summary>

<!-- AUTOWSP_RESULTS:BEGIN -->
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
<!-- AUTOWSP_RESULTS:END -->

</details>

Regenerate this block after a preserved bench run with:

```bash
python scripts/make_results_table.py /path/to/bench_compress \
  --out docs/results/v18/results.md --label v18 --update-readme README.md
```

## Local UI

A local React/Vite interface lives in [ui/](ui/):

```bash
cd ui
npm ci
npm run dev
```

The first-run experience is a bounded synthetic replay and needs no Python server. It includes the layered weight-space brain view, ΔW heatmap, search/Pareto view, before/after generation comparison, compression evidence, and MCP task-pack report viewer. For REST integration, start `AUTOWSP_RESULTS_DIR=docs/results/v18 autowsp serve` and open the Compression view.

<details>
<summary><strong>More UI screenshots</strong></summary>

![Compression evidence view](docs/img/ui-compression.png)

![Task-pack report view](docs/img/ui-taskpacks.png)

</details>

See [ui/README.md](ui/README.md), [ui/EVENTS.md](ui/EVENTS.md), and [ui/THIRD_PARTY.md](ui/THIRD_PARTY.md).

## Documentation and development

Key documentation:

- [docs/API.md](docs/API.md) — local REST endpoints and examples
- [docs/mcp.md](docs/mcp.md) — MCP task-pack format, tools, sandbox limits, and client setup
- [docs/codeforge.md](docs/codeforge.md) — codeforge task-distillation experiment
- [docs/results/v18/](docs/results/v18/) — preserved v18 evidence files
- [V18_NOTES.md](V18_NOTES.md) — calibration diagnosis and limitations behind the v18 recipe
- [CONTRIBUTING.md](CONTRIBUTING.md) — benchmark and certification honesty rules

<details>
<summary><strong>Repository layout</strong></summary>

| Path | Purpose |
|---|---|
| `autowsp/cli.py` | `autowsp` command-line interface |
| `autowsp/mcp_server.py` | MCP stdio server, including task-pack tools |
| `autowsp/codeforge/` | coding-task evaluation, sandboxed grading, and low-rank distillation |
| `autowsp/api/` | optional local HTTP API |
| `autowsp/bench/` | benchmark lanes, adapters, certification gates |
| `autowsp/core/` | model harness, quantization, repair, surgery, search primitives |
| `autowsp/eval/` | benchmark evaluation, splits, statistics, safety probes |
| `autowsp/results.py` | result-directory parsing and generated Markdown tables |
| `scripts/make_results_table.py` | regenerates compact result tables |
| `scripts/make_readme_charts.py` | regenerates the README compression chart |
| `kaggle/` | Kaggle notebook/driver used for GPU benchmark runs |
| `docs/results/v18/` | small preserved v18 evidence export |
| `docs/results/v17/` | small preserved v17 evidence export |
| `docs/history/` | historical design and debugging reports |
| `V11_REPORT.md` | running versioned research report |
| `tests/` | offline CPU test suite |

</details>

Development setup:

```bash
pip install -e ".[dev]"
PYTHONPATH=. pytest -q
```

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before changing benchmark or certification code. In particular: do not weaken gates, do not tune on the test split, and do not claim a win without the corresponding certified run artifacts.

## License

MIT — see [LICENSE](LICENSE). Vendored third-party components retain their own licence notices under `autowsp/third_party/`.
