# `autowsp.codeforge` — agentic code distillation MVP

`codeforge` measures whether a small open-weight coding model can improve on a fixed distribution of tiny Python tasks after rejection-sampled, low-rank supervised distillation. It does **not** make a 0.5B model frontier-class; the success metric is held-out pass@1 with confidence intervals, reported honestly even when the gain is insignificant.

## Task data and leakage boundary

The package ships 28 original MIT-compatible tasks in `autowsp/codeforge/data/specs.json`: 24 single-function tasks and 4 tiny multi-file package projects. Spec ids are hash-sorted into deterministic splits (14 train / 6 validation / 8 test). Training and checkpoint selection receive only `training_specs() == (train, val)`. Test specs are loaded only for the final paired evaluation. Hidden train/validation tests are used as execution feedback within their own split; hidden test tests are never used for samples, training targets, or checkpoint selection.

## Safety model

Generated code and hidden tests run in a fresh temporary directory in a subprocess with wall-clock/CPU and best-effort memory rlimits, a scrubbed environment, output caps, a Python-level network socket block, and Python-level denial of writes outside the sandbox. This is a containment MVP, not a complete kernel sandbox: the exact mechanism and residual limits are explicit in `sandbox.py`.

## Frontier agents

`agents.py` exposes one `FrontierAgent` interface. `claude`, `codex`, and `cursor-agent` are probed on `PATH`; without `--allow-frontier` plus already-existing credentials/login the runner falls back to `ReferenceAgent`, which replays verified reference solutions. Calls are capped by `--max-calls`; transcripts are content-addressed under `~/.cache/autowsp/codeforge/frontier/` so cache hits never re-call. Keys are never printed or stored.

## Distillation

The student samples train tasks, keeps only samples passing hidden train tests, and uses the reference/frontier solution when every sample fails. A small low-rank output-side adapter on the last few `o_proj`/`down_proj` projections is optimized by SFT. Validation pass@1 chooses the best checkpoint, a general-text perplexity guard rejects degradation, and plateau/budget rules stop training. The edit manifest records tensor names, rank, and delta norms.

## Commands

```bash
python -m autowsp.codeforge list-specs
python -m autowsp.codeforge eval --student Qwen/Qwen2.5-Coder-0.5B-Instruct --split val --out runs/codeforge/eval
python -m autowsp.codeforge run --student Qwen/Qwen2.5-Coder-0.5B-Instruct --agent reference --rounds 2 --samples 2 --max-steps 24
python -m autowsp.codeforge report runs/codeforge/<stamp>
```

Outputs are `results.json` and `report.md`, including before/after pass@1, Wilson intervals, paired exact McNemar comparison, per-spec rows, edit-manifest summary, agent/cache counts, and caveats.

For user-defined project task packs and the MCP coding-agent interface, see [mcp.md](mcp.md).
