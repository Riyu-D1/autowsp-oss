# AutoWSP over MCP: task packs, evaluation, and weight edits

AutoWSP exposes an MCP stdio server that a coding agent (Cursor, Claude Code, or another MCP client) can use to turn a project-specific eval into a **task pack**, measure an open-weight model on it, edit that model using train tasks only, and then open the held-out test split once for a paired report.

This is a measurement tool for narrow task distributions. It is not a frontier-model replacement and does not claim frontier parity. Small packs have wide confidence intervals; improvements can be real on the pack and still fail to transfer to other tasks, models, or decoding settings.

## Connect the server

Install the package first (`pip install -e ".[dev,api]"` in a checkout, or install the package in the Python environment used by the MCP client).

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

If the client launches Python from an environment where `autowsp` is not installed, install it there or set `PYTHONPATH` in the server configuration. Real model evaluation downloads the selected Hugging Face model unless it is already cached. The task-pack tools load only the `model` argument passed to them; the older runtime model is initialized lazily if an `autowsp_*` tool is called. Starting the server with `--device cuda` (or another torch device) also makes task-pack students use that device. The test suite uses local stubs and does not download models.

## MCP tools

The task-pack tools are independent of the older `autowsp_*` runtime tools:

1. `taskpack_validate(path)` — parse the pack, report schema errors, task count, deterministic split sizes, and run every reference solution in its sandboxed grader.
2. `taskpack_evaluate(path, model, split="val", samples=1)` — evaluate an open-weight model without editing it. Returns pass@1, a 95% Wilson interval, per-task rows, a run id, and the JSON artifact path.
3. `taskpack_edit(path, model, rounds=2, samples=2, max_steps=24)` — start rejection-sampled low-rank distillation in the background. Only train tasks are optimized and only validation tasks select checkpoints; the perplexity guard can reject degraded rounds. Very long prompt/reference pairs are truncated to fit the training window, with part of the reference reserved for supervised tokens. Returns a run id immediately.
4. `taskpack_status(run_id)` — report `running`, `completed`, or `failed`; completed runs include the edit-manifest summary.
5. `taskpack_report(run_id)` — load the saved edit, evaluate before/after on test once at the end, and return pass@1 intervals, exact McNemar paired statistics, and caveats. Repeating the call returns the cached report rather than re-opening test.

`model` is a Hugging Face model id or a local model directory loadable by `transformers.AutoModelForCausalLM`. The editor currently supports architectures exposing `self_attn.o_proj` and/or `mlp.down_proj` modules (the Qwen-style layout used by codeforge). The server never calls a paid frontier API. Distillation targets come from `reference/` files in the pack, so the connected agent can write or repair those files itself and then re-run validation.

The same operations are available without MCP:

```bash
python -m autowsp.codeforge taskpack-validate examples/packs/static-site
python -m autowsp.codeforge taskpack-evaluate examples/packs/static-site \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct --split val --samples 1
python -m autowsp.codeforge taskpack-edit examples/packs/static-site \
  --model Qwen/Qwen2.5-Coder-0.5B-Instruct --rounds 2 --samples 2 --max-steps 24
python -m autowsp.codeforge taskpack-status <run-id>
python -m autowsp.codeforge taskpack-report <run-id>
```

The CLI edit command runs synchronously, then prints the run id needed by status/report. Run artifacts default to `runs/taskpacks/<run-id>/`; set `AUTOWSP_TASKPACK_RUNS` to choose another root.

## Task-pack format

A pack is a directory:

```text
my-pack/
  pack.yaml
  tasks/
    task-id/
      task.yaml
      prompt.md
      starter/          # optional files copied into the workspace first
        ...
      reference/        # optional reference solution files
        ...
      grade.py          # one possible grader layout
      hidden_tests/     # another possible layout; never shown to the model
        ...
```

`pack.yaml`:

```yaml
name: my-pack
description: What this pack measures.
file_marker: "# file:"
prompt_template: |
  Complete this task:

  {prompt}

  Required output files:
  {expected_files}

  Existing starter files:
  {starter_files}

  Return only complete files. Introduce each file with `{file_marker} path`.
```

Supported template replacements are `{task_id}`, `{name}`, `{prompt}`, `{signature}`, `{examples}`, `{expected_files}`, `{starter_files}`, and `{file_marker}`. Replacement is literal string replacement, so braces in ordinary text do not need Python-format escaping. Grader files are never inserted into the prompt.

`tasks/<id>/task.yaml`:

```yaml
name: human-readable-name
grade: python grade.py
submission_mode: files       # files (default) or raw
expected_files:
  - index.html
```

- `files` mode parses model output into files using lines that begin with `file_marker` followed by the path, for example `# file: index.html`.
- `raw` mode treats the whole model output as the contents of at most one expected file. Use it for single-function Python tasks where `solution.py` is the natural output. Optional `signature` and `visible_examples` strings are available to the prompt template as `{signature}` and `{examples}`.
- `starter/` files are copied into the grading workspace first and are also included in the prompt through `{starter_files}`.
- `reference/` files are copied as a submission during validation and used as offline distillation targets. They are optional for evaluation but required for every train task used by editing.
- Every other UTF-8 file in the task directory except `task.yaml`, `prompt.md`, `starter/`, and `reference/` is treated as grader support and copied into the workspace after the submission. This includes `grade.py` and hidden tests. Because grader files are copied last, a submission cannot overwrite them.

Splits are assigned only by AutoWSP's deterministic SHA-256 hash ordering of task ids. A pack cannot choose train/val/test membership and a `split` key in task metadata is ignored. The original 28-task builtin suite is exactly 14 train / 6 validation / 8 test; other pack sizes use the existing proportional fallback (about 50% train, 20% validation, remainder test). Very small packs can have no validation or test tasks; editing requires at least one train and one validation task, and reporting requires at least one test task.

## Grader contract

The grade command in `task.yaml` is split with POSIX-style `shlex` and executed without a shell. A first argument of `python` or `python3` is mapped to the same interpreter running AutoWSP, so `python -m pytest -q hidden_tests/` and `python grade.py` are portable commands. Pytest is only available to a grader if it is installed in that interpreter environment; plain-Python grader scripts need no extra dependency.

The command runs with the candidate workspace as its current directory:

1. starter files are written;
2. the model/reference submission is written;
3. grader support files are written last.

The contract is:

- exit code `0` means pass;
- any other exit code means fail;
- if standard output is exactly a JSON object with a numeric `score` in `[0, 1]`, that score is recorded as partial credit, for example `{"score": 0.5}`; partial credit does not change the binary pass/fail meaning of the exit code.

Keep graders small and deterministic. Static-site graders in `examples/packs/static-site/` use `html.parser` and plain text checks; no browser or JavaScript dependency is required in v1.

## Sandbox and honest security limits

Graders run in a fresh temporary directory with output caps, wall-clock timeout, POSIX CPU/memory rlimits where available, a scrubbed environment (`PATH`, `HOME`, `TMPDIR`, and Python settings only), and a Python `sitecustomize` guard that blocks socket connections and Python-level writes outside the temporary directory.

This is best-effort local containment, not a complete kernel sandbox. In particular, non-Python subprocesses can bypass the Python-level guards, process cleanup and resource limits are OS-dependent, and a malicious pack or model artifact should not be run. Treat the sandbox as protection against ordinary accidents, not as a boundary against adversarial code.

## Builtin compatibility pack

The original 28 codeforge tasks remain in `autowsp/codeforge/data/specs.json` for backwards compatibility. The task-pack reader accepts the alias `builtin`, and `autowsp/codeforge/packs/builtin/pack.yaml` points at the same legacy data without duplicating it:

```text
taskpack_validate("builtin")
```

Those tasks use the original legacy hidden-test runner and prompt format, so existing codeforge commands and tests retain their behavior. New packs should use the directory format above.

## Example

`examples/packs/static-site/` contains six tiny static-site tasks with references. They cover navigation links, a contact form with partial-credit output, semantic layout, a linked stylesheet, image alt text, and updating a starter footer. On this machine-sized suite the deterministic split is 3 train / 1 validation / 2 test, which is intentionally small and therefore statistically weak.

A typical agent workflow is:

1. write or copy a pack;
2. add or repair `reference/` solutions until `taskpack_validate` passes;
3. run `taskpack_evaluate` on validation;
4. run `taskpack_edit` and poll `taskpack_status`;
5. only after editing is complete, call `taskpack_report` once and read the paired held-out result.

Do not edit a pack or local model directory between edit and report. The report artifact records this caveat because changing either one in between would make the before/after comparison ambiguous.
