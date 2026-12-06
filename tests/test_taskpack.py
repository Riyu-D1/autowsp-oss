import json
import shutil
import time
from pathlib import Path

import pytest
import torch

import autowsp.mcp_server as srv
from autowsp.codeforge.distill import _loss_for_pair, solution_to_text
from autowsp.codeforge.sandbox import run_hidden_tests
from autowsp.codeforge.specs import TaskSpec
from autowsp.codeforge.student import render_prompt
from autowsp.codeforge.taskpack import (
    edit_taskpack,
    load_taskpack,
    validate_taskpack,
)

STATIC_PACK = Path(__file__).parents[1] / "examples" / "packs" / "static-site"


def test_taskpack_loader_schema_and_deterministic_splits(tmp_path):
    pack = load_taskpack(STATIC_PACK)
    again = load_taskpack(STATIC_PACK)
    assert pack.name == "static-site-tiny"
    assert len(pack.tasks) == 6
    assert pack.split_sizes == {"train": 3, "val": 1, "test": 2}
    assert [(t.id, t.split) for t in pack.tasks] == [
        (t.id, t.split) for t in again.tasks
    ]
    assert all(t.grader_files for t in pack.tasks)
    footer = next(t for t in pack.tasks if t.id == "footer-year")
    rendered = render_prompt(footer)
    assert "Copyright placeholder" in rendered
    assert "footer text mismatch" not in rendered

    copied = tmp_path / "pack"
    shutil.copytree(STATIC_PACK, copied)
    task_yaml = copied / "tasks" / "nav-links" / "task.yaml"
    task_yaml.write_text(task_yaml.read_text() + "split: train\n")
    rigged = load_taskpack(copied)
    assert [(t.id, t.split) for t in rigged.tasks] == [
        (t.id, t.split) for t in pack.tasks
    ]


def test_taskpack_validate_and_schema_errors(tmp_path):
    out = validate_taskpack(STATIC_PACK)
    assert out["valid"] is True
    assert out["schema_errors"] == []
    assert out["task_count"] == 6
    assert out["split_sizes"] == {"train": 3, "val": 1, "test": 2}
    assert out["reference_complete"] is True
    assert all(r["passed"] for r in out["reference_results"])

    copied = tmp_path / "broken"
    shutil.copytree(STATIC_PACK, copied)
    task_yaml = copied / "tasks" / "nav-links" / "task.yaml"
    original = task_yaml.read_text()
    task_yaml.write_text(original.replace("grade: python grade.py\n", ""))
    bad = validate_taskpack(copied)
    assert bad["valid"] is False
    assert any("grade" in e for e in bad["schema_errors"])
    task_yaml.write_text(original.replace("  - index.html\n", "  - /tmp/index.html\n"))
    bad = validate_taskpack(copied)
    assert bad["valid"] is False
    assert any("unsafe expected_files" in e for e in bad["schema_errors"])


def test_raw_function_pack_roundtrip(tmp_path):
    task = tmp_path / "tasks" / "double-fn"
    (task / "reference").mkdir(parents=True)
    (tmp_path / "pack.yaml").write_text(
        "name: raw-fn\n"
        "file_marker: '# file:'\n"
        "prompt_template: 'Task: {prompt}\\n'\n"
    )
    (task / "task.yaml").write_text(
        "name: double-fn\n"
        "grade: python grade.py\n"
        "submission_mode: raw\n"
        "expected_files: [solution.py]\n"
    )
    (task / "prompt.md").write_text("Write double(x) in solution.py.\n")
    (task / "grade.py").write_text(
        "from solution import double\n"
        "raise SystemExit(0 if double(2) == 4 else 1)\n"
    )
    (task / "reference" / "solution.py").write_text(
        "def double(x):\n    return x * 2\n"
    )
    pack = load_taskpack(tmp_path)
    assert len(pack.tasks) == 1
    assert pack.tasks[0].submission_mode == "raw"
    assert validate_taskpack(tmp_path)["valid"] is True


def _command_spec(source: str) -> TaskSpec:
    return TaskSpec(
        id="cmd", kind="project", name="cmd", prompt="make a file",
        files=("index.html",), grade_command="python grade.py",
        grader_files={"grade.py": source}, submission_mode="files",
        file_marker="# file:",
    )


def test_grader_pass_fail_partial_timeout_and_network_block():
    submission = {"index.html": "<html></html>\n"}
    ok = run_hidden_tests(_command_spec("print('PASS')\n"), submission)
    assert ok.passed and ok.returncode == 0

    fail = run_hidden_tests(_command_spec("raise SystemExit(1)\n"), submission)
    assert not fail.passed and fail.returncode == 1

    partial_src = (
        "import json\n"
        "print(json.dumps({'score': 0.5}))\n"
        "raise SystemExit(1)\n"
    )
    partial = run_hidden_tests(_command_spec(partial_src), submission)
    assert not partial.passed and partial.score == pytest.approx(0.5)

    slow = run_hidden_tests(
        _command_spec("while True:\n    pass\n"), submission, timeout_s=0.5)
    assert not slow.passed and slow.timeout

    net = run_hidden_tests(
        _command_spec(
            "import socket\n"
            "socket.create_connection(('example.com', 80), timeout=1)\n"
        ), submission)
    assert not net.passed
    assert "network disabled" in net.stderr


def test_pytest_grader_command_and_nested_hidden_tests():
    spec = TaskSpec(
        id="pytest-task", kind="function", name="double", prompt="double",
        files=("solution.py",), grade_command="python -m pytest -q hidden_tests/",
        grader_files={
            "hidden_tests/test_hidden.py": (
                "from solution import double\n\n"
                "def test_double():\n    assert double(2) == 4\n"
            )
        },
        submission_mode="raw",
    )
    assert run_hidden_tests(spec, "def double(x):\n    return x * 2\n").passed
    assert not run_hidden_tests(spec, "def double(x):\n    return x\n").passed


def test_absolute_and_parent_submission_paths_are_rejected():
    for bad_path in ("/tmp/escape.txt", "../escape.txt"):
        result = run_hidden_tests(
            _command_spec("print('PASS')\n"), {bad_path: "escaped"})
        assert not result.passed
        assert "submission write" in result.error


def test_grader_python_write_outside_sandbox_is_denied(tmp_path):
    target = tmp_path / "escape.txt"
    source = (
        "from pathlib import Path\n"
        f"Path({str(target)!r}).write_text('escaped')\n"
    )
    result = run_hidden_tests(_command_spec(source), {"index.html": "<html></html>\n"})
    assert not result.passed
    assert "write outside sandbox denied" in result.stderr
    assert not target.exists()


def test_builtin_specs_load_through_taskpack_reader():
    pack = load_taskpack("builtin")
    assert pack.split_sizes == {"train": 14, "val": 6, "test": 8}
    assert len(pack.tasks) == 28
    assert len(load_taskpack("builtin", split="val").tasks) == 6


def test_taskpack_validate_cli_equivalent(capsys):
    from autowsp.codeforge.cli import main

    assert main(["taskpack-validate", str(STATIC_PACK)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True and out["task_count"] == 6


class _TokenizerWithEOS:
    def __init__(self, base):
        self.base = base
        self.eos_token = "\0"
        self.eos_token_id = 0
        self.pad_token_id = 0

    def __call__(self, text, return_tensors="pt"):
        return self.base(text, return_tensors=return_tensors)

    def decode(self, ids):
        return self.base.decode(ids)


class _StubStudent:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = _TokenizerWithEOS(tokenizer)
        self.device = torch.device("cpu")

    def generate_batch(self, specs, *, n=1, temperature=0.0, seed=0):
        out = []
        for spec in specs:
            solution = (
                dict(spec.reference_files)
                if spec.reference_files is not None else spec.reference
            )
            out.append([solution_to_text(spec, solution) for _ in range(int(n))])
        return out


@pytest.fixture()
def stub_student(tiny_model, tokenizer):
    return _StubStudent(tiny_model, tokenizer)


def test_static_pack_references_have_supervised_training_tokens(stub_student):
    for spec in load_taskpack(STATIC_PACK, split="train").tasks:
        target = solution_to_text(spec, dict(spec.reference_files))
        loss = _loss_for_pair(stub_student, spec, target)
        assert loss is not None
        assert torch.isfinite(loss)


def test_mcp_taskpack_tools_with_stub_student(monkeypatch, tmp_path, stub_student):
    monkeypatch.setenv("AUTOWSP_TASKPACK_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(srv, "_load_student", lambda model: stub_student)

    val = srv.taskpack_validate(str(STATIC_PACK))
    assert val["valid"] is True

    ev = srv.taskpack_evaluate(str(STATIC_PACK), "stub-model", split="val", samples=1)
    assert ev["metrics"]["n"] == 1
    assert ev["metrics"]["pass@1"] == 1.0
    assert ev["rows"][0]["task_id"] == "nav-links"
    assert (tmp_path / "runs" / ev["run_id"] / "eval.json").exists()

    started = srv.taskpack_edit(
        str(STATIC_PACK), "stub-model", rounds=1, samples=1, max_steps=1)
    assert started["status"] == "running"
    deadline = time.time() + 30
    while time.time() < deadline:
        status = srv.taskpack_status(started["run_id"])
        if status["status"] != "running":
            break
        time.sleep(0.05)
    assert status["status"] == "completed", status.get("error", status)
    assert "edit_manifest" in status

    report = srv.taskpack_report(started["run_id"])
    assert report["before"]["n"] == report["after"]["n"] == 2
    assert set(report["paired_test"]) == {"gained", "lost", "mcnemar_p"}
    assert report["cached"] is False
    cached = srv.taskpack_report(started["run_id"])
    assert cached["cached"] is True


def test_edit_path_never_reads_test_task_files(monkeypatch, tmp_path, stub_student):
    test_ids = {t.id for t in load_taskpack(STATIC_PACK, split="test").tasks}
    assert test_ids
    original_read_text = Path.read_text

    def guarded_read_text(self, *args, **kwargs):
        if any(f"tasks/{task_id}" in str(self) for task_id in test_ids):
            raise AssertionError("test split file read during edit")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    out = edit_taskpack(
        STATIC_PACK, "stub-model", rounds=1, samples=1, max_steps=1,
        student=stub_student, runs_root=tmp_path / "runs")
    assert out["status"] == "completed"
