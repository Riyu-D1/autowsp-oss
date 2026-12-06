"""Task-pack loading, validation, evaluation, editing, and reporting."""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

from .agents import ReferenceAgent
from .distill import (
    distill,
    evaluate_specs,
    load_editor_state,
    save_editor_state,
)
from .sandbox import run_hidden_tests
from .score import compare_before_after, pass1_table
from .specs import TaskSpec, _coerce, split_assignments
from .student import HFStudent

_SPLITS = {"train", "val", "test"}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_IGNORED = {".DS_Store", "__pycache__", ".pytest_cache"}


class TaskPackError(ValueError):
    def __init__(self, errors):
        self.errors = [str(e) for e in errors]
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class TaskPack:
    path: str
    name: str
    description: str
    prompt_template: str
    file_marker: str
    tasks: tuple[TaskSpec, ...]
    split_sizes: dict[str, int]


def new_run_id(prefix: str) -> str:
    return _new_run_id(prefix)


def taskpack_runs_root() -> Path:
    return Path(os.environ.get("AUTOWSP_TASKPACK_RUNS", "runs/taskpacks"))


def _new_run_id(prefix: str) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _read_json(path: Path):
    return json.loads(path.read_text())


def _yaml_mapping(path: Path, errors: list[str]) -> dict:
    try:
        data = yaml.safe_load(path.read_text())
    except Exception as e:
        errors.append(f"{path.name}: unreadable YAML: {e}")
        return {}
    if data is None:
        return {}
    if not isinstance(data, dict):
        errors.append(f"{path.name}: top-level YAML value must be a mapping")
        return {}
    return data


def _read_text(path: Path, errors: list[str], label: str) -> str | None:
    try:
        return path.read_text()
    except UnicodeDecodeError:
        errors.append(f"{label}: not valid UTF-8 text")
    except OSError as e:
        errors.append(f"{label}: {e}")
    return None


def _ignored_path(path: Path) -> bool:
    return any(part in _IGNORED for part in path.parts)


def _read_tree(root: Path, errors: list[str], label: str) -> dict[str, str] | None:
    if not root.exists():
        return None
    if not root.is_dir():
        errors.append(f"{label}: exists but is not a directory")
        return None
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if _ignored_path(rel) or not path.is_file():
            continue
        text = _read_text(path, errors, f"{label}/{rel.as_posix()}")
        if text is not None:
            out[rel.as_posix()] = text
    return out


def _read_grader_files(task_dir: Path, errors: list[str], task_id: str) -> dict[str, str]:
    out = {}
    for path in sorted(task_dir.rglob("*")):
        rel = path.relative_to(task_dir)
        if _ignored_path(rel) or not path.is_file():
            continue
        first = rel.parts[0] if rel.parts else ""
        if rel.as_posix() in {"task.yaml", "prompt.md"} or first in {"starter", "reference"}:
            continue
        text = _read_text(path, errors, f"tasks/{task_id}/{rel.as_posix()}")
        if text is not None:
            out[rel.as_posix()] = text
    return out


def _valid_rel(path: str) -> bool:
    p = Path(str(path).strip())
    return bool(str(path).strip()) and not p.is_absolute() and ".." not in p.parts


def _string_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def _split_sizes(ids: list[str], assign: dict[str, str]) -> dict[str, int]:
    return {sp: sum(1 for x in ids if assign[x] == sp) for sp in ("train", "val", "test")}


def _legacy_pack(split: str | None, *, path: str = "builtin",
                 name: str = "builtin-codeforge",
                 description: str = "The original 28 codeforge tasks",
                 specs_path: Path | None = None) -> TaskPack:
    if specs_path is None:
        data = resources.files("autowsp.codeforge.data").joinpath("specs.json").read_text()
    else:
        data = specs_path.read_text()
    raw = json.loads(data)
    ids = [x["id"] for x in raw]
    assign = split_assignments(ids)
    specs = [
        _coerce(x, assign[x["id"]]) for x in raw
        if split is None or assign[x["id"]] == split
    ]
    return TaskPack(
        path=path, name=name, description=description, prompt_template="",
        file_marker="# file:", tasks=tuple(specs),
        split_sizes=_split_sizes(ids, assign))


def _load_task(task_dir: Path, task_id: str, split: str, pack_meta: dict,
               errors: list[str]) -> TaskSpec | None:
    yaml_path = task_dir / "task.yaml"
    prompt_path = task_dir / "prompt.md"
    if not yaml_path.is_file():
        errors.append(f"tasks/{task_id}/task.yaml: missing")
        return None
    if not prompt_path.is_file():
        errors.append(f"tasks/{task_id}/prompt.md: missing")
        return None
    meta = _yaml_mapping(yaml_path, errors)
    prompt = _read_text(prompt_path, errors, f"tasks/{task_id}/prompt.md")
    if prompt is None:
        return None
    if not prompt.strip():
        errors.append(f"tasks/{task_id}/prompt.md: empty")
        return None
    grade = meta.get("grade")
    if not isinstance(grade, str) or not grade.strip():
        errors.append(f"tasks/{task_id}/task.yaml: grade must be a non-empty string")
        return None
    mode = meta.get("submission_mode", "files")
    if mode not in {"files", "raw"}:
        errors.append(f"tasks/{task_id}/task.yaml: submission_mode must be 'files' or 'raw'")
        return None
    expected = meta.get("expected_files", [])
    if not _string_list(expected):
        errors.append(f"tasks/{task_id}/task.yaml: expected_files must be a list of strings")
        return None
    bad = [x for x in expected if not _valid_rel(x)]
    if bad:
        errors.append(f"tasks/{task_id}/task.yaml: unsafe expected_files entries: {bad}")
        return None
    if mode == "raw" and len(expected) > 1:
        errors.append(f"tasks/{task_id}/task.yaml: raw mode accepts at most one expected file")
        return None
    examples = meta.get("visible_examples", [])
    if not _string_list(examples):
        errors.append(f"tasks/{task_id}/task.yaml: visible_examples must be a list of strings")
        return None
    starter = _read_tree(task_dir / "starter", errors, f"tasks/{task_id}/starter") or {}
    reference = _read_tree(task_dir / "reference", errors, f"tasks/{task_id}/reference")
    if reference is not None and mode == "raw" and len(reference) > 1:
        errors.append(f"tasks/{task_id}/reference: raw mode accepts one reference file")
        return None
    reference_text = ""
    if reference:
        reference_text = next(iter(reference.values())) if mode == "raw" else ""
    name = meta.get("name", task_id)
    if not isinstance(name, str):
        errors.append(f"tasks/{task_id}/task.yaml: name must be a string")
        return None
    kind = meta.get("kind") or ("function" if mode == "raw" else "project")
    if kind not in {"function", "project"}:
        errors.append(f"tasks/{task_id}/task.yaml: kind must be 'function' or 'project'")
        return None
    return TaskSpec(
        id=task_id, kind=kind, name=name, prompt=prompt.strip(),
        signature=str(meta.get("signature", "")),
        visible_examples=tuple(examples), files=tuple(expected),
        reference=reference_text,
        reference_files=dict(reference) if reference else None,
        split=split, grade_command=grade.strip(), starter_files=starter,
        grader_files=_read_grader_files(task_dir, errors, task_id),
        submission_mode=mode,
        prompt_template=str(pack_meta.get("prompt_template", "")),
        file_marker=str(pack_meta.get("file_marker", "# file:")))


def load_taskpack(path, split: str | None = None) -> TaskPack:
    if split is not None and split not in _SPLITS:
        raise TaskPackError([f"split must be one of {sorted(_SPLITS)}"])
    if str(path) in {"builtin", "builtin-codeforge"}:
        return _legacy_pack(split)
    root = Path(path).expanduser().resolve()
    errors: list[str] = []
    pack_yaml = root / "pack.yaml"
    if not root.is_dir():
        raise TaskPackError([f"pack path is not a directory: {path}"])
    if not pack_yaml.is_file():
        raise TaskPackError([f"pack.yaml: missing in {path}"])
    meta = _yaml_mapping(pack_yaml, errors)
    if errors:
        raise TaskPackError(errors)
    if "legacy_specs" in meta:
        legacy = meta["legacy_specs"]
        if not isinstance(legacy, str):
            raise TaskPackError(["pack.yaml: legacy_specs must be a string"])
        return _legacy_pack(
            split, path=str(root), name=str(meta.get("name", "builtin-codeforge")),
            description=str(meta.get("description", "The original 28 codeforge tasks")),
            specs_path=(root / legacy).resolve())
    name = meta.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("pack.yaml: name must be a non-empty string")
    template = meta.get("prompt_template")
    if not isinstance(template, str) or not template.strip():
        errors.append("pack.yaml: prompt_template must be a non-empty string")
    elif "{prompt}" not in template:
        errors.append("pack.yaml: prompt_template must contain {prompt}")
    marker = meta.get("file_marker")
    if not isinstance(marker, str) or not marker:
        errors.append("pack.yaml: file_marker must be a non-empty string")
    tasks_root = root / "tasks"
    if not tasks_root.is_dir():
        errors.append("tasks/: missing")
    if errors:
        raise TaskPackError(errors)
    task_ids = sorted(p.name for p in tasks_root.iterdir() if p.is_dir())
    if not task_ids:
        errors.append("tasks/: pack contains no task directories")
    bad_ids = [x for x in task_ids if not _ID_RE.fullmatch(x)]
    if bad_ids:
        errors.append(f"tasks/: unsafe task ids: {bad_ids}")
    if errors:
        raise TaskPackError(errors)
    assign = split_assignments(task_ids)
    tasks = []
    for task_id in task_ids:
        task_split = assign[task_id]
        if split is not None and task_split != split:
            continue
        spec = _load_task(tasks_root / task_id, task_id, task_split, meta, errors)
        if spec is not None:
            tasks.append(spec)
    if errors:
        raise TaskPackError(errors)
    return TaskPack(
        path=str(root), name=name.strip(),
        description=str(meta.get("description", "")),
        prompt_template=template, file_marker=marker, tasks=tuple(tasks),
        split_sizes=_split_sizes(task_ids, assign))


def _reference_submission(spec: TaskSpec):
    if spec.reference_files is not None:
        return dict(spec.reference_files)
    return spec.reference


def validate_taskpack(path) -> dict:
    try:
        pack = load_taskpack(path)
    except TaskPackError as e:
        return {
            "valid": False, "schema_errors": e.errors, "task_count": 0,
            "split_sizes": {"train": 0, "val": 0, "test": 0},
            "reference_results": [], "all_references_pass": False,
            "reference_complete": False,
        }
    rows = []
    for spec in pack.tasks:
        has_ref = spec.reference_files is not None or bool(spec.reference)
        row = {"task_id": spec.id, "has_reference": has_ref, "passed": None, "stderr": ""}
        if has_ref:
            result = run_hidden_tests(spec, _reference_submission(spec))
            row.update({
                "passed": result.passed, "stderr": (result.stderr or result.error)[-300:],
                "score": result.score,
            })
        rows.append(row)
    checked = [r for r in rows if r["has_reference"]]
    all_pass = all(bool(r["passed"]) for r in checked)
    return {
        "valid": all_pass,
        "schema_errors": [],
        "name": pack.name,
        "description": pack.description,
        "task_count": len(pack.tasks),
        "split_sizes": pack.split_sizes,
        "reference_results": rows,
        "all_references_pass": all_pass,
        "reference_complete": len(checked) == len(rows),
    }


def _public_row(row: dict) -> dict:
    return {
        "task_id": row["spec_id"], "passed": row["passed"],
        "passes": row["passes"], "n": row["n"], "score": row.get("score"),
        "stderr": row.get("stderr", ""),
    }


def _artifact_run_dir(run_id: str, runs_root: Path | None = None) -> Path:
    if not _RUN_ID_RE.fullmatch(run_id):
        raise TaskPackError(["invalid run id"])
    return (runs_root or taskpack_runs_root()) / run_id


def evaluate_taskpack(path, model: str, *, split: str = "val", samples: int = 1,
                      student=None, student_factory=None,
                      runs_root: Path | None = None,
                      run_id: str | None = None) -> dict:
    if int(samples) < 1:
        raise TaskPackError(["samples must be at least 1"])
    pack = load_taskpack(path, split=split)
    student = student or (student_factory or HFStudent)(model)
    rows = evaluate_specs(student, pack.tasks, n=int(samples))
    run_id = run_id or _new_run_id("eval")
    run_dir = _artifact_run_dir(run_id, runs_root)
    artifact = {
        "type": "taskpack_eval", "run_id": run_id, "pack_path": pack.path,
        "pack_name": pack.name, "model": model, "split": split,
        "samples": int(samples), "metrics": pass1_table(rows), "rows": rows,
    }
    _write_json(run_dir / "eval.json", artifact)
    return {
        "run_id": run_id, "split": split, "metrics": artifact["metrics"],
        "rows": [_public_row(r) for r in rows],
        "artifact": str(run_dir / "eval.json"),
    }


def _missing_or_bad_references(specs) -> list[str]:
    bad = []
    for spec in specs:
        if spec.reference_files is None and not spec.reference:
            bad.append(f"{spec.id}: missing reference")
            continue
        result = run_hidden_tests(spec, _reference_submission(spec))
        if not result.passed:
            bad.append(f"{spec.id}: reference fails grader")
    return bad


def edit_taskpack(path, model: str, *, rounds: int = 2, samples: int = 2,
                  max_steps: int = 24, student=None, student_factory=None,
                  runs_root: Path | None = None, run_id: str | None = None) -> dict:
    if int(rounds) < 1 or int(samples) < 1 or int(max_steps) < 1:
        raise TaskPackError(["rounds, samples, and max_steps must be positive"])
    train_pack = load_taskpack(path, split="train")
    val_pack = load_taskpack(path, split="val")
    if not train_pack.tasks or not val_pack.tasks:
        raise TaskPackError(["pack must contain at least one train and one validation task"])
    bad_refs = _missing_or_bad_references(train_pack.tasks)
    if bad_refs:
        raise TaskPackError(bad_refs)
    student = student or (student_factory or HFStudent)(model)
    agent = ReferenceAgent()
    run_id = run_id or _new_run_id("edit")
    run_dir = _artifact_run_dir(run_id, runs_root)
    baseline_val_rows = evaluate_specs(student, val_pack.tasks, n=1, seed=700)
    dres = distill(
        student, agent, train_pack.tasks, val_pack.tasks,
        rounds=int(rounds), samples_per_spec=int(samples),
        max_steps=int(max_steps), out_dir=run_dir)
    editor = dres.pop("_editor")
    try:
        distilled_val_rows = evaluate_specs(student, val_pack.tasks, n=1, seed=900)
        save_editor_state(editor, run_dir / "editor_state.pt")
    finally:
        editor.close()
    artifact = {
        "type": "taskpack_edit", "run_id": run_id, "pack_path": train_pack.path,
        "pack_name": train_pack.name, "model": model, "rounds": int(rounds),
        "samples": int(samples), "max_steps": int(max_steps),
        "split_sizes": train_pack.split_sizes,
        "baseline_val": pass1_table(baseline_val_rows),
        "baseline_val_rows": baseline_val_rows,
        "distilled_val": pass1_table(distilled_val_rows),
        "distilled_val_rows": distilled_val_rows,
        "distill": dres,
        "edit_manifest": dres["edit_manifest"],
    }
    _write_json(run_dir / "edit.json", artifact)
    return {
        "run_id": run_id, "status": "completed",
        "edit_manifest": artifact["edit_manifest"],
        "baseline_val": artifact["baseline_val"],
        "distilled_val": artifact["distilled_val"],
        "rounds_run": dres["rounds_run"],
        "artifact": str(run_dir / "edit.json"),
    }


def _report_markdown(result: dict) -> str:
    def row(label, metrics):
        return (f"| {label} | {metrics['pass@1']:.3f} | {metrics['passed']}/{metrics['n']} | "
                f"[{metrics['ci95'][0]:.3f}, {metrics['ci95'][1]:.3f}] |")
    lines = [
        "# task pack held-out report", "",
        "| model | test pass@1 | passed | 95% CI |", "|---|---:|---:|---|",
        row("before", result["before"]), row("after", result["after"]), "",
        f"Paired test: gained {result['paired_test']['gained']}, lost {result['paired_test']['lost']}, McNemar p={result['paired_test']['mcnemar_p']:.3f}.",
        "", "## Caveats", *[f"- {x}" for x in result["caveats"]], "",
    ]
    return "\n".join(lines)


def report_taskpack(run_id: str, *, student=None, student_factory=None,
                    runs_root: Path | None = None) -> dict:
    run_dir = _artifact_run_dir(run_id, runs_root)
    report_path = run_dir / "test_report.json"
    edit_path = run_dir / "edit.json"
    if report_path.exists():
        result = _read_json(report_path)
        return {
            "run_id": run_id, "before": result["before"], "after": result["after"],
            "paired_test": result["paired_test"], "caveats": result["caveats"],
            "artifact": str(report_path), "cached": True,
        }
    if not edit_path.exists():
        raise TaskPackError([f"edit run not found or incomplete: {run_id}"])
    edit = _read_json(edit_path)
    pack = load_taskpack(edit["pack_path"], split="test")
    if not pack.tasks:
        raise TaskPackError(["pack has no test tasks to report"])
    student = student or (student_factory or HFStudent)(edit["model"])
    editor = load_editor_state(student, run_dir / "editor_state.pt")
    try:
        after_rows = evaluate_specs(student, pack.tasks, n=1, seed=1100)
    finally:
        editor.close()
    before_rows = evaluate_specs(student, pack.tasks, n=1, seed=1100)
    result = {
        "type": "taskpack_report", "run_id": run_id,
        "pack_path": edit["pack_path"], "pack_name": edit["pack_name"],
        "model": edit["model"],
        "before": pass1_table(before_rows), "before_rows": before_rows,
        "after": pass1_table(after_rows), "after_rows": after_rows,
        "paired_test": compare_before_after(
            [r["passed"] for r in before_rows], [r["passed"] for r in after_rows]),
        "edit_manifest": edit["edit_manifest"],
        "caveats": [
            "small held-out suite: confidence intervals are wide",
            "task-pack gains are narrow and may not transfer to other tasks or models",
            "this does not make a small open-weight model frontier-class",
            "the pack and local model files must not be edited between taskpack_edit and taskpack_report",
        ],
    }
    _write_json(report_path, result)
    (run_dir / "report.md").write_text(_report_markdown(result))
    return {
        "run_id": run_id, "before": result["before"], "after": result["after"],
        "paired_test": result["paired_test"], "caveats": result["caveats"],
        "artifact": str(report_path), "report_md": str(run_dir / "report.md"),
        "cached": False,
    }


def taskpack_run_status(run_id: str, *, runs_root: Path | None = None) -> dict:
    try:
        run_dir = _artifact_run_dir(run_id, runs_root)
    except TaskPackError as e:
        return {"run_id": run_id, "status": "unknown", "error": str(e)}
    out = {"run_id": run_id, "status": "unknown", "path": str(run_dir)}
    if (run_dir / "test_report.json").exists():
        out["status"] = "reported"
    elif (run_dir / "edit.json").exists():
        out["status"] = "completed"
    elif (run_dir / "eval.json").exists():
        out["status"] = "completed"
    return out
