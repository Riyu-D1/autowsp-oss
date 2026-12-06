"""Small best-effort local subprocess sandbox for generated Python code."""
from __future__ import annotations

import json
import os
import resource
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SandboxResult:
    passed: bool
    returncode: int | None
    stdout: str
    stderr: str
    timeout: bool = False
    error: str = ""
    score: float | None = None


def _sitecustomize() -> str:
    return r'''
import builtins, io, os, socket
ROOT = os.path.realpath(os.getcwd())
def _outside(path):
    try:
        p = os.path.realpath(os.path.abspath(os.path.join(ROOT, str(path))))
        if p == os.path.realpath(os.devnull):
            return False
        return not (p == ROOT or p.startswith(ROOT + os.sep))
    except Exception:
        return True
_open = builtins.open
def safe_open(file, mode='r', *a, **k):
    if any(c in mode for c in 'wax+') and _outside(file):
        raise PermissionError('write outside sandbox denied')
    return _open(file, mode, *a, **k)
builtins.open = safe_open
io.open = safe_open
os_open = os.open
def safe_os_open(file, flags, *a, **k):
    if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC) and _outside(file):
        raise PermissionError('write outside sandbox denied')
    return os_open(file, flags, *a, **k)
os.open = safe_os_open
class _NoNet(Exception): pass
def _blocked(*a, **k): raise OSError('network disabled in codeforge sandbox')
socket.socket.connect = _blocked
socket.create_connection = _blocked
'''


def _limits(memory_mb: int):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
        mem = int(memory_mb) * 1024 * 1024
        for r in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
            try:
                resource.setrlimit(r, (mem, mem))
            except (ValueError, OSError):
                pass
    return apply


def _safe_relpath(rel) -> Path:
    text = str(rel).strip()
    path = Path(text)
    if not text or path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe file path")
    return path


def _write_files(root: Path, files: dict) -> None:
    for rel, text in files.items():
        p = root / _safe_relpath(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(text))


def write_submission(root: Path, spec, submission) -> None:
    mode = spec.submission_mode or ("files" if spec.kind == "project" else "raw")
    if mode == "files":
        files = submission if isinstance(submission, dict) else parse_file_markers(
            str(submission), marker=spec.file_marker)
        _write_files(root, files)
        return
    if mode == "raw":
        if isinstance(submission, dict):
            if spec.files and spec.files[0] in submission:
                text = submission[spec.files[0]]
            elif len(submission) == 1:
                text = next(iter(submission.values()))
            else:
                raise ValueError("raw submission must contain its single expected file")
        else:
            text = str(submission)
        target = spec.files[0] if spec.files else "solution.py"
        _write_files(root, {target: text})
        return
    raise ValueError(f"unknown submission mode: {mode}")


def parse_file_markers(text: str, marker: str = "# file:") -> dict[str, str]:
    """Parse file-marker sections emitted by the student prompt."""
    if not marker:
        raise ValueError("file marker must not be empty")
    out, cur, buf = {}, None, []
    for line in text.splitlines():
        if line.startswith(marker):
            if cur: out[cur] = "\n".join(buf).strip() + "\n"
            cur, buf = line[len(marker):].strip(), []
        elif cur:
            buf.append(line)
    if cur: out[cur] = "\n".join(buf).strip() + "\n"
    return out


def _sandbox_env(root: Path) -> dict:
    return {
        "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root),
        "PYTHONNOUSERSITE": "1", "HOME": str(root), "TMPDIR": str(root),
    }


def _run_argv(argv, root: Path, *, timeout_s: float, memory_mb: int,
             output_cap: int) -> SandboxResult:
    (root / "sitecustomize.py").write_text(_sitecustomize())
    env = _sandbox_env(root)
    outp, errp = root / "stdout.txt", root / "stderr.txt"
    with outp.open("wb") as so, errp.open("wb") as se:
        kwargs = {
            "cwd": root, "env": env, "stdout": so, "stderr": se,
            "preexec_fn": _limits(memory_mb) if os.name == "posix" else None,
        }
        if os.name == "posix":
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(argv, **kwargs)
        try:
            proc.wait(timeout=timeout_s)
            rc, timeout = proc.returncode, False
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, 9)
                else:
                    proc.kill()
            finally:
                proc.wait()
            rc, timeout = None, True
    stdout = outp.read_bytes()[:output_cap].decode(errors="replace")
    stderr = errp.read_bytes()[:output_cap].decode(errors="replace")
    return SandboxResult(
        bool(rc == 0 and not timeout), rc, stdout, stderr,
        timeout=timeout, error="timeout" if timeout else "")


def _extract_score(stdout: str) -> float | None:
    try:
        obj = json.loads(stdout.strip())
    except Exception:
        return None
    if not isinstance(obj, dict) or "score" not in obj:
        return None
    score = obj["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    if 0.0 <= float(score) <= 1.0:
        return float(score)
    return None


def run_grade_command(spec, submission, *, timeout_s: float = 10.0,
                      memory_mb: int = 256, output_cap: int = 20000) -> SandboxResult:
    try:
        argv = shlex.split(spec.grade_command)
    except ValueError as e:
        return SandboxResult(False, None, "", "", error=f"grade command: {e}")
    if not argv:
        return SandboxResult(False, None, "", "", error="grade command is empty")
    if Path(argv[0]).name in {"python", "python3"}:
        argv[0] = sys.executable
    with tempfile.TemporaryDirectory(prefix="codeforge-") as td:
        root = Path(td)
        try:
            _write_files(root, spec.starter_files or {})
            write_submission(root, spec, submission)
            _write_files(root, spec.grader_files or {})
        except Exception as e:
            return SandboxResult(False, None, "", "", error=f"submission write: {e}")
        result = _run_argv(argv, root, timeout_s=timeout_s,
                           memory_mb=memory_mb, output_cap=output_cap)
        result.score = _extract_score(result.stdout)
        return result


def run_hidden_tests(spec, submission, *, timeout_s: float = 10.0,
                     memory_mb: int = 256, output_cap: int = 20000) -> SandboxResult:
    if spec.grade_command:
        return run_grade_command(
            spec, submission, timeout_s=timeout_s, memory_mb=memory_mb,
            output_cap=output_cap)
    with tempfile.TemporaryDirectory(prefix="codeforge-") as td:
        root = Path(td)
        try:
            write_submission(root, spec, submission)
        except Exception as e:
            return SandboxResult(False, None, "", "", error=f"submission write: {e}")
        if spec.kind == "project":
            test_src = spec.hidden_test
        else:
            test_src = "from solution import *\n" + "\n".join(spec.hidden_tests) + "\n"
        (root / "test_hidden.py").write_text(test_src)
        (root / "runner.py").write_text(
            "import traceback\n"
            "try:\n"
            "    ns={\"__name__\":\"test_hidden\"}\n"
            "    exec(compile(open('test_hidden.py').read(), 'test_hidden.py', 'exec'), ns)\n"
            "    tests=[v for k,v in ns.items() if k.startswith('test_') and callable(v)]\n"
            "    if not tests: pass\n"
            "    for f in tests: f()\n"
            "    print('PASS')\n"
            "except Exception:\n"
            "    traceback.print_exc(); raise SystemExit(1)\n")
        return _run_argv(
            [sys.executable, "runner.py"], root, timeout_s=timeout_s,
            memory_mb=memory_mb, output_cap=output_cap)
