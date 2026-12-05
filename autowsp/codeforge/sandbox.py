"""Small best-effort local subprocess sandbox for generated Python code."""
from __future__ import annotations

import os
import resource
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


def _sitecustomize() -> str:
    return r'''
import builtins, os, socket
ROOT = os.path.realpath(os.getcwd())
def _outside(path):
    try:
        p = os.path.realpath(os.path.abspath(os.path.join(ROOT, str(path))))
        return not (p == ROOT or p.startswith(ROOT + os.sep))
    except Exception:
        return True
_open = builtins.open
def safe_open(file, mode='r', *a, **k):
    if any(c in mode for c in 'wax+') and _outside(file):
        raise PermissionError('write outside sandbox denied')
    return _open(file, mode, *a, **k)
builtins.open = safe_open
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


def write_submission(root: Path, spec, submission) -> None:
    if spec.kind == "project":
        files = submission if isinstance(submission, dict) else parse_file_markers(str(submission))
        for rel, text in files.items():
            rel = str(rel).strip().lstrip("/")
            if not rel or ".." in Path(rel).parts:
                raise ValueError("unsafe project file path")
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
    else:
        (root / "solution.py").write_text(str(submission))


def parse_file_markers(text: str) -> dict[str, str]:
    """Parse '# file: path' sections emitted by the student prompt."""
    out, cur, buf = {}, None, []
    for line in text.splitlines():
        if line.startswith("# file:"):
            if cur: out[cur] = "\n".join(buf).strip() + "\n"
            cur, buf = line.split(":", 1)[1].strip(), []
        elif cur:
            buf.append(line)
    if cur: out[cur] = "\n".join(buf).strip() + "\n"
    return out


def run_hidden_tests(spec, submission, *, timeout_s: float = 10.0,
                     memory_mb: int = 256, output_cap: int = 20000) -> SandboxResult:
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
        (root / "sitecustomize.py").write_text(_sitecustomize())
        env = {
            "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root),
            "PYTHONNOUSERSITE": "1", "HOME": str(root),
        }
        outp, errp = root / "stdout.txt", root / "stderr.txt"
        with outp.open("wb") as so, errp.open("wb") as se:
            try:
                cp = subprocess.run(
                    [sys.executable, "runner.py"],
                    cwd=root, env=env, stdout=so, stderr=se,
                    timeout=timeout_s, preexec_fn=_limits(memory_mb)
                    if os.name == "posix" else None)
                rc, timeout = cp.returncode, False
            except subprocess.TimeoutExpired:
                rc, timeout = None, True
        stdout = outp.read_bytes()[:output_cap].decode(errors="replace")
        stderr = errp.read_bytes()[:output_cap].decode(errors="replace")
        return SandboxResult(
            bool(rc == 0 and not timeout), rc, stdout, stderr,
            timeout=timeout,
            error="timeout" if timeout else "")
