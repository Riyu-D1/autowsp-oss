"""Frontier-agent adapters, credential gating, and content-addressed cache."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


class FrontierAgent:
    name = "agent"
    calls = 0
    cache_hits = 0

    def solve(self, spec) -> str | dict:
        raise NotImplementedError


class ReferenceAgent(FrontierAgent):
    """Offline oracle replaying the spec's verified reference solution."""
    name = "reference"

    def solve(self, spec):
        if spec.reference_files is not None:
            return dict(spec.reference_files)
        return spec.reference


class MockAgent(ReferenceAgent):
    name = "mock"


class CLIFrontierAgent(FrontierAgent):
    def __init__(self, executable: str, cache_dir: Path | None = None,
                 allow_frontier: bool = False, max_calls: int = 8):
        self.executable = executable
        self.name = Path(executable).name
        self.allow_frontier = allow_frontier
        self.max_calls = int(max_calls)
        self.cache_dir = cache_dir or (
            Path.home() / ".cache" / "autowsp" / "codeforge" / "frontier" / self.name)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = self.cache_hits = 0

    def _cache_path(self, spec):
        key = hashlib.sha256(
            (self.name + "\n" + spec.content_hash + "\n" + spec.prompt).encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.json"

    def solve(self, spec):
        path = self._cache_path(spec)
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())["solution"]
        if not self.allow_frontier:
            raise RuntimeError("frontier calls require --allow-frontier")
        if self.calls >= self.max_calls:
            raise RuntimeError("frontier max-calls cap reached")
        self.calls += 1
        text = self._call(spec)
        path.write_text(json.dumps({"spec": spec.id, "solution": text}))
        return text

    def _call(self, spec):
        cmd = [self.executable, "-p", spec.prompt]
        cp = subprocess.run(cmd, text=True, capture_output=True, timeout=120)
        if cp.returncode != 0:
            raise RuntimeError(f"{self.name} exited {cp.returncode}")
        return cp.stdout.strip()


def credentials_present(name: str) -> bool:
    if name.startswith("claude"):
        return bool(os.environ.get("ANTHROPIC_API_KEY")) or bool(
            Path.home().joinpath(".claude").exists())
    if name.startswith("codex"):
        return bool(os.environ.get("OPENAI_API_KEY"))
    return False


def detect_agent(prefer: str = "auto", *, allow_frontier: bool = False,
                 max_calls: int = 8, path: str | None = None) -> FrontierAgent:
    """Detect an installed frontier CLI, falling back to the reference oracle."""
    if prefer == "reference":
        return ReferenceAgent()
    candidates = [prefer] if prefer != "auto" else ["claude", "codex", "cursor-agent"]
    for name in candidates:
        exe = shutil.which(name, path=path)
        if exe and allow_frontier and credentials_present(name):
            return CLIFrontierAgent(
                exe, allow_frontier=allow_frontier, max_calls=max_calls)
    return ReferenceAgent()
