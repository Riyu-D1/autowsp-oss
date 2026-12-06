"""Original tiny coding-task specs and deterministic leakage-safe splits."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib import resources
from typing import Any


@dataclass(frozen=True)
class TaskSpec:
    id: str
    kind: str  # function | project
    name: str
    prompt: str
    signature: str = ""
    visible_examples: tuple = ()
    hidden_tests: tuple = ()
    hidden_test: str = ""
    files: tuple = ()
    reference: str = ""
    reference_files: dict | None = None
    split: str = ""
    grade_command: str = ""
    starter_files: dict | None = None
    grader_files: dict | None = None
    submission_mode: str = ""
    prompt_template: str = ""
    file_marker: str = "# file:"

    @property
    def content_hash(self) -> str:
        payload = {
            "id": self.id, "kind": self.kind, "prompt": self.prompt,
            "signature": self.signature, "files": self.files,
        }
        if self.grade_command:
            payload.update({
                "grade_command": self.grade_command,
                "starter_files": self.starter_files or {},
                "submission_mode": self.submission_mode,
                "file_marker": self.file_marker,
            })
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _coerce(raw: dict[str, Any], split: str) -> TaskSpec:
    return TaskSpec(
        id=raw["id"], kind=raw["kind"], name=raw["name"],
        prompt=raw["prompt"], signature=raw.get("signature", ""),
        visible_examples=tuple(raw.get("visible_examples", ())),
        hidden_tests=tuple(raw.get("hidden_tests", ())),
        hidden_test=raw.get("hidden_test", ""), files=tuple(raw.get("files", ())),
        reference=raw.get("reference", ""),
        reference_files=raw.get("reference_files"), split=split)


def split_assignments(ids: list[str]) -> dict[str, str]:
    """Hash-sorted deterministic split: 14 train / 6 val / 8 test."""
    ordered = sorted(
        ids, key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    if len(ids) != 28:
        # stable proportional fallback for filtered/test datasets
        nt = max(1, int(round(len(ids) * .5)))
        nv = max(1, int(round(len(ids) * .2)))
    else:
        nt, nv = 14, 6
    return {
        x: ("train" if i < nt else "val" if i < nt + nv else "test")
        for i, x in enumerate(ordered)
    }


def load_specs(split: str | None = None) -> list[TaskSpec]:
    data = resources.files("autowsp.codeforge.data").joinpath("specs.json")
    raw = json.loads(data.read_text())
    assign = split_assignments([x["id"] for x in raw])
    specs = [_coerce(x, assign[x["id"]]) for x in raw]
    if split is not None:
        return [s for s in specs if s.split == split]
    return specs


def split_specs() -> dict[str, list[TaskSpec]]:
    specs = load_specs()
    return {sp: [s for s in specs if s.split == sp]
            for sp in ("train", "val", "test")}


def training_specs() -> tuple[list[TaskSpec], list[TaskSpec]]:
    """The only intended entry point for optimization/selection code."""
    parts = split_specs()
    return parts["train"], parts["val"]
