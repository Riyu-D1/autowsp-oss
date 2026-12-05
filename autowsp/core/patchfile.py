"""Shareable ``.wsp`` patch files: safetensors + JSON manifest.

A patch is a stack of one or more *edit groups*. Each group stores, per
edited layer, the column indices, the direction used, alpha, and the exact
per-column delta — enough to apply, verify, and revert the edit
deterministically on a copy of the same base model. Single-candidate
edits are a one-group stack; DSL programs (``core/dsl.py``) serialise to
multi-group stacks. Generative params (strategy, direction source,
program ops) are recorded for transparency; the stored deltas are what
actually apply/revert.

Layout (group ``i``)::

    tensors:  "g{i}.layers"      int64 [L]           layer indices
              "g{i}.columns"     int64 [L, K]        padded with -1
              "g{i}.deltas"      float32 [L, K, D]   per-column weight delta
              "g{i}.directions"  float32 [L, d_dir]  fault direction used
              "g{i}.alphas"      float32 [L]
    metadata: JSON manifest — model_id, base sha256, per-group tensor and
              params (``groups``), eval results, creation time.

Format v1 files (unprefixed single-group keys) still load: they decode to
a single group.
"""

from __future__ import annotations

import hashlib
import json
import time

import torch

FORMAT_VERSION = 2


def model_sha256(model) -> str:
    """SHA-256 over the full state dict (sorted names, raw tensor bytes).

    Hashes the *stored bytes* via ``view(torch.uint8)`` — dtype-agnostic
    (NumPy has no bfloat16, so ``t.numpy()`` crashes on bf16 weights),
    so the fingerprint works identically for fp32/bf16/fp16 models.
    """
    h = hashlib.sha256()
    for name in sorted(model.state_dict()):
        t = model.state_dict()[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _normalise_groups(
    groups, manifest, layers, columns, deltas, directions, alphas
) -> list[dict]:
    """Accept either explicit groups or the legacy single-edit kwargs."""
    if groups:
        return list(groups)
    return [
        {
            "tensor": manifest.get("tensor", "mlp.down_proj"),
            "layers": layers,
            "columns": columns,
            "deltas": deltas,
            "directions": directions,
            "alphas": alphas,
            "params": manifest.get("params", {}),
        }
    ]


def save_patch(
    path: str,
    *,
    layers: list[int] | None = None,
    columns: dict[int, list[int]] | None = None,
    deltas: dict[int, torch.Tensor] | None = None,
    directions: dict[int, torch.Tensor] | None = None,
    alphas: dict[int, float] | None = None,
    groups: list[dict] | None = None,
    manifest: dict,
) -> str:
    """Write a .wsp safetensors file.

    Each group's ``deltas[layer]`` is a ``[K, d_out]`` tensor — the change
    applied to ``W[:, col]`` for each column. The manifest records each
    group's tensor name and params under ``groups``.
    """
    from safetensors.torch import save_file

    groups = _normalise_groups(
        groups, manifest, layers, columns, deltas, directions, alphas
    )
    tensors: dict[str, torch.Tensor] = {}
    group_meta = []
    for i, g in enumerate(groups):
        glayers = list(g["layers"])
        K = max(len(g["columns"][l]) for l in glayers)
        D = next(iter(g["deltas"].values())).shape[1]
        d_dir = next(iter(g["directions"].values())).shape[0]
        # serialization containers — .wsp files are a CPU format
        cols = torch.full(
            (len(glayers), K), -1, dtype=torch.int64, device="cpu")
        dels = torch.zeros(
            len(glayers), K, D, dtype=torch.float32, device="cpu")
        dirs = torch.zeros(
            len(glayers), d_dir, dtype=torch.float32, device="cpu")
        alps = torch.zeros(len(glayers), dtype=torch.float32, device="cpu")
        for j, l in enumerate(glayers):
            cs = g["columns"][l]
            cols[j, : len(cs)] = torch.as_tensor(
                cs, dtype=torch.int64, device="cpu")
            dels[j, : len(cs)] = g["deltas"][l].float().cpu()
            dirs[j] = g["directions"][l].float().cpu()
            alps[j] = g["alphas"][l]
        tensors[f"g{i}.layers"] = torch.as_tensor(
            glayers, dtype=torch.int64, device="cpu")
        tensors[f"g{i}.columns"] = cols
        tensors[f"g{i}.deltas"] = dels
        tensors[f"g{i}.directions"] = dirs
        tensors[f"g{i}.alphas"] = alps
        group_meta.append(
            {"tensor": g["tensor"], "params": g.get("params", {})}
        )
    meta = dict(manifest)
    meta["format_version"] = FORMAT_VERSION
    meta["n_groups"] = len(groups)
    meta["groups"] = group_meta
    meta.setdefault("tensor", groups[0]["tensor"])
    save_file(tensors, path, metadata={"manifest": json.dumps(meta)})
    return path


def _decode_group(tensors: dict, prefix: str, meta: dict) -> dict:
    """One group's tensors -> {tensor, layers, columns, deltas, ...}."""
    layers = [int(l) for l in tensors[f"{prefix}layers"].tolist()]
    cols_t, dels, dirs, alps = (
        tensors[f"{prefix}columns"],
        tensors[f"{prefix}deltas"],
        tensors[f"{prefix}directions"],
        tensors[f"{prefix}alphas"],
    )
    columns, deltas, directions, alphas = {}, {}, {}, {}
    for j, l in enumerate(layers):
        cs = [int(c) for c in cols_t[j].tolist() if c >= 0]
        columns[l] = cs
        deltas[l] = dels[j, : len(cs)]
        directions[l] = dirs[j]
        alphas[l] = float(alps[j])
    return {
        "tensor": meta.get("tensor", "mlp.down_proj"),
        "layers": layers,
        "columns": columns,
        "deltas": deltas,
        "directions": directions,
        "alphas": alphas,
        "params": meta.get("params", {}),
    }


def load_patch(path: str) -> dict:
    """Read a .wsp file -> {"tensors", "manifest", "groups"}."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    tensors = load_file(path)
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
    manifest = json.loads(meta.get("manifest", "{}"))
    group_meta = manifest.get("groups") or []
    groups = []
    i = 0
    while f"g{i}.layers" in tensors:
        gm = group_meta[i] if i < len(group_meta) else manifest
        groups.append(_decode_group(tensors, f"g{i}.", gm))
        i += 1
    if not groups and "layers" in tensors:  # format v1: unprefixed keys
        groups.append(_decode_group(tensors, "", manifest))
    return {"tensors": tensors, "manifest": manifest, "groups": groups}


def groups_sha256(groups: list[dict]) -> str:
    """Content hash over serialisable group data — the artifact fingerprint.

    Covers the applied payload (tensor name, layers, columns, float32 delta
    bytes, alphas, params JSON) so two handles carrying byte-identical
    edits hash identically regardless of how the groups were produced.
    """
    h = hashlib.sha256()
    for g in groups:
        h.update(str(g.get("tensor", "")).encode())
        for l in sorted(g["layers"]):
            h.update(int(l).to_bytes(4, "little"))
            cols = [int(c) for c in g["columns"][l]]
            h.update(len(cols).to_bytes(4, "little"))
            h.update(
                torch.as_tensor(cols, dtype=torch.int64, device="cpu")
                .numpy()
                .tobytes()
            )
            h.update(
                g["deltas"][l].detach().cpu().float().contiguous().numpy().tobytes()
            )
            h.update(
                torch.tensor(
                    float(g["alphas"][l]), dtype=torch.float32,
                    device="cpu")
                .numpy()
                .tobytes()
            )
        h.update(
            json.dumps(g.get("params", {}), default=str, sort_keys=True).encode()
        )
    return h.hexdigest()


def _iter_edits(groups: list[dict]):
    """Yield (tensor, layer, columns, delta[K, d_out], alpha, direction)."""
    for g in groups:
        for l in g["layers"]:
            yield (
                g["tensor"],
                l,
                g["columns"][l],
                g["deltas"][l],
                g["alphas"][l],
                g["directions"][l],
            )


def apply_patch(harness, patch: dict, sign: float = 1.0) -> list[str]:
    """Apply (sign=+1) or revert (sign=-1) stored column deltas. Returns the
    list of "layer.tensor" keys that were edited.

    Transactional: an exception mid-apply restores every weight already
    written (each touched tensor is snapshotted once, on first write)
    before propagating, so a malformed patch cannot leave the model
    partially edited.
    """
    from . import search as srch

    edited = []
    applied: list[tuple[torch.Tensor, torch.Tensor]] = []
    seen: set[int] = set()
    try:
        with torch.no_grad():
            for tensor_name, layer, cols, delta, _a, _d in _iter_edits(
                patch["groups"]
            ):
                W = harness.layer_weight(layer, tensor_name)
                if id(W) not in seen:  # snapshot once per tensor
                    seen.add(id(W))
                    applied.append((W, W.detach().clone()))
                idx = torch.as_tensor(cols, dtype=torch.long, device=W.device)
                W[:, idx] += sign * delta.T.to(W.device, W.dtype)
                edited.append(f"{layer}.{tensor_name}")
    except Exception:
        srch._rollback(applied)
        raise
    return edited


def verify_patch(harness, patch: dict, check_base_sha: bool = True) -> dict:
    """Structural + base-model checks.

    - every referenced column index is in range
    - delta dims match the weight's output dim
    - if ``check_base_sha`` and the manifest carries ``base_sha256``,
      the current weights' sha must match (i.e. the model is the base the
      patch was created on — call before applying, not after)
    """
    manifest = patch["manifest"]
    problems = []
    for tensor_name, layer, cols, delta, _a, _d in _iter_edits(
        patch["groups"]
    ):
        try:
            W = harness.layer_weight(layer, tensor_name)
        except Exception as e:
            problems.append(f"layer {layer}: {e}")
            continue
        if cols and max(cols) >= W.shape[1]:
            problems.append(f"layer {layer}: column {max(cols)} >= d_in {W.shape[1]}")
        if delta.shape[1] != W.shape[0]:
            problems.append(
                f"layer {layer}: delta d_out {delta.shape[1]} != weight d_out {W.shape[0]}"
            )
    sha_ok = None
    if check_base_sha and manifest.get("base_sha256"):
        sha_ok = model_sha256(harness.model) == manifest["base_sha256"]
        if not sha_ok:
            problems.append("base sha256 mismatch — not the model this patch was made on")
    return {"ok": not problems and sha_ok is not False, "problems": problems, "base_sha_ok": sha_ok}


def build_manifest(
    *,
    model_id: str,
    base_sha256: str,
    tensor: str,
    params: dict,
    eval_results: dict | None = None,
) -> dict:
    return {
        "model_id": model_id,
        "base_sha256": base_sha256,
        "tensor": tensor,
        "params": params,
        "eval": eval_results or {},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
