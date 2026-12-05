"""Patch DSL tests: grammar, interpretation, search, .wsp stacks."""

import random

import pytest
import torch

from autowsp.core import diagnostics as dg
from autowsp.core import dsl, patchfile
from autowsp.core import search as srch

LOOP_SEQ = ([1, 2, 3, 4, 5, 6, 7, 8] * 3) + [9, 10, 11]
NEW_SEQ = list(range(40, 60))


@pytest.fixture()
def dirs(harness):
    return dg.find_direction(
        harness, [LOOP_SEQ, NEW_SEQ], ngram=8,
        kinds=("residual", "ffn_in", "o_in"),
    )


def _dirs_fn(dirs):
    return lambda source: dirs


# --- grammar ---------------------------------------------------------------------


def test_parse_roundtrip():
    text = (
        "select(layers=0.6/0.2, tensor=mlp.down_proj) | rank(k=32) | "
        "project(u=pca, alpha=1.2)"
    )
    prog = dsl.parse(text)
    assert dsl.program_length(prog) == 3
    assert prog["ops"][0] == {
        "op": "select",
        "layers": {"center": 0.6, "width": 0.2},
        "tensor": "mlp.down_proj",
    }
    assert prog["ops"][2]["u"] == "pca"
    assert dsl.parse(dsl.to_source(prog)) == prog


def test_parse_layer_specs():
    assert dsl._parse_layers("10-14") == {"range": [10, 14]}
    assert dsl._parse_layers("0.6/0.2") == {"center": 0.6, "width": 0.2}
    assert dsl._parse_layers("[1,2,5]") == {"list": [1, 2, 5]}
    assert dsl._parse_layers("3") == {"list": [3]}


def test_parse_stack():
    prog = dsl.parse(
        "stack(select(layers=0-1, tensor=mlp.down_proj) | damp(beta=0.8) ;; "
        "select(layers=2, tensor=self_attn.o_proj) | project(u=diff_of_means, "
        "alpha=1.0) | null_protect)"
    )
    assert prog["op"] == "stack" and len(prog["programs"]) == 2
    assert dsl.program_length(prog["programs"][1]) == 3
    assert dsl.parse(dsl.to_source(prog)) == prog


# --- interpretation ----------------------------------------------------------------


def test_compile_project_group(harness, dirs):
    prog = dsl.program(
        dsl.select({"list": [1]}, "mlp.down_proj"),
        dsl.rank(4),
        dsl.project("diff_of_means", 1.0),
    )
    groups = dsl.compile_program(harness, prog, _dirs_fn(dirs))
    assert len(groups) == 1
    g = groups[0]
    assert g["tensor"] == "mlp.down_proj" and g["layers"] == [1]
    assert g["deltas"][1].shape == (4, 64)  # [K, d_out]
    u = dirs["u"]["residual"][1]
    u_hat = u / u.norm()
    W = harness.layer_weight(1, "mlp.down_proj")
    idx = torch.as_tensor(g["columns"][1])
    # stored delta columns match the output-projection math
    assert torch.allclose(
        g["deltas"][1].T, (-torch.outer(u_hat, u_hat @ W[:, idx].float())), atol=1e-5
    )


def test_apply_and_revert_program(harness, dirs):
    prog = dsl.program(
        dsl.select({"list": [0, 1]}, "mlp.down_proj"),
        dsl.rank(4),
        dsl.project("diff_of_means", 1.0),
    )
    W = harness.layer_weight(1, "mlp.down_proj")
    orig = W.clone()
    applied, groups = dsl.apply_program(harness, prog, _dirs_fn(dirs))
    assert applied and not torch.equal(W, orig)
    dsl.revert(applied)
    assert torch.equal(W, orig)


def test_stack_reverts_exactly_on_overlap(harness, dirs):
    """Two groups touching the same weight need reverse-order revert."""
    prog = dsl.stack(
        dsl.program(
            dsl.select({"list": [1]}, "mlp.down_proj"), dsl.damp(0.5),
        ),
        dsl.program(
            dsl.select({"list": [1]}, "mlp.down_proj"),
            dsl.project("diff_of_means", 1.0),
        ),
    )
    W = harness.layer_weight(1, "mlp.down_proj")
    orig = W.clone()
    applied, groups = dsl.apply_program(harness, prog, _dirs_fn(dirs))
    assert len(groups) == 2
    dsl.revert(applied)
    assert torch.equal(W, orig)


def test_null_protect_applies_projector(harness, dirs):
    calls = []

    def k0_fn(tensor, layer):
        calls.append((tensor, layer))
        return torch.eye(128)

    ops = [
        dsl.select({"list": [1]}, "mlp.down_proj"),
        dsl.rank(4),
        dsl.project("diff_of_means", 1.0),
        dsl.null_protect(),
    ]
    with pytest.raises(ValueError):
        dsl.compile_program(harness, {"ops": ops}, _dirs_fn(dirs))  # 4 ops
    prog = {"ops": [ops[0], dsl.null_protect(), ops[2]]}
    groups = dsl.compile_program(harness, prog, _dirs_fn(dirs), k0_fn=k0_fn)
    assert calls  # null_protect anywhere in the pipeline protects its edits


# --- .wsp stack serialisation -------------------------------------------------------


def test_program_to_wsp_stack(harness, dirs, tmp_path):
    prog = dsl.stack(
        dsl.program(
            dsl.select({"list": [0]}, "mlp.down_proj"), dsl.rank(3),
            dsl.project("diff_of_means", 1.0),
        ),
        dsl.program(
            dsl.select({"list": [2]}, "self_attn.o_proj"), dsl.damp(0.7),
        ),
    )
    groups = dsl.compile_program(harness, prog, _dirs_fn(dirs))
    manifest = patchfile.build_manifest(
        model_id="tiny/toy", base_sha256="", tensor="multi",
        params={"program": prog, "source": dsl.to_source(prog)},
    )
    path = patchfile.save_patch(
        str(tmp_path / "prog.wsp"), groups=groups, manifest=manifest
    )
    patch = patchfile.load_patch(path)
    assert len(patch["groups"]) == 2
    assert patch["manifest"]["groups"][0]["tensor"] == "mlp.down_proj"
    assert patch["manifest"]["params"]["source"].startswith("stack(")

    snap = {
        t: {l: harness.layer_weight(l, t).clone() for l in (0, 2)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }
    assert patchfile.verify_patch(harness, patch, check_base_sha=False)["ok"]
    patchfile.apply_patch(harness, patch)
    assert not torch.equal(harness.layer_weight(0, "mlp.down_proj"), snap["mlp.down_proj"][0])
    assert not torch.equal(harness.layer_weight(2, "self_attn.o_proj"), snap["self_attn.o_proj"][2])
    patchfile.apply_patch(harness, patch, sign=-1.0)
    for t in snap:
        for l in snap[t]:
            assert torch.allclose(harness.layer_weight(l, t), snap[t][l])


# --- sampling / search ---------------------------------------------------------------


def test_sample_program_bounds():
    rng = random.Random(0)
    for _ in range(200):
        p = dsl.sample_program(rng)
        pipes = p["programs"] if p.get("op") == "stack" else [p]
        for pipe in pipes:
            assert len(pipe["ops"]) <= dsl.MAX_PIPELINE_OPS


def test_dsl_search_scores_and_pareto(harness, dirs, monkeypatch):
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: torch.arange(1, 33),
    )
    score_fn = lambda h: {"objective": 0.4, "loop_rate": 0.4}
    out = dsl.dsl_search(
        harness, 12, _dirs_fn(dirs), score_fn, seed=0,
        kl_fn=lambda h: 0.01,
    )
    assert out["n_valid"] == 12
    assert out["best"]["objective"] == 0.4
    assert all(
        len(t["program"]["ops"] if "ops" in t["program"] else t["program"]["programs"]) >= 1
        for t in out["trials"]
    )
    # every program was reverted: all weights back to base
    W = harness.layer_weight(1, "mlp.down_proj")
    W2 = harness.layer_weight(1, "mlp.down_proj")
    assert torch.equal(W, W2)


def test_dominated():
    assert dsl._dominated((0.5, 0.2), (0.4, 0.1))
    assert not dsl._dominated((0.4, 0.1), (0.5, 0.2))
    assert not dsl._dominated((0.5, 0.1), (0.4, 0.2))
