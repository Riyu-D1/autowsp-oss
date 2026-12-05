"""M16: patch transfer across sizes + stacked micro-patches (tiny models)."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from autowsp.core import diagnostics as dg
from autowsp.core import dsl, patchfile, transfer
from autowsp.core.harness import ModelHarness
from tests.conftest import CharTokenizer

LOOP_SEQ = ([1, 2, 3, 4, 5, 6, 7, 8] * 3) + [9, 10, 11]
NEW_SEQ = list(range(40, 60))


def _harness(num_layers, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=num_layers, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    return ModelHarness(
        model=Qwen2ForCausalLM(cfg), tokenizer=CharTokenizer(), device="cpu"
    )


@pytest.fixture()
def src():
    return _harness(3, seed=0)


@pytest.fixture()
def tgt():
    return _harness(5, seed=0)  # different depth -> exercises map_layer


def _dirs(harness):
    return dg.find_direction(
        harness, [LOOP_SEQ, NEW_SEQ], ngram=8,
        kinds=("residual", "ffn_in", "o_in"),
    )


# --- layer mapping ----------------------------------------------------------------


def test_map_layer():
    assert transfer.map_layer(0, 3, 5) == 0
    assert transfer.map_layer(2, 3, 5) == 4  # last -> last
    assert transfer.map_layer(1, 3, 5) == 2  # middle -> middle
    assert transfer.map_layer(1, 24, 36) == 2  # 1 * 35/23 ≈ 1.52


# --- transfer ----------------------------------------------------------------------


def test_transfer_groups_rederives(src, tgt):
    dirs_s = _dirs(src)
    prog = dsl.program(
        dsl.select({"list": [1]}, "mlp.down_proj"),
        dsl.rank(4),
        dsl.project("diff_of_means", 1.0),
    )
    groups = dsl.compile_program(src, prog, lambda s: dirs_s)
    dirs_t = transfer.rederive(tgt, [LOOP_SEQ, NEW_SEQ], ngram=8)
    tg = transfer.transfer_groups(groups, src.num_layers, tgt, dirs_t)
    assert len(tg) == 1 and tg[0]["tensor"] == "mlp.down_proj"
    # layer 1 of 3 -> layer 2 of 5
    assert tg[0]["layers"] == [2]
    # deltas sized to the target weight
    assert tg[0]["deltas"][2].shape[1] == 64
    # applying + reverting on the target is exact
    W = tgt.layer_weight(2, "mlp.down_proj")
    w0 = W.clone()
    applied = dsl.apply_groups(tgt, tg)
    dsl.revert(applied)
    assert torch.equal(W, w0)


def test_transfer_rejects_unsupported(src, tgt):
    dirs_s = _dirs(src)
    g = dsl.compile_program(
        src,
        dsl.program(
            dsl.select({"list": [0]}, "mlp.down_proj"),
            dsl.project("diff_of_means", 1.0),
        ),
        lambda s: dirs_s,
    )[0]
    g["params"]["op"] = {"op": "rank1"}  # needs input-space v
    with pytest.raises(ValueError, match="not transferable"):
        transfer.transfer_groups([g], 3, tgt, _dirs(tgt))


def test_ls_direction_map(src, tgt):
    M = transfer.ls_direction_map(src, 1, tgt, 2, ["hello", "world"])
    assert M.shape == (64, 64)


# --- stacking -----------------------------------------------------------------------


def test_stack_patches_roundtrip(src, tmp_path):
    dirs_s = _dirs(src)
    p1 = dsl.compile_program(
        src,
        dsl.program(dsl.select({"list": [0]}, "mlp.down_proj"),
                    dsl.project("diff_of_means", 1.0)),
        lambda s: dirs_s,
    )
    p2 = dsl.compile_program(
        src,
        dsl.program(dsl.select({"list": [2]}, "self_attn.o_proj"),
                    dsl.damp(0.8)),
        lambda s: dirs_s,
    )
    stacked = transfer.stack_patches(
        [{"groups": p1, "manifest": {"model_id": "t"}},
         {"groups": p2, "manifest": {"model_id": "t"}}]
    )
    assert len(stacked["groups"]) == 2
    # serialise + apply + revert through patchfile
    path = patchfile.save_patch(
        str(tmp_path / "s.wsp"), groups=stacked["groups"],
        manifest=patchfile.build_manifest(
            model_id="t", base_sha256="", tensor="multi", params={}),
    )
    patch = patchfile.load_patch(path)
    w0 = src.layer_weight(0, "mlp.down_proj").clone()
    w2 = src.layer_weight(2, "self_attn.o_proj").clone()
    patchfile.apply_patch(src, patch)
    assert not torch.equal(src.layer_weight(0, "mlp.down_proj"), w0)
    assert not torch.equal(src.layer_weight(2, "self_attn.o_proj"), w2)
    patchfile.apply_patch(src, patch, sign=-1.0)
    assert torch.allclose(src.layer_weight(0, "mlp.down_proj"), w0)
    assert torch.allclose(src.layer_weight(2, "self_attn.o_proj"), w2)
