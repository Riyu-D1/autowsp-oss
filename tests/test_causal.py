"""Causal localisation tests: micro-probes, causal vs correlational rank."""

import pytest
import torch

from autowsp.core import causal as cz
from autowsp.core import diagnostics as dg
from autowsp.core import search as srch
from autowsp.runtime import WSPRuntime

LOOP_SEQ = ([1, 2, 3, 4, 5, 6, 7, 8] * 3) + [9, 10, 11]
NEW_SEQ = list(range(40, 60))
PROMPTS = ["L0", "P0", "L1", "P1"]


@pytest.fixture()
def env(harness, monkeypatch):
    """Fake decoder: loops on L* until layer-1 down_proj is edited."""
    W_ref = harness.layer_weight(1, "mlp.down_proj")
    orig = W_ref.clone()

    def fake(prompt, max_new_tokens=64, **_kw):
        if prompt.startswith("L") and torch.equal(W_ref, orig):
            return torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 4)
        return torch.tensor(list(range(10, 30)) + [0])

    monkeypatch.setattr(harness, "generate", fake)
    dirs = dg.find_direction(
        harness, [LOOP_SEQ, NEW_SEQ], ngram=8,
        kinds=("residual", "ffn_in", "o_in"),
    )
    return harness, dirs


def test_propose_shape(env):
    harness, dirs = env
    props = cz.propose(harness, dirs, n_layers=4, k_cols=8)
    assert props and len(props) <= 4
    assert all(
        {"tensor", "layer", "columns", "corr_score"} <= set(p)
        for p in props
    )
    assert all(len(p["columns"]) == 8 for p in props)
    scores = [p["corr_score"] for p in props]
    assert scores == sorted(scores, reverse=True)


def test_probe_reverts_and_measures(env):
    harness, dirs = env
    props = cz.propose(harness, dirs, tensors=["mlp.down_proj"], n_layers=3)
    p1 = next(p for p in props if p["layer"] == 1)
    p0 = next(p for p in props if p["layer"] == 0)
    W0, W1 = (harness.layer_weight(l, "mlp.down_proj") for l in (0, 1))
    o0, o1 = W0.clone(), W1.clone()

    hit = cz.probe(
        harness, p1, dirs, prompts=PROMPTS, rollout_tokens=32, ngram=8
    )
    assert hit["d_fail"] > 0  # layer-1 edit causally fixes the loops
    miss = cz.probe(
        harness, p0, dirs, prompts=PROMPTS, rollout_tokens=32, ngram=8
    )
    assert miss["d_fail"] <= 0
    assert torch.equal(W0, o0) and torch.equal(W1, o1)  # exact revert


def test_shortlist_prefers_causal_layer(env):
    harness, dirs = env
    props = cz.propose(harness, dirs, tensors=["mlp.down_proj"], n_layers=3)
    out = cz.shortlist(
        harness, props, dirs, prompts=PROMPTS, rollout_tokens=32, ngram=8
    )
    assert out["hits"] and out["hits"][0]["layer"] == 1
    assert "spearman_corr_vs_causal" in out
    # determinism: same inputs -> identical hit ordering
    out2 = cz.shortlist(
        harness, props, dirs, prompts=PROMPTS, rollout_tokens=32, ngram=8
    )
    assert [h["layer"] for h in out["hits"]] == [
        h["layer"] for h in out2["hits"]
    ]


def test_layer_allow_and_priors():
    hits = [
        {"tensor": "mlp.down_proj", "layer": 1, "columns": [0, 1],
         "strategy": "output_proj", "direction_source": "diff_of_means"},
        {"tensor": "self_attn.o_proj", "layer": 2, "columns": [3],
         "strategy": "output_proj", "direction_source": "diff_of_means"},
    ]
    assert cz.layer_allow(hits) == {
        "mlp.down_proj": [1], "self_attn.o_proj": [2],
    }
    ps = cz.priors(hits, num_layers=3)
    assert ps[0]["layer_center"] == pytest.approx(0.5)
    assert ps[0]["tensor"] == "mlp.down_proj"


def test_search_layer_allow_remaps(harness, monkeypatch, tmp_path):
    """With a causal allowlist, sampled bands snap onto allowed layers."""
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: torch.arange(1, 33),
    )
    dirs = {
        "diff_of_means": dg.find_direction(
            harness, [LOOP_SEQ, NEW_SEQ], ngram=8
        ),
        "pca": dg.find_direction(
            harness, [LOOP_SEQ, NEW_SEQ], ngram=8, method="pca"
        ),
    }
    s = srch.EditSearch(
        harness, prompts=PROMPTS, neutral_texts=["neutral"],
        base_logits=dg.sequence_logits(harness, ["neutral"]),
        directions_fn=dirs.get, baseline_loop_rate=0.5,
        rollout_tokens=16, storage_dir=str(tmp_path),
        study_name="causal_test", n_startup_trials=2,
        layer_allow={"mlp.down_proj": [1]},
    )
    s.run(n_trials=6)
    edited = [
        l
        for t in s.study.trials
        for l in (t.user_attrs.get("layers") or [])
        if t.params["tensor"] == "mlp.down_proj"
    ]
    assert edited and all(l == 1 for l in edited)


def test_runtime_causal_localise_wires_search(harness, monkeypatch, tmp_path):
    """Runtime: causal hits become the search's layer allowlist + priors."""
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: (
            torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 4)
            if p.startswith("L")
            and torch.equal(
                harness.layer_weight(1, "mlp.down_proj"),
                test_runtime_causal_localise_wires_search._orig,
            )
            else torch.tensor(list(range(10, 30)) + [0])
        ),
    )
    test_runtime_causal_localise_wires_search._orig = (
        harness.layer_weight(1, "mlp.down_proj").clone()
    )
    rt = WSPRuntime(
        model_id="tiny/toy", harness=harness,
        ppl_texts=["some text", "more text"], rollout_tokens=32,
        max_new_tokens=64, max_ppl_degradation_pct=1e9,
        storage_dir=str(tmp_path / "runs"),
    )
    rt.splits = {
        "train": [{"prompt": p, "answer": "x", "sample_id": i}
                  for i, p in enumerate(PROMPTS)],
        "val": [{"prompt": "L9", "answer": "x", "sample_id": 9}],
        "test": [],
    }
    rt.diagnose()
    out = rt.causal_localise(
        tensors=["mlp.down_proj"], n_layers=3, n_prompts=4
    )
    assert "error" not in out
    assert out["hits"] and out["hits"][0]["layer"] == 1
    res = rt.run_search(n_trials=4, causal=True)
    assert res["trials"] >= 4
    assert rt.search.layer_allow == {"mlp.down_proj": {1}}
    # causal prior enqueued: the hit layer's params appear among trials
    assert any(
        t.params["tensor"] == "mlp.down_proj"
        and abs(t.params["layer_center"] - 0.5) < 0.26
        for t in rt.search.study.trials
    )
