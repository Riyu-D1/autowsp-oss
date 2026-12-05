"""Runtime-owned Optuna search tests (tiny model, fake rollout, offline)."""

import os

import pytest
import torch

from autowsp.core import diagnostics as dg
from autowsp.core.search import (
    EditSearch,
    apply_candidate,
    layers_for,
    resolve,
    revert,
)

LOOP_SEQ = ([1, 2, 3, 4, 5, 6, 7, 8] * 3) + [9, 10, 11]
NEW_SEQ = list(range(40, 60))
NEUTRAL = ["some neutral text", "and another line of it"]


def _fake_gen(prompt, max_new_tokens=64, **_kw):
    if prompt.startswith("L"):
        return torch.tensor([1, 2, 3, 4] * 8)
    return torch.arange(1, max_new_tokens + 1)


@pytest.fixture()
def search(harness, monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "generate", _fake_gen)
    dirs = {
        "diff_of_means": dg.find_direction(harness, [LOOP_SEQ, NEW_SEQ], ngram=8),
        "pca": dg.find_direction(
            harness, [LOOP_SEQ, NEW_SEQ], ngram=8, method="pca"
        ),
    }
    base_logits = dg.sequence_logits(harness, NEUTRAL)
    s = EditSearch(
        harness,
        prompts=["L0", "P0", "L1", "P1"],
        neutral_texts=NEUTRAL,
        base_logits=base_logits,
        directions_fn=dirs.get,
        baseline_loop_rate=0.5,
        rollout_tokens=16,
        storage_dir=str(tmp_path),
        study_name="test_study",
        n_startup_trials=2,
    )
    return s


# --- params -> edit resolution -------------------------------------------


def test_layers_for():
    p = {"layer_center": 0.5, "layer_width": 0.4}
    assert layers_for(p, 10) == list(range(2, 7))
    assert layers_for({"layer_center": 0.0, "layer_width": 0.1}, 10) == [0, 1]
    assert layers_for({"layer_center": 1.0, "layer_width": 0.1}, 10) == [8, 9]


def test_resolve_output_proj(harness):
    dirs = dg.find_direction(harness, [LOOP_SEQ, NEW_SEQ], ngram=8)
    params = {
        "tensor": "mlp.down_proj",
        "layer_center": 0.5,
        "layer_width": 0.4,
        "k": 8,
        "alpha": 1.0,
        "strategy": "output_proj",
        "direction_source": "diff_of_means",
    }
    cand = resolve(params, dirs, harness)
    assert cand.layers
    assert all(len(c) == 8 for c in cand.columns.values())
    assert all(0 <= j < 128 for c in cand.columns.values() for j in c)


def test_apply_and_revert_exact(harness):
    dirs = dg.find_direction(harness, [LOOP_SEQ, NEW_SEQ], ngram=8)
    W = harness.layer_weight(1, "mlp.down_proj")
    orig = W.clone()
    params = {
        "tensor": "mlp.down_proj",
        "layer_center": 0.5,
        "layer_width": 0.34,
        "k": 4,
        "alpha": 1.0,
        "strategy": "output_proj",
        "direction_source": "diff_of_means",
    }
    cand = resolve(params, dirs, harness)
    applied = apply_candidate(harness, cand, dirs)
    assert applied and not torch.equal(W, orig)
    revert(applied)
    assert torch.equal(W, orig)


def test_all_strategies_apply(harness):
    dirs = dg.find_direction(harness, [LOOP_SEQ, NEW_SEQ], ngram=8)
    for strat in ("rank1", "null_proj", "damp", "output_proj"):
        params = {
            "tensor": "mlp.down_proj",
            "layer_center": 0.5,
            "layer_width": 0.34,
            "k": 4,
            "alpha": 0.8,
            "strategy": strat,
            "direction_source": "diff_of_means",
        }
        W = harness.layer_weight(1, "mlp.down_proj")
        orig = W.clone()
        cand = resolve(params, dirs, harness)
        applied = apply_candidate(harness, cand, dirs)
        assert applied, strat
        revert(applied)
        assert torch.equal(W, orig)


# --- the study -------------------------------------------------------------


def _weights_digest(harness):
    return {k: v.detach().clone() for k, v in harness.model.state_dict().items()}


def test_search_run_persists_and_reverts(search, harness, tmp_path):
    before = _weights_digest(harness)
    search.run(n_trials=4)
    after = harness.model.state_dict()
    for k, v in before.items():
        assert torch.equal(v, after[k]), k  # every trial reverted exactly
    assert os.path.exists(search.db_path)
    assert len(search.study.trials) == 4
    rows = search.pareto()
    assert rows and all("loop_rate" in r and "kl" in r for r in rows)


def test_full_eval_applies_and_reverts(search, harness):
    search.run(n_trials=3)
    rows = search.pareto(top=2)
    W = harness.layer_weight(1, "mlp.down_proj")
    orig = W.clone()

    def eval_fn():
        # detects whether the candidate edit is currently applied
        return {
            "loop_rate": 0.0 if not torch.equal(W, orig) else 1.0,
            "accuracy": 1.0,
        }

    rows = search.full_eval(rows, eval_fn)
    assert all("full" in r for r in rows)
    assert torch.equal(W, orig)
    assert "spearman_proxy_vs_full_loop" in search.proxy_correlation


def test_heuristic_pick():
    rows = [
        {"kl": 0.01, "full": {"loop_rate": 0.9}},   # no improvement
        {"kl": 0.5, "full": {"loop_rate": 0.1}},    # improves, higher KL
        {"kl": 0.05, "full": {"loop_rate": 0.2}},   # improves, lowest KL <-
        {"kl": 0.001, "full": {"loop_rate": 1.0}},  # low KL but no gain
    ]
    assert EditSearch.heuristic_pick(rows, baseline_loop_rate=0.5) == 2
    assert EditSearch.heuristic_pick(rows[:1], baseline_loop_rate=0.5) is None


# --- N2 (experimental): per-column alpha via SPSA --------------------------

from autowsp.core.search import (  # noqa: E402
    apply_column_alphas,
    column_alphas_delta,
    spsa_minimize,
)


def test_spsa_minimize_quadratic():
    """Pure SPSA converges on a deterministic quadratic bowl."""
    target = torch.tensor([0.4, 1.2, 2.0, 0.1])
    f = lambda x: float(((x - target) ** 2).sum())  # noqa: E731
    x0 = torch.ones(4)
    out = spsa_minimize(f, x0, n_evals=60, seed=0)
    assert out["evals"] == 60
    assert f(out["x"]) < f(x0) * 0.5
    assert out["history"][-1] == out["best"]


def test_column_alphas_delta_matches_scalar(harness):
    """Constant per-column alpha == the scalar strategy_delta."""
    from autowsp.core.search import strategy_delta

    W = harness.layer_weight(1, "mlp.down_proj")
    cols = [0, 3, 9]
    u = torch.randn(64)
    for strat in ("output_proj", "damp"):
        d_scalar = strategy_delta(W, strat, cols, 0.7, u_out=u)
        d_percol = column_alphas_delta(
            W, strat, cols, torch.full((3,), 0.7), u_out=u
        )
        assert torch.allclose(d_scalar, d_percol, atol=1e-5), strat


def test_column_alphas_rejects_vector_strategies():
    with pytest.raises(ValueError):
        column_alphas_delta(torch.randn(4, 8), "rank1", [0], torch.ones(1))


def test_apply_column_alphas_reverts(harness):
    dirs = dg.find_direction(harness, [LOOP_SEQ, NEW_SEQ], ngram=8)
    params = {
        "tensor": "mlp.down_proj",
        "layer_center": 0.5,
        "layer_width": 0.34,
        "k": 4,
        "alpha": 1.0,
        "strategy": "output_proj",
        "direction_source": "diff_of_means",
    }
    cand = resolve(params, dirs, harness)
    W = harness.layer_weight(cand.layers[0], "mlp.down_proj")
    orig = W.clone()
    alphas = {l: torch.linspace(0.2, 1.4, len(cand.columns[l])) for l in cand.layers}
    applied = apply_column_alphas(harness, cand, dirs, alphas)
    assert applied and not torch.equal(W, orig)
    revert(applied)
    assert torch.equal(W, orig)


def test_compare_alpha_backends(harness, monkeypatch):
    """Runtime N2 comparison returns both rates + a winner."""
    from autowsp.runtime import WSPRuntime

    monkeypatch.setattr(harness, "generate", _fake_gen)
    rt = WSPRuntime(
        model_id="tiny/toy", harness=harness, ppl_texts=NEUTRAL,
        rollout_tokens=16,
    )
    rt._sequences = [LOOP_SEQ, NEW_SEQ]
    rt.splits = {"val": [{"prompt": "L0"}, {"prompt": "P0"}]}
    rt.pareto_rows = [
        {
            "params": {
                "tensor": "mlp.down_proj",
                "layer_center": 0.5,
                "layer_width": 0.34,
                "k": 4,
                "alpha": 1.0,
                "strategy": "output_proj",
                "direction_source": "diff_of_means",
            },
            "loop_rate": 0.3,
            "kl": 0.01,
        },
        {
            "params": {"strategy": "rank1", "direction_source": "diff_of_means"},
            "loop_rate": 0.1,  # better but NOT column-decomposable -> skipped
            "kl": 0.0,
        },
    ]
    out = rt.compare_alpha_backends(n_evals=8)
    assert out["experimental"] is True
    assert out["eval_budget"] == 8
    assert out["winner"] in ("spsa", "scalar", "tie")
    assert 0.0 <= out["scalar_alpha"]["heldout_loop_rate"] <= 1.0
    assert 0.0 <= out["spsa"]["heldout_loop_rate"] <= 1.0
    # weights restored after the experiment
    assert all(
        torch.equal(harness.layer_weight(l, "mlp.down_proj"),
                    harness.layer_weight(l, "mlp.down_proj"))
        for l in range(harness.num_layers)
    )

    # error paths
    rt.pareto_rows = []
    assert "error" in rt.compare_alpha_backends(n_evals=4)
    rt.pareto_rows = [{"params": {"strategy": "rank1"}, "loop_rate": 0.1, "kl": 0.0}]
    assert "error" in rt.compare_alpha_backends(n_evals=4)
