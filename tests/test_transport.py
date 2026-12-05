"""WOT (Wasserstein Output-Transport) edit tests — tiny model, CPU, offline."""

import pytest
import torch

from autowsp.bench import methods as bm
from autowsp.core import diagnostics as dg
from autowsp.core import search as srch
from autowsp.core import transport as tr

LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
PASS_IDS = list(range(10, 30)) + [0]


def _seqs():
    return [
        [30, 31] + LOOP_IDS,
        [40, 41, 42] + LOOP_IDS,
        [9, 10] + PASS_IDS + LOOP_IDS[:16],
    ]


# --- transport map ----------------------------------------------------------


def test_gauss_transport_recovers_law():
    torch.manual_seed(0)
    d = 8
    mu_l = torch.randn(d)
    L = torch.randn(d, d)
    s_l = L @ L.T + 0.1 * torch.eye(d)
    mu_c = torch.randn(d)
    C = torch.randn(d, d)
    s_c = C @ C.T + 0.1 * torch.eye(d)
    acc = {
        "sum_y_l": mu_l * 100, "sq_y_l": 100 * (s_l + torch.outer(mu_l, mu_l)),
        "n_y_l": 100, "y_l_dim": d,
        "sum_y_c": mu_c * 100, "sq_y_c": 100 * (s_c + torch.outer(mu_c, mu_c)),
        "n_y_c": 100, "y_c_dim": d,
    }
    A, b, err, m_l, m_c = tr.gauss_transport(acc)
    assert err < 0.05
    # transported mean/cov match the clean law
    assert torch.allclose(mu_l @ A + b, mu_c, atol=0.05)
    assert torch.allclose(A @ s_l @ A, s_c, atol=0.1)


def test_solve_delta_regresses_target():
    """With gamma=lambda~0 the solve matches plain least squares."""
    torch.manual_seed(0)
    n, d_in, d_out = 64, 16, 8
    X = torch.randn(n, d_in).double()
    Xc = torch.randn(n, d_in).double()
    R = torch.randn(n, d_out).double()
    acc = {
        "sq_g_l": X.T @ X, "sq_g_c": Xc.T @ Xc, "b": X.T @ R,
    }
    D = tr.solve_delta(acc, lam_rel=1e-9, gamma=0.0)
    assert D.shape == (d_in, d_out)
    D_ref = torch.linalg.lstsq(X, R).solution
    assert torch.allclose(D.double(), D_ref, atol=1e-4)
    # ridge shrinks the solve when the target is identical but lambda is big
    D_shrunk = tr.solve_delta(acc, lam_rel=1e6, gamma=0.0)
    assert D_shrunk.norm() < D.norm()
    # the gamma term keeps the same solve from moving clean-state outputs
    D_clean = tr.solve_delta(acc, lam_rel=1e-8, gamma=1e4)
    assert (Xc @ D_clean.double()).norm() < (Xc @ D.double()).norm()


def test_transport_columns_rank_mean_shift():
    acc = {
        "sum_x_l": torch.tensor([4.0, 0.0, 1.0, 0.0]),
        "n_x_l": 2,
        "sum_x_c": torch.tensor([0.0, 0.0, 0.5, 0.0]),
        "n_x_c": 2,
        "sq_x_l": torch.eye(4),
    }
    cols = tr.transport_columns(acc, 2)
    assert cols == [0, 2]


# --- moments + groups on the tiny model -------------------------------------


def test_collect_moments_labels_loop_positions(harness):
    moms = tr.collect_moments(harness, _seqs(), "mlp.down_proj", [0, 1], ngram=8)
    assert set(moms) == {0, 1}
    a = moms[0]
    assert a["n_x_l"] > 0 and a["n_x_c"] > 0
    d_ff = harness.layer_weight(0, "mlp.down_proj").shape[1]
    d_out = harness.layer_weight(0, "mlp.down_proj").shape[0]
    assert a["sq_x_l"].shape == (d_ff, d_ff)
    assert a["sq_y_l"].shape == (d_out, d_out)


def test_wot_groups_shape_and_apply_revert(harness):
    g = tr.wot_groups(harness, _seqs(), "mlp.down_proj", [1], ngram=8, k=32)
    assert "error" not in g
    assert g["op"] == "wot" and g["tensor"] == "mlp.down_proj"
    l = g["layers"][0]
    assert len(g["columns"][l]) <= 32
    assert g["deltas"][l].shape[1] == harness.hidden_size
    W = harness.layer_weight(l, "mlp.down_proj")
    orig = W.clone()
    applied = tr.apply_wot(harness, g)
    assert not torch.equal(W, orig)
    srch.revert(applied)
    assert torch.equal(W, orig)


def _loop_outputs(harness, seqs, l, ngram=8):
    """(mask positions, current down_proj outputs) pairs per sequence."""
    out = []
    for s in seqs:
        ids = torch.as_tensor(s)
        mask = torch.as_tensor(
            dg.repeated_ngram_positions(ids.tolist(), ngram=ngram)
        )
        if not mask.any() or mask.all():
            continue
        cap = harness.capture(ids[None, :], layer_range=range(l, l + 1))
        y = cap[f"{l}.down_proj"][0].float()
        out.append((mask, y[mask]))
    return out


def test_wot_edit_moves_loop_outputs_toward_clean(harness):
    """The edit must shrink ||(W+D)x - T(Wx)|| — fixed target, same states."""
    seqs = _seqs() * 3
    g = tr.wot_groups(harness, seqs, "mlp.down_proj", [1], ngram=8, k=64,
                      lam_rel=1e-3)
    l = g["layers"][0]
    moms = tr.collect_moments(harness, seqs, "mlp.down_proj", [l], ngram=8)
    moms[l]["y_l_dim"] = moms[l]["sq_y_l"].shape[0]
    moms[l]["y_c_dim"] = moms[l]["sq_y_c"].shape[0]
    A, b, _e, _ml, _mc = tr.gauss_transport(moms[l])

    y_old = _loop_outputs(harness, seqs, l)
    n_tot = sum(m.sum().item() for m, _ in y_old)
    base = sum(
        ((y @ A + b) - y).pow(2).sum().item() for _, y in y_old
    ) / n_tot
    applied = tr.apply_wot(harness, g)
    try:
        y_new = _loop_outputs(harness, seqs, l)
    finally:
        srch.revert(applied)
    # new outputs must sit closer to the transport of the *original* states
    after = sum(
        ((y0 @ A + b) - y1).pow(2).sum().item()
        for (_, y0), (_, y1) in zip(y_old, y_new)
    ) / n_tot
    assert after < base


def test_wot_groups_no_contrast_errors(harness):
    # sequences without a repeated n-gram -> both classes absent -> error
    g = tr.wot_groups(
        harness, [[1, 2, 3, 4, 5]], "mlp.down_proj", [0], ngram=8
    )
    assert "error" in g


# --- bench adapter ------------------------------------------------------------


def _ctx(harness, tmp_path):
    seqs = _seqs()
    ctx = bm.MethodContext(
        harness=harness, model_id="tiny/toy", benchmark="toy",
        train=[
            {"prompt": p, "answer": "x", "sample_id": i}
            for i, p in enumerate(["L0", "P0", "L1", "P1", "T0", "P2"])
        ],
        val=[], seed=0, trials=2, storage_dir=str(tmp_path),
        max_new_tokens=32, rollout_tokens=16, ngram=8,
        ppl_texts=["some neutral text", "more of it"],
        neutral_texts=["some neutral text", "more of it"],
        synthetic=False, steer_tokens=4,
        directions=dg.find_direction(harness, seqs, ngram=8,
                                     kinds=("residual", "ffn_in", "o_in")),
        sequences=seqs, _test=[],
    )
    return ctx


def _flat_ppl(self, *a, **k):
    return 10.0  # preflight PPL is exercised by the TPE adapter tests


def _edit_sensitive_fake(harness):
    """Fake decode: L-prompts loop until any weight changes (then all pass)."""
    orig = {
        t: {l: harness.layer_weight(l, t).clone() for l in range(harness.num_layers)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }

    def edited():
        return any(
            not torch.equal(harness.layer_weight(l, t), orig[t][l])
            for t in orig for l in orig[t]
        )

    def fake(p, max_new_tokens=64, **_kw):
        if p in ("L0", "L1", "L2") and not edited():
            return torch.tensor(LOOP_IDS)
        return torch.tensor(PASS_IDS)

    return fake


def test_wot_adapter_prepare_apply_revert(harness, tmp_path, monkeypatch):
    """Adapter returns a weights handle; apply/revert is exact; meta is honest."""
    monkeypatch.setattr(
        "autowsp.core.guardrails.Guardrail.perplexity", _flat_ppl
    )
    monkeypatch.setattr(harness, "generate", _edit_sensitive_fake(harness))
    ctx = _ctx(harness, tmp_path)
    h = bm.AutowspWOT(n_layers=2, k=32, kappas=(0.3,)).prepare(ctx)
    assert h.kind == "weights", h.meta
    assert h.meta["mechanism"] == "wasserstein_output_transport"
    assert h.meta["n_evals"] == 1 and "chosen" in h.meta
    W = harness.layer_weight(h.meta["layers"][0], h.meta["tensor"])
    orig = W.clone()
    applied = h.apply()
    assert applied and not torch.equal(W, orig)
    h.revert(applied)
    assert torch.equal(W, orig)
    assert h.artifacts["groups"]


def test_wot_adapter_vetoes_when_no_improvement(harness, tmp_path, monkeypatch):
    """If the proxy gets worse, the handle must behave as unedited."""
    monkeypatch.setattr(
        "autowsp.core.guardrails.Guardrail.perplexity", _flat_ppl
    )
    monkeypatch.setattr(
        harness, "generate",
        lambda p, max_new_tokens=64, **kw: torch.tensor(LOOP_IDS),
    )
    ctx = _ctx(harness, tmp_path)
    h = bm.AutowspWOT(n_layers=2, k=32, kappas=(0.3,)).prepare(ctx)
    assert h.kind == "decode" and "veto" in h.meta


def test_wot_registered_for_head_to_head():
    assert bm.ADAPTERS["autowsp_wot"] is bm.AutowspWOT
    assert "autowsp_wot" in bm.ALL_METHODS


def test_wot_meta_json_safe(harness, tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(
        "autowsp.core.guardrails.Guardrail.perplexity", _flat_ppl
    )
    monkeypatch.setattr(harness, "generate", _edit_sensitive_fake(harness))
    ctx = _ctx(harness, tmp_path)
    h = bm.AutowspWOT(n_layers=2, k=32, kappas=(0.3,)).prepare(ctx)
    json.dumps(h.meta)  # meta must stay serialisable for the report
