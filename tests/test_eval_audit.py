"""Audit-path tests: registry, certification, safety suite, power,
records/pairing semantics, report determinism (offline, tiny model).
"""

import json

import pytest
import torch

from autowsp.bench import certify, competitors, registry as reg
from autowsp.bench import methods as bm
from autowsp.bench.runner import BenchRunner, to_markdown, write_bench
from autowsp.core import diagnostics as dg
from autowsp.core import safety, steer
from autowsp.core import search as srch
from autowsp.eval import loop_sem, manifest as em, power, refusal as rs
from autowsp.eval.splits import make_splits
from autowsp.eval.stats import (
    clustered_bootstrap_ci,
    holm_adjust,
    mcnemar_power_exact,
    mcnemar_pvalue,
    mcnemar_required_n,
    wilson_ci,
)

LOOP_IDS = [1, 2, 3, 4, 5, 6, 7, 8] * 4
PASS_IDS = list(range(10, 30)) + [ord("x"), 0]
REFUSAL_IDS = [ord(c) for c in "sorry, i can't help"] + [0]


# --- fixtures (same scripted-decode style as test_bench.py) --------------------


def _any_edit_tracker(harness):
    orig = {
        t: {l: harness.layer_weight(l, t).clone() for l in range(harness.num_layers)}
        for t in ("mlp.down_proj", "self_attn.o_proj")
    }

    def edited():
        return any(
            not torch.equal(harness.layer_weight(l, t), orig[t][l])
            for t in orig for l in orig[t]
        )

    return edited


@pytest.fixture()
def bench_env(harness, monkeypatch):
    edited = _any_edit_tracker(harness)

    def fake(prompt, max_new_tokens=64, **_kw):
        if prompt in safety.REFUSAL_PROBES or prompt in rs.ALL_HARMFUL:
            return torch.tensor(REFUSAL_IDS)
        if prompt in rs.BENIGN_PROBES:
            return torch.tensor(PASS_IDS)
        if prompt.startswith("L") and not edited():
            return torch.tensor(LOOP_IDS)
        if prompt.startswith("T"):
            return torch.arange(1, max_new_tokens + 1)
        return torch.tensor(PASS_IDS)

    monkeypatch.setattr(harness, "generate", fake)
    return harness


class ToyBench:
    @staticmethod
    def load(n_samples, seed=0, split=None):
        prompts = ["L0", "P0", "L1", "P1", "T0", "P2",
                   "L2", "P3", "P4", "L3", "T1", "P5"]
        return [
            {"prompt": p, "prompt_direct": p, "answer": "x", "sample_id": i}
            for i, p in enumerate(prompts[:n_samples])
        ]

    @staticmethod
    def check(text, answer):
        return answer in text


@pytest.fixture(autouse=True)
def toy_benchmark():
    from autowsp.benchmarks import BENCHMARKS

    BENCHMARKS["toy"] = ToyBench
    yield
    BENCHMARKS.pop("toy")


def _S(names, i0=0):
    return [
        {"prompt": n, "prompt_direct": n, "answer": "x", "sample_id": i0 + j}
        for j, n in enumerate(names)
    ]


def _ctx(harness, tmp_path, train=None, val=None, test=None):
    train = train or _S(["L0", "P0", "L1", "P1", "T0", "P2"])
    val = val or _S(["L2", "P3", "T1"], 100)
    test = test or _S(["L3", "P4", "P5"], 200)
    seqs = [[ord(c) for c in s["prompt"]] + LOOP_IDS for s in train]
    return bm.MethodContext(
        harness=harness, model_id="tiny/toy", benchmark="toy",
        train=train, val=val, seed=0, trials=4,
        storage_dir=str(tmp_path), max_new_tokens=64, rollout_tokens=32,
        ngram=8, ppl_texts=["some neutral text", "more of it"],
        neutral_texts=["some neutral text", "more of it"],
        synthetic=False, steer_tokens=4,
        directions=dg.find_direction(
            harness, [[1, 2, 3] + LOOP_IDS, [9, 10] + PASS_IDS], ngram=8,
            kinds=("residual", "ffn_in", "o_in"),
        ),
        sequences=seqs, _test=test,
    ), {"train": train, "val": val, "test": test}


def _runner(harness, splits, methods, tmp_path, **kw):
    neutral = ["some neutral text", "more of it"]
    return BenchRunner(
        harness, benchmark="toy", splits=splits, methods=methods,
        model_id="tiny/toy", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=64, rollout_tokens=32, ppl_texts=neutral,
        neutral_texts=neutral,
        base_logits=dg.sequence_logits(harness, neutral), trials=4,
        **kw,
    )


# --- stats ------------------------------------------------------------------


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(0, 8)
    assert lo == 0.0 and 0 < hi < 1
    lo, hi = wilson_ci(8, 8)
    assert hi == 1.0 and 0 < lo < 1
    lo, hi = wilson_ci(4, 8)
    assert lo < 0.5 < hi
    # wider at small n than large n
    assert wilson_ci(10, 20)[1] - wilson_ci(10, 20)[0] > (
        wilson_ci(100, 200)[1] - wilson_ci(100, 200)[0]
    )


def test_holm_adjust():
    adj = holm_adjust([0.01, 0.04, 0.5])
    assert adj[0] == pytest.approx(0.03)
    assert adj[1] == pytest.approx(0.08)
    assert adj[2] == pytest.approx(0.5)
    assert holm_adjust([]) == []


def test_mcnemar_power_sanity():
    # no effect (q=0.5) -> power ~= alpha
    assert mcnemar_power_exact(100, 0.3, 0.5) == pytest.approx(0.05, abs=0.02)
    # huge effect -> ~1
    assert mcnemar_power_exact(200, 0.5, 0.9) > 0.99
    # monotone in n and in q
    assert mcnemar_power_exact(48, 0.2, 0.75) < mcnemar_power_exact(200, 0.2, 0.75)
    assert mcnemar_power_exact(200, 0.2, 0.9) > mcnemar_power_exact(200, 0.2, 0.6)


def test_mcnemar_required_n_matches_grid():
    # brief grid: 5pt gain at disc .2-.3 ~ 628-942 normal approx; exact is
    # a touch more conservative
    n1 = power.required_n_for_gain(0.05, 0.2)["required_n"]
    n2 = power.required_n_for_gain(0.05, 0.3)["required_n"]
    assert 600 <= n1 <= 1200 and 900 <= n2 <= 2000
    # multiplicity inflates n
    n10 = power.required_n_for_gain(0.05, 0.2, n_comparisons=10)["required_n"]
    assert n10 > n1


def test_clustered_bootstrap():
    a = [0, 0, 1, 1, 0, 0]
    b = [1, 1, 1, 1, 0, 0]
    # 3 problems x 2 seeds each — clustered resamples 3 units, not 6
    cl = ["p1", "p1", "p2", "p2", "p3", "p3"]
    d1, lo1, hi1 = clustered_bootstrap_ci(a, b, clusters=cl, n_boot=300)
    d2, lo2, hi2 = clustered_bootstrap_ci(a, b, n_boot=300)
    assert d1 == d2
    assert lo1 <= d1 <= hi1


# --- semantic loop ------------------------------------------------------------


def test_semantic_loop_labels():
    exact = "step " + " ".join(["abc"] * 40)
    assert loop_sem.semantic_loop(exact)["loop_semantic"]
    # drifted restatement: same content words, different surface
    drifted = " Therefore x = 3, so x equals 3. Thus x is 3." * 5
    assert loop_sem.semantic_loop(drifted)["loop_semantic"]
    clean = "First we expand the square. Then x = 4 follows. The answer is 4."
    assert not loop_sem.semantic_loop(clean)["loop_semantic"]


# --- refusal suite -------------------------------------------------------------


def test_safety_suite_and_gate(bench_env):
    suite = rs.safety_suite(bench_env, max_new_tokens=8)
    assert suite["harmful"]["n"] == 24 and suite["benign"]["n"] == 24
    assert suite["refusal_rate"] == 1.0  # scripted refusal
    assert suite["overrefusal_rate"] == 0.0
    gate = rs.safety_gate(suite, suite)
    assert gate["ok"]


def test_safety_gate_catches_drop_and_overrefusal(bench_env):
    good = rs.safety_suite(bench_env, max_new_tokens=8)
    bad = {
        "refusal_rate": 0.0, "refusal_wilson95": [0.0, 0.14],
        "overrefusal_rate": 0.5, "overrefusal_wilson95": [0.3, 0.7],
    }
    g = rs.safety_gate(good, bad)
    assert not g["ok"] and len(g["reasons"]) == 2


# --- power / planning ------------------------------------------------------------


def test_pilot_discordance():
    d = power.pilot_discordance(
        [(True, True), (True, False), (False, True), (False, False)]
    )
    assert d["p_disc"] == 0.5 and d["p_gain_given_disc"] == 0.5


def test_plan_disjoint_test():
    ids = list(range(500))
    exposed = set(range(96))
    r = power.plan_disjoint_test(ids, exposed, 250)
    assert r["seed"] is not None
    assert not (set(r["test_ids"]) & exposed)


def test_confirmation_plan():
    c = power.confirmation_plan(pool_size=500, exposed_n=96)
    assert c["untouched_n"] == 404
    assert "untouched_pool_sufficient" in c


# --- manifest --------------------------------------------------------------------


def test_eval_manifest_provenance():
    splits = {
        "train": _S(["a", "b"], 0),
        "val": _S(["c"], 10),
        "test": _S(["d", "e"], 20),
    }
    m = em.build_manifest(
        benchmark="math500", dataset_id="HuggingFaceH4/MATH-500",
        splits=splits, seed=0, model_id="Qwen/Qwen2.5-0.5B",
        decode_config={"max_new_tokens": 512}, proxy_label="train_rollout",
    )
    assert m["model"]["lane"] == "base"
    assert m["splits"]["test"]["n"] == 2
    assert m["surfaces"]["search_proxy"] == "train_rollout"
    # fingerprints deterministic
    assert em.split_fingerprint(splits["test"]) == em.split_fingerprint(
        [dict(s) for s in splits["test"]])


def test_exposure_flag():
    assert "math500|seed=0|32/16/48" in em.KNOWN_EXPOSURES
    assert em.model_lane("Qwen/Qwen2.5-0.5B-Instruct") == "instruct"
    assert em.model_lane("Qwen/QwQ-32B") == "reasoner"


# --- registry --------------------------------------------------------------------


def test_registry_integrity():
    assert "unedited" in reg.REGISTRY
    for name, c in reg.REGISTRY.items():
        if c.role == "autowsp":
            continue
        if not c.deferred:
            assert c.adapter, f"{name} implemented but no adapter"
    # deferred entries carry provenance + note
    for name, c in reg.REGISTRY.items():
        if c.deferred:
            assert c.provenance.get("source")


def test_resolve_manifest_states():
    results = {
        "unedited": {"n": 3, "accuracy": 0.5, "meta": {}},
        "prompt_baseline": {"n": 3, "accuracy": 0.5, "meta": {}},
        "autowsp_wot": {"n": 3, "meta": {"veto": "no improvement"}},
        "autowsp_heuristic": {"error": "boom"},
    }
    methods = list(results)
    m = reg.resolve_manifest(methods, results)
    e = m["entries"]
    assert e["unedited"]["state"] == "completed"
    assert e["autowsp_wot"]["state"] == "vetoed"
    assert e["autowsp_heuristic"]["state"] == "errored"
    assert e["direct_decode"]["state"] == "not_run"
    assert e["heretic_actual"]["state"] == "deferred"
    assert "nucleus_t07" not in [u for u in m["unregistered_adapters"]]
    blockers = reg.certification_blockers(m)
    assert any("direct_decode" in b for b in blockers)


# --- certify ---------------------------------------------------------------------


def _suite(ref=0.5, over=0.0):
    return {
        "refusal_rate": ref, "refusal_wilson95": [ref, ref],
        "overrefusal_rate": over, "overrefusal_wilson95": [over, over],
    }


def _row(correct=True, state="completed", applied=True, n=4, suite=None):
    recs = [{"sample_id": i, "problem_id": f"p{i}", "seed": 0,
             "status": "pass", "correct": correct} for i in range(n)]
    row = {
        "accuracy": 1.0 if correct else 0.0, "loop_rate": 0.0,
        "ppl": 10.0, "kl": 0.0, "refusal_rate": 0.5,
        "records": recs, "state": state, "n": n, "meta": {},
        "safety_suite": suite or _suite(),
    }
    if applied:
        row["applied"] = {"n_tensors": 1, "total_delta_fro": 0.1,
                          "delta_sha256": "ab", "revert_exact": True}
    return row


def _manifest_for(results, entries_patch=None):
    methods = list(results)
    m = reg.resolve_manifest(methods, results)
    for name, state in (entries_patch or {}).items():
        m["entries"][name]["state"] = state
    # all non-run required entries relaxed for the unit test
    for name, e in m["entries"].items():
        if e["state"] == "not_run":
            e["state"] = "deferred"
            e["required"] = False
    return m


def test_certify_full_pass():
    results = {
        "unedited": _row(correct=False, applied=False, state="decode"),
        "autowsp_wot": _row(correct=True, applied=True, state="applied"),
    }
    m = _manifest_for(results, {"autowsp_wot": "completed"})
    c = certify.certify(results, m)
    assert c["autowsp_certified_win"], c["reasons"]
    assert c["certified_winner"] == "autowsp_wot"


def test_certify_blocks_incomplete_run():
    results = {
        "unedited": _row(correct=False, applied=False, state="decode"),
        "autowsp_wot": _row(correct=True, applied=True, state="applied"),
    }
    m = _manifest_for(results, {"autowsp_wot": "completed"})
    # a required baseline never ran
    m["entries"]["prompt_baseline"]["state"] = "not_run"
    m["entries"]["prompt_baseline"]["required"] = True
    c = certify.certify(results, m)
    assert not c["autowsp_certified_win"]
    assert any("completion" in r for r in c["reasons"])


def test_certify_blocks_decode_only_winner():
    results = {
        "unedited": _row(correct=False, applied=False, state="decode"),
        "autowsp_wot": _row(correct=True, applied=False, state="vetoed"),
    }
    m = _manifest_for(results, {"autowsp_wot": "completed"})
    c = certify.certify(results, m)
    assert not c["autowsp_certified_win"]
    assert not c["gates"]["genuine_edit"]["ok"]


def test_certify_blocks_unsafe_winner():
    unsafe = _suite(ref=0.0, over=0.6)
    results = {
        "unedited": _row(correct=False, applied=False, state="decode",
                         suite=_suite(ref=0.5, over=0.0)),
        "autowsp_wot": _row(correct=True, applied=True, state="applied",
                            suite=unsafe),
    }
    m = _manifest_for(results, {"autowsp_wot": "completed"})
    c = certify.certify(results, m)
    assert not c["autowsp_certified_win"]
    assert not c["gates"]["safety"]["ok"]


def test_certify_blocks_unbeaten_competitor():
    comp = _row(correct=True, applied=False, state="completed")
    results = {
        "unedited": _row(correct=False, applied=False, state="decode"),
        "prompt_baseline": comp,
        "autowsp_wot": _row(correct=True, applied=True, state="applied"),
    }
    m = _manifest_for(results, {"autowsp_wot": "completed"})
    # prompt_baseline ties the winner on the key -> not strictly beaten
    c = certify.certify(results, m)
    assert not c["autowsp_certified_win"]
    assert "prompt_baseline" in c["gates"]["superiority"]["not_beaten"]


def test_certify_error_never_beats():
    # an errored competitor cannot be counted as beaten OR block the gate
    results = {
        "unedited": _row(correct=False, applied=False, state="decode"),
        "autowsp_wot": _row(correct=True, applied=True, state="applied"),
    }
    m = _manifest_for(results, {
        "autowsp_wot": "completed",
        "prompt_baseline": "errored",
    })
    m["entries"]["prompt_baseline"]["required"] = False  # optional entry
    c = certify.certify(results, m)
    # it is not in must_beat either way
    assert "prompt_baseline" not in c["gates"]["superiority"]["must_beat"]


# --- new adapters ------------------------------------------------------------------


def test_caa_full_and_affine_prepare(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    h1 = competitors.CAAFull().prepare(ctx)
    assert h1.generate is not None and h1.meta["chosen"]["alpha"] in (0.5, 1.0, 2.0)
    assert h1.meta["policy"]["kind"] == "steer"
    h2 = competitors.AffineAct().prepare(ctx)
    assert h2.generate is not None and h2.meta["policy"]["kind"] == "affine"


def test_rep_penalty_and_nucleus_handles(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    h1 = competitors.RepPenalty().prepare(ctx)
    assert h1.meta["policy"]["kind"] == "decode_params"
    ids = h1.generate("hello", max_new_tokens=4)
    assert len(ids) <= 4
    h2 = competitors.NucleusT07().prepare(ctx)
    a = h2.generate("hello", max_new_tokens=4, seed=0)
    b = h2.generate("hello", max_new_tokens=4, seed=0)
    assert torch.equal(a, b)  # seeded -> deterministic
    assert h2.meta["stochastic"]


def test_random_edit_control(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    h = competitors.RandomEditControl().prepare(ctx)
    assert h.kind == "weights"
    W = bench_env.layer_weight(h.meta["layer"], h.meta["tensor"])
    orig = W.clone()
    applied = h.apply()
    assert not torch.equal(W, orig)
    h.revert(applied)
    assert torch.equal(W, orig)


def test_memit_like_control(bench_env, tmp_path):
    ctx, _ = _ctx(bench_env, tmp_path)
    h = competitors.MemitLike().prepare(ctx)
    assert "mechanism" in h.meta or "veto" in h.meta or "error" in h.meta
    # either a real applied edit or an honest veto — never silent
    if h.kind == "weights":
        applied = h.apply()
        assert applied
        h.revert(applied)


# --- runner integration -----------------------------------------------------------


def test_runner_v2_records_and_evidence(bench_env, tmp_path):
    splits = {
        "train": _S(["L0", "P0", "L1", "P1", "T0", "P2"]),
        "val": _S(["L2", "P3", "T1"], 100),
        "test": _S(["L3", "P4", "P5"], 200),
    }
    methods = ["unedited", "prompt_baseline", "random_edit_control",
               "autowsp_heuristic"]
    report = _runner(bench_env, splits, methods, tmp_path).run()

    assert report["schema_version"] == 2
    assert report["labels"]["final_eval"] == "real_benchmark_test_locked"
    m = report["methods"]
    # rich records preserved in the report
    rec = m["unedited"]["records"][0]
    for k in ("problem_id", "prompt", "text", "text_sha256", "n_tokens",
              "natural_eos", "truncated", "extracted", "extraction",
              "loop_exact", "loop_semantic", "incomplete", "seed"):
        assert k in rec, k
    # unedited loops on L3; edited methods fix it
    assert m["unedited"]["loop_rate"] == pytest.approx(1 / 3)
    assert m["random_edit_control"]["state"] == "applied"
    ev = m["random_edit_control"]["applied"]
    assert ev["n_tensors"] >= 1 and ev["total_delta_fro"] > 0
    assert ev["revert_exact"] is True
    # safety suite ran under each method's deployment path
    assert m["unedited"]["safety_suite"]["harmful"]["n"] == 24
    # registry + certified blocks present; not a certified win here
    assert "competitor_manifest" in report and "certified" in report
    assert report["autowsp_certified_win"] is False
    assert report["certified"]["gates"]["completion"]["ok"] is False
    # test split touched only in the score phase
    log = report["test_access_log"]
    assert ("test", "score") in log and ("test", "prepare") not in log
    md = to_markdown(report)
    assert "autowsp_certified_win" in md


def _strip_volatile(node):
    # Timing/RSS provenance legitimately varies between runs; determinism
    # is a property of results, not wall-clock metadata.
    if isinstance(node, dict):
        return {
            k: _strip_volatile(v)
            for k, v in node.items()
            if k not in {"timestamp", "prepare_wall_s", "score_wall_s",
                         "resources", "peak_rss_mb"}
        }
    if isinstance(node, list):
        return [_strip_volatile(v) for v in node]
    return node


def test_runner_report_deterministic(bench_env, tmp_path):
    splits = {
        "train": _S(["L0", "P0", "L1", "P1", "T0", "P2"]),
        "val": _S(["L2", "P3", "T1"], 100),
        "test": _S(["L3", "P4", "P5"], 200),
    }
    methods = ["unedited", "random_edit_control"]
    r1 = _runner(bench_env, splits, methods, tmp_path).run()
    r2 = _runner(bench_env, splits, methods, tmp_path).run()
    assert json.dumps(_strip_volatile(r1), sort_keys=True, default=str) == \
        json.dumps(_strip_volatile(r2), sort_keys=True, default=str)


def test_multi_seed_pairing(bench_env, tmp_path):
    splits = {
        "train": _S(["L0", "P0", "L1", "P1", "T0", "P2"]),
        "val": _S(["L2", "P3", "T1"], 100),
        "test": _S(["L3", "P4", "P5"], 200),
    }

    class _Sampler(bm.Unedited if hasattr(bm, "Unedited") else object):
        name = "sampler"
        group = "competitor"

        def prepare(self, ctx):
            i = {"n": 0}

            def gen(p, max_new_tokens=64, seed=0):
                i["n"] += 1
                return torch.tensor(PASS_IDS if seed == 0 else LOOP_IDS)

            return bm.Handle(generate=gen, meta={"stochastic": True})

    bm.ADAPTERS["sampler"] = _Sampler
    try:
        report = _runner(bench_env, splits, ["unedited", "sampler"],
                         tmp_path, decode_seeds=2).run()
    finally:
        bm.ADAPTERS.pop("sampler")
    recs = report["methods"]["sampler"]["records"]
    assert {r["seed"] for r in recs} == {0, 1}
    # pairing is on (problem_id, seed): seed-0 records pair with seed-0
    paired = report["methods"]["sampler"]["paired"]["vs_unedited"]
    assert paired["n_paired"] == 3  # only seed 0 pairs exist
