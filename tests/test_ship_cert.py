"""Top-tier certificate: schema, honest ranks, duplicate-delta flag.

The certificate is computed from ``report['compress']['rows']``
(role, linear_bpw, acc/KL/ppl) + ``report['methods']`` (records,
applied.delta_sha256). These tests pin the schema against synthetic
reports and the real ``BenchRunner._assemble`` path on the tiny
model — the v13 artifact is the reference implementation's output.
"""

import torch

import autowsp.bench  # noqa: F401  (registers all adapter lanes)
import pytest
from autowsp import ship_cert
from autowsp.bench.runner import BenchRunner, COMPRESS_HEADLINE, to_markdown
from autowsp.core import diagnostics as dg
from autowsp.eval.splits import make_splits

from tests.test_compress_lane import NEUTRAL, ToyBench, _harness, _scripted_decode


@pytest.fixture(autouse=True)
def toy_benchmark():
    from autowsp.benchmarks import BENCHMARKS

    BENCHMARKS["toy"] = ToyBench
    yield
    BENCHMARKS.pop("toy")


def _rec(pid, correct, seed=0):
    return {"problem_id": pid, "sample_id": pid, "seed": seed,
            "correct": correct, "status": "ok"}


def _row(role, acc, kl, ppl, bpw, state="applied"):
    return {"state": state, "role": role, "accuracy": acc, "kl": kl,
            "ppl": ppl, "linear_bpw": bpw}


def _synthetic_report():
    """One ~4.25-4.5 bucket: 2 autowsp, 1 control, 2 external."""
    methods = {
        "autowsp_quant_repair": {
            "role": "autowsp", "state": "applied",
            "applied": {"delta_sha256": "aaa"},
            "records": [_rec(i, i < 20) for i in range(96)]},
        "autowsp_quant_repair_free": {
            "role": "control", "state": "applied",
            "applied": {"delta_sha256": "aaa"},
            "records": [_rec(i, i < 20) for i in range(96)]},
        "autowsp_gptaq_med_4bit": {
            "role": "autowsp", "state": "applied",
            "applied": {"delta_sha256": "bbb"},
            "records": [_rec(i, i < 19) for i in range(96)]},
        "quant_hqq_4bit": {
            "role": "baseline", "state": "applied",
            "applied": {"delta_sha256": "ccc"},
            "records": [_rec(i, i < 8) for i in range(96)]},
        "quant_gptq_4bit": {
            "role": "baseline", "state": "applied",
            "applied": {"delta_sha256": "ddd"},
            "records": [_rec(i, i < 15) for i in range(96)]},
        "autowsp_quant_repair_random": {
            "role": "control", "state": "vetoed",
            "records": [_rec(i, i < 28) for i in range(96)]},
    }
    return {
        "model": "tiny/syn", "benchmark": "toy", "seed": 0,
        "splits": {"train": 6, "val": 3, "test": 96},
        "methods": methods,
        "compress": {
            "rows": {
                "autowsp_quant_repair": _row("autowsp", .208, .14, 21.0, 4.5),
                "autowsp_quant_repair_free": _row("control", .208, .14, 21.0, 4.5),
                "autowsp_gptaq_med_4bit": _row("autowsp", .198, .08, 20.2, 4.25),
                "quant_hqq_4bit": _row("baseline", .083, .38, 21.8, 4.5),
                "quant_gptq_4bit": _row("baseline", .156, .98, 27.5, 4.25),
                "autowsp_quant_repair_random": _row(
                    "control", .29, .001, 21.9, 4.5, state="vetoed"),
            },
            "fp16_reference": {"accuracy": .292, "kl": .0009,
                               "ppl": 21.9, "state": "decode"},
        },
    }


def test_duplicate_edit_groups_flagged():
    rep = _synthetic_report()
    groups = ship_cert.duplicate_edit_groups(rep["methods"])
    assert groups == [["autowsp_quant_repair",
                       "autowsp_quant_repair_free"]]


def test_certificate_bucket_ranks_and_membership():
    cert = ship_cert.build_certificate(_synthetic_report())
    assert cert["schema"] == "top_tier_certificate/v1"
    b = cert["buckets"]["~4.25-4.5"]
    # vetoed + fp16 excluded; control reported, not counted external
    assert b["n_applied"] == 5
    assert b["external_methods"] == ["quant_gptq_4bit", "quant_hqq_4bit"]
    assert b["control_methods"] == ["autowsp_quant_repair_free"]
    assert b["champion"] == "autowsp_quant_repair"
    assert b["autowsp_rank_overall"] == 1
    assert b["autowsp_rank_vs_external"] == 1
    assert b["autowsp_top3"] is True
    assert b["beats_all_external_on_kl"] is True
    kl = b["metrics"]["kl"]
    assert kl["best_autowsp"] == "autowsp_gptaq_med_4bit"
    assert kl["best_external"] == "quant_hqq_4bit"


def test_high_repair_bpw_row_excluded_from_4bit_bucket():
    """v15 honesty bug: autowsp_quant_repair was the ~4.25-4.5 champion
    on 4.25 payload bpw while deploying 11.5 repair-inclusive. Bucket
    membership now keys on repair-inclusive bpw: the 11.5 bpw row lands
    in no bucket, cannot champion one, and the certificate text can
    never claim a 4-bit win for it."""
    rep = _synthetic_report()
    rows = rep["compress"]["rows"]
    # quant_repair at 11.513 repair-inclusive (its v15 Kaggle figure)
    rows["autowsp_quant_repair"]["linear_bpw_with_repair"] = 11.513
    rows["autowsp_quant_repair_free"]["linear_bpw_with_repair"] = 10.823
    # the remaining rows carry honest repair-inclusive figures too
    rows["autowsp_gptaq_med_4bit"]["linear_bpw_with_repair"] = 4.483
    rows["quant_hqq_4bit"]["linear_bpw_with_repair"] = 4.5
    rows["quant_gptq_4bit"]["linear_bpw_with_repair"] = 4.25
    cert = ship_cert.build_certificate(rep)
    b = cert["buckets"]["~4.25-4.5"]
    member_names = {m["method"] for m in b["members"]}
    assert "autowsp_quant_repair" not in member_names
    assert "autowsp_quant_repair_free" not in member_names
    assert b["champion"] != "autowsp_quant_repair"
    for label, bucket in cert["buckets"].items():
        assert "autowsp_quant_repair" not in {
            m["method"] for m in bucket.get("members", [])}, label
    claims = " ".join(
        str(bucket.get("claim")) for bucket in cert["buckets"].values())
    assert "autowsp_quant_repair` acc" not in claims
    # the honest capped row is the bucket champion instead
    assert b["champion"] == "autowsp_gptaq_med_4bit"


def test_payload_bpw_still_reported_but_not_bucketed():
    rep = _synthetic_report()
    rows = rep["compress"]["rows"]
    rows["autowsp_quant_repair"]["linear_bpw"] = 4.25
    rows["autowsp_quant_repair"]["linear_bpw_with_repair"] = 11.513
    cert = ship_cert.build_certificate(rep)
    b = cert["buckets"].get("~4.25-4.5")
    member = {m["method"]: m for m in b["members"]}
    # members report both figures; membership is repair-inclusive
    assert all("linear_bpw" in m for m in b["members"])
    assert "autowsp_quant_repair" not in member


def test_paired_comparisons_orientation():
    cert = ship_cert.build_certificate(_synthetic_report())
    b = cert["buckets"]["~4.25-4.5"]
    cmp = b["comparisons"]["quant_hqq_4bit"]
    # champion correct on 20, hqq on 8 (subset): b = base-only wins = 0,
    # c = champion-only wins = 12 — the orientation certified.json uses
    assert cmp["n_paired"] == 96
    assert cmp["mcnemar"]["b"] == 0
    assert cmp["mcnemar"]["c"] == 12
    assert cmp["acc_diff"] > 0
    assert cmp["mcnemar"]["p"] < 0.05
    assert b["significant_vs"] == ["quant_hqq_4bit"]
    assert "quant_hqq_4bit" in b["claim"]


def test_no_autowsp_bucket_claim():
    rep = _synthetic_report()
    rep["compress"]["rows"] = {
        "quant_hqq_2bit": _row("baseline", .14, 9.0, 700.0, 2.5),
    }
    rep["methods"] = {"quant_hqq_2bit": rep["methods"]["quant_hqq_4bit"]}
    cert = ship_cert.build_certificate(rep)
    b = cert["buckets"]["~2.5"]
    assert b["champion"] is None
    assert b["autowsp_present"] is False
    assert "no applied AutoWSP method" in b["claim"]
    assert cert["verdict"][
        "autowsp_number1_vs_external_on_accuracy"] is False


def test_claim_limits_itself_to_the_numbers():
    cert = ship_cert.build_certificate(_synthetic_report())
    claim = cert["buckets"]["~4.25-4.5"]["claim"]
    # 20 vs 17 correct IS significant at n=96 -> the claim may cite it
    assert "significant" in claim
    assert "fp16 parity" in claim  # the below-fp16 caveat always lands
    assert "certified_win" not in claim


def test_light_mode_skips_bootstrap():
    rep = _synthetic_report()
    full = ship_cert.build_certificate(rep)
    light = ship_cert.build_certificate(rep, light=True)
    fb = full["buckets"]["~4.25-4.5"]["comparisons"]["quant_hqq_4bit"]
    lb = light["buckets"]["~4.25-4.5"]["comparisons"]["quant_hqq_4bit"]
    assert lb["acc_diff"] == fb["acc_diff"]
    assert fb["acc_diff_ci95"][0] is not None
    assert lb["acc_diff_ci95"] == [None, None]


def test_certificate_markdown_sections():
    cert = ship_cert.build_certificate(_synthetic_report())
    md = ship_cert.certificate_markdown(cert)
    assert "## top-tier certificate" in md
    assert "NOT the certified-win gate" in md
    assert "| accuracy | autowsp_quant_repair |" in md
    assert "note: rank claims only" in md


def test_assemble_emits_certificate(tmp_path):
    """The real runner assembles the cert + duplicate flag itself —
    the next Kaggle run emits it with no extra code."""
    h = _harness(torch.bfloat16)
    _scripted_decode(h)
    pool = ToyBench.load(12)
    splits = make_splits(pool, train=6, val=3, test=3, seed=0)
    runner = BenchRunner(
        h, benchmark="toy", splits=splits,
        methods=["unedited", "quant_hqq_4bit", "autowsp_quant_repair",
                 "autowsp_quant_repair_free"],
        model_id="tiny/cert", seed=0, storage_dir=str(tmp_path),
        max_new_tokens=32, rollout_tokens=16, ngram=8,
        ppl_texts=NEUTRAL, neutral_texts=NEUTRAL,
        base_logits=dg.sequence_logits(h, NEUTRAL),
        trials=1, refusal_n=1,
    )
    report = runner.run()
    cert = report.get("top_tier_certificate")
    assert cert is not None
    assert cert["schema"] == "top_tier_certificate/v1"
    assert cert["generated_by"] == "autowsp.ship_cert"
    assert "duplicate_edit_groups" in report
    assert report["compress_headline"] == COMPRESS_HEADLINE
    md = to_markdown(report)
    assert "top-tier certificate" in md
