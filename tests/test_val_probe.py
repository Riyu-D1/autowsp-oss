"""v17: prepare-time probe and calibration never touch the reported probes.

v16 calibrated GPTAQ on the neutral KL sentences and the ppl texts
(``calib_general_rows`` tiled them into whole rows), gated repairs on KL
measured on those same sentences, and reported that KL on the row — the
reported KL measured text the quantizer had fit.
"""

from __future__ import annotations

import importlib.util
import os
from types import SimpleNamespace

import pytest
import torch

import autowsp.bench  # noqa: F401  (registers all adapter lanes)
from autowsp.bench import compress as cb
from autowsp.core import diagnostics as dg
from autowsp.core import search as srch

from tests.test_compress_lane import _harness

VAL = [{"prompt": "val prompt alpha"}, {"prompt": "val prompt beta"}]
TRAIN = [{"prompt": "train prompt one"}, {"prompt": "train prompt two"}]
PROBES = ["neutral probe sentence", "ppl probe sentence"]


def _ctx(h, tmp_path):
    return SimpleNamespace(
        harness=h, train=TRAIN, val=VAL,
        neutral_texts=PROBES[:1], ppl_texts=PROBES,
        storage_dir=str(tmp_path), seed=0, max_new_tokens=8,
        _fp_state_cache=None)


def _run_bench():
    spec = importlib.util.spec_from_file_location(
        "run_bench", os.path.join(
            os.path.dirname(__file__), "..", "kaggle", "run_bench.py"))
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    return rb


def test_general_seeds_disjoint_from_reported_probes():
    rb = _run_bench()
    probes = set(rb.NEUTRAL) | set(rb.PPL_TEXTS)
    for seed in cb.GENERAL_CALIB_SEEDS:
        assert not any(seed in p or p in seed for p in probes)


def test_calibration_rows_exclude_val_and_probes(tmp_path):
    h = _harness(torch.float32)
    rows = cb._calib_ids(_ctx(h, tmp_path), {
        "calib_seqs": 4, "calib_seq_len": 96, "calib_general_rows": 1,
        "calib_gen_tokens": 8, "calib_gen_rows": 1})
    text = "".join(h.decode(r.tolist()) for r in rows)
    assert "train prompt" in text
    for banned in [s["prompt"] for s in VAL] + PROBES:
        assert banned not in text


def test_completion_probe_zero_at_teacher_and_positive_after_edit():
    h = _harness(torch.float32)
    rows = [(h.encode("abc def").reshape(-1), torch.tensor([65, 66, 67, 0]))]
    teacher = dg.teacher_topk(h, rows, k=16, eos_rows={0})
    same = dg.completion_probe(h, rows, teacher["topk"], eos_rows={0})
    assert same["kl"] == pytest.approx(0.0, abs=1e-6)
    for key in ("ppl", "eos_nll"):
        assert same[key] == pytest.approx(teacher["fp"][key], rel=1e-5)
    w = h.layer_weight(0, "mlp.down_proj")
    w.data += 0.5 * torch.randn_like(w)
    assert dg.completion_probe(h, rows, teacher["topk"])["kl"] > 1e-4


def test_completion_probe_sees_eos_collapse():
    """The v16 3-bit failure mode in miniature: weights that stop
    ending their answers. EOS is 1 token of the row, so the mean KL
    barely moves, but eos_nll exposes it."""
    h = _harness(torch.float32)
    rows = [(h.encode("abc").reshape(-1), torch.tensor([65] * 30 + [0]))]
    teacher = dg.teacher_topk(h, rows, eos_rows={0})

    def suppress_eos(_m, _i, out):
        out[..., 0] -= 20.0
        return out
    hook = h.model.lm_head.register_forward_hook(suppress_eos)
    try:
        probe = dg.completion_probe(h, rows, teacher["topk"], eos_rows={0})
    finally:
        hook.remove()
    assert probe["eos_nll"] > teacher["fp"]["eos_nll"] + 10.0
    assert probe["kl"] < 0.2 * (probe["eos_nll"] - teacher["fp"]["eos_nll"])


def test_repair_gate_reads_val_teacher_not_reported_probes(
        monkeypatch, tmp_path):
    """The beat check is measured on fp val completions only: the
    reported neutral-KL and ppl probes are never read at prepare."""
    from autowsp.core import guardrails as gr

    def banned(*a, **k):
        raise AssertionError("prepare read a reported probe")
    monkeypatch.setattr(cb.dg, "kl_to_base", banned)
    monkeypatch.setattr(cb.dg, "sequence_logits", banned)
    monkeypatch.setattr(gr.Guardrail, "perplexity", banned)
    h = _harness(torch.float32)
    ctx = _ctx(h, tmp_path)
    handle = cb.QuantRepairFree().prepare(ctx)
    teacher = cb._val_teacher(ctx)
    prompts = [h.decode(p.tolist()) for p, _g in teacher["rows"]]
    assert prompts == [s["prompt"] for s in VAL]
    assert handle.meta["kl_quant_baseline"] > 0
    srch.revert(handle.apply())


def test_repair_that_kills_val_eos_is_vetoed(monkeypatch, tmp_path):
    """A repair that lowers token-mean val KL but makes the fp answers'
    EOS less likely is a degrade — "helps KL, kills EOS" never ships."""
    calls = iter([{"kl": 5.0, "ppl": 10.0, "eos_nll": 1.0},
                  {"kl": 4.0, "ppl": 10.0, "eos_nll": 2.0}])
    monkeypatch.setattr(
        cb.dg, "completion_probe", lambda *a, **k: next(calls))
    handle = cb.QuantRepairFree().prepare(
        _ctx(_harness(torch.float32), tmp_path))
    assert "eos_nll=2.000" in handle.meta["veto"]
    assert handle.meta["veto_fallback"] == "quantize_only_baseline"


def test_answer_rows_carry_fp_answer_and_eos(monkeypatch, tmp_path):
    """calib_gen rows are train prompt + the fp model's own answer, EOS
    kept in-row — the decode distribution the val teacher measures."""
    h = _harness(torch.float32)
    answer = torch.tensor([ord(c) for c in " so 42"] + [0])
    monkeypatch.setattr(
        h, "generate_batch",
        lambda prompts, max_new_tokens=0: [answer.clone() for _ in prompts])
    rows = cb._calib_ids(_ctx(h, tmp_path), {
        "calib_seqs": 2, "calib_seq_len": 64, "calib_general_rows": 0,
        "calib_gen_tokens": 16, "calib_gen_rows": 1})
    head = rows[0].tolist()
    prompt = next(s["prompt"] for s in TRAIN
                  if h.decode(head).startswith(s["prompt"] + " so 42"))
    n = len(prompt)  # CharTokenizer: one id per character
    assert head[n:n + answer.numel()] == answer.tolist()  # EOS id 0 kept


def test_v17_headline_calibrates_on_answers():
    assert cb.AutowspV17Headline4.spec["calib_gen_tokens"] > 0
    assert cb.AutowspV17Repair4.spec == cb.AutowspV17Headline4.spec


def test_v18_rows_use_the_diverse_calibration():
    """v18 headlines (and their repair controls) calibrate on sampled
    general rows; only the 4-bit row adds fp train answers; payloads stay
    at the v17 bpw (gs128 4-bit, gs256 3-bit)."""
    s4, s3 = cb.AutowspV18Headline4.spec, cb.AutowspV18ThreeBit.spec
    for s in (s4, s3):
        assert s["calib_seqs"] == 64 and s["calib_general_rows"] == 40
        assert s["calib_general_temp"] > 0
    assert s4["calib_gen_tokens"] > 0 and s3["calib_gen_tokens"] == 0
    assert (s4["bits"], s4["group_size"]) == (4, 128)
    assert (s3["bits"], s3["group_size"]) == (3, 256)
    assert cb.AutowspV18Repair4.spec == s4
    assert cb.AutowspV18Repair3.spec == s3


def test_sampled_general_rows_stream_seeded_rounds(monkeypatch, tmp_path):
    """v18: ``calib_general_temp`` rows are seeded nucleus samples of the
    general openers, streamed into rows (no sample is duplicated when one
    ends early), shared across specs round by round, and the global RNG
    is left untouched."""
    h = _harness(torch.float32)
    calls = []

    def fake_chunk(prompts, max_new_tokens, **kw):
        calls.append(kw)
        r = len(calls)
        return [torch.full((5 + i,), 40 + (r * 7 + i) % 50)
                for i in range(len(prompts))]
    monkeypatch.setattr(h, "_generate_chunk", fake_chunk, raising=False)
    ctx = _ctx(h, tmp_path)
    state = torch.random.get_rng_state()
    spec = {"calib_seqs": 3, "calib_seq_len": 64, "calib_general_rows": 2,
            "calib_general_temp": 0.8}
    rows = cb._calib_ids(ctx, spec)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert calls and all(c["do_sample"] and c["temperature"] == 0.8
                         for c in calls)
    general = torch.cat(rows[:2])
    assert general.numel() == 2 * 64
    text = h.decode(general.tolist())
    assert cb.GENERAL_CALIB_SEEDS[0] in text
    for banned in [s["prompt"] for s in VAL] + PROBES:
        assert banned not in text
    n_calls = len(calls)
    wider = cb._calib_ids(ctx, {**spec, "calib_seqs": 4,
                                "calib_general_rows": 3})
    assert torch.equal(torch.cat(wider[:2]), general)
    assert len(calls) == n_calls  # round 0 is reused, never regenerated
