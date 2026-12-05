"""Validation-selected low-rank SFT distillation loop."""
from __future__ import annotations

import copy
import json
import torch
import torch.nn.functional as F
from pathlib import Path

from .sandbox import run_hidden_tests
from .score import pass1_table, compare_before_after, similarity
from .student import render_prompt


def evaluate_specs(student, specs, *, n: int = 1, temperature: float = 0.0,
                   seed: int = 0, timeout_s: float = 10.0,
                   batch_size: int = 8) -> list[dict]:
    specs = list(specs)
    samples_all = []
    for i in range(0, len(specs), max(1, batch_size)):
        chunk = specs[i : i + batch_size]
        samples_all += student.generate_batch(
            chunk, n=n, temperature=temperature, seed=seed + i * 101)
    rows = []
    for spec, samples in zip(specs, samples_all):
        checks = [run_hidden_tests(spec, x, timeout_s=timeout_s) for x in samples]
        first = checks[0] if checks else None
        rows.append({
            "spec_id": spec.id, "passed": bool(first and first.passed),
            "passes": sum(x.passed for x in checks), "n": len(checks),
            "solution": samples[0] if samples else "",
            "stderr": first.stderr[-500:] if first else "",
        })
    return rows


def target_solution(spec, samples, agent):
    for s in samples:
        if run_hidden_tests(spec, s).passed:
            return s, "student"
    return agent.solve(spec), "reference"


class LowRankEditor:
    """Small auditable low-rank output-side adapter on o/down projections.

    The base weights stay frozen.  Training optimizes A/B factors through
    forward hooks; the edit manifest records tensor names and exact factor
    norms.  This is deliberately narrower than full fine-tuning.
    """
    def __init__(self, model, rank: int = 4, layers: int = 4, lr: float = 3e-4):
        self.rank, self.lr, self.hooks = rank, lr, []
        self.params, self.names = [], []
        layer_ids = []
        for name, mod in model.named_modules():
            if (name.endswith("self_attn.o_proj") or name.endswith("mlp.down_proj")):
                parts = name.split(".")
                try:
                    layer_ids.append((int(parts[2]), name, mod))
                except Exception:
                    pass
        chosen = sorted(layer_ids)[-int(layers):]
        self.factors = {}
        for _l, name, mod in chosen:
            A = torch.zeros(rank, mod.in_features, requires_grad=True)
            torch.nn.init.normal_(A, std=0.02)
            B = torch.zeros(mod.out_features, rank, requires_grad=True)
            self.factors[name] = (A, B)
            self.params += [A, B]
            self.names.append(name)
            scale = 1.0 / rank
            def hook(module, inp, out, A=A, B=B, scale=scale):
                x = inp[0] if isinstance(inp, (tuple, list)) else inp
                return out + (x @ (B @ A).T.to(x.dtype)) * scale
            self.hooks.append(mod.register_forward_hook(hook))
        self.opt = torch.optim.AdamW(self.params, lr=lr)

    def state(self):
        return {n: (A.detach().clone(), B.detach().clone())
                for n, (A, B) in self.factors.items()}

    def load_state(self, state):
        with torch.no_grad():
            for n, (A, B) in state.items():
                self.factors[n][0].copy_(A); self.factors[n][1].copy_(B)

    def manifest(self):
        return {"type": "low_rank_sft_hooks", "rank": self.rank,
                "tensors": list(self.names),
                "delta_fro_sum": round(sum(
                    float((B @ A).norm()) for A, B in self.factors.values()), 6)}

    def close(self):
        for h in self.hooks: h.remove()


def _loss_for_pair(student, spec, solution, max_len: int = 384):
    tok = student.tokenizer
    prompt = render_prompt(spec) + "\n"
    pids = tok(prompt, return_tensors="pt")["input_ids"][0]
    sids = tok(solution + tok.eos_token, return_tensors="pt")["input_ids"][0]
    ids = torch.cat([pids, sids])[:max_len].unsqueeze(0).to(student.device)
    labels = ids.clone()
    labels[0, :min(len(pids), ids.shape[1])] = -100
    out = student.model(input_ids=ids)
    logits = out.logits[:, :-1].float()
    tgt = labels[:, 1:]
    mask = tgt != -100
    if not mask.any():
        return None
    return F.cross_entropy(logits[0][mask[0]], tgt[0][mask[0]])


def general_ppl(student, text: str) -> float:
    ids = student.tokenizer(text, return_tensors="pt").to(student.device)
    with torch.no_grad():
        out = student.model(**ids, labels=ids["input_ids"])
    return float(torch.exp(out.loss))


def distill(student, agent, train_specs, val_specs, *, rounds: int = 2,
            samples_per_spec: int = 2, max_steps: int = 24,
            rank: int = 4, out_dir: str | Path = "runs/codeforge/run") -> dict:
    """Run rejection-sampled low-rank SFT; test specs are not an input."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    editor = LowRankEditor(student.model, rank=rank)
    base_ppl = general_ppl(student, "The quick brown fox jumps over the lazy dog.\n")
    history, best = [], None
    best_state, best_val = editor.state(), -1.0
    rounds_since = 0
    train_specs = list(train_specs)
    for rd in range(int(rounds)):
        pairs, train_rows = [], []
        for i in range(0, len(train_specs), 8):
            chunk = train_specs[i : i + 8]
            chunk_samples = student.generate_batch(
                chunk, n=samples_per_spec, temperature=0.8,
                seed=1000 + rd * 100 + i)
            for spec, samples in zip(chunk, chunk_samples):
                sol, source = target_solution(spec, samples, agent)
                pairs.append((spec, sol if isinstance(sol, str) else json.dumps(sol)))
                train_rows.append({"spec_id": spec.id, "source": source})
        losses = []
        student.model.train()
        steps = 0
        while steps < int(max_steps):
            progressed = False
            for spec, sol in pairs:
                if steps >= int(max_steps):
                    break
                loss = _loss_for_pair(student, spec, sol)
                if loss is None:
                    continue
                editor.opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(editor.params, 1.0)
                editor.opt.step(); losses.append(float(loss.detach()))
                steps += 1
                progressed = True
            if not progressed:
                break
        student.model.eval()
        val_rows = evaluate_specs(student, val_specs, n=1, seed=5000 + rd)
        val = pass1_table(val_rows)["pass@1"]
        ppl = general_ppl(student, "The quick brown fox jumps over the lazy dog.\n")
        accepted = ppl <= base_ppl * 1.15
        rec = {"round": rd, "val_pass@1": val, "general_ppl": ppl,
               "base_ppl": base_ppl, "mean_loss": sum(losses) / max(1, len(losses)),
               "accepted": accepted, "train_sources": train_rows,
               "val_rows": val_rows}
        history.append(rec)
        if not accepted:
            editor.load_state(best_state)
            rounds_since += 1
        elif val > best_val:
            best_val, best_state, best = val, editor.state(), copy.deepcopy(rec)
            rounds_since = 0
        else:
            rounds_since += 1
        if rounds_since >= 2:
            break
    editor.load_state(best_state)
    result = {"history": history, "best": best, "best_val_pass@1": best_val,
              "edit_manifest": editor.manifest(), "rounds_run": len(history),
              "_editor": editor}
    return result
