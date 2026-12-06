"""Validation-selected low-rank SFT distillation loop."""
from __future__ import annotations

import copy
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
            "score": first.score if first else None,
            "solution": samples[0] if samples else "",
            "stderr": first.stderr[-500:] if first else "",
        })
    return rows


def target_solution(spec, samples, agent):
    for s in samples:
        if run_hidden_tests(spec, s).passed:
            return s, "student"
    return agent.solve(spec), "reference"


def solution_to_text(spec, solution) -> str:
    if not isinstance(solution, dict):
        return str(solution)
    mode = spec.submission_mode or ("files" if spec.kind == "project" else "raw")
    if mode == "raw":
        if spec.files and spec.files[0] in solution:
            return str(solution[spec.files[0]])
        if len(solution) == 1:
            return str(next(iter(solution.values())))
        raise ValueError("raw reference must contain its single expected file")
    ordered = list(spec.files) + sorted(k for k in solution if k not in spec.files)
    return "\n\n".join(
        f"{spec.file_marker} {path}\n{str(solution[path]).rstrip()}"
        for path in ordered if path in solution
    ) + "\n"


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
        if not chosen:
            raise ValueError("no supported self_attn.o_proj or mlp.down_proj layers found")
        self.factors = {}
        for _l, name, mod in chosen:
            A = torch.zeros(
                rank, mod.in_features, requires_grad=True,
                device=mod.weight.device, dtype=mod.weight.dtype)
            torch.nn.init.normal_(A, std=0.02)
            B = torch.zeros(
                mod.out_features, rank, requires_grad=True,
                device=mod.weight.device, dtype=mod.weight.dtype)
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


def save_editor_state(editor: LowRankEditor, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rank": editor.rank,
        "manifest": editor.manifest(),
        "factors": {
            name: (A.detach().cpu(), B.detach().cpu())
            for name, (A, B) in editor.state().items()
        },
    }
    torch.save(payload, path)


def load_editor_state(student, path) -> LowRankEditor:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    editor = LowRankEditor(student.model, rank=int(payload["rank"]))
    editor.load_state(payload["factors"])
    return editor


def _truncate_middle(ids: torch.Tensor, budget: int) -> torch.Tensor:
    if len(ids) <= budget:
        return ids
    head = budget // 2
    tail = budget - head
    return torch.cat([ids[:head], ids[-tail:]]) if tail else ids[:head]


def _loss_for_pair(student, spec, solution, max_len: int = 1024):
    tok = student.tokenizer
    prompt = render_prompt(spec) + "\n"
    pids = tok(prompt, return_tensors="pt")["input_ids"][0]
    sids = tok(solution + tok.eos_token, return_tensors="pt")["input_ids"][0]
    model_cap = int(getattr(getattr(student.model, "config", None),
                            "max_position_embeddings", max_len) or max_len)
    cap = max(2, min(int(max_len), model_cap))
    if len(pids) + len(sids) > cap:
        solution_budget = min(len(sids), cap // 2)
        prompt_budget = cap - solution_budget
        if len(pids) < prompt_budget:
            solution_budget = min(
                len(sids), solution_budget + prompt_budget - len(pids))
            prompt_budget = cap - solution_budget
        pids = _truncate_middle(pids, prompt_budget)
        sids = sids[:solution_budget]
    ids = torch.cat([pids, sids])[:cap].unsqueeze(0).to(student.device)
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
    encoded = student.tokenizer(text, return_tensors="pt")
    ids = {k: v.to(student.device) for k, v in encoded.items()}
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
                pairs.append((spec, solution_to_text(spec, sol)))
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
