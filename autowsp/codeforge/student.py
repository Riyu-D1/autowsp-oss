"""Open-weight student wrapper."""
from __future__ import annotations

import re
import torch


def render_prompt(spec) -> str:
    examples = "\n".join(spec.visible_examples[:2])
    if spec.prompt_template:
        expected = "\n".join(f"- {f}" for f in spec.files) or "(not fixed)"
        if spec.starter_files:
            starter = "\n\n".join(
                f"{spec.file_marker} {path}\n{text.rstrip()}"
                for path, text in sorted(spec.starter_files.items()))
        else:
            starter = "(none)"
        out = spec.prompt_template
        for key, value in {
            "{task_id}": spec.id,
            "{name}": spec.name,
            "{prompt}": spec.prompt,
            "{signature}": spec.signature,
            "{examples}": examples,
            "{expected_files}": expected,
            "{starter_files}": starter,
            "{file_marker}": spec.file_marker,
        }.items():
            out = out.replace(key, value)
        return out
    if spec.kind == "project":
        layout = "\n".join(f"# file: {f}" for f in spec.files)
        return (
            "Write the complete tiny Python project for this specification. "
            "Output only code, with each file introduced exactly by '# file: path'.\n\n"
            f"Specification:\n{spec.prompt}\nRequired files:\n{layout}\n"
            f"Examples:\n{examples}\n")
    return (
        "Write a correct Python solution. Output only Python code, no markdown or explanation.\n\n"
        f"Task: {spec.prompt}\nRequired signature:\n{spec.signature}\n"
        f"Examples:\n{examples}\n")


def extract_code(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    return text.strip() + "\n"


class HFStudent:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
                 device: str = "cpu", max_new_tokens: int = 192):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_id = model_id
        self.device = torch.device(device)
        self.max_new_tokens = int(max_new_tokens)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32).to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, spec, *, n: int = 1, temperature: float = 0.0,
                 seed: int = 0) -> list[str]:
        return self.generate_batch([spec], n=n, temperature=temperature,
                                   seed=seed)[0]

    def generate_batch(self, specs, *, n: int = 1, temperature: float = 0.0,
                       seed: int = 0) -> list[list[str]]:
        """Left-padded batched generation across specs -> per-spec samples.

        Same greedy/sampled decode as the per-prompt loop; batching is what
        makes CPU evaluation feasible at all (the per-step cost is nearly
        batch-size invariant, the sequential loop pays it per prompt).
        Deterministic given the same spec ordering and seed.
        """
        prompts = [render_prompt(s) for s in specs]
        tok = self.tokenizer
        old_side = getattr(tok, "padding_side", "right")
        try:
            tok.padding_side = "left"
            enc = tok(prompts, return_tensors="pt", padding=True)
        finally:
            tok.padding_side = old_side
        enc = {k: v.to(self.device) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        sample = temperature > 0
        per_spec = [[] for _ in specs]
        with torch.no_grad():
            for i in range(int(n)):
                torch.manual_seed(int(seed) + i)
                gen = self.model.generate(
                    **enc, max_new_tokens=self.max_new_tokens,
                    do_sample=sample,
                    temperature=float(temperature) if sample else None,
                    top_p=0.95 if sample else None,
                    pad_token_id=tok.pad_token_id)
                for r in range(len(specs)):
                    text = tok.decode(
                        gen[r, n_in:], skip_special_tokens=True)
                    per_spec[r].append(extract_code(text))
        return per_spec
