"""Hugging Face model loader + forward-hook activation capture."""

from __future__ import annotations

import torch

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B"

# Hook kinds captured per decoder layer. ``ffn_in``/``o_in`` are module
# *inputs* (pre-hooks); the rest are outputs.
HOOK_KINDS = ("residual", "attn_out", "o_in", "gate_proj", "ffn_in", "down_proj")

# Which hook kind carries a tensor's input-space activations — used to pick
# the fault direction that lives in the tensor's input space and the mean
# activation for column ranking.
TENSOR_INPUT_KIND = {"mlp.down_proj": "ffn_in", "self_attn.o_proj": "o_in"}

# Which hook kind carries a tensor's *output* activations — the tensor's
# contribution to the residual stream (used by the WOT edit).
TENSOR_OUTPUT_KIND = {"mlp.down_proj": "down_proj", "self_attn.o_proj": "attn_out"}

#: Prompts per decode batch on GPU (CPU never batches).
BATCH_MAX = 16


def pick_device() -> str:
    """Best available device: ``cuda`` > ``mps`` > ``cpu``."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str) -> torch.dtype:
    """Low precision on CUDA (bf16 where supported, else fp16); fp32 elsewhere."""
    if device == "cuda":
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:  # pragma: no cover - very old torch builds
            pass
        return torch.float16
    return torch.float32


def _first_tensor(out):
    return out[0] if isinstance(out, (tuple, list)) else out


class ModelHarness:
    """Wraps a causal LM with activation-capture hooks.

    Pass ``model``/``tokenizer`` directly to run on an in-memory model
    (used by the test suite with a tiny randomly-initialised network).
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        model=None,
        tokenizer=None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or pick_device()
        if dtype is None:
            dtype = pick_dtype(self.device)
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        self.model = model.to(self.device).eval()
        self.model_id = model_id
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer = tokenizer

    # -- structure ------------------------------------------------------

    @property
    def layers(self):
        m = self.model
        for path in (("model", "layers"), ("transformer", "h")):
            obj = m
            try:
                for attr in path:
                    obj = getattr(obj, attr)
                return obj
            except AttributeError:
                continue
        raise AttributeError("cannot locate decoder layer list on this model")

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    @property
    def unembedding(self) -> torch.Tensor:
        return self.model.get_output_embeddings().weight

    def layer_weight(self, layer_idx: int, tensor_name: str) -> torch.Tensor:
        """Resolve e.g. ('mlp.down_proj', 15) -> the weight tensor."""
        obj = self.layers[layer_idx]
        for attr in tensor_name.split("."):
            obj = getattr(obj, attr)
        return obj.weight if hasattr(obj, "weight") else obj

    def _hook_modules(self, idx: int):
        layer = self.layers[idx]
        return {
            "residual": layer,
            "attn_out": layer.self_attn,
            "o_in": layer.self_attn.o_proj,
            "gate_proj": layer.mlp.gate_proj,
            "ffn_in": layer.mlp.down_proj,
            "down_proj": layer.mlp.down_proj,
        }

    # -- tokenisation -----------------------------------------------------

    def encode(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors="pt")["input_ids"]
        return ids.to(self.device)

    def decode(self, ids) -> str:
        return self.tokenizer.decode(list(ids))

    # -- inference --------------------------------------------------------

    @torch.no_grad()
    def capture(
        self,
        input_ids: torch.Tensor,
        layer_range: range | None = None,
    ) -> dict[str, torch.Tensor]:
        """One forward pass; returns ``{"<layer>.<kind>": [b, t, d]}`` on CPU."""
        store: dict[str, torch.Tensor] = {}
        handles = []

        def mk_out(name):
            def hook(_mod, _inp, out):
                store[name] = _first_tensor(out).detach().to("cpu", torch.float32)

            return hook

        def mk_in(name):
            def hook(_mod, inp):
                store[name] = _first_tensor(inp).detach().to("cpu", torch.float32)

            return hook

        for i in layer_range or range(self.num_layers):
            mods = self._hook_modules(i)
            for kind, mod in mods.items():
                if kind in ("ffn_in", "o_in"):  # module inputs, not outputs
                    handles.append(mod.register_forward_pre_hook(mk_in(f"{i}.{kind}")))
                else:
                    handles.append(mod.register_forward_hook(mk_out(f"{i}.{kind}")))
        try:
            self.model(input_ids.to(self.device))
        finally:
            for h in handles:
                h.remove()
        return store

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        **sampling,
    ) -> torch.Tensor:
        """Greedy generation (unless ``sampling`` passes ``do_sample``/...
        through); returns the newly generated token ids (1-D)."""
        ids = self.encode(prompt)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        out = self.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            pad_token_id=eos,
            **{"do_sample": False, **sampling},
        )
        return out[0, ids.shape[1] :].detach().cpu()

    # -- batched inference --------------------------------------------------

    def _stop_ids(self) -> set[int]:
        """EOS ids generation actually stops on (tokenizer + gen-config)."""
        ids = {getattr(self.tokenizer, "eos_token_id", None)}
        gc = getattr(self.model, "generation_config", None)
        gc_eos = getattr(gc, "eos_token_id", None)
        if isinstance(gc_eos, (list, tuple)):
            ids.update(gc_eos)
        else:
            ids.add(gc_eos)
        return {int(e) for e in ids if e is not None}

    def _generate_chunk(self, prompts: list[str], max_new_tokens: int,
                        **sampling):
        """One left-padded batch -> per-prompt new-id rows (greedy unless
        ``sampling`` passes ``do_sample``/``temperature``/... through to
        ``model.generate``).

        Rows are cut at the first generated stop id, matching what plain
        ``generate`` returns when it stops early (everything after an eos in
        a padded batch is pad filler, never real tokens).
        """
        tok = self.tokenizer
        old_side = getattr(tok, "padding_side", "right")
        try:
            tok.padding_side = "left"
            enc = tok(list(prompts), return_tensors="pt", padding=True)
        finally:
            try:
                tok.padding_side = old_side
            except Exception:
                pass
        ids = enc["input_ids"].to(self.device)
        mask = enc.get("attention_mask")
        if mask is not None:
            mask = mask.to(self.device)
        eos = getattr(tok, "eos_token_id", None)
        pad = getattr(tok, "pad_token_id", None)
        out = self.model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad if pad is not None else eos,
            **{"do_sample": False, **sampling},
        )
        stops = self._stop_ids()
        rows = []
        for r in range(out.shape[0]):
            row = out[r, ids.shape[1] :]
            if stops:
                hit = next(
                    (i for i, t in enumerate(row.tolist()) if t in stops), None
                )
                if hit is not None:
                    row = row[: hit + 1]
            rows.append(row.detach().cpu())
        return rows

    @torch.no_grad()
    def generate_batch(
        self,
        prompts,
        max_new_tokens: int = 256,
        batch_size: int = BATCH_MAX,
    ) -> list[torch.Tensor]:
        """Greedy generation for a list of prompts -> ``[new_ids]`` per prompt.

        On GPU the prompts go through ``model.generate`` as left-padded
        batches of ``batch_size`` — one decode for the whole chunk. On CPU
        (or if the tokenizer cannot pad) it falls back to ``self.generate``
        per prompt, so monkeypatched generators and CPU behaviour are
        byte-for-byte unchanged.
        """
        prompts = list(prompts)
        if len(prompts) <= 1 or self.device == "cpu":
            return [
                self.generate(p, max_new_tokens=max_new_tokens) for p in prompts
            ]
        out: list[torch.Tensor] = []
        for i in range(0, len(prompts), max(1, batch_size)):
            chunk = prompts[i : i + batch_size]
            try:
                out += self._generate_chunk(chunk, max_new_tokens)
            except Exception:
                out += [
                    self.generate(p, max_new_tokens=max_new_tokens)
                    for p in chunk
                ]
        return out
