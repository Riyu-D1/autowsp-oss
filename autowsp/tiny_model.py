"""Create a tiny randomly-initialised Qwen2 checkpoint for offline smoke tests.

The checkpoint is a plumbing fixture: its weights are random, its tokenizer is
trained only on the small alphabet corpus below, and its generations are not
meaningful model output.  It exists so quickstart users can exercise the CLI,
quantization artifact format, and benchmark plumbing without downloading a real
model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ALPHABET_CORPUS = """
0123456789 abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ
.,?!:;-+=*/\\()[]{}<>#_@%&|^~`'"$€£¥
The quick brown fox jumps over the lazy dog.
Solve: what is 17 plus 25? Explain briefly and finish.
Machine learning is a subfield of artificial intelligence.
Water is composed of hydrogen and oxygen atoms.
"""


def _build_tokenizer(vocab_size: int = 320):
    from tokenizers import decoders, models, pre_tokenizers, trainers, Tokenizer
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator([_ALPHABET_CORPUS] * 4, trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )


def write_tiny_model(out: str | Path) -> dict:
    """Write the deterministic tiny checkpoint and return its metadata."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    out_path = Path(out).expanduser()
    if out_path.exists() and not out_path.is_dir():
        raise ValueError(f"output path exists and is not a directory: {out_path}")
    if out_path.is_dir() and any(out_path.iterdir()):
        raise ValueError(f"output directory is not empty: {out_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = _build_tokenizer()
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = Qwen2ForCausalLM(config)
    model.save_pretrained(str(out_path), safe_serialization=True)
    tokenizer.save_pretrained(str(out_path))

    metadata = {
        "schema": "autowsp-tiny-model/v1",
        "purpose": "offline CLI/API/benchmark plumbing smoke fixture",
        "warning": "random weights and a tiny byte-level tokenizer; generations "
                   "and benchmark scores are meaningless",
        "parameters": sum(p.numel() for p in model.parameters()),
        "vocab_size": len(tokenizer),
        "seed": 0,
    }
    (out_path / "autowsp_tiny_model.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return {"output_dir": str(out_path), **metadata}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autowsp.tiny_model",
        description="write a tiny random Qwen2 checkpoint for offline smoke tests")
    parser.add_argument("out", help="empty output directory")
    args = parser.parse_args(argv)
    try:
        result = write_tiny_model(args.out)
    except (OSError, ValueError) as e:
        print(f"autowsp tiny-model: error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
