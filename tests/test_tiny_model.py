"""Offline tiny-model fixture used by the quickstart smoke path."""

import json

from autowsp.tiny_model import main, write_tiny_model


def test_write_tiny_model_loads_offline(tmp_path):
    out = tmp_path / "tiny"
    result = write_tiny_model(out)

    assert result["schema"] == "autowsp-tiny-model/v1"
    assert result["parameters"] < 200_000
    assert result["vocab_size"] <= 320
    assert (out / "model.safetensors").is_file()
    assert json.loads((out / "autowsp_tiny_model.json").read_text())["seed"] == 0
    assert (out / "config.json").is_file()
    assert (out / "tokenizer.json").is_file()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(out)
    tokenizer = AutoTokenizer.from_pretrained(out)
    assert model.config.vocab_size == len(tokenizer)
    encoded = tokenizer("Solve: 17 + 25", return_tensors="pt")
    assert encoded["input_ids"].shape[0] == 1
    logits = model(**encoded).logits
    assert logits.shape[-1] == len(tokenizer)


def test_tiny_model_refuses_nonempty_output(tmp_path, capsys):
    out = tmp_path / "tiny"
    out.mkdir()
    (out / "existing").write_text("x")
    assert main([str(out)]) == 2
    assert "not empty" in capsys.readouterr().err
