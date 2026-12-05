"""Recipe library tests: load, match, warm-start enqueue, learned append."""

import os

import pytest

from autowsp import recipes as rcp
from autowsp.core.search import DEFAULT_SPACE


def test_load_bundled_recipes():
    recipes = rcp.load_recipes()
    names = {r.name for r in recipes}
    assert "qwen35_thinking_loop.yaml" in names
    assert "generic_thinking_loop.yaml" in names
    assert "generic_short_reasoning.yaml" in names
    for r in recipes:
        assert set(r.params) <= set(rcp.PARAM_KEYS)


def test_match_family_and_failure():
    recipes = rcp.load_recipes()
    matched = rcp.match_recipes("Qwen/Qwen3.5-0.8B", "loop", recipes)
    assert matched[0].model_family == "qwen3.5"  # specific before "*"
    matched = rcp.match_recipes("meta/Llama-3-8B", "loop", recipes)
    assert matched and all(r.model_family == "*" for r in matched)
    assert rcp.match_recipes("Qwen/Qwen3.5-0.8B", "refusal", recipes) == []


def test_recipe_params_within_space():
    for r in rcp.load_recipes():
        p = r.params
        assert p["tensor"] in DEFAULT_SPACE["tensor"]
        assert p["strategy"] in DEFAULT_SPACE["strategy"]
        assert p["direction_source"] in DEFAULT_SPACE["direction_source"]
        assert DEFAULT_SPACE["k"][0] <= p["k"] <= DEFAULT_SPACE["k"][1]
        assert DEFAULT_SPACE["alpha"][0] <= p["alpha"] <= DEFAULT_SPACE["alpha"][1]
        lo, hi = DEFAULT_SPACE["layer_center"]
        assert lo <= p["layer_center"] <= hi
        lo, hi = DEFAULT_SPACE["layer_width"]
        assert lo <= p["layer_width"] <= hi


def test_append_recipe_roundtrip(tmp_path):
    path = rcp.append_recipe(
        {
            "model_family": "qwen2.5",
            "failure_types": ["loop"],
            "tensor": "mlp.down_proj",
            "strategy": "output_proj",
            "k": 32,
            "alpha": 0.8,
        },
        directory=str(tmp_path),
    )
    assert os.path.exists(path)
    loaded = rcp.load_recipes(extra_dirs=[str(tmp_path)])
    learned = [r for r in loaded if r.name == path.split("/")[-1]]
    assert learned and learned[0].params["k"] == 32


def test_few_shot_block():
    block = rcp.few_shot_block(rcp.load_recipes(), n=2)
    assert len(block) == 2 and "params" in block[0] and "for" in block[0]
