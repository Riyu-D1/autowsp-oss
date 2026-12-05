"""Recipe library: declarative edit priors keyed by (model family, failure).

Shipped YAML files live in ``recipes/`` at the repo root; user and learned
recipes are also loaded from ``recipes/`` and ``runs/recipes/`` under the
working directory. Recipes warm-start the TPE search via ``enqueue_trial``
and serve as few-shot examples for the supervisor.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import yaml

_REPO_RECIPES = os.path.join(os.path.dirname(os.path.dirname(__file__)), "recipes")
_SEARCH_DIRS = (_REPO_RECIPES, "recipes", os.path.join("runs", "recipes"))

#: Recipe keys that map onto search-space params.
PARAM_KEYS = (
    "tensor",
    "strategy",
    "direction_source",
    "layer_center",
    "layer_width",
    "k",
    "alpha",
)


@dataclass
class Recipe:
    model_family: str
    failure_types: list[str]
    params: dict
    name: str = ""
    note: str = ""

    def matches(self, model_id: str, failure_type: str) -> bool:
        fam = self.model_family.lower()
        fam_ok = fam == "*" or fam in model_id.lower()
        return fam_ok and failure_type in self.failure_types


def load_recipes(extra_dirs: list[str] | None = None) -> list[Recipe]:
    """Load every recipe YAML from the package dir + user/learned dirs."""
    out = []
    for d in [*_SEARCH_DIRS, *(extra_dirs or [])]:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith((".yaml", ".yml")):
                continue
            with open(os.path.join(d, fn)) as f:
                raw = yaml.safe_load(f) or {}
            fts = raw.get("failure_types") or [raw.get("failure_type", "loop")]
            out.append(
                Recipe(
                    model_family=str(raw.get("model_family", "*")),
                    failure_types=list(fts),
                    params={k: raw[k] for k in PARAM_KEYS if k in raw},
                    name=fn,
                    note=str(raw.get("note", raw.get("source", ""))),
                )
            )
    return out


def match_recipes(
    model_id: str, failure_type: str, recipes: list[Recipe] | None = None
) -> list[Recipe]:
    """Recipes matching this model family and failure type, specific first."""
    recipes = load_recipes() if recipes is None else recipes
    matched = [r for r in recipes if r.matches(model_id, failure_type)]
    return sorted(matched, key=lambda r: r.model_family == "*")


def append_recipe(recipe: dict, directory: str = "recipes") -> str:
    """Persist a learned recipe (successful runs append). Returns the path."""
    os.makedirs(directory, exist_ok=True)
    name = recipe.get("name") or (
        f"learned_{recipe.get('model_family', 'model')}"
        f"_{recipe.get('failure_type', 'failure')}.yaml"
    )
    path = os.path.join(directory, name)
    with open(path, "w") as f:
        yaml.safe_dump(recipe, f, sort_keys=False)
    return path


def few_shot_block(recipes: list[Recipe], n: int = 3) -> list[dict]:
    """Compact recipe params for the supervisor report / few-shot prompt."""
    return [{"params": r.params, "for": r.model_family} for r in recipes[:n]]
