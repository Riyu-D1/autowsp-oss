"""Runtime-owned black-box search over closed-form edits (Optuna TPE).

The search — not the supervisor — owns the hard parts of the edit: which
direction source, which layers (as depth fractions), how many columns, and
how strong. Each trial applies a candidate edit, scores it with cheap
proxies (short-rollout loop rate and KL to base on neutral prompts), then
reverts the weights exactly. Only the top Pareto candidates get the full
eval. Studies persist to SQLite under ``runs/``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import torch

from . import diagnostics as dg
from . import surgery
from .harness import TENSOR_INPUT_KIND
from .surgery import null_projector_from_cov  # noqa: F401  (re-exported for callers)

STRATEGIES = ("rank1", "null_proj", "damp", "output_proj")
DIRECTION_SOURCES = ("diff_of_means", "pca")
TENSORS = tuple(TENSOR_INPUT_KIND)

#: Default search space. ``space_override`` from the supervisor (or a test)
#: merges over this: categorical keys take a list of allowed values,
#: numeric keys take a (lo, hi) range.
DEFAULT_SPACE = {
    "direction_source": list(DIRECTION_SOURCES),
    "tensor": list(TENSORS),
    "layer_center": (0.0, 1.0),
    "layer_width": (0.05, 0.4),
    "k": (16, 256),
    "alpha": (0.5, 1.5),
    "strategy": list(STRATEGIES),
    "null_protect": [False, True],
}


@dataclass
class CandidateEdit:
    """A concrete, applicable edit resolved from search params."""

    params: dict
    tensor: str
    layers: list[int]
    columns: dict[int, list[int]]
    reports: list[dict] = field(default_factory=list)


def layers_for(params: dict, num_layers: int) -> list[int]:
    """Depth-fraction centre/width -> contiguous layer range."""
    center = params["layer_center"] * (num_layers - 1)
    half = max(1.0, params["layer_width"] * num_layers / 2)
    lo = max(0, int(round(center - half)))
    hi = min(num_layers - 1, int(round(center + half)))
    return list(range(lo, hi + 1))


def columns_for(
    harness, directions: dict, tensor: str, layer: int, strategy: str, k: int
) -> list[int]:
    """Top-``k`` columns of ``tensor`` at ``layer`` for ``strategy``.

    Correlational ranking |u_outᵀ W[:, j]| * mean positive activation —
    shared by ``resolve`` and the causal layer-remap in ``EditSearch``.
    """
    kind_in = TENSOR_INPUT_KIND[tensor]
    u_out = directions["u"].get("residual", {}).get(layer)
    v_in = directions["u"].get(kind_in, {}).get(layer)
    if u_out is None or (strategy in ("rank1", "null_proj") and v_in is None):
        return []
    W = harness.layer_weight(layer, tensor)
    mean_pos = directions["mean_pos"].get(kind_in, {}).get(layer)
    return [j for j, _ in dg.rank_columns(W, u_out, mean_pos, k=k)]


def resolve(params: dict, directions: dict, harness) -> CandidateEdit:
    """Turn search params + found directions into a concrete edit.

    Columns are ranked per layer by |u_out^T W[:, j]| * mean positive
    activation, where u_out is the residual-stream fault direction.
    """
    tensor = params["tensor"]
    layers, columns = [], {}
    for l in layers_for(params, harness.num_layers):
        cols = columns_for(
            harness, directions, tensor, l, params["strategy"], int(params["k"])
        )
        if cols:
            layers.append(l)
            columns[l] = cols
    return CandidateEdit(params=params, tensor=tensor, layers=layers, columns=columns)


def strategy_delta(
    W: torch.Tensor,
    strategy: str,
    cols: list[int],
    alpha: float,
    v_in: torch.Tensor | None = None,
    u_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense weight delta for a strategy — identical math to surgery.py.

    Column strategies produce deltas nonzero only in those columns, so a
    candidate can also be stored as (columns, deltas) for apply/revert.
    The algebra runs in ``surgery.math_dtype(W)`` (fp32 floor, fp64
    preserved) and the returned delta is cast to ``W.dtype`` — exactly
    what ``W += delta`` will store — so the reported delta norm is the
    effective one.
    """
    idx = torch.as_tensor(cols, dtype=torch.long, device=W.device)
    dt = surgery.math_dtype(W)
    delta = torch.zeros_like(W, dtype=dt)
    if strategy == "output_proj":
        if u_out is None:
            raise ValueError("output_proj requires u_out")
        u = surgery.align_operand(W, u_out, dt)
        u = u / (u.norm() + 1e-12)
        delta[:, idx] = -alpha * torch.outer(u, u @ W[:, idx].to(dt))
        return delta.to(W.dtype)
    if strategy == "damp":
        delta[:, idx] = (alpha - 1.0) * W[:, idx].to(dt)
        return delta.to(W.dtype)
    if strategy in ("rank1", "null_proj"):
        if v_in is None:
            raise ValueError(f"{strategy} requires v_in")
        v = surgery.align_operand(W, v_in, dt)
        masked = torch.zeros_like(v)
        masked[idx] = v[idx]
        v_hat = masked / (masked.norm() + 1e-12)
        a = 1.0 if strategy == "null_proj" else alpha
        return (-a * torch.outer(W.to(dt) @ v_hat, v_hat)).to(W.dtype)
    raise ValueError(f"unknown strategy {strategy!r}")


class RevertError(RuntimeError):
    """A weight could not be restored — the model may be left corrupted.

    Raised after a best-effort restore: every ``(weight, original)`` pair
    that still failed to copy back is listed in ``failures``. Callers must
    treat the model as suspect (the bench marks downstream methods
    contaminated) rather than silently scoring dirty weights.
    """

    def __init__(self, failures: list[tuple[int, Exception]]):
        self.failures = failures
        detail = "; ".join(f"pair {i}: {type(e).__name__}: {e}" for i, e in failures)
        super().__init__(f"revert failed for {len(failures)} weight(s): {detail}")


def _rollback(applied: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Best-effort restore of an ``apply_*`` list, in reverse order."""
    with torch.no_grad():
        for i in range(len(applied) - 1, -1, -1):
            W, orig = applied[i]
            W.copy_(orig)


def revert(applied: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Restore every edited weight exactly, newest first (fails closed).

    Reverse order matters when stacked groups touched the same weight —
    only restoring the latest edit's original last reproduces the base
    tensor. A pair that cannot be restored does not stop the others; any
    failure is reported as :class:`RevertError` after all are attempted.
    """
    failures = []
    with torch.no_grad():
        for i in range(len(applied) - 1, -1, -1):
            W, orig = applied[i]
            try:
                W.copy_(orig)
            except Exception as e:  # keep restoring the rest, then fail closed
                failures.append((i, e))
    if failures:
        raise RevertError(failures)


def apply_candidate(
    harness, cand: CandidateEdit, directions: dict, k0_fn=None
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Apply the edit in place; return ``(weight, original)`` pairs to revert.

    With ``params["null_protect"]``, the delta is right-projected onto the
    near-null space of the tensor's input covariance (AlphaEdit-style):
    ``k0_fn(tensor, layer)`` supplies the projector P (or None to skip).

    Transactional: an exception mid-apply restores every layer already
    written before propagating, so a failed candidate never leaves the
    model partially edited.
    """
    kind_in = TENSOR_INPUT_KIND[cand.tensor]
    strategy = cand.params["strategy"]
    alpha = cand.params["alpha"]
    applied = []
    try:
        for l in cand.layers:
            W = harness.layer_weight(l, cand.tensor)
            orig = W.detach().to("cpu", copy=True)
            delta = strategy_delta(
                W, strategy, cand.columns[l], alpha,
                v_in=directions["u"][kind_in].get(l),
                u_out=directions["u"]["residual"].get(l),
            )
            if cand.params.get("null_protect") and k0_fn is not None:
                P = k0_fn(cand.tensor, l)
                if P is not None:
                    delta = delta @ surgery.align_operand(delta, P)
            with torch.no_grad():
                W += delta
            cand.reports.append(
                {"layer": l, "strategy": strategy, "columns": len(cand.columns[l])}
            )
            applied.append((W, orig))
    except Exception:
        _rollback(applied)
        raise
    return applied


# -- N2 (experimental): per-column alpha tuning --------------------------------

#: Strategies whose delta decomposes per column — required for N2.
COLUMN_ALPHA_STRATEGIES = ("output_proj", "damp")


def column_alphas_delta(
    W: torch.Tensor,
    strategy: str,
    cols: list[int],
    alphas: torch.Tensor,
    u_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-column-alpha variant of strategy_delta (N2 experiment).

    ``alphas[j]`` scales column ``cols[j]``'s delta independently.
    """
    if strategy not in COLUMN_ALPHA_STRATEGIES:
        raise ValueError(
            f"per-column alpha requires one of {COLUMN_ALPHA_STRATEGIES}, "
            f"got {strategy!r}"
        )
    idx = torch.as_tensor(cols, dtype=torch.long, device=W.device)
    dt = surgery.math_dtype(W)
    a = surgery.align_operand(W, alphas, dt)
    delta = torch.zeros_like(W, dtype=dt)
    if strategy == "output_proj":
        if u_out is None:
            raise ValueError("output_proj requires u_out")
        u = surgery.align_operand(W, u_out, dt)
        u = u / (u.norm() + 1e-12)
        delta[:, idx] = -u[:, None] * (a * (u @ W[:, idx].to(dt)))[None, :]
    else:  # damp
        delta[:, idx] = (a[None, :] - 1.0) * W[:, idx].to(dt)
    return delta.to(W.dtype)


def apply_column_alphas(
    harness, cand: CandidateEdit, directions: dict, alphas: dict[int, torch.Tensor],
    k0_fn=None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """apply_candidate with a per-column alpha vector ``{layer: [K]}``."""
    applied = []
    try:
        for l in cand.layers:
            W = harness.layer_weight(l, cand.tensor)
            orig = W.detach().to("cpu", copy=True)
            delta = column_alphas_delta(
                W, cand.params["strategy"], cand.columns[l], alphas[l],
                u_out=directions["u"]["residual"].get(l),
            )
            if cand.params.get("null_protect") and k0_fn is not None:
                P = k0_fn(cand.tensor, l)
                if P is not None:
                    delta = delta @ surgery.align_operand(delta, P)
            with torch.no_grad():
                W += delta
            applied.append((W, orig))
    except Exception:
        _rollback(applied)
        raise
    return applied


def spsa_minimize(
    f,
    x0: torch.Tensor,
    n_evals: int,
    *,
    a: float = 0.5,
    c: float = 0.1,
    clip: tuple[float, float] = (0.0, 3.0),
    seed: int = 0,
) -> dict:
    """Pure-Python SPSA: ~n_evals/2 iterations, 2 objective calls each.

    Standard gains a_k = a/(k+1+A)^0.602, c_k = c/(k+1)^0.101 with
    A = 10% of the iteration count. Returns the best *evaluated* point
    (more robust than the last iterate on a noisy objective).
    """
    gen = torch.Generator().manual_seed(seed)
    x = x0.float().clone().clamp(*clip)
    A = max(1, n_evals // 10)
    best_x, best_y = x.clone(), float("inf")
    evals, history = 0, []
    while evals + 2 <= n_evals:
        k = evals // 2
        ak = a / (k + 1 + A) ** 0.602
        ck = c / (k + 1) ** 0.101
        delta = torch.randint(
            0, 2, x.shape, generator=gen, device="cpu"
        ).to(x.device).float() * 2 - 1
        xp = (x + ck * delta).clamp(*clip)
        xm = (x - ck * delta).clamp(*clip)
        yp, ym = f(xp), f(xm)
        evals += 2
        g = (yp - ym) / (2 * ck) * delta  # element / ±1 == element * ±1
        x = (x - ak * g).clamp(*clip)
        y_better, x_better = (yp, xp) if yp < ym else (ym, xm)
        if y_better < best_y:
            best_y, best_x = y_better, x_better
        history.append(best_y)
    return {"x": best_x, "best": best_y, "evals": evals, "history": history}


class EditSearch:
    """Multi-objective Optuna search: minimise (proxy loop rate, KL)."""

    def __init__(
        self,
        harness,
        *,
        prompts: list[str],
        neutral_texts: list[str],
        base_logits: list[torch.Tensor],
        directions_fn,
        baseline_loop_rate: float,
        k0_fn=None,
        rollout_tokens: int = 128,
        ngram: int = 8,
        storage_dir: str = "runs",
        study_name: str | None = None,
        seed: int = 0,
        n_startup_trials: int = 10,
        space: dict | None = None,
        score_fn=None,
        objective_key: str = "loop_rate",
        layer_allow: dict | None = None,
    ):
        """``directions_fn(method)`` returns find_direction results for a
        direction source; called lazily so only the sources trials sample
        get computed. ``base_logits``/``baseline_loop_rate`` are measured on
        the unedited model once.

        ``score_fn(harness) -> dict`` replaces the default short-rollout
        proxy (e.g. a synthetic-verifier scorer); the first objective is
        ``score[objective_key]``. ``layer_allow`` maps ``tensor -> [layers]``
        from causal localisation: a hard constraint that remaps the sampled
        layer band onto the allowed layers instead of rejecting the trial.
        """
        import optuna

        self.harness = harness
        self.prompts = prompts
        self.neutral_texts = neutral_texts
        self.base_logits = base_logits
        self.directions_fn = directions_fn
        self.k0_fn = k0_fn
        self.baseline_loop_rate = baseline_loop_rate
        self.rollout_tokens = rollout_tokens
        self.ngram = ngram
        self.proxy_correlation: dict = {}

        os.makedirs(storage_dir, exist_ok=True)
        name = study_name or f"autowsp_{time.strftime('%Y%m%d_%H%M%S')}"
        self.db_path = os.path.join(storage_dir, f"{name}.db")
        sampler = optuna.samplers.TPESampler(
            multivariate=True, seed=seed, n_startup_trials=n_startup_trials
        )
        self.study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=sampler,
            storage=f"sqlite:///{self.db_path}",
            study_name=name,
            load_if_exists=True,
        )
        self._directions_cache: dict[str, dict] = {}
        self.space = dict(DEFAULT_SPACE)
        if space:
            self.set_space_override(space)
        self.score_fn = score_fn
        self.objective_key = objective_key
        self.layer_allow = {
            t: set(ls) for t, ls in (layer_allow or {}).items()
        }

    def _score(self) -> dict:
        if self.score_fn is not None:
            return self.score_fn(self.harness)
        return dg.rollout_loop_rate(
            self.harness, self.prompts,
            max_new_tokens=self.rollout_tokens, ngram=self.ngram,
        )

    # -- search space ---------------------------------------------------

    def set_space_override(self, override: dict) -> None:
        """Narrow/override space keys, e.g. {"alpha": [0.8, 1.2]}."""
        for k, v in override.items():
            if k not in self.space:
                raise ValueError(f"unknown space key {k!r}")
            self.space[k] = v

    def enqueue(self, params: dict) -> None:
        """Warm-start: enqueue fixed params (e.g. from a recipe)."""
        full = {
            "direction_source": self.space["direction_source"][0],
            "tensor": self.space["tensor"][0],
            "layer_center": sum(self.space["layer_center"]) / 2,
            "layer_width": sum(self.space["layer_width"]) / 2,
            "k": self.space["k"][0],
            "alpha": 1.0,
            "strategy": self.space["strategy"][0],
            "null_protect": False,
            **params,
        }
        self.study.enqueue_trial(full)

    def suggest_params(self, trial) -> dict:
        sp = self.space
        return {
            "direction_source": trial.suggest_categorical(
                "direction_source", list(sp["direction_source"])
            ),
            "tensor": trial.suggest_categorical("tensor", list(sp["tensor"])),
            "layer_center": trial.suggest_float("layer_center", *sp["layer_center"]),
            "layer_width": trial.suggest_float("layer_width", *sp["layer_width"]),
            "k": trial.suggest_int("k", *sp["k"], log=True),
            "alpha": trial.suggest_float("alpha", *sp["alpha"]),
            "strategy": trial.suggest_categorical("strategy", list(sp["strategy"])),
            "null_protect": trial.suggest_categorical(
                "null_protect", list(sp["null_protect"])
            ),
        }

    def _directions(self, source: str) -> dict:
        if source not in self._directions_cache:
            self._directions_cache[source] = self.directions_fn(source)
        return self._directions_cache[source]

    # -- trials -----------------------------------------------------------

    def _remap_causal(self, params: dict, cand: CandidateEdit, dirs: dict) -> None:
        """Hard causal constraint: snap the sampled band onto allowed layers."""
        allow = self.layer_allow.get(params["tensor"])
        if allow is None:
            return
        sel = [l for l in cand.layers if l in allow]
        if not sel:
            center = params["layer_center"] * (self.harness.num_layers - 1)
            near = min(allow, key=lambda l: abs(l - center))
            cols = columns_for(
                self.harness, dirs, cand.tensor, near,
                params["strategy"], int(params["k"]),
            )
            sel, cand.columns = ([near], {near: cols}) if cols else ([], {})
        else:
            cand.columns = {l: cand.columns[l] for l in sel}
        cand.layers = sel

    def _objective(self, trial) -> tuple[float, float]:
        params = self.suggest_params(trial)
        dirs = self._directions(params["direction_source"])
        cand = resolve(params, dirs, self.harness)
        self._remap_causal(params, cand, dirs)
        if not cand.layers:
            # no editable layers -> the unedited model: zero disruption,
            # no improvement (a legitimately dominated point).
            return self.baseline_loop_rate, 0.0
        applied = apply_candidate(self.harness, cand, dirs, self.k0_fn)
        try:
            score = self._score()
            obj = float(score.get(self.objective_key, self.baseline_loop_rate))
            kl = dg.kl_to_base(self.harness, self.neutral_texts, self.base_logits)
        finally:
            revert(applied)
        trial.set_user_attr("layers", cand.layers)
        trial.set_user_attr("n_columns", sum(len(c) for c in cand.columns.values()))
        for k, v in score.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                trial.set_user_attr(f"proxy_{k}", v)
        return obj, kl

    def run(self, n_trials: int) -> "EditSearch":
        # ``catch`` keeps a single failing trial (e.g. a malformed sampled
        # space point) from killing the whole study; transactional apply
        # means the model is already clean before optuna records the FAIL.
        self.study.optimize(
            self._objective, n_trials=n_trials, catch=(Exception,)
        )
        return self

    @property
    def n_failed_trials(self) -> int:
        """Trials that raised (optuna FAIL state) — surfaced in reports."""
        return sum(t.state.name == "FAIL" for t in self.study.trials)

    # -- pareto / full eval -------------------------------------------------

    def pareto(self, top: int = 10) -> list[dict]:
        """Pareto-front trials, deduplicated by params, best loop rate first."""
        seen, rows = set(), []
        trials = sorted(
            self.study.best_trials, key=lambda t: (t.values[0], t.values[1])
        )
        for t in trials:
            key = tuple(sorted(t.params.items()))
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "trial": t.number,
                    "loop_rate": round(t.values[0], 4),
                    "kl": round(t.values[1], 5),
                    "params": t.params,
                }
            )
            if len(rows) >= top:
                break
        return rows

    def full_eval(self, rows: list[dict], eval_fn) -> list[dict]:
        """Apply each candidate, run ``eval_fn()`` (e.g. val-split eval), revert.

        Also logs the Spearman correlation between the proxy objective and
        the full eval — the honesty check on the cheap proxy.
        """
        proxy_loop, proxy_kl, full_loop, full_acc = [], [], [], []
        for r in rows:
            cand = resolve(
                r["params"], self._directions(r["params"]["direction_source"]),
                self.harness,
            )
            applied = apply_candidate(
                self.harness, cand, self._directions(r["params"]["direction_source"]),
                self.k0_fn,
            )
            try:
                r["full"] = eval_fn()
            finally:
                revert(applied)
            r["layers"] = cand.layers
            proxy_loop.append(r["loop_rate"])
            proxy_kl.append(r["kl"])
            full_loop.append(r["full"].get("loop_rate"))
            full_acc.append(r["full"].get("accuracy"))
        self.proxy_correlation = {
            "spearman_proxy_vs_full_loop": dg_spearman(proxy_loop, full_loop),
            "spearman_proxy_vs_full_acc": dg_spearman(proxy_loop, full_acc),
            "n": len(rows),
        }
        return rows

    @staticmethod
    def heuristic_pick(rows: list[dict], baseline_loop_rate: float) -> int | None:
        """Index of the min-KL candidate that improves on the baseline.

        The no-LLM policy: any candidate whose full-eval loop rate beats the
        baseline qualifies; among those, take the least disruptive.
        """
        best, best_kl = None, float("inf")
        for i, r in enumerate(rows):
            full = r.get("full") or {}
            improves = (
                full.get("loop_rate") is not None
                and full["loop_rate"] < baseline_loop_rate
            )
            if improves and r["kl"] < best_kl:
                best, best_kl = i, r["kl"]
        return best


def dg_spearman(x, y) -> float:
    from ..eval.stats import spearman

    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 2:
        return float("nan")
    xs, ys = zip(*pairs)
    return round(spearman(list(xs), list(ys)), 4)
