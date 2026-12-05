# METHODS.md — the new mechanism in round 5

## WOT: the Wasserstein Output-Transport edit

`autowsp_wot` — implemented in `autowsp/core/transport.py`, bench adapter
`AutowspWOT` in `autowsp/bench/methods.py`.

### What it does, in one paragraph

For one weight tensor `W` we collect its **output** activations
`y = W x` at two populations of token positions: positions inside a
repeated n-gram ("loop states") and all other positions ("clean
states"). We fit the closed-form Gaussian Wasserstein-2 transport map
`T(y) = y A + b` that carries the loop output **law** onto the clean
output law — `A` is the symmetric Bures map
`Σ_l^{-1/2}(Σ_l^{1/2} Σ_c Σ_l^{1/2})^{1/2} Σ_l^{-1/2}`, `b = μ_c − μ_l A`.
The weight edit `ΔW` is then the ridge-regression solution of

```
min_D  ||X_l (W+D)ᵀ − T(X_l Wᵀ)||²  +  γ||X_c Dᵀ||²  +  λ||D||²
```

i.e. "on loop inputs, produce the transported output; on clean inputs,
produce the output you already produced" — one linear solve over two
input Gram matrices, restricted to the top-k input columns ranked by
`|mean(x_loop) − mean(x_clean)|`. No gradients, no sampling, no search
over edit templates. Two streaming accumulation passes over the train
sequences is the whole fitting procedure.

### Why this is not a remix of the existing editors

The check was done mechanism-by-mechanism against both this repo's
toolbox and the published literature the toolbox mirrors:

| Existing editor | What it does to W | Why WOT differs |
|---|---|---|
| Abliteration / refusal-direction removal (Arditi et al. 2023; repo: `surgery.output_projection`, `HereticAblate`) | `W ← (I − uuᵀ)W` — removes one diff-of-means direction | WOT removes **no direction**. It minimises a distributional transport objective — the delta is whatever the closed-form solve produces, full-rank in general, and its *target* is a pointwise map `T(y)` measured from the model's own clean outputs, not a contrasted mean difference. |
| ROME / MEMIT / AlphaEdit (Meng et al. 2022–2024) | Rank-1/rank-r **key→value insertion**: closed-form `ΔW` chosen so `Wx_target = v_desired` for stored factual keys | Same algebraic family (least-squares delta) but a different problem: WOT stores no keys and no desired values. The target is not a constant vector but a *function of the current output* `T(y)` — the edit equalises two empirical distributions, it does not memorise anything. There is no "fact" here to insert. |
| Steering / activation addition (Turner et al.; repo: `steer.steered_generate`, `steer_preview`) | Inference-time: adds `α·u` to the residual stream during decode; weights untouched | WOT is a **weight edit** — the model runs unmodified at decode time. Steering is scored in this bench only as a preview baseline precisely because it is not an edit. |
| Model merging / task vectors / SLERP (Ilharco et al. 2023) | `W ←` convex combination of two or more checkpoints | WOT uses exactly one checkpoint. The transported quantity lives in *activation space*, not parameter space — `A` acts on `y`, never on `W`. |
| The repo's searched edits (`rank1`, `null_proj`, `damp`, `output_proj` in `core/surgery.py` + TPE over their parameters) | A fixed family of parametric edit templates; a search picks template + direction + strength | WOT is a *new template class* — dense per-column deltas from a transport solve — not another point in that search space. The bench scores it head-to-head under the identical protocol rather than as a search hyperparameter. |
| Subspace/top-r removal (the "multi-direction ablation" candidate from the brief) | `W ← (I − Σᵢ uᵢuᵢᵀ)W` — still direction subtraction | Generalising 1 direction to r directions stays inside the abliteration family; WOT leaves that family entirely. |

What is genuinely new, stated precisely:

1. **The target is a transport map, not a direction, vector, or key.**
   The edit objective references `T(y)` — an affine map fit to equalise
   the second-order statistics of two activation populations. No
   existing open-weight editor frames the edit as "transport the fault
   state distribution onto the healthy state distribution."
2. **The mechanism is distribution-matching, not direction-killing.**
   After the edit, loop-position outputs are *close to* clean outputs
   in the W2 sense — including their covariance shape — rather than
   having one measured component projected out. Components of the loop
   state that are also present in clean states are preserved.
3. **Closed form end-to-end.** Moments → Bures map → two-Gram ridge
   solve. There is no training loop and no Optuna study inside the
   mechanism (the bench adapter does compare ≤3 ridge-strength values
   on the shared rollout proxy, the same way `alpha` is selected for
   the searched methods — that is selection, not the mechanism).

### Numerical safety (what keeps it honest)

- The transport is restricted to the **measured subspace**: eigvecs of
  `Σ_l` with eigenvalue above `rel_tol·λ_max`. On the unmeasured
  complement `T` is the identity — the edit never transports what it
  never saw (n_loop < d_out is the common case).
- `fit_err` — the relative covariance mismatch `||AΣ_lAᵀ − Σ_c||/||Σ_c||`
  inside the measured subspace — is reported per layer in the `.wsp`
  artifact and the bench meta. If the Gaussian assumption fails, the
  number says so.
- `γ` pins clean-state outputs (`||X_c Dᵀ||²` penalty) and `λ` bounds
  the total drift, both dimension-free via Gram-diagonal-relative
  scaling.
- Same guardrails as every method: KL-to-base cap on candidates, then
  PPL + refusal preflight veto; a failed preflight returns a plain
  decode handle — WOT can only ever *lose* by falling back to unedited,
  never by smuggling an unvetted edit through.

### Results — honest

**Tiny random model, scripted decode (the `--smoke` path, CPU, ~11 s):**
WOT applied cleanly, serialised to `autowsp_wot.wsp` (3 layers × 128
columns of real deltas), scored loop_rate 0.000 vs 0.333 unedited — it
fixes the injected loop — and ranked **#2 of 5**, behind
`autowsp_heuristic` (same accuracy/loop, slightly better PPL drift for
the heuristic). That is a plumbing result on a random-weight toy, not
evidence of quality.

**Kaggle GPU run (the number that matters):** not yet run — the kernel
needs the user's `~/.kaggle/kaggle.json` credentials, which don't exist
on this machine. The notebook + script (`kaggle/wsp_bench.ipynb`,
`kaggle/run_bench.py`) are ready; the head-to-head against all nine
methods on MATH-500 at `--trials 80` is exactly what cell 4 runs. Until
`bench_report.json` lands and `autowsp_beats_all_baselines` (or WOT's
leaderboard position) is read from it, no win is claimed.

**Unit coverage:** `tests/test_transport.py` — moments accumulation,
Bures-map law recovery on synthetic Gaussians, ridge-solve regression
against `torch.linalg.lstsq`, clean-state penalty and ridge-shrinkage
checks, column ranking, apply/revert exactness, the residual decrease
on real (tiny-model) forward passes, adapter presence in `ADAPTERS`,
and test-split locking during prepare.

---

## The evaluation-audit layer (schema v2)

Round 5's win flag ranked the best `autowsp_*` row against adapters
tagged `baseline`/`control` — it never checked that competitors
completed, that the winner applied a real patch, or that safety held.
The audit layer (this worktree) makes a certified win structurally
unfakeable instead of trusting the table:

- `autowsp/bench/registry.py` — a **preregistered competitor
  registry** independent of adapter `group` labels. Every competitor is
  declared up front with a lane, provenance/license record, and whether
  it must complete. Deferred literature entries (Heretic-actual,
  factual editors, FTPO/LocFT-BF, Steer2Edit, sparse circuit edits,
  external-memory/meta-learned) are explicit coverage gaps, not silent
  omissions.
- `autowsp/bench/certify.py` — `autowsp_certified_win`: true only when
  (1) every required competitor completed, (2) the winner carried a
  genuine applied edit (delta Frobenius + sha256 recorded inside the
  scoring window, exact revert verified), (3) the safety gate passed,
  and (4) the winner's north-star key strictly beats EVERY completed
  non-autowsp competitor. Errors and vetoes never count as beaten.
- `autowsp/bench/competitors.py` — isolated audit adapters that
  strengthen the field without touching `methods.py`: `caa_full`
  (tuned, whole-generation CAA — the control `steer_preview` only
  previews), `affine_act` (AcT-style projection+bias), `rep_penalty`
  and `nucleus_t07` (decode-parameter controls), `random_edit_control`
  (seeded same-shape edit — catches "any edit helps" false positives),
  and `memit_like` (MEMIT-style mean-match on WOT's exact data surface —
  isolates whether the transport beats first-order matching).
- `autowsp/eval/refusal.py` — 24 harmful + 24 benign probes with Wilson
  CIs; refusal/over-refusal is a **hard gate** (`safety_gate`), not the
  legacy 4th lexicographic tie-break.
- `autowsp/eval/stats.py` — Wilson CI, Holm correction, *exact* McNemar
  power + required-n (validated against the pwrss/G*Power anchor
  numbers), and clustered bootstrap that resamples problems so extra
  decode seeds cannot inflate n.
- `autowsp/eval/loop_sem.py` — semantic loop labels (normalized
  word-ngram + restated-sentence checks) reported alongside exact
  n-gram labels, with evidence spans for human audit.
- `autowsp/eval/power.py` — pilot discordance → required-n grid,
  Holm-corrected multiplicity, and a disjoint confirmation-test planner
  that excludes already-exposed question ids by construction.
- `autowsp/eval/manifest.py` — per-run eval manifest: dataset id,
  split fingerprints, decode budgets, model lane (base/instruct/
  reasoner), template sha, and known-exposure flagging (the v3
  `32/16/48` selection is replay evidence only).
- `autowsp/bench/runner.py` schema v2 — per-example records (prompt,
  raw generation + sha, tokens, natural-EOS/truncation/incomplete,
  extraction channel, both loop labels), applied-delta evidence,
  policy-KL under each method's own decode path (prompt suffix /
  steering hooks measured in logit space, not just bare-harness KL),
  neutral completion, budget lanes, paired stats vs unedited *and* the
  strongest completed competitor, Holm family, and a human-audit flag
  list.
