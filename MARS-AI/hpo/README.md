# Hyperparameter & architecture search with DeepHyper (`hpo/`)

Automated **Bayesian hyperparameter optimization + light neural-architecture search**
for the unified MLP forward surrogate (`SharedEncoderMLPUnified`, see [`../MLP`](../MLP)),
using [DeepHyper](https://deephyper.readthedocs.io/) Centralized Bayesian Optimization
(CBO). This directory holds the **pipeline scripts, the search results, the searched best
architecture, and the plots**.

The headline result: the automated search found a **better** configuration than the
hand-tuned recipe — a non-monotone `[512, 1024, 512]` MLP — and it **matches or beats the
hand-tuned baseline on all 10 (root × target) test cells**, 4-split mean, on the untouched
test set (**+0.005 mean R²**).

---

## Contents

| path | what |
|------|------|
| [`hpo_mlp_deephyper.py`](hpo_mlp_deephyper.py) | the search pipeline — 3 architecture-search modes (`--phase presets/option1/option2/all`), shared Tier-1 optimization HPs, multi-fidelity early-discarding |
| [`retrain_4split.py`](retrain_4split.py) | Phase 6 — retrain the winner + baseline at the full 400-ep + EMA recipe across the 4 splits, evaluate on test |
| [`plot_hpo_trajectory.py`](plot_hpo_trajectory.py) | **self-contained** — search-trajectory plots from `results/*.csv` |
| [`plot_hpo_v2.py`](plot_hpo_v2.py) | **self-contained** — scaled-budget (50/150-eval) trajectory vs the 20-eval demo |
| [`plot_phase6.py`](plot_phase6.py) | **self-contained** — winner-vs-baseline test comparison from `results/phase6_aggregate.json` |
| [`capacity_doppler_5layer.py`](capacity_doppler_5layer.py) | **latest-recipe capacity study** (edge-Doppler + relative-γ) — uniform `[w]×4`, 0.15→4 M, 4-split |
| [`plot_capacity_curve.py`](plot_capacity_curve.py) | **self-contained** — capacity curve from `results/capacity/aggregate.json` |
| [`hpo_joint_1M.py`](hpo_joint_1M.py) | **joint architecture + training-HP search at a fixed ~1 M budget** (latest recipe) |
| `results/best_config.json` | **the searched best architecture + parameters** (headline deliverable) |
| `results/capacity/` | latest-recipe capacity sweep (per-width × per-split + `aggregate.json`) |
| `results/joint_1M/` | 1 M joint search — `results.csv` (40 evals), `topk.json`, `confirmed.json` (4-split test) |
| `results/{presets,option1,option2}_{summary.json,results.csv}` | per-phase best + full per-evaluation log |
| `results/hpo_all_summary.json` | consolidated 3-phase summary |
| `results/phase6_aggregate.json`, `results/phase6_per_split/` | Phase-6 test metrics (4-split mean±std + per-split) |
| `plots/` | the generated figures (below) |

---

## The three architecture-search modes

All three share the Tier-1 optimization HPs (`lr, weight_decay, dropout, batch, warmup_epochs`)
and differ only in how the architecture is parameterized:

- **`presets`** — categorical over 5 hand-designed shapes (paper Model A–E).
- **`option1`** — parametric **depth × first-width × shrink** (`n_layers`, `width0`,
  `width_decay`) → monotone pyramids.
- **`option2`** — independent **per-layer widths** with ConfigSpace conditions
  (`width_k` active iff `n_layers ≥ k`) → arbitrary topologies (true NAS).

Search setup: DeepHyper CBO, **20 evaluations/phase**, multi-fidelity
`SuccessiveHalvingStopper` (early-discard by the epoch-wise val curve), 150-epoch search
budget, objective = **mean validation R²** over the 10 cells {γ, ω, X1, Bn, Bp} × {Root1,
Root2}, evaluating **raw (non-EMA) weights** during search. The test split is never touched.

### Search results (best per phase, 150-epoch search budget, val R²)

| Phase | Best val R² | Architecture | Params | key HPs |
|---|---|---|---|---|
| presets | 0.9642 | `[1024,512,256,256]` (E) | 1.37 M | lr 5.5e-4, wd 1.7e-4, drop 0.0 |
| option1 | 0.9569 | `[256,128]` | 0.32 M | n_layers 2, width0 256, decay 0.5 |
| **option2** | **0.9649** | **`[512,1024,512]`** | 1.68 M | n_layers 3, lr 3.5e-3, drop 0.05 |

Each successive level of freedom helps: presets recover a strong large model; Option 1
*decouples depth/width* and surfaces a compact `[256,128]` at ~4× fewer params; Option 2's
per-layer freedom finds a **non-monotone `[512,1024,512]`** topology that beats both — a shape
neither presets nor the monotone-shrink Option 1 can express.

![HPO search trajectory](plots/hpo_trajectory.png)

*Best-so-far validation accuracy vs search iteration; ★ marks each phase's best. CBO finds
strong configs within the first few evaluations.*

---

## Searched best architecture (the deliverable)

See [`results/best_config.json`](results/best_config.json). Overall winner (Option 2):

```json
{ "hidden": [512, 1024, 512], "lr": 3.49e-3, "weight_decay": 4.6e-6,
  "dropout": 0.05, "batch": 23, "warmup_epochs": 36,
  "full_recipe": { "epochs": 400, "ema_decay": 0.99, "optimizer": "Adam",
                   "lr_schedule": "ReduceLROnPlateau(0.5, patience 10)" } }
```

Notably every phase winner landed on **low dropout (0–0.05)** and **weight decay ≈ 1e-4 → 0**,
consistent with the project finding that stronger weight decay over-regularizes this model.

---

## Scaled-budget search (presets + option1)

The 20-eval runs above are a *demonstration* budget. To check sufficiency (see
`HPO_DeepHyper_Plan.md §12`), `presets` and `option1` were re-run at larger budgets with
**enlarged initial design** (`n_initial_points`) and a **widened `weight_decay` range**
(`1e-6 → 1e-8`), in parallel one-per-GPU. Same 150-epoch search budget / objective.

| Phase | budget | 20-eval best | **scaled-budget best** | Δ | architecture (20-eval → scaled) | params |
|---|---|---|---|---|---|---|
| presets | 50 evals | 0.9642 | 0.9691 | +0.0049 | E `[1024,512,256,256]` → E (same) | 1.37 M |
| option1 | 150 evals | 0.9569 | 0.9679 | +0.0110 | `[256,128]` → **`[1024,1024]`** (changed) | 2.19 M |
| **option2** | 400 evals | 0.9649 | **0.9731** | +0.0082 | `[512,1024,512]` → **`[128,1024,512,1024,512]`** | 2.20 M |

- **presets**: same best *architecture* (already resolved at 20 evals) but better *training
  HPs* (lr 5.5e-4→7.6e-4, batch 66→31, warm-up 5→13) → +0.005.
- **option1**: the best *architecture* **changed** (`[256,128]` → `[1024,1024]`) and the
  winner was **found past eval 50** — i.e. 20 evals was genuinely too few for the 32-arch space.
- **option2** (full per-layer NAS): the 400-eval budget found a deep non-monotone
  `[128,1024,512,1024,512]` at **0.9731**, the best of all modes — far beyond what 20 evals
  reached (`weight_decay` settled near the widened 1e-8 edge, confirming the range repair).

**Top-k → 4-split test confirmation.** The 3 mode winners + baseline retrained 400ep+EMA on
the 4 splits, ranked on the untouched **test** set (mean R² over 10 cells): option1_v2
`[1024,1024]` **0.9367** ≈ option2_v2 0.9365 > presets_v2 0.9351 > baseline 0.9320. option2
won on *val* but ties option1 on *test* → **final deployable: option1_v2 `[1024,1024]`**
(simplest top performer, +0.005 over baseline). See `plots/confirmation.png`,
`results/phase6_v2_aggregate.json`.

Scaled-budget bests + params are in `results/best_config.json` (`scaled_budget_search`);
per-eval logs in `results/{presets,option1}_v2_results.csv`. Plot:
`python plot_hpo_v2.py` → `plots/hpo_v2_trajectory.png`.

![Scaled-budget HPO trajectory](plots/hpo_v2_trajectory.png)

> *(option2 at the planned ~300–500-eval budget is a separate, longer run.)*

---

## Phase 6 — confirmation on the untouched test set (4-split)

The final deployable from the scaled-budget search, **option1_v2 `[1024,1024]`**, and the
hand-tuned baseline `[512,512,256,256]` (the deployed `uni_mlp_orig` design) were each
**retrained from scratch** at the full recipe (400 ep, EMA 0.99) on **all 4 group splits** and
evaluated on each split's **held-out test** set. Per-target R² is the 4-split mean ± std:

| Target | HPO winner `[1024,1024]` | hand-tuned baseline `[512,512,256,256]` | Δ |
|---|---|---|---|
| Root1 γ | 0.995 ± 0.002 | 0.993 ± 0.005 | +0.003 |
| Root1 ω | 0.949 ± 0.017 | 0.946 ± 0.016 | +0.004 |
| Root1 X1 | 0.986 ± 0.003 | 0.982 ± 0.004 | +0.004 |
| Root1 Bn | 0.981 ± 0.008 | 0.975 ± 0.019 | +0.006 |
| Root1 Bp | 0.994 ± 0.001 | 0.993 ± 0.002 | +0.001 |
| Root2 γ | 0.913 ± 0.029 | 0.909 ± 0.027 | +0.005 |
| Root2 ω | 0.938 ± 0.021 | 0.923 ± 0.023 | +0.016 |
| Root2 X1 | 0.935 ± 0.009 | 0.928 ± 0.010 | +0.008 |
| Root2 Bn | 0.779 ± 0.074 | 0.779 ± 0.070 | +0.000 |
| Root2 Bp | 0.896 ± 0.046 | 0.895 ± 0.038 | +0.001 |
| **mean over 10 cells** | **0.9367** | 0.9320 | **+0.0047** |

The winner is ≥ baseline on every cell, with the only clear win being Root2 ω (+0.016);
everything else is within ±1σ. Full table: `results/phase6_v2_aggregate.json`.

**Does HPO actually improve accuracy?** Modestly. The gain is **+0.005 mean R²** (0.9320 →
0.9367) — small and mostly within split noise, but **consistent** (baseline is lowest on all
4 splits, and all three searched winners tie ~0.936 > baseline). The reason it isn't larger:
the hand-tuned recipe was already near the accuracy ceiling set by **data limitation on
Root2** (Bn/Bp can't be pushed past ~0.78/0.90 no matter the config). So HPO's value here is
to **confirm and slightly beat** the manual recipe and **automate** the architecture choice —
not a breakthrough. The bigger HPO gains were *robustness/efficiency*: a wide `[1024,1024]`
that ties an 8× hand-tuning effort, found automatically.

![Phase 6 winner vs baseline](plots/confirmation.png)

> "Hand-tuned baseline" = the **same architecture and hyperparameters as the deployed
> `uni_mlp_orig`** ([`../MLP`](../MLP)), retrained from scratch on each split with identical
> code so the only variable vs the winner is the searched config. The earlier 20-eval winner
> `[512,1024,512]` also reached 0.9367; the scaled-budget search confirms ~0.937 is the
> 4-split-test ceiling for this dataset.

---

## Fair-architecture check — per-architecture training-param search

The presets/option1/option2 searches tuned architecture **and** training HPs *jointly*, so the
three finalist architectures got **unequal** training-HP tuning (`[1024,1024]` received 73
training-HP trials, `[128,1024,512,1024,512]` only 17). To rule out that the ranking was an
artifact of under-tuning, each finalist architecture was given an **equal 50-eval training-HP
search** (architecture fixed, `hpo_mlp_deephyper.py --phase fixed --fixed-hidden …`), and each
architecture's own best config was run through the 4-split test.

| architecture | joint-search test | **fixed-arch test (own optimal HP)** | Δ |
|---|---|---|---|
| option1 `[1024,1024]` | 0.9367 | **0.9381** | +0.0014 |
| option2 `[128,1024,512,1024,512]` | 0.9365 | **0.9379** | +0.0014 |
| presets `[1024,512,256,256]` | 0.9351 | 0.9353 | +0.0002 |
| baseline `[512,512,256,256]` | 0.9320 | 0.9320 | — |

Dedicated tuning **did** help the under-searched nets (option2 +0.0014), but the **ranking is
unchanged**: `[1024,1024]` (0.9381) and the deep option2 net (0.9379) remain a statistical tie
(Δ 0.0002), both > presets > baseline. So the conclusion holds *at each architecture's own
optimal training parameters* — `[1024,1024]` stays the pragmatic pick. Artifacts:
`results/fixarch/`, `results/phase6_fix/`, `results/phase6_fix_aggregate.json`.

![Per-architecture HP search: joint vs fixed](plots/fixarch_vs_joint.png)

---

## Iso-encoder & capacity study — shape vs capacity (§13)

Even at each architecture's own optimal HPs, the finalist test R² tracked **total parameter
count** almost monotonically (2.19 M→0.9381, 1.37 M→0.9353, 0.93 M→0.9320), and comparing
shapes at equal *total* params is biased (a small `h_last` shrinks the heads and hands the
encoder more capacity). The clean test fixes **`h_last = 512`** (identical heads) and matches
the **encoder weight count** (~1.75 M), then gives each shape its own HP search + 4-split test:

| shape (h_last=512) | test R² (4-split) |
|---|---|
| 5-layer expand–contract `[128,1024,512,1024,512]` | 0.9379 ± 0.0108 |
| 3-layer narrowing `[1344,672,512]` | 0.9364 ± 0.0103 |
| 2-layer uniform `[2048,512]` | 0.9356 ± 0.0111 |

**Spread 0.0023 ≪ per-shape std ~0.011 → a statistical tie: architecture *shape* does not
matter at equal encoder capacity.** The **capacity curve** shows why: accuracy saturates at the
Root2 data-limit ceiling, and all finalists fall on that same curve — the option1≈option2>presets
ranking was a pure **capacity** effect (presets sat below the knee). Artifacts:
`results/iso_encoder/`, `results/iso_encoder_aggregate.json`; scripts `iso_shape_pipeline.sh`,
`plot_iso.py`.

![Iso-encoder 3-shape comparison](plots/iso_encoder_shapes.png)

### Capacity curve — refreshed with the latest recipe (edge-Doppler + relative-γ)

The capacity study was re-run under the **current headline recipe** (ε-floored relative-γ loss
+ edge-Doppler ω, linear per-root γ, `log_X1n` removed from the head), fixed depth
**`n_layers=4`**, **uniform width `[w]×4`** (last-layer width scales with capacity), 8 points
0.15→4.1 M, identical HPs across widths, 4-split test. `capacity_doppler_5layer.py` →
`results/capacity/`; plot via `plot_capacity_curve.py`.

| `[w]×4` | params | **test R² (4-split, 10 cells)** |
|---|---|---|
| 32 | 0.15 M | 0.9208 ± 0.0088 |
| 96 | 0.24 M | 0.9308 ± 0.0113 |
| 224 | 0.49 M | 0.9311 ± 0.0110 |
| **384** | **0.95 M** | **0.9386 ± 0.0119** |
| 512 | 1.42 M | 0.9372 ± 0.0127 |
| 640 | 1.99 M | 0.9377 ± 0.0107 |
| 832 | 3.03 M | 0.9371 ± 0.0098 |
| 992 | 4.07 M | 0.9376 ± 0.0098 |

Accuracy rises to ~0.95 M then **plateaus flat through 4 M** (all ≥0.95 M within ±1σ); the knee
is **≈1 M** (earlier than the original plain-MSE curve's ~2.2 M — the relative-γ + edge-Doppler
recipe reaches the data ceiling with less capacity). Ceiling = Root2 data limit (Root2 γ ~0.92,
X1 ~0.94 saturate at the same knee), not architecture. The σ (~0.01) exceeds the plateau's
point-to-point spread, so the honest statement is *"saturates by ~1 M."*

![Capacity curve](plots/capacity_curve.png)

---

## Joint architecture + training-parameter search at a fixed ~1 M budget

Since the capacity knee is ~1 M, a **joint** DeepHyper CBO search (40 evals, multi-fidelity)
optimizes **architecture *and* training HPs together**, with every candidate **auto-scaled to
~1 M params** (latest recipe). Search space: depth `n_layers ∈ {2..5}` × width-`shape ∈
{uniform, narrowing, widening, diamond, hourglass}` (24 shapes/depths, all ~1 M) × `lr, weight_decay,
dropout, batch, warmup`. Objective = mean **val** R² over the 10 cells; top-3 by val retrained at
the full recipe (400 ep + EMA) and ranked on the untouched **test**. `hpo_joint_1M.py` →
`results/joint_1M/`.

| rank (by test) | shape | architecture | params | val R² | **4-split test R²** |
|---|---|---|---|---|---|
| **1** | diamond | `[360, 720, 360]` (L3) | 1.00 M | 0.9646 | **0.9385 ± 0.0097** |
| 2 | hourglass | `[480, 320, 320, 480]` (L4) | 1.01 M | 0.9716 | 0.9384 ± 0.0118 |
| 3 | widening | `[240, 400, 664]` (L3) | 0.99 M | 0.9675 | 0.9362 ± 0.0121 |

**Winner `[360,720,360]` (diamond, L3, 1.0 M)** — `lr 1.58e-3, wd 1.21e-4, dropout 0, batch 32,
warm-up 19`. Findings: (1) **shape is irrelevant at fixed 1 M — the top-3 tie** (spread 0.002 ≪
±0.01 σ); (2) **top-val ≠ top-test** (hourglass won val, diamond won test → confirms the top-k →
held-out-test rule); (3) **~1 M is enough** — this 1 M optimum (0.9385) matches the 2–4 M models
(`[1024,1024]` 2.2 M → 0.9367; 5-layer 2.2 M → 0.9379) at ~half the size.

![Joint 1M search: trajectory + top-3 tie](plots/joint_1M_search.png)

---

## Stratified 1 M search — converged model, 300 evals, shape + depth + HPs

Re-ran the joint search on the **converged model** and the **Root2-stratified splits** at a fixed
~1 M budget, over the full shape space and 300 evals (`hpo_stratified_1M.py`). Search:
`n_layers ∈ {2..5}` × `shape ∈ {uniform, narrowing, widening, diamond, hourglass}` (width
auto-scaled to ~1 M) × training HPs × physics-loss weights (γ-rel w, ε). Objective = mean **val**
R² over the **4 Root2-stratified splits** (4 models/candidate in lockstep so Successive-Halving
prunes on the 4-fold mean); multi-fidelity, both GPUs (thread evaluator). Top-5 retrained
400 ep + EMA and ranked on the 4 stratified **test** sets.

**Winner — widening `[144,240,400,664]` (L4, 0.99 M): test R² 0.9518 ± 0.0025** (val 0.9748);
lr 3.7e-4, wd 1.9e-5, dropout 0, batch 45, warmup 0, γ-rel w 3.26 / ε 0.029. Per-cell test:
R1 γ/ω/X1/Bn/Bp = 0.998/0.984/0.992/0.990/0.995; R2 = 0.958/0.945/0.962/**0.797**/0.897.

| shape | evals | best val | median val |
|---|---|---|---|
| **widening** | 191 | **0.9748** | 0.9567 |
| hourglass | 46 | 0.9729 | 0.9146 |
| narrowing | 29 | 0.9715 | 0.9087 |
| diamond | 22 | 0.9566 | 0.8945 |
| uniform | 13 | 0.9542 | 0.9116 |

**Best config per shape, confirmed on the 4 stratified test splits** (a fair per-shape
comparison — each shape's best-val config retrained 400 ep + EMA;
`results/hpo_strat1M/bestshape_confirmed.json`):

| shape | arch | val R² | **test R²** |
|---|---|---|---|
| **widening** | `[144,240,400,664]` (L4) | 0.9748 | **0.9518 ± 0.0025** |
| narrowing | `[736,440]` (L2) | 0.9715 | 0.9511 ± 0.0021 |
| hourglass | `[560,280,560]` (L3) | 0.9729 | 0.9510 ± 0.0024 |
| uniform | `[368]×5` | 0.9542 | 0.9501 ± 0.0036 |

**Findings.** (1) On **validation** the search strongly prefers `widening` (191/301 evals; its
best val 0.975 is highest). (2) But on the untouched **test the four shapes are a statistical
tie** — spread 0.9501→0.9518 (0.0017) with ±0.002–0.004 error bars that overlap. The validation
preference is largely selection optimism (widening received 191 evals vs uniform's 13 →
winner's-curse over more draws) plus a larger val→test gap for widening. **Shape-invariance
still holds on held-out test at ~1 M.** (3) Root2 Bn = 0.797 (widening) is the highest recorded
but within noise of the 0.782 baseline — data-limited, not a fix. _Artifacts:_
`results/hpo_strat1M/{results.csv, topk.json, confirmed.json, bestshape_confirmed.json}`.

![Stratified 1M search: (a) val vs eval by shape, (b) best-per-shape test tie](plots/hpo_strat1M_search.png)

---

## Running it

**Regenerate the plots (self-contained — only numpy/pandas/matplotlib):**

```bash
python plot_hpo_trajectory.py     # -> plots/hpo_trajectory.png, plots/hpo_summary.png
python plot_phase6.py             # -> plots/phase6_comparison.png
```

**Re-run the search / retrain (requires the MARS-AI *training* environment):**
`hpo_mlp_deephyper.py` and `retrain_4split.py` import the `marsai` package (dataset, masked
loss, `SharedEncoderMLPUnified`) and need the QHDB `.mat` dataset under `dataset/Root{1,2}/`
plus the split CSVs (`runs/common_split_8020.csv`, `runs/split_v{1,2,3}.csv`) and
`deephyper` (`pip install deephyper`, Python ≥3.10). From the training repo root:

```bash
# 3-phase architecture+HP search
PYTHONPATH=. python hpo/hpo_mlp_deephyper.py --phase all --max-evals 20 \
    --epochs 150 --eval-every 10 --min-steps 30 --method serial

# Phase 6 confirmation across the 4 splits (parallelize over 2 GPUs)
PYTHONPATH=. python hpo/retrain_4split.py --splits common_split_8020,split_v1 --device cuda:0
PYTHONPATH=. python hpo/retrain_4split.py --splits split_v2,split_v3      --device cuda:1
```
