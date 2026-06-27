# Analysis, plotting & stability scripts (`analysis/`)

Evaluation-result plots and stability experiments from `paper_draft.pdf`, computed
directly from the deployed surrogate weights in [`../MLP`](../MLP) and
[`../conv_enc`](../conv_enc). Every script works for **either** model via
`--model {mlp,conv}`.

Self-contained: depends only on `torch`, `numpy`, `scipy`, `matplotlib`. The shared
helpers (MARS-F `.mat` loader, input pipeline, checkpoint/model loader, dataset
grouping) live in [`common.py`](common.py). The QHDB dataset must be on disk:

```
<data-root>/Root1/QHDB_*.mat
<data-root>/Root2/QHDB_*.mat
```

Pass it with `--data-root` (auto-detected if a `dataset/` folder sits next to the
repo). Figures are written to `analysis/figures/` by default.

---

## Scripts ↔ paper figures / experiments

| script | paper | what it produces |
|--------|-------|------------------|
| [`plot_parity.py`](plot_parity.py) | **Fig. 2** (§7.4) | true-vs-predicted parity for growth rate γτ_A and frequency ωτ_A, train + test, coloured by toroidal mode `n` |
| [`plot_mode_structure.py`](plot_mode_structure.py) | **Fig. 3** (§7.4) | spatial mode-structure overlay: predicted vs MARS-F for X1, Bn, Bp on random held-out test cases |
| [`plot_sweep.py`](plot_sweep.py) | **Fig. 4** (§7.6) | 1D parameter sweeps of γ and ω vs resistivity (1×→100× Spitzer) and vs rotation (0×→1.25×), MARS-F grid overlaid |
| [`stability_classification.py`](stability_classification.py) | **Table EXP5** (§7.5) | Spitzer (ke=1) stability classification: confusion matrix, accuracy, stable-recall, ROC-AUC |
| [`plot_boundary_map.py`](plot_boundary_map.py) | **Fig. 5** (§7.6) | 2D marginal-stability maps: log10 γ over (resistivity, rotation) with the γ=1e-6 contour and present/absent MARS-F grid |

All five use the unified per-(root × n) prediction, so a single forward pass yields
the full `n = 1,2,3` spectrum for the requested root.

---

## Usage

```bash
# growth-rate / frequency accuracy parity (Fig. 2)
python plot_parity.py --model mlp  --root Root1 --data-root /path/to/dataset

# mode structure X1, Bn, Bp (Fig. 3)
python plot_mode_structure.py --model conv --root Root1 --n-cases 3 --data-root /path/to/dataset

# 1D parameter sweeps (Fig. 4); auto-picks a benchmark family, or pin --shot/--km
python plot_sweep.py --model mlp --root Root1 --shot 163519.01750 --km 1 --data-root /path/to/dataset

# stability classification at Spitzer (Table EXP5)
python stability_classification.py --model mlp --root Root1 --data-root /path/to/dataset --json exp5_mlp.json

# 2D marginal-stability boundary maps (Fig. 5)
python plot_boundary_map.py --model mlp --root Root1 --n-panels 6 --data-root /path/to/dataset
```

Common flags: `--model {mlp,conv}`, `--root {Root1,Root2}`, `--device {cpu,cuda:0}`,
`--data-root`, `--out`. Use `--device cuda:0` to speed up the 2D maps (a 40×40 grid
is 1600 forward passes per panel).

### The boundary deployable (γ-monotone)

`plot_boundary_map.py` and `stability_classification.py` use the shipped baseline
checkpoint by default. Per §7.5 the **γ-monotone** training variant is the intended
*boundary* deployable (higher accuracy / stable-recall); if you train it, point the
scripts at it with `--checkpoint /path/to/gamma_monotone_best.pt`.

---

## Representative output (deployed checkpoints, Root1 test split)

- **Parity (Fig. 2):** γ R² ≈ 0.998 train / 0.995 test; ω R² ≈ 0.99 train / 0.92 test
  (test ω scatter concentrated in the small, sign-changing n=1 frequencies).
- **Stability (Table EXP5), MLP Root1:** accuracy ≈ 0.78, ROC-AUC ≈ 0.92,
  stable-recall ≈ 0.41 (data-loss-only checkpoint; the γ-monotone variant raises
  accuracy/recall as reported in §7.5).

Numbers are produced from the single shipped checkpoints; the paper's tables report
4-split means, so individual values differ slightly but are consistent.
