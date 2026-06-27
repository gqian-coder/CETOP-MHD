# MLP Shared-Encoder forward surrogate (`MLP/`)

Fully-connected **"Shared Encoder" MLP** forward surrogate for the DIII-D QH-mode
MARS-F database (Madireddy et al., *Model D*). This is the **MLP** of the two
forward-model architectures developed in MARS-AI; the convolutional counterpart
lives in [`../conv_enc`](../conv_enc).

The shipped checkpoint [`best.pt`](best.pt) is the **unified** model: a single,
toroidal-mode-number-free network that predicts the full low-`n` spectrum of both
unstable eigenmodes — **2 roots × 3 modes (`n=1,2,3`) = 6 output slots** — from one
equilibrium input.

---

## Files

| file | purpose |
|------|---------|
| [`model.py`](model.py) | model code: `SharedEncoderMLP` (single-mode Model D) and `SharedEncoderMLPUnified` (deployed unified model) |
| [`evaluate.py`](evaluate.py) | self-contained evaluation script (torch + numpy + scipy only) |
| [`default_config.json`](default_config.json) | default training configuration + scenario variants |
| [`common_split_8020.csv`](common_split_8020.csv) | the leak-free 80/20 group split used for train/val/test |
| [`best.pt`](best.pt) | **best checkpoint** (portable: state-dict + bundled normalisation stats) |

---

## Architecture

```
flat input  x  (353-d, "n-free": no toroidal-mode-number input)
  = bound(2×50=100) + prof_in(3×50=150) + drive(2×50=100) + eq-scalars(3)
        │
        ▼
  Shared encoder  [512, 512, 256, 256]
  (each layer: Linear → LayerNorm → ReLU → Dropout(0.1))
        │  256-d latent z   (one z per equilibrium — shared by both roots)
        │
        ├──── Root1 head branch ────┐        ├──── Root2 head branch ────┐
        │  scalar 256→64 →9         │        │  scalar 256→64 →9         │
        │  Bn     256→64 →150       │        │  Bn     256→64 →150       │
        │  Bp     256→64 →150       │        │  Bp     256→64 →150       │
        │  X1     256→128→300       │        │  X1     256→128→300       │
        └──────────┬────────────────┘        └──────────┬────────────────┘
                   │  reshape to 3 modes                 │  reshape to 3 modes
                   └──────────────┬──────────────────────┘
                                  ▼
            concatenate → 6 output slots  (2 roots × 3 modes)
            slot = (root−1)·3 + (n−1),   root ∈ {1,2},  n ∈ {1,2,3}
            γ, ω, log_X1n : (6,)     X1 : (6,100)     Bn, Bp : (6,50)
```

**Why "n-free" — `n` is an output index, not an input.** For a fixed equilibrium
`(shot, ke, km, kr)` the MARS-F cases for toroidal mode numbers `n = 1, 2, 3` have
**byte-identical inputs** (same boundary, profiles, drive, scalars) — only the
eigen-*outputs* differ. So `n` is not an independent physical input. Feeding it as a
one-hot (the original 356-d Model D) just stores each equilibrium three times and
lets the `n=1` copy leak into training while the `n=2` copy tests. The unified model
therefore **drops `n` from the input** (353-d instead of 356-d — hence *n-free*) and
instead predicts the **whole `n=1,2,3` spectrum at the output** in one pass. This
removes the `n`-duplication leak by construction and yields the most-unstable mode
(`argmax_n γ`) directly.

**How both roots come out at once — two parallel head branches.** Root1 and Root2
are the **two distinct unstable eigenmodes** (two roots of the same dispersion
relation) of the *same* equilibrium, so they share the *same* input and the *same*
encoder latent `z`. The unified model has **two parallel sets of heads off `z` — one
branch per root** (`root_scalar[0/1]`, `root_bn`, `root_bp`, `root_x1`, an
`nn.ModuleList` of length `n_roots=2`). Each branch emits that root's full 3-mode
spectrum (scalar head → `3 modes × 3` values; Bn/Bp → `3 × 50`; X1 → `3 × 100`). The
two branches are concatenated into **6 `(root, n)` slots**, so a single forward pass
returns *both* roots × *all three* modes. During training a per-slot **presence mask**
zeroes the loss for any `(root, n)` absent for a given equilibrium (≈22% of groups
are incomplete), and each root uses its **own target normalisation** (Root1 and Root2
γ live on different scales).

- **Input** is the structured equilibrium: plasma boundary `(R,Z)`, the three
  equilibrium profiles (`pprime`, `ffprime`, `ne`), the two drive profiles
  (`log10|resistivity|`, `rot`), and three equilibrium scalars
  (`QPSI95`, `BETAN`, `ASPECT`). No toroidal mode number.
- **Outputs** per `(root, n)` slot: growth rate `γ`, frequency `ω`, X1 normalisation
  factor `log_X1n`, the X1 radial mode structure (100 pts), and the wall fields
  `Bn`, `Bp` (50 poloidal pts each).
- **Parameters:** ~0.93 M (≈ 5–8× smaller than the conv model at matched accuracy).

`SharedEncoderMLP` is the original single-root, single-mode Model D (explicit `n`
one-hot, 356-d input, one model per root). `SharedEncoderMLPUnified` (the deployed
model) is the n-free, two-root-branch network above: one network serving both roots
and the full spectrum.

---

## Configuration parameters under different scenarios

See [`default_config.json`](default_config.json) for the full machine-readable
spec. Summary:

| scenario | model | input | notes |
|----------|-------|-------|-------|
| **unified (default, shipped)** | `SharedEncoderMLPUnified` | 353-d, n-free | both roots × 3 modes; best single deployable |
| single-mode Root1 (paper Model D) | `SharedEncoderMLP` | 356-d (+ n one-hot) | one model per root |
| `+ γ-relative` | unified | 353-d | sharper in-distribution small-γ; separate checkpoint |
| `+ γ-monotone` | unified | 353-d | stability-boundary map; separate checkpoint (not stackable with γ-relative) |

**Default training recipe** (produced `best.pt`): Adam, `lr 2e-3`, weight-decay
`1e-4`, batch 64, 400 epochs, dropout 0.1, EMA decay 0.99, 20-epoch LR warm-up,
`ReduceLROnPlateau(0.5, patience 10)`, masked MSE over present slots with per-root
target normalisation, on the leak-free common 80/20 group split.

```bash
# reproduce the shipped checkpoint (from the MARS-AI repo root, dataset present)
PYTHONPATH=. python3 scripts/train_unified.py --mlp --per-root-heads \
    --group-split-csv runs/common_split_8020.csv --out runs/uni_mlp_orig
```

> The physics add-ons (`--gamma-rel-loss`, `--gamma-mono`) are **training-time**
> terms → each is a *separate checkpoint*, not an inference switch, and the two
> cannot be stacked (they pull γ in opposite directions). Use the baseline /
> `+γ-relative` model for in-distribution point predictions and the `+γ-monotone`
> model for boundary maps.

---

## Evaluation

`evaluate.py` is self-contained (only `torch`, `numpy`, `scipy`) — it loads
`best.pt`, rebuilds the model from `model.py`, and reproduces the per-root metrics.
It needs the QHDB dataset on disk (`<data-root>/Root1/*.mat`, `<data-root>/Root2/*.mat`).

```bash
python evaluate.py --data-root /path/to/dataset            # test split (default)
python evaluate.py --data-root /path/to/dataset --split val --device cuda:0
python evaluate.py --data-root /path/to/dataset --json metrics.json
```

### Results — test split (common 80/20, `best.pt`)

| root | count | γ R² | γ MAE | ω R² | X1 R² | Bn R² | Bp R² |
|------|------:|-----:|------:|-----:|------:|------:|------:|
| Root1 | 554 | 0.9949 | 1.75e-3 | 0.9248 | 0.9833 | 0.9288 | 0.9941 |
| Root2 | 361 | 0.9292 | 1.20e-3 | 0.9383 | 0.9216 | 0.7772 | 0.8954 |

The unified MLP matches the conv model on every target of both roots at ~1/8 the
parameters, and is more robust than the conv single-mode model on the data-limited
Root2. See [`../conv_enc`](../conv_enc) for the convolutional counterpart and a
head-to-head comparison.

---

## Checkpoint provenance

`best.pt` was converted from the training run `runs/uni_mlp_orig/best.pt` into a
portable form: the raw `state_dict` plus the fitted input/target normalisation
statistics stored as plain NumPy arrays (no project-package dependency required to
load it). Reconstruct with `SharedEncoderMLPUnified(**cfg)` using the bundled `cfg`.
