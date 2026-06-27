# Convolutional multi-encoder forward surrogate (`conv_enc/`)

Multi-encoder, fully-convolutional **forward surrogate** for the DIII-D QH-mode
MARS-F database: a circular-conv boundary encoder + conv profile/drive encoders +
a scalar MLP fuse into a shared latent, which feeds convolutional / U-Net decoder
heads. This is the **conv_enc** of the two forward-model architectures developed in
MARS-AI; the fully-connected counterpart lives in [`../MLP`](../MLP).

The shipped checkpoint [`best.pt`](best.pt) is the **unified** model: a single,
toroidal-mode-number-free network that predicts the full low-`n` spectrum of both
unstable eigenmodes — **2 roots × 3 modes (`n=1,2,3`) = 6 output slots** — from one
equilibrium input, with a **separate head branch per root**
(`UnifiedPerRootHeadSurrogate`).

---

## Files

| file | purpose |
|------|---------|
| [`model.py`](model.py) | model code: encoders, `UNetWallDecoder`, `MARSFSurrogate`, and `UnifiedPerRootHeadSurrogate` (deployed unified model) |
| [`evaluate.py`](evaluate.py) | self-contained evaluation script (torch + numpy + scipy only) |
| [`default_config.json`](default_config.json) | default training configuration + scenario variants |
| [`common_split_8020.csv`](common_split_8020.csv) | the leak-free 80/20 group split used for train/val/test |
| [`best.pt`](best.pt) | **best checkpoint** (portable: state-dict + bundled normalisation stats) |

---

## Architecture

```
 bound   (B,2,50)  ─► CircularConv1D encoder (32,64,128) ─┐
 prof_in (B,3,50)  ─► Conv1D encoder        (32,64,128) ─┤
 drive   (B,2,50)  ─► Conv1D encoder        (32,64,128) ─┤ concat ─► fuse MLP ─► latent z (1024)
 scalars (B,3)     ─► MLP encoder           (128,128)   ─┘
                                                                       │
                  ┌──────────────── per root (Root1, Root2) ───────────┤
                  ▼                       ▼                            ▼
            scalar head              X1 head                    UNetWallDecoder
        z→256→128→3·n             z→256→128→100·n          (circular U-Net + Fourier PE,
        (γ, ω, log_X1n / mode)    (X1 structure / mode)      channels 96) → 2·n × 50  (Bn,Bp)
```

- Both the **boundary encoder** and the **wall decoder** use **circular padding**,
  so inputs `(R,Z)` and outputs `(Bn,Bp)` are continuous functions of poloidal angle.
- The toroidal mode number `n` is **not** an input — it is an output index (the
  `n`-leak is removed by construction).
- A **separate head branch per root** lets Root1 and Root2 (the two unstable
  eigenmodes of the same eigenproblem, on different target scales) fully specialise.
- **Parameters:** ~7.26 M.

`MARSFSurrogate` is the single-mode base model; `UnifiedPerRootHeadSurrogate` (the
deployed model) reuses its encoder and replaces the heads with per-root branches.

---

## Configuration parameters under different scenarios

See [`default_config.json`](default_config.json) for the full machine-readable
spec. Summary:

| scenario | model | input | notes |
|----------|-------|-------|-------|
| **unified per-root-head (default, shipped)** | `UnifiedPerRootHeadSurrogate` | n-free | both roots × 3 modes; best conv accuracy |
| multi-mode shared head | `MultiModeSurrogate` | n-free | one shared 6-slot head (~4.5 M params) |
| single-mode Root1 | `MARSFSurrogate` | + n one-hot (scalar_dim 6) | one model per root |
| `+ γ-relative` | unified | n-free | sharper in-distribution small-γ; separate checkpoint |
| `+ γ-monotone` | unified | n-free | stability-boundary map; separate checkpoint (not stackable with γ-relative) |

**Default training recipe** (produced `best.pt`): Adam, `lr 2e-3`, weight-decay
`1e-4`, batch 64, 400 epochs, dropout 0.1, EMA decay 0.99, 20-epoch LR warm-up,
`ReduceLROnPlateau(0.5, patience 10)`, latent dim 1024, masked MSE over present
slots with per-root target normalisation, on the leak-free common 80/20 group split.

```bash
# reproduce the shipped checkpoint (from the MARS-AI repo root, dataset present)
PYTHONPATH=. python3 scripts/train_unified.py --per-root-heads \
    --group-split-csv runs/common_split_8020.csv --out runs/cs_unified_prh
```

> **Use `lr=1e-3` for data-limited / Root2-only training** — the conv encoder can
> diverge at `lr=2e-3` on small group sets (~9 batches/epoch). The physics add-ons
> (`--gamma-rel-loss`, `--gamma-mono`) are **training-time** terms → each is a
> *separate checkpoint*, not an inference switch, and cannot be stacked.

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
| Root1 | 554 | 0.9959 | 1.67e-3 | 0.9364 | 0.9816 | 0.9673 | 0.9963 |
| Root2 | 361 | 0.9025 | 1.41e-3 | 0.9541 | 0.9193 | 0.8240 | 0.9237 |

The convolutional design reaches MLP-level accuracy and is marginally strongest on
the spatial wall fields (Bn/Bp) on Root1; its distinct value over the MLP is
structural (spatial inductive bias, one-pass spectrum) rather than raw scalar
accuracy. See [`../MLP`](../MLP) for the smaller fully-connected counterpart.

---

## Checkpoint provenance

`best.pt` was converted from the training run `runs/cs_unified_prh/best.pt` into a
portable form: the raw `state_dict` plus the fitted input/target normalisation
statistics stored as plain NumPy arrays (no project-package dependency required to
load it). Reconstruct with `UnifiedPerRootHeadSurrogate(SurrogateConfig(**cfg))`
using the bundled `cfg`.
