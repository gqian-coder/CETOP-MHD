# Loading & Predicting with the Production Dynamic-Head Checkpoints

This guide explains how to load the production MARS-AI surrogate checkpoints

```
prod_dynhead/production-dynHead_root2_strat_s{0,1,2,3}.pt   # 5-seed ensemble / fold
```

and use them to predict the ten MARS‑F eigenmode outputs from a plasma case.

## Where the files are (this repo)

Everything referenced below lives in **this `doppler/` folder**. Paths in the code
examples are written relative to it, so you can source the checkpoints and scripts
directly:

| Artifact | Location in this repo (relative to `doppler/`) |
|----------|------------------------------------------------|
| Ensemble checkpoints | [`prod_dynhead/production-dynHead_root2_strat_s{0-3}.pt`](prod_dynhead/) |
| Per-fold scorecards | [`prod_dynhead/root2_strat_s{0-3}.json`](prod_dynhead/) |
| Fold split CSVs | [`prod_dynhead/root2_strat_s{0-3}.csv`](prod_dynhead/) |
| Generating script | [`production_dynhead_ab.py`](production_dynhead_ab.py) |
| Model class | [`doppler_dynamic_ab.py`](doppler_dynamic_ab.py), [`doppler_5layer.py`](doppler_5layer.py) |
| Load-and-predict helper | [`predict_dynhead.py`](predict_dynhead.py) |
| `marsai` package + `dataset/` | **not vendored** — from the MARS-AI project (needed to run) |

> **Runtime note.** The scripts here preserve their original imports (`from marsai
> import ...`, `from scripts.doppler_5layer import ...`) and, as written, resolve
> `runs/prod_dynhead/…`, `runs/root2_stratified_splits/…`, and `dataset/…` from the
> **MARS-AI project root**. The checkpoints/scorecards/splits archived here under
> `prod_dynhead/` are byte-identical copies. So: to *run* inference, use the MARS-AI
> project tree (which has `marsai/`, `dataset/`, and these files under `runs/…`); to
> *locate/download* the model + weights, use the `prod_dynhead/` paths in this repo.
> Each code example marks the checkpoint/split path with its project-tree equivalent
> in a comment.

---

## 1. What these checkpoints are

Each `production-dynHead_root2_strat_s{k}.pt` is one of a **4-fold Root2‑stratified**
cross-validation ensemble. For every fold it stores a **5-seed ensemble** of the same
architecture.

* **Generating code:** [`production_dynhead_ab.py`](production_dynhead_ab.py)
* **Model class:** `DynamicDopplerUnifiedMLP` in [`doppler_dynamic_ab.py`](doppler_dynamic_ab.py),
  a subclass of `DopplerUnifiedMLP` ([`doppler_5layer.py`](doppler_5layer.py)),
  itself a subclass of `SharedEncoderMLPUnified` (`marsai/mlp_baseline.py`, external).
* **Architecture:** shared MLP encoder with **widening hidden layers `[144, 240, 400, 664]`**
  (each block = `Linear → LayerNorm → ReLU → Dropout(0.0)`), then per-root heads emitting
  `2 roots × 3 modes = 6` slots for each of gamma, omega, X1(100), Bn(50), Bp(50).
* **Dynamic Doppler head:** an extra branch `z → Linear(h,64) → ReLU → Linear(64,50) → softmax`
  produces **per-sample** rotation weights `w`, giving the Doppler shift
  `D = Σ_j w_j · Ω_j(ψ)` that reconstructs the lab-frame frequency
  `ω_lab = ω_plasma + n·D/σ_ω`.
* **Input dim:** `IN_DIM = 353` (n-free): bound `2×50`, prof_in `3×50`, drive `2×50`,
  eq scalars `EQ_DIM` (0 by default).
* **Params:** ~1.04 M per seed.

### Checkpoint file structure

```python
{
  "hidden":       (144, 240, 400, 664),
  "doppler":      "dynamic_head",
  "fold":         "root2_strat_s0",
  "state_dicts":  [sd0, sd1, sd2, sd3, sd4],   # list of 5 seed state_dicts
}
```

The **Doppler physics buffers are baked into each `state_dict`** — `rot_mean`, `rot_std`,
`omega_std_slots`, `n_slots`, `doppler_w`. So the forward pass runs entirely in
normalized space with no external tensors. You still need the dataset to (a) build the
model **inputs** from raw `.mat` cases and (b) map the model **outputs** back to physical
units — both use per-fold z-score stats that are refit from the fold's 80% train split.

---

## 2. Requirements

* Python 3.10+, `torch`, `numpy`, `pandas`, `scipy` (for `scipy.io.loadmat`).
* The `marsai` package (external) and this folder's scripts on `PYTHONPATH` — run from
  the MARS-AI working tree root with `PYTHONPATH=.`.
* The dataset (`dataset/Root1`, `dataset/Root2`) and the fold split CSVs
  ([`prod_dynhead/root2_strat_s{0-3}.csv`](prod_dynhead/); the scripts read them from
  `runs/root2_stratified_splits/` in the project tree) — needed to refit the
  normalization/denormalization statistics for a fold.

> **PyTorch ≥ 2.6:** `torch.load` defaults to `weights_only=True`. These checkpoints
> contain only tensors/strings, but pass `weights_only=False` (as the helpers do) to be safe.

---

## 3. Quick start — the helper

The simplest path is [`predict_dynhead.py`](predict_dynhead.py), which rebuilds the
model, restores the weights, refits the fold stats, and returns physical-unit predictions.

```bash
# Run from the MARS-AI project root. Reproduces prod_dynhead/root2_strat_s0.json.
# The helper ([predict_dynhead.py](predict_dynhead.py)) loads the ensemble from
# runs/prod_dynhead/production-dynHead_<fold>.pt — the same weights archived here at
# prod_dynhead/production-dynHead_<fold>.pt (copy them there, or run from the project tree).
PYTHONPATH=. python scripts/predict_dynhead.py --fold root2_strat_s0 --device cpu
```

Programmatic use:

```python
from scripts.predict_dynhead import load_ensemble, predict_fold
from scripts.production_dynhead_ab import metrics

# 5 seed models + the fold bundle D (datasets D["tr"], D["te"] and denorm stats)
models, D = load_ensemble("root2_strat_s0", device="cpu")

# {cell: (ground_truth_phys, prediction_phys)} for R{1,2}_{gamma,omega,X1,Bn,Bp}
preds = predict_fold(models, D, D["te"])
R2, relL2 = metrics(preds)
print(R2["mean10"], R2["R2_omega"])
```

---

## 4. What the loader does (manual version)

If you want to load without the helper, this is the exact recipe used to generate the
files, so predictions reproduce the saved JSON bit-for-bit:

```python
import numpy as np, torch
from marsai import io
from scripts.doppler_5layer import N_OF_SLOT, IN_DIM
from scripts.doppler_dynamic_ab import DynamicDopplerUnifiedMLP
from scripts.production_dynhead_ab import prepare_fold, build, collect, metrics, HIDDEN

fold, device = "root2_strat_s0", "cpu"

# 1. Refit the fold's normalization stats from the 80% train split.
df = io.index_dataset(["dataset/Root1", "dataset/Root2"]); df = df[df["is_valid"]]
D = prepare_fold(fold, df)          # builds D["tr"], D["te"], per-target stats, Doppler stats

# 2. Rebuild each seed and load its weights. `build(D, device)` constructs the exact
#    DynamicDopplerUnifiedMLP(IN_DIM, rot_mean=..., rot_std=..., omega_std_slots=...,
#    n_slots=N_OF_SLOT, hidden=HIDDEN, dropout=0.0). The saved buffers overwrite the
#    placeholder Doppler stats on load_state_dict, so weights are self-consistent.
# checkpoint path — this repo: doppler/prod_dynhead/ ; MARS-AI project tree: runs/prod_dynhead/
CKPT_DIR = "prod_dynhead"          # set to "runs/prod_dynhead" when running from the project root
ck = torch.load(f"{CKPT_DIR}/production-dynHead_{fold}.pt",
                map_location=device, weights_only=False)
assert tuple(ck["hidden"]) == tuple(HIDDEN)
models = []
for sd in ck["state_dicts"]:
    m = build(D, device); m.load_state_dict(sd); m.eval(); models.append(m)

# 3. Predict. `collect` runs every model, ensemble-averages, and denormalizes to
#    physical units per (root, target) cell.
cells = collect(models, D["te"], D, device)   # {"R2_omega": (gt, pred), ...}
R2, relL2 = metrics(cells)
```

### Raw forward pass (normalized space)

If you only need the raw normalized model output (e.g. to feed your own denorm), build the
input batch with `marsai.multimode._case_inputs` (or via `UnifiedGroupDataset`) and call:

```python
out = models[0](batch)   # dict: gamma (B,6), omega (B,6) [lab-frame], X1 (B,6,100), Bwall (B,6,2,50)
# slots 0-2 = Root1 n=1,2,3 ; slots 3-5 = Root2 n=1,2,3
```

`out["omega"]` is already the **lab-frame** frequency (the dynamic Doppler head is applied
inside `forward`); `out["omega_plasma"]` is the plasma-frame value before the shift.
Denormalize each target with the per-root `TargetStats` (`gamma = out["gamma"]*std + mean`,
etc.) — see `marsai.dataset.denormalize_predictions` and `collect()` for the exact mapping.

---

## 5. Predicting on a NEW case

To score cases that are not in a saved split, put the new `.mat` files under a directory
indexed by `io.index_dataset`, then build a `UnifiedGroupDataset` with **the fold's fitted
stats** (never refit stats on the new data — use the train-split stats the checkpoint was
made with):

```python
from marsai.multimode import UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats
from marsai.dataset import fit_drive_stats, fit_profile_stats, fit_target_stats
import pandas as pd

# reuse the exact fold-train stats (this is what prepare_fold does internally).
# split CSV — this repo: doppler/prod_dynhead/ ; MARS-AI project tree: runs/root2_stratified_splits/
tr, va, te = split_by_csv(df, f"prod_dynhead/{fold}.csv")
tr80 = pd.concat([tr, va])
ss  = fit_eq_scalar_stats(tr80); ds_ = fit_drive_stats(tr80); ps = fit_profile_stats(tr80)
ts  = {1: fit_target_stats(tr80[tr80.root == "Root1"]),
       2: fit_target_stats(tr80[tr80.root == "Root2"])}

new_df = io.index_dataset(["path/to/new_cases"]); new_df = new_df[new_df["is_valid"]]
new_ds = UnifiedGroupDataset(new_df, scalar_stats=ss, drive_stats=ds_,
                             prof_in_stats=ps, target_stats=ts)

cells = collect(models, new_ds, D, device)   # physical-unit predictions on the new cases
```

Cross-fold usage: for a truly held-out case, average predictions across all four folds'
ensembles (20 models total), matching the reported 4-fold-mean scorecard.

---

## 6. Expected numbers (sanity check)

Running the helper on `root2_strat_s0` (TEST partition) reproduces
`prod_dynhead/root2_strat_s0.json` exactly:

| cell | R² | relL2 |
|------|------|-------|
| R1_gamma | 0.9993 | 0.017 |
| R1_omega | 0.9946 | 0.067 |
| R1_X1 | 0.9948 | 0.055 |
| R1_Bn | 0.9828 | 0.096 |
| R1_Bp | 0.9954 | 0.053 |
| R2_gamma | 0.9774 | 0.075 |
| R2_omega | 0.9839 | 0.112 |
| R2_X1 | 0.9675 | 0.151 |
| R2_Bn | 0.7973 | 0.375 |
| R2_Bp | 0.9041 | 0.268 |
| **mean10** | **0.9597** | **0.127** |

The 4-fold aggregate table is produced by
`PYTHONPATH=. python scripts/production_dynhead_ab.py --final`.

---

## 7. File map

| File | Role |
|------|------|
| [`production_dynhead_ab.py`](production_dynhead_ab.py) | Generating script; `prepare_fold`, `build`, `train`, `collect`, `metrics`, HPs |
| [`doppler_dynamic_ab.py`](doppler_dynamic_ab.py) | `DynamicDopplerUnifiedMLP` (per-sample softmax Doppler head) |
| [`doppler_5layer.py`](doppler_5layer.py) | `DopplerUnifiedMLP` parent, `N_OF_SLOT`, `IN_DIM`, physics |
| [`predict_dynhead.py`](predict_dynhead.py) | Minimal load-and-predict helper (this guide's quick start) |
| [`prod_dynhead/`](prod_dynhead/) | The 4 production checkpoints, per-fold scorecards, and fold split CSVs |
| `marsai/` (external) | `SharedEncoderMLPUnified`, `UnifiedGroupDataset`, stats, `.mat` I/O |
