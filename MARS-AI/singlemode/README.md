# Single-mode surrogate: architecture comparison under the random cross-*n* split (`singlemode/`)

The **conventional per-mode** MARS-F forward surrogate — mode number *n* is an **input**
(one-hot appended to the equilibrium scalars) and the model predicts that single *n*-mode's
outputs {γ, ω, X1, Bn, Bp} — trained under the **author-sanctioned random cross-*n* split**
(all *n* = 1,2,3 cases shuffled, then split at random), for **both roots**, comparing the
**preset MLP shared-encoder** against the **convolutional multi-encoder**, over **4 random
splits**.

This complements the leak-free *group-split* study in [`../MLP`](../MLP) / [`../hpo`](../hpo):
the MARS-dataset author confirmed that the three *n* of a family are physically distinct
MARS-F eigenproblems (not duplicated labels), so random cross-*n* splitting is acceptable.
This directory validates the per-mode model and the architecture choice under that protocol.

---

## Headline result

| | params | γ R² | ω R² | X1 R² | Bn R² | Bp R² | **mean R²** |
|---|---|---|---|---|---|---|---|
| **Root1** MLP (lr 2e-3) | 0.75 M | 0.996 | 0.973 | 0.982 | 0.983 | 0.992 | **0.985 ± 0.002** |
| **Root1** conv (lr 1e-3) | 4.48 M | 0.996 | 0.981 | 0.985 | 0.986 | 0.995 | **0.989 ± 0.001** |
| **Root2** MLP (lr 2e-3) | 0.75 M | 0.910 | 0.915 | 0.927 | 0.864 | 0.906 | **0.904 ± 0.022** |
| **Root2** conv (lr 5e-4) | 4.48 M | 0.882 | 0.920 | 0.909 | 0.839 | 0.920 | **0.894 ± 0.036** |

(4 random splits, mean ± std; each architecture at its stable learning rate.)

- **Root1 (data-rich):** the two encoders are **statistically tied** (every target within ±1σ).
- **Root2 (~1750 cases):** **comparable, with the compact MLP more robust** — the 6×-larger
  conv is *more* split-variable (e.g. Bn ±0.127 vs the MLP's ±0.077).
- The random-split numbers bracket the leak-free group-split numbers from above (the 19
  equilibria are shared across train/test under random splitting — the interpolation regime
  the author judged acceptable).

**Conclusion:** the lightweight preset MLP `[512, 512, 256, 256]` matches or beats the
6×-larger conv encoder on this task, so it remains the headline model here too.

### Training-stability caveat (fairness, not capacity)

At the MLP learning rate (**lr 2e-3**) the **conv encoder is unstable**: its loss oscillates
and the EMA best-val freezes early, collapsing Root2 mean R² to ~0.47. Lowering to **lr ≤ 1e-3**
(1e-3 on Root1, 5e-4 on Root2) restores the numbers above. The compact MLP is robust across
this range — an additional practical argument for the MLP headline. The table and plot report
each architecture at its own **stable** recipe. The `lr2e-3` conv runs are retained under
`results/` for transparency.

---

## Contents

| path | what |
|------|------|
| [`train_singlemode.py`](train_singlemode.py) | trainer — `--arch {mlp,conv} --root {Root1,Root2} --seed --lr`; random 70/10/20 cross-*n* split; per-target R²/MSE. Imports the `marsai` package (run from the project root with `PYTHONPATH=.`). |
| [`run_singlemode.sh`](run_singlemode.sh) | driver — {mlp,conv} × {Root1,Root2} × {seed 0–3} = 16 runs, split across 2 GPUs |
| [`run_singlemode_convlr.sh`](run_singlemode_convlr.sh) | conv learning-rate sweep {5e-4, 1e-3} (the stability fix) |
| [`aggregate_singlemode.py`](aggregate_singlemode.py) | aggregate per-arch/per-root 4-split mean ± std |
| [`plot_singlemode.py`](plot_singlemode.py) | **self-contained** — regenerates the figure from `results/*.json` |
| `results/{arch}_{root}_lr{lr}_s{seed}.json` | per-run test metrics (R²/MSE per target, params, split sizes) |
| `results/fair_comparison.json` | consolidated per-config 4-split mean ± std |
| `plots/singlemode_mlp_vs_conv.png` | the per-target comparison figure |

## Reproduce

```bash
# from the marsai project root (with the dataset/ and marsai/ package present):
PYTHONPATH=. python singlemode/train_singlemode.py --arch mlp  --root Root1 --seed 0 --out runs/sm_mlp_root1_s0
PYTHONPATH=. python singlemode/train_singlemode.py --arch conv --root Root2 --seed 0 --lr 5e-4 --out runs/sm_conv_root2_s0

# full 16-run comparison + conv lr sweep:
bash singlemode/run_singlemode.sh
bash singlemode/run_singlemode_convlr.sh

# regenerate the plot from the shipped metrics (no GPU / no marsai needed):
python singlemode/plot_singlemode.py
```

![MLP vs conv, single-mode, random cross-n split](plots/singlemode_mlp_vs_conv.png)
