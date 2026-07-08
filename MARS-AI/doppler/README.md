# Differentiable Doppler layer for the frequency prediction (`doppler/`)

A physics-embedded variant of the unified MLP that enforces the EHO **Doppler
relation** in the forward pass, on the 5-layer optimal architecture
`[128,1024,512,1024,512]` (the iso-encoder test-R² winner from [`../hpo`](../hpo)).

## The idea

In the lab frame the mode frequency is Doppler-shifted by the toroidal plasma
rotation $\Omega(\psi)$. Instead of regressing $\omega_\text{lab}$ directly, the
scalar head predicts the **plasma-frame** $\omega_\text{plasma}$ and the lab-frame
value is reconstructed differentiably:

$$\omega_\text{lab} = \omega_\text{plasma} + n \sum_{j=0}^{49} w_j\,\mathrm{rot}_j$$

Implemented in z-space so the loss scale is unchanged:
$\omega_{\text{lab},z} = \omega_{\text{plasma},z} + n\,(\sum_j w_j\,\mathrm{rot}_j^{\text{phys}})/\sigma_\omega$,
where $\mathrm{rot}^{\text{phys}}$ is the un-normalised 50-point rotation profile,
$n$ the toroidal mode number (known per output slot), and $\sigma_\omega$ the
per-root frequency scale.

Three variants (all: 5-layer arch, HPO-optimal HP from `fixarch_option2`,
$\varepsilon$-floored relative-γ loss $w{=}3$, 400 ep + EMA 0.99, 4 group splits):

| variant | $w_j$ | note |
|---|---|---|
| `direct` | — | current model: head predicts $\omega_\text{lab}$ directly |
| `doppler` | **learnable** `(50,)`, init $1/50$ | learns the Doppler reference profile |
| `doppler_edge` | **fixed** edge (uniform over outer 5 $\psi$ points) | ablation: hard edge-rotation prior, no learning |

Initialising the learnable $w_j=1/50$ reproduces the mean-Doppler reference
exactly, so the layer is a strict, physically-grounded generalisation.

## Result — ω test $R^2$ (4-split mean ± std)

| variant | Root1 ω | Root2 ω |
|---|---|---|
| direct-ω | 0.950 ± 0.015 | **0.931 ± 0.024** |
| Doppler (learnable) | 0.958 ± 0.019 | 0.932 ± 0.034 |
| Doppler (fixed edge) | **0.964 ± 0.020** | 0.894 ± 0.061 |

- **The learnable Doppler layer improves Root1 ω (+0.008) and is neutral on Root2** — no target regresses; Root2 γ even nudges up (0.914 → 0.922).
- **Ablation — the fixed edge prior is strongest on Root1 (+0.014) but hurts Root2 (−0.037, high variance).** Root1's EHO is edge-localized, so an edge-rotation Doppler reference is exactly right; Root2's modes depend on rotation differently, so the rigid edge prior misfires. The **learnable** weighting is the robust choice across both roots.
- **The learned $w_j$ independently discovers edge dominance** (see `plots/doppler_weights.png`): starting from uniform, it rises sharply for $\psi \gtrsim 0.85$ and peaks near $\psi \approx 0.98$ (edge/core weight ratio $\approx 7\times$) — recovering the edge-Doppler physics from data without being told.

**Takeaway:** embedding the Doppler relation is a physically-motivated, no-downside
refinement — a modest ω gain plus an interpretable, edge-peaked rotation weighting.
The fixed-edge ablation shows why the weighting should be *learned* rather than
imposed: the right reference differs between the two eigenvalue branches.

## Contents

| path | what |
|---|---|
| [`doppler_5layer.py`](doppler_5layer.py) | `DopplerUnifiedMLP` + trainer; `--variants direct,doppler,doppler_edge`. Imports `marsai` (run from project root, `PYTHONPATH=.`). |
| [`plot_doppler.py`](plot_doppler.py) | **self-contained** — regenerates both figures from `results/*.json` |
| `results/{split}__{variant}.json` | per-run test metrics (+ the learned/fixed `doppler_w`) |
| `results/summary.json` | 4-split mean ± std per variant/root/target |
| `plots/doppler_omega.png` | ω $R^2$ per variant per root |
| `plots/doppler_weights.png` | learned vs fixed rotation weighting $w_j(\psi)$ |

## Reproduce

```bash
# from the marsai project root (dataset/ + marsai/ present):
PYTHONPATH=. python doppler/doppler_5layer.py \
    --splits common_split_8020,split_v1,split_v2,split_v3 \
    --variants direct,doppler,doppler_edge --out runs/doppler5

# regenerate the figures from the shipped metrics (no GPU / no marsai needed):
python doppler/plot_doppler.py
```

![omega accuracy](plots/doppler_omega.png)
![learned rotation weighting](plots/doppler_weights.png)
