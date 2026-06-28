#!/usr/bin/env python3
"""Phase 6 plot — HPO-winner vs hand-tuned baseline, per-target test R²
(4-split mean ± std). Reads results/phase6_aggregate.json, writes plots/."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
agg = json.load(open(HERE / "results" / "phase6_aggregate.json"))
cells = [f"{r}_{t}" for r in ("Root1", "Root2")
         for t in ("gamma", "omega", "X1", "Bn", "Bp")]
labels = [c.replace("Root", "R").replace("_", " ") for c in cells]
wm = np.array([agg[c]["winner"][0] for c in cells]); ws = np.array([agg[c]["winner"][1] for c in cells])
bm = np.array([agg[c]["baseline"][0] for c in cells]); bs = np.array([agg[c]["baseline"][1] for c in cells])

x = np.arange(len(cells)); w = 0.38
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.bar(x - w/2, bm, w, yerr=bs, capsize=3, color="tab:gray", label="hand-tuned baseline [512,512,256,256]")
ax.bar(x + w/2, wm, w, yerr=ws, capsize=3, color="tab:green", label="HPO winner [512,1024,512]")
for i in range(len(cells)):
    d = wm[i] - bm[i]
    ax.annotate(f"{d:+.3f}", (x[i], max(wm[i], bm[i]) + 0.012), ha="center", fontsize=7,
                color="green" if d > 0 else "red")
ax.axvline(4.5, color="k", ls=":", alpha=0.4)
ax.text(2, 0.66, "Root1", ha="center", fontsize=11, weight="bold")
ax.text(7, 0.66, "Root2", ha="center", fontsize=11, weight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_ylabel("test R²  (4-split mean ± std)")
ax.set_ylim(0.6, 1.02)
ax.set_title("Phase 6 — DeepHyper HPO winner vs hand-tuned baseline (untouched test set, 4 splits)")
ax.legend(loc="lower left"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
out = HERE / "plots" / "phase6_comparison.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print("saved", out)
print(f"mean R² over 10 cells:  winner {wm.mean():.4f}  baseline {bm.mean():.4f}  (Δ {wm.mean()-bm.mean():+.4f})")
