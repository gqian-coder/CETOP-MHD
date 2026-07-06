#!/usr/bin/env python3
"""§13 plots: (A) capacity curve (test R2 vs total params, saturation),
(B) iso-encoder 3-shape comparison (shape doesn't matter at equal capacity),
(C) fixarch search trajectories (the missing per-search plots)."""
import glob, json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAR = ["gamma", "omega", "X1", "Bn", "Bp"]
def mean10(r): return np.mean([r["test"][f"Root{k}"][f"{t}_R2"] for k in (1, 2) for t in TAR])


# ── (A) capacity curve ──
cap_params = {"cap_0p5M_288": 488866, "cap_1M_576": 1025410, "cap_2p2M_1024": 2189762,
              "cap_3M_1280": 3035330, "cap_4M_1536": 4011970}
cap = defaultdict(list)
for f in glob.glob(str(ROOT / "runs/phase6_cap/*__*.json")):
    r = json.load(open(f)); cap[r["config"]].append(mean10(r))
xs = [cap_params[k] for k in cap_params]
ys = [np.mean(cap[k]) for k in cap_params]
es = [np.std(cap[k]) for k in cap_params]

# overlay: fixarch finalists + iso-encoder shapes (all near 2.2M)
overlay = {"baseline [512,512,256,256]": (926146, 0.9320, "tab:red"),
           "presets [1024,512,256,256]": (1370562, 0.9353, "tab:purple"),
           "option1 [1024,1024]": (2189762, 0.9381, "tab:green"),
           "option2 [128,1024,512,1024,512]": (2204610, 0.9379, "tab:orange")}

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(xs, ys, "o-", color="tab:blue", lw=2, ms=7,
        label="uniform [k,k] ladder (h_last varies)")
for lab, (p, r, c) in overlay.items():
    ax.scatter([p], [r], color=c, s=110, zorder=5, edgecolor="k", linewidth=0.6, label=lab)
ax.axhline(0.9381, color="gray", ls=":", lw=1, alpha=0.6)
ax.annotate("saturation ~0.938 (Root2 data-limit ceiling)", (5.2e5, 0.9385), fontsize=8, color="gray")
ax.set_xscale("log"); ax.set_xlabel("total parameters")
ax.set_ylabel("test R² (4-split mean over 10 cells)")
ax.set_title("Capacity curve: accuracy rises to ~2.2M params then saturates, regardless of shape")
ax.set_ylim(0.930, 0.940); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
ax.text(0.015, 0.03, "(4-split std per point ≈ ±0.011, common to all configs; the relative trend is what matters)",
        transform=ax.transAxes, fontsize=7, color="gray")
fig.tight_layout(); fig.savefig(ROOT / "runs/phase6_cap/capacity_curve.png", dpi=150)
print("saved capacity_curve.png")

# ── (B) iso-encoder 3-shape bar (equal encoder capacity) ──
agg = json.load(open(ROOT / "runs/phase6_iso_enc/aggregate.json"))
lab = {"iso_2layer": "2-layer\n[2048,512]", "iso_3layer_narrow": "3-layer narrowing\n[1344,672,512]",
       "iso_5layer(option2)": "5-layer exp-contract\n[128,1024,512,1024,512]"}
order = ["iso_2layer", "iso_3layer_narrow", "iso_5layer(option2)"]
m = [agg[k][0] for k in order]; s = [agg[k][1] for k in order]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(range(3), m, yerr=s, capsize=6, color=["tab:blue", "tab:purple", "tab:orange"])
for i, (mm, ss) in enumerate(zip(m, s)):
    ax.annotate(f"{mm:.4f}\n±{ss:.4f}", (i, mm + ss + 0.0008), ha="center", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels([lab[k] for k in order], fontsize=8)
ax.set_ylabel("test R² (4-split mean)")
ax.set_ylim(0.90, 0.955)
ax.set_title("Iso-encoder (h_last=512, ~1.75M enc weights): shape does NOT matter\n"
             f"spread {max(m)-min(m):.4f} ≪ per-shape std ~{np.mean(s):.3f} → statistical tie")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "runs/phase6_iso_enc/iso_encoder_shapes.png", dpi=150)
print("saved iso_encoder_shapes.png")

# ── (C) fixarch search trajectories (the missing per-search plots) ──
runs = {"fixarch_option1": ("[1024,1024]", "tab:green"),
        "fixarch_option2": ("[128,1024,512,1024,512]", "tab:orange"),
        "fixarch_presets": ("[1024,512,256,256]", "tab:purple"),
        "fixarch_narrowing": ("[1408,704,352,352] (superseded)", "tab:gray")}
fig, ax = plt.subplots(figsize=(9, 5))
for run, (lab_, c) in runs.items():
    fp = ROOT / f"runs/{run}/results.csv"
    if not fp.exists():
        continue
    d = pd.read_csv(fp).sort_values("job_id").reset_index(drop=True)
    d["eval"] = np.arange(1, len(d) + 1)
    bsf = d["objective"].clip(lower=-0.05).cummax()
    ax.step(d["eval"], bsf, where="post", color=c, lw=2, label=f"{run} {lab_} (best {bsf.iloc[-1]:.4f})")
    ax.scatter(d["eval"], d["objective"].clip(lower=0.9), s=12, color=c, alpha=0.3)
ax.set_xlabel("training-HP search evaluation"); ax.set_ylabel("val R² (best-so-far)")
ax.set_title("§12/§13 fixed-architecture training-HP search trajectories")
ax.set_ylim(0.94, 0.975); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(ROOT / "runs/hpo_plots/fixarch_trajectories.png", dpi=150)
print("saved fixarch_trajectories.png")
