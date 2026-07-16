"""Self-contained plots for the differentiable-Doppler-layer study, reading the
per-run metrics under results/.

  (1) omega test R2 per variant (direct / learnable-Doppler / fixed-edge-Doppler /
      dynamic-head-Doppler), per root, 4-split mean +/- std. The `dynamic` variant is
      the production per-sample softmax head; its metrics are read from the
      dop_dynamic_ab run (results/{split}__dynamic.json), the other three from the
      doppler5 A/B — all on the same 5-layer arch, recipe, and 4 group splits.
  (2) the learned vs fixed rotation-profile weighting w_j.

    python plot_doppler.py            # -> plots/doppler_omega.png, plots/doppler_weights.png
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = ["common_split_8020", "split_v1", "split_v2", "split_v3"]
VARIANTS = [("direct", "direct-\u03c9", "#1f77b4"),
            ("doppler", "Doppler (learnable w)", "#d62728"),
            ("doppler_edge", "Doppler (fixed edge w)", "#2ca02c"),
            ("dynamic", "Doppler (dynamic head w)", "#ff7f0e")]
TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")


def load(results, v, sp):
    return json.load(open(os.path.join(results, f"{sp}__{v}.json")))


def omega_stats(results, v):
    out = {}
    for r in ("Root1", "Root2"):
        xs = [load(results, v, sp)["test"][r]["omega_R2"] for sp in SPLITS]
        out[r] = (float(np.mean(xs)), float(np.std(xs)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(HERE, "results"))
    p.add_argument("--plots", default=os.path.join(HERE, "plots"))
    args = p.parse_args()
    os.makedirs(args.plots, exist_ok=True)

    # ---- (1) omega R2 per variant per root ----
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    roots = ("Root1", "Root2")
    x = np.arange(len(roots))
    n = len(VARIANTS)
    w = 0.8 / n                       # grouped-bar width, scales with #variants
    for j, (v, label, c) in enumerate(VARIANTS):
        st = omega_stats(args.results, v)
        means = [st[r][0] for r in roots]
        errs = [st[r][1] for r in roots]
        ax.bar(x + (j - (n - 1) / 2) * w, means, w, yerr=errs, capsize=3, label=label,
               color=c, alpha=0.87, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(roots)
    ax.set_ylabel(r"$\omega$ test $R^2$  (mean $\pm$ std, 4 splits)")
    ax.set_ylim(0.80, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(r"Differentiable Doppler layer — $\omega$ accuracy "
                 r"(5-layer [128,1024,512,1024,512])")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.plots, "doppler_omega.png"), dpi=150)
    print("saved", os.path.join(args.plots, "doppler_omega.png"))

    # ---- (2) learned vs fixed rotation weighting ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    psi = np.linspace(0, 1, 50)
    wl = np.mean([np.array(load(args.results, "doppler", sp)["doppler_w"]) for sp in SPLITS], 0)
    we = np.array(load(args.results, "doppler_edge", SPLITS[0])["doppler_w"])
    ax.plot(psi, wl, "-o", ms=3, color="#d62728", label="learnable w (4-split mean)")
    ax.plot(psi, we, "--s", ms=3, color="#2ca02c", label=f"fixed edge w (outer 5)")
    ax.axhline(1 / 50, color="gray", lw=0.8, ls=":", label="uniform 1/50 (mean-Doppler init)")
    ax.set_xlabel(r"normalised flux $\psi_N$  (0 = axis, 1 = edge)")
    ax.set_ylabel(r"Doppler weight $w_j$")
    ax.set_title(r"Learned rotation weighting is edge-peaked "
                 r"($\sum w$-edge/core $\approx 7\times$)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.plots, "doppler_weights.png"), dpi=150)
    print("saved", os.path.join(args.plots, "doppler_weights.png"))


if __name__ == "__main__":
    main()
