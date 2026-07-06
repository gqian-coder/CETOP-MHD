"""Self-contained plot of the single-mode (n-as-input) MLP-vs-conv comparison, reading
the per-run metrics under results/. Each architecture is shown at its stable recipe
(MLP lr2e-3; conv lr1e-3 on Root1, lr5e-4 on Root2).

    python plot_singlemode.py                 # -> plots/singlemode_mlp_vs_conv.png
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
TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")
TLABEL = {"gamma": r"$\gamma$", "omega": r"$\omega$", "X1": r"$X_1$",
          "Bn": r"$B_n$", "Bp": r"$B_p$"}


def load(pat):
    return [json.load(open(f)) for f in sorted(glob.glob(pat))]


def stats(runs):
    return {t: (np.mean([r["r2"][t] for r in runs]), np.std([r["r2"][t] for r in runs]))
            for t in TARGETS}, len(runs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(HERE, "results"))
    p.add_argument("--out", default=os.path.join(HERE, "plots", "singlemode_mlp_vs_conv.png"))
    args = p.parse_args()
    R = args.results

    panels = {
        "Root1": [
            ("MLP (0.75M, lr2e-3)", f"{R}/mlp_Root1_lr2e-3_s*.json"),
            ("conv (4.48M, lr1e-3)", f"{R}/conv_Root1_lr1e-3_s*.json"),
        ],
        "Root2": [
            ("MLP (0.75M, lr2e-3)", f"{R}/mlp_Root2_lr2e-3_s*.json"),
            ("conv (4.48M, lr5e-4)", f"{R}/conv_Root2_lr5e-4_s*.json"),
        ],
    }
    colors = {"MLP": "#1f77b4", "conv": "#d62728"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    x = np.arange(len(TARGETS))
    w = 0.38
    for ax, (root, series) in zip(axes, panels.items()):
        for j, (label, pat) in enumerate(series):
            runs = load(pat)
            m, n = stats(runs)
            means = [m[t][0] for t in TARGETS]
            errs = [m[t][1] for t in TARGETS]
            c = colors["MLP" if label.startswith("MLP") else "conv"]
            ax.bar(x + (j - 0.5) * w, means, w, yerr=errs, capsize=3,
                   label=label, color=c, alpha=0.85, edgecolor="black", linewidth=0.4)
        ax.set_title(f"{root}  (single-mode, n as input, {n}-split)")
        ax.set_xticks(x)
        ax.set_xticklabels([TLABEL[t] for t in TARGETS])
        ax.set_ylim(0.75, 1.005)
        ax.axhline(1.0, color="gray", lw=0.6, ls=":")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower left", fontsize=9)
    axes[0].set_ylabel(r"test $R^2$  (mean $\pm$ std over splits)")
    fig.suptitle("Single-mode surrogate: preset MLP vs. conv-encoder "
                 "(random cross-$n$ split, both roots)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
