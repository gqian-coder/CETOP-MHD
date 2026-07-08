#!/usr/bin/env python3
"""Self-contained plot of the capacity curve (no training required).

Reads runs/cap_dop/aggregate.json and produces paper_plots/capacity_curve.png.

Usage:
    python scripts/plot_capacity_curve.py
    python scripts/plot_capacity_curve.py --agg runs/cap_dop/aggregate.json \
                                           --out paper_plots/capacity_curve.png \
                                           --dpi 150
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# ── fixed-arch overlay points (4-split test mean, from retrain_4split.py Phase 6) ──
OVERLAY = {
    "baseline\n[512,512,256,256]":      (926146,  0.9320, "tab:red"),
    "presets\n[1024,512,256,256]":      (1370562, 0.9353, "tab:purple"),
    "option1 [1024,1024]":              (2189762, 0.9381, "tab:green"),
    "option2\n[128,1024,512,1024,512]": (2204610, 0.9379, "tab:orange"),
}

SATURATION = 0.938          # approximate ceiling imposed by Root2 data limitation
# KNEE_M is computed from the data in main() — first point within tol of the max
KNEE_TOL = 0.002            # within this of the max is considered "saturated"


def load(agg_path):
    a = json.load(open(agg_path))
    ws = sorted(a, key=lambda k: a[k]["n_params"])
    P   = [a[w]["n_params"] / 1e6                           for w in ws]
    Y   = [a[w]["mean10_R2"][0]                              for w in ws]
    E   = [a[w]["mean10_R2"][1]                              for w in ws]
    # Root1 mean ± std over 5 targets (split-to-split)
    YR1 = [float(np.mean(
               [a[w]['cells'][f'R1_{t}'][0] for t in ('gamma','omega','X1','Bn','Bp')]))
           for w in ws]
    ER1 = [float(np.mean(
               [a[w]['cells'][f'R1_{t}'][1] for t in ('gamma','omega','X1','Bn','Bp')]))
           for w in ws]
    # Root2 mean ± std over 5 targets (split-to-split)
    YR2 = [float(np.mean(
               [a[w]['cells'][f'R2_{t}'][0] for t in ('gamma','omega','X1','Bn','Bp')]))
           for w in ws]
    ER2 = [float(np.mean(
               [a[w]['cells'][f'R2_{t}'][1] for t in ('gamma','omega','X1','Bn','Bp')]))
           for w in ws]
    return P, Y, E, YR1, ER1, YR2, ER2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", default=str(ROOT / "runs/cap_dop/aggregate.json"))
    ap.add_argument("--out", default=str(ROOT / "paper_plots/capacity_curve.png"))
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--no-saturation", action="store_true",
                    help="omit the saturation annotation and shaded region")
    ap.add_argument("--figsize", default="8,4.6")
    args = ap.parse_args()

    P, Y, E, YR1, ER1, YR2, ER2 = load(args.agg)
    figw, figh = [float(x) for x in args.figsize.split(",")]
    label_fs = 16;  legend_fs = 12

    # ── data-driven knee: first point within KNEE_TOL of the max ────────────
    y_max = max(Y)
    knee_m = next(p for p, y in zip(P, Y) if y >= y_max - KNEE_TOL)
    print(f"knee at {knee_m:.2f} M params (max mean10={y_max:.4f}, tol={KNEE_TOL})")

    fig, ax = plt.subplots(figsize=(figw, figh))

    # ── saturation: vertical band from knee to right edge ───────────────────
    if not args.no_saturation:
        ax.axvspan(knee_m, max(P) * 1.6, alpha=0.08, color="green", zorder=0,
                   label="_")
        ax.axvline(knee_m, color="green", ls="--", lw=1.2, alpha=0.7)
        ax.annotate(
            f"Saturation (≥{knee_m:.1f} M)",
            xy=(knee_m, 0.826), xytext=(knee_m * 1.25, 0.826),
            fontsize=label_fs - 1, color="green", style="italic",
        )

    # ── capacity ladder: overall mean + per-root means ────────────────────────
    ax.errorbar(P, Y,   yerr=E,   fmt="o-", color="tab:blue",   lw=2,   ms=7,  capsize=3,
                label=r"mean $R^2$ over 10 cells (both roots)")
    ax.errorbar(P, YR1, yerr=ER1, fmt="s--", color="tab:orange", lw=1.6, ms=6, capsize=3,
                alpha=0.85, label=r"Root1 mean $R^2$ (5 targets)")
    ax.errorbar(P, YR2, yerr=ER2, fmt="^--", color="tab:red",    lw=1.6, ms=6, capsize=3,
                alpha=0.85, label=r"Root2 mean $R^2$ (5 targets)")

    ax.set_xscale("log")
    ax.set_xlabel("Total parameters (million)", fontsize=label_fs)
    ax.set_ylabel(r"Test $R^2$ (4-split mean)", fontsize=label_fs)
    # ax.set_title(
    #     r"Capacity curve: $n_\mathrm{layers}=4$ uniform $[w\!\times\!4]$"
    #     "\n(edge-Doppler + relative-γ loss, 4 group splits)",
    #     fontsize=label_fs,
    # )
    ax.set_xlim(min(P) * 0.85, max(P) * 1.15)
    ax.set_ylim(0.80, 1.005)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=legend_fs, loc="best", framealpha=0.85, edgecolor="gray")

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
