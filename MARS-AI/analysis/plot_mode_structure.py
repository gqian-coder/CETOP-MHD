#!/usr/bin/env python3
"""Figure 3 — spatial mode-structure overlay: predicted (red dashed) vs MARS-F
ground truth (black solid) for the radial displacement X1 and the wall
perturbations Bn, Bp, for a few randomly selected held-out test cases.

Uses the deployed MLP or conv_enc checkpoint (../MLP/best.pt or ../conv_enc/best.pt).

    python plot_mode_structure.py --model mlp  --root Root1 --n-cases 3 --data-root /path/to/dataset
    python plot_mode_structure.py --model conv --root Root1 --n-cases 4 --data-root /path/to/dataset
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp", choices=["mlp", "conv"])
    ap.add_argument("--root", default="Root1")
    ap.add_argument("--n-cases", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--split-csv", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model, ck = C.load_model(args.model, device)
    ri = C.root_int(args.root)
    data_root = C.find_data_root(args.data_root)
    split_csv = Path(args.split_csv) if args.split_csv else C.MODEL_DIRS[args.model] / "common_split_8020.csv"

    # gather every present (root,n) test case for this root
    groups = C.iter_split_groups(data_root, split_csv, "test", roots=(args.root,))
    cases = []
    for _gk, members in groups.items():
        for (root, n), path in members.items():
            case = C.load_case(path)
            if case["is_valid"]:
                cases.append((root, n, path))
    rng = np.random.default_rng(args.seed)
    pick = [cases[i] for i in rng.choice(len(cases), size=min(args.n_cases, len(cases)), replace=False)]

    T = C.target_stats(ck, ri)
    nrows = len(pick)
    fig, axes = plt.subplots(nrows, 3, figsize=(13, 3.2 * nrows))
    axes = np.atleast_2d(axes)
    for r, (root, n, path) in enumerate(pick):
        case = C.load_case(path)
        out = C.forward(model, case, ck, device)
        s = C.slot_index(root, n)
        x1_p = out["X1"][0, s].cpu().numpy() * T["X1_std"] + T["X1_mean"]
        bn_p = out["Bwall"][0, s, 0].cpu().numpy() * T["Bn_std"] + T["Bn_mean"]
        bp_p = out["Bwall"][0, s, 1].cpu().numpy() * T["Bp_std"] + T["Bp_mean"]

        for ax, gt, pr, xax, ylab, ttl in (
            (axes[r, 0], case["X1"], x1_p, C.PSI_100_X1, "X1 (radial displacement)", "X1"),
            (axes[r, 1], case["Bn"], bn_p, C.WALL_THETA_DEG, "Bn (normal wall field)", "Bn"),
            (axes[r, 2], case["Bp"], bp_p, C.WALL_THETA_DEG, "Bp (tangential wall field)", "Bp"),
        ):
            ax.plot(xax, gt, "k-", lw=1.6, label="MARS-F")
            ax.plot(xax, pr, "r--", lw=1.4, label="predicted")
            ax.set_ylabel(ylab, fontsize=8)
            ax.set_xlabel("psiN (X1)" if ttl == "X1" else "poloidal angle [deg]", fontsize=8)
            if r == 0:
                ax.legend(fontsize=7)
        shot = case["shot"]
        axes[r, 0].set_title(f"{shot}  Root{root} n={n}", fontsize=9, loc="left")

    fig.suptitle(f"{args.model.upper()} unified — mode structure (X1, Bn, Bp), {args.root}",
                 fontsize=12)
    fig.tight_layout()
    out = args.out or str(HERE / "figures" / f"mode_structure_{args.model}_{args.root}.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved {out}  ({nrows} cases)")


if __name__ == "__main__":
    main()
