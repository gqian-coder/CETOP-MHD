#!/usr/bin/env python3
"""Figure 2 — true-vs-predicted parity for the scalar eigenvalue metrics
(growth rate gamma*tau_A and frequency omega*tau_A), on the train and test splits,
points coloured by toroidal mode number n.

Uses the deployed MLP or conv_enc checkpoint (../MLP/best.pt or ../conv_enc/best.pt).

    python plot_parity.py --model mlp  --root Root1 --data-root /path/to/dataset
    python plot_parity.py --model conv --root Root2 --data-root /path/to/dataset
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


def collect(model, ck, device, data_root, split_csv, split, ri):
    groups = C.iter_split_groups(data_root, split_csv, split, roots=(f"Root{ri}",))
    rec = {"g_t": [], "g_p": [], "o_t": [], "o_p": [], "n": []}
    for _gk, members in groups.items():
        base = C.load_case(next(iter(members.values())))
        out = C.forward(model, base, ck, device)
        T = C.target_stats(ck, ri)
        for (root, n), path in members.items():
            case = C.load_case(path)
            if not case["is_valid"]:
                continue
            s = C.slot_index(root, n)
            rec["g_p"].append(float(out["gamma"][0, s].cpu()) * T["gamma_std"] + T["gamma_mean"])
            rec["g_t"].append(case["growth_rate"])
            rec["o_p"].append(float(out["omega"][0, s].cpu()) * T["omega_std"] + T["omega_mean"])
            rec["o_t"].append(case["frequency"])
            rec["n"].append(n)
    return {k: np.array(v) for k, v in rec.items()}


def panel(ax, t, p, ns, title, label):
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    for n in (1, 2, 3):
        msk = ns == n
        if msk.any():
            ax.scatter(t[msk], p[msk], s=10, alpha=0.6, c=colors[n], label=f"n={n}")
    lo = min(t.min(), p.min()); hi = max(t.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel(f"MARS-F {label}"); ax.set_ylabel(f"predicted {label}")
    ax.set_title(f"{title}  (R2={C.r2(t, p):.4f})", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp", choices=["mlp", "conv"])
    ap.add_argument("--root", default="Root1")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--split-csv", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = args.device if (args.device == "cpu" or __import__("torch").cuda.is_available()) else "cpu"
    model, ck = C.load_model(args.model, device)
    ri = C.root_int(args.root)
    data_root = C.find_data_root(args.data_root)
    split_csv = Path(args.split_csv) if args.split_csv else C.MODEL_DIRS[args.model] / "common_split_8020.csv"

    tr = collect(model, ck, device, data_root, split_csv, "train", ri)
    te = collect(model, ck, device, data_root, split_csv, "test", ri)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    panel(axes[0, 0], tr["g_t"], tr["g_p"], tr["n"], f"{args.root} gamma — train", "gamma*tau_A")
    panel(axes[0, 1], te["g_t"], te["g_p"], te["n"], f"{args.root} gamma — test", "gamma*tau_A")
    panel(axes[1, 0], tr["o_t"], tr["o_p"], tr["n"], f"{args.root} omega — train", "omega*tau_A")
    panel(axes[1, 1], te["o_t"], te["o_p"], te["n"], f"{args.root} omega — test", "omega*tau_A")
    fig.suptitle(f"{args.model.upper()} unified — eigenvalue parity ({args.root})", fontsize=12)
    fig.tight_layout()

    out = args.out or str(HERE / "figures" / f"parity_{args.model}_{args.root}.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved {out}")
    print(f"  train gamma R2={C.r2(tr['g_t'], tr['g_p']):.4f}  test gamma R2={C.r2(te['g_t'], te['g_p']):.4f}")
    print(f"  train omega R2={C.r2(tr['o_t'], tr['o_p']):.4f}  test omega R2={C.r2(te['o_t'], te['o_p']):.4f}")


if __name__ == "__main__":
    main()
