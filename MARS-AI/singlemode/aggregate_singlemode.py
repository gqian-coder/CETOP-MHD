"""Aggregate single-mode n-input results across 4 random splits (seeds) for both
architectures and both roots. Reads runs/singlemode/<arch>_<root>_s<seed>/test_metrics.json.

    PYTHONPATH=. python scripts/aggregate_singlemode.py --runs-dir runs/singlemode
"""
import argparse
import glob
import json
import os

import numpy as np

TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")
ARCHES = ("mlp", "conv")
ROOTS = ("Root1", "Root2")


def load(runs_dir, arch, root):
    """Return list of metrics dicts for all seeds of (arch, root)."""
    out = []
    for path in sorted(glob.glob(os.path.join(runs_dir, f"{arch}_{root}_s*", "test_metrics.json"))):
        out.append(json.load(open(path)))
    return out


def agg(vals):
    a = np.asarray(vals, float)
    return float(a.mean()), float(a.std())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs/singlemode")
    p.add_argument("--out", default="runs/singlemode/summary.json")
    args = p.parse_args()

    summary = {}
    print("=" * 78)
    print("Single-mode (n-as-input) surrogate — random 4-split comparison")
    print("=" * 78)
    for root in ROOTS:
        summary[root] = {}
        print(f"\n### {root}")
        header = f"{'arch':6s} {'params':>10s} {'seeds':>6s} " + \
                 " ".join(f"{t:>14s}" for t in TARGETS) + f" {'mean_R2':>10s}"
        print(header)
        for arch in ARCHES:
            runs = load(args.runs_dir, arch, root)
            if not runs:
                print(f"{arch:6s}  (no runs found)")
                continue
            npar = runs[0]["params"]
            per_target = {}
            for t in TARGETS:
                r2s = [r["r2"][t] for r in runs]
                mses = [r["mse"][t] for r in runs]
                r2_m, r2_s = agg(r2s)
                mse_m, mse_s = agg(mses)
                per_target[t] = {
                    "r2_mean": r2_m, "r2_std": r2_s,
                    "mse_mean": mse_m, "mse_std": mse_s,
                    "r2_seeds": r2s, "mse_seeds": mses,
                }
            mean_r2s = [r["r2_mean"] for r in runs]
            mr_m, mr_s = agg(mean_r2s)
            summary[root][arch] = {
                "params": npar, "n_seeds": len(runs),
                "per_target": per_target,
                "mean_r2_mean": mr_m, "mean_r2_std": mr_s,
            }
            cells = " ".join(f"{per_target[t]['r2_mean']:.3f}±{per_target[t]['r2_std']:.3f}"
                             for t in TARGETS)
            print(f"{arch:6s} {npar:>10,d} {len(runs):>6d} {cells}  {mr_m:.3f}±{mr_s:.3f}")

        # head-to-head delta (conv - mlp) per target
        if "mlp" in summary[root] and "conv" in summary[root]:
            print(f"  delta (conv - mlp) mean R2:")
            for t in TARGETS:
                d = summary[root]["conv"]["per_target"][t]["r2_mean"] - \
                    summary[root]["mlp"]["per_target"][t]["r2_mean"]
                print(f"    {t:6s} {d:+.4f}")
            dov = summary[root]["conv"]["mean_r2_mean"] - summary[root]["mlp"]["mean_r2_mean"]
            print(f"    {'overall':6s} {dov:+.4f}")

    json.dump(summary, open(args.out, "w"), indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
