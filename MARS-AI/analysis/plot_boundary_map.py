#!/usr/bin/env python3
"""Figure 5 — 2D marginal-stability maps: predicted log10(gamma) over the
(resistivity, rotation) plane with the gamma*tau_A = 1e-6 contour drawn as the
marginal-stability boundary, for a few benchmark families. The MARS-F grid is
overlaid: present cells = unstable (open circle), absent low-drive cells = stable
(red cross), per the Section 7.5 censoring labels.

Uses the deployed MLP or conv_enc checkpoint (../MLP/best.pt or ../conv_enc/best.pt).
The gamma-monotone variant is the intended "boundary deployable" (Section 7.5); pass
its checkpoint via --checkpoint if available.

    python plot_boundary_map.py --model mlp  --root Root1 --n-panels 6 --data-root /path/to/dataset
    python plot_boundary_map.py --model conv --root Root1 --data-root /path/to/dataset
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
    ap.add_argument("--checkpoint", default=None,
                    help="override checkpoint (e.g. a gamma-monotone variant)")
    ap.add_argument("--n-panels", type=int, default=6)
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model, ck = C.load_model(args.model, device, checkpoint=args.checkpoint)
    ri = C.root_int(args.root)
    data_root = C.find_data_root(args.data_root)

    # families keyed (shot,n,km) -> {(ke,kr): path}; choose ones with a clear boundary
    fam: dict = {}
    for f in sorted((data_root / args.root).glob("QHDB_*.mat")):
        m = C._FNAME_RE.match(f.name)
        if not m:
            continue
        key = (m["shot"], C.NN[int(m["kn"]) - 1], int(m["km"]))
        fam.setdefault(key, {})[(int(m["ke"]), int(m["kr"]))] = f
    cand = [(k, c) for k, c in fam.items()
            if not any(ke == 1 for ke, kr in c) and len(c) >= 10
            and any(kr >= 2 for ke, kr in c)]
    cand = (cand or list(fam.items()))[:args.n_panels]

    NS = args.grid
    setas = np.logspace(0, 2, NS); srots = np.linspace(0, 1.25, NS)
    ncol = (len(cand) + 1) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(4.2 * ncol, 8))
    axes = np.atleast_1d(axes).ravel()
    T = C.target_stats(ck, ri)

    for ax, (key, cells) in zip(axes, cand):
        shot, n, km = key
        ref = next((C.load_case(p) for (ke, kr), p in cells.items()
                    if kr >= 2 and C.load_case(p)["srot"] > 0), None)
        if ref is None:
            ref = C.load_case(next(iter(cells.values())))
        base_seta, base_srot = ref["seta"], ref["srot"]
        G = np.zeros((NS, NS))
        for i, se in enumerate(setas):
            for j, sr in enumerate(srots):
                rs = se / base_seta
                ros = (sr / base_srot) if base_srot > 0 else 0.0
                out = C.forward(model, ref, ck, device, res_scale=rs, rot_scale=ros)
                G[j, i] = float(out["gamma"][0, C.slot_index(ri, n)].cpu()) * T["gamma_std"] + T["gamma_mean"]
        Gc = np.clip(G, 1e-8, None)
        pc = ax.pcolormesh(setas, srots, np.log10(Gc), shading="auto", cmap="viridis")
        try:
            ax.contour(setas, srots, np.log10(Gc), levels=[np.log10(C.GMARG)],
                       colors="r", linewidths=2)
        except Exception:
            pass
        for ke in range(1, 6):
            for kr in range(1, 7):
                xs, ys = C.SETA[ke - 1], C.SROT[kr - 1]
                if (ke, kr) in cells:
                    ax.plot(xs, ys, "o", mfc="none", mec="w", ms=7, mew=1.5)
                else:
                    ax.plot(xs, ys, "x", color="r", ms=7, mew=1.5)
        ax.set_xscale("log"); ax.set_xlabel("resistivity (xSpitzer)"); ax.set_ylabel("rotation")
        ax.set_title(f"{shot} n={n} km={km}", fontsize=8)
        fig.colorbar(pc, ax=ax, label="log10 gamma")

    for ax in axes[len(cand):]:
        ax.axis("off")
    fig.suptitle(f"{args.model.upper()} unified — marginal-stability maps {args.root}  "
                 f"(o=unstable present, x=absent/stable, red=gamma=1e-6)", fontsize=11)
    fig.tight_layout()
    out = args.out or str(HERE / "figures" / f"boundary_map_{args.model}_{args.root}.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"saved {out}  ({len(cand)} families)")


if __name__ == "__main__":
    main()
