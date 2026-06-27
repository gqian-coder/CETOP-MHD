#!/usr/bin/env python3
"""Figure 4 — 1D parameter sweeps: gamma*tau_A and omega*tau_A versus resistivity
scaling (1x->100x Spitzer, log axis) and versus rotation amplitude (0x->1.25x), for
a benchmark equilibrium, with the discrete MARS-F grid solves overlaid as ground
truth. The unified model predicts the whole n=1,2,3 spectrum in one pass, so a
single sweep yields all mode curves at once.

Uses the deployed MLP or conv_enc checkpoint (../MLP/best.pt or ../conv_enc/best.pt).

    python plot_sweep.py --model mlp  --root Root1 --data-root /path/to/dataset
    python plot_sweep.py --model conv --root Root1 --shot 163519.01750 --km 1 --data-root /path/to/dataset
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
COLORS = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}


def gather_siblings(data_root, root_name, shot, km):
    """All present+valid cases for (shot, km) keyed (n,ke,kr) -> case."""
    out = {}
    for f in sorted((data_root / root_name).glob(f"QHDB_{shot}_*_*_{km}_*.mat")):
        case = C.load_case(f)
        if case["is_valid"] and case["km"] == km and case["shot"] == shot:
            out[(case["n"], case["ke"], case["kr"])] = case
    return out


def pick_default_family(data_root, root_name):
    """Choose the (shot, km) with the most present valid cases."""
    counts = {}
    for f in (data_root / root_name).glob("QHDB_*.mat"):
        m = C._FNAME_RE.match(f.name)
        if m:
            counts[(m["shot"], int(m["km"]))] = counts.get((m["shot"], int(m["km"])), 0) + 1
    return max(counts, key=counts.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp", choices=["mlp", "conv"])
    ap.add_argument("--root", default="Root1")
    ap.add_argument("--shot", default=None, help="e.g. 163519.01750 (auto if omitted)")
    ap.add_argument("--km", type=int, default=None, help="flow type 1=fluid, 2=ExB")
    ap.add_argument("--n-points", type=int, default=50)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model, ck = C.load_model(args.model, device)
    ri = C.root_int(args.root)
    data_root = C.find_data_root(args.data_root)

    shot, km = args.shot, args.km
    if shot is None or km is None:
        d_shot, d_km = pick_default_family(data_root, args.root)
        shot = shot or d_shot
        km = km if km is not None else d_km
    sib = gather_siblings(data_root, args.root, shot, km)
    if not sib:
        raise SystemExit(f"no present valid cases for shot={shot} km={km} in {args.root}")

    # reference case with rotation > 0 so rotation scaling is defined; smallest seta
    refs = [c for c in sib.values() if c["srot"] > 0]
    rc = min(refs or list(sib.values()), key=lambda c: (c["seta"], c["kr"]))
    base_seta, base_srot = rc["seta"], rc["srot"]
    modes = sorted({k[0] for k in sib})

    setas = np.logspace(0, 2, args.n_points)
    srots = np.linspace(0, 1.25, args.n_points)

    # continuous predictions (n-free input -> all slots per scan point)
    def sweep(scan_vals, axis):
        curves = {n: {"g": [], "o": []} for n in modes}
        for v in scan_vals:
            rs = (v / base_seta) if axis == "res" else 1.0
            ros = (v / base_srot if base_srot > 0 else 0.0) if axis == "rot" else 1.0
            out = C.forward(model, rc, ck, device, res_scale=rs, rot_scale=ros)
            T = C.target_stats(ck, ri)
            for n in modes:
                s = C.slot_index(ri, n)
                curves[n]["g"].append(float(out["gamma"][0, s].cpu()) * T["gamma_std"] + T["gamma_mean"])
                curves[n]["o"].append(float(out["omega"][0, s].cpu()) * T["omega_std"] + T["omega_mean"])
        return curves

    res_curves = sweep(setas, "res")
    rot_curves = sweep(srots, "rot")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    (ax_gs, ax_gr), (ax_os, ax_or) = axes

    for n in modes:
        c = COLORS[n]
        ax_gs.plot(setas, np.clip(res_curves[n]["g"], 1e-8, None), "-", color=c, label=f"n={n}")
        ax_os.plot(setas, res_curves[n]["o"], "-", color=c, label=f"n={n}")
        ax_gr.plot(srots, np.clip(rot_curves[n]["g"], 1e-8, None), "-", color=c, label=f"n={n}")
        ax_or.plot(srots, rot_curves[n]["o"], "-", color=c, label=f"n={n}")
        # MARS-F ground truth: resistivity scan = fixed kr (rc.kr), vary ke
        gt_res = [(s["seta"], s["growth_rate"], s["frequency"]) for (nn, ke, kr), s in sib.items()
                  if nn == n and kr == rc["kr"]]
        gt_rot = [(s["srot"], s["growth_rate"], s["frequency"]) for (nn, ke, kr), s in sib.items()
                  if nn == n and ke == rc["ke"]]
        for xs, g, o in gt_res:
            ax_gs.plot(xs, g, "o", color=c, mec="k", ms=6)
            ax_os.plot(xs, o, "o", color=c, mec="k", ms=6)
        for xs, g, o in gt_rot:
            ax_gr.plot(xs, g, "o", color=c, mec="k", ms=6)
            ax_or.plot(xs, o, "o", color=c, mec="k", ms=6)

    for ax in (ax_gs, ax_os):
        ax.set_xscale("log"); ax.set_xlabel("resistivity scale (xSpitzer)")
    for ax in (ax_gr, ax_or):
        ax.set_xlabel("rotation amplitude (xexperimental)")
    ax_gs.set_yscale("log"); ax_gr.set_yscale("log")
    ax_gs.set_ylabel("gamma*tau_A"); ax_gr.set_ylabel("gamma*tau_A")
    ax_os.set_ylabel("omega*tau_A"); ax_or.set_ylabel("omega*tau_A")
    ax_gs.set_title("gamma vs resistivity"); ax_gr.set_title("gamma vs rotation")
    ax_os.set_title("omega vs resistivity"); ax_or.set_title("omega vs rotation")
    for ax in axes.ravel():
        ax.legend(fontsize=7)
    fig.suptitle(f"{args.model.upper()} unified — 1D sweeps  {args.root}  shot {shot} km={km}  "
                 f"(lines=surrogate, markers=MARS-F)", fontsize=11)
    fig.tight_layout()
    out = args.out or str(HERE / "figures" / f"sweep_{args.model}_{args.root}_{shot}_km{km}.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved {out}  (shot={shot} km={km} modes={modes})")


if __name__ == "__main__":
    main()
