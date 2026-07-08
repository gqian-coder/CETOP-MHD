#!/usr/bin/env python3
"""Capacity study with the latest loss (eps-floored relative-gamma + edge-Doppler omega),
linear per-root gamma normalization, over a UNIFORM-WIDTH [w,w,w,w] family (fixed depth
n_layers=4; h_last=w scales with capacity -- NOT held constant).

8 width points spanning ~0.15M..4.1M params, each trained on the 4 group splits with an
identical recipe (fixarch_option2 HPs, 400 ep + EMA 0.99) so accuracy differences reflect
capacity only. Reports per-width 4-split mean R2 (10 cells) and plots R2 vs params.

  PYTHONPATH=. python scripts/capacity_doppler_5layer.py --device cuda:0 --out runs/cap_dop
"""
from __future__ import annotations
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from marsai import io
from marsai.dataset import EQ_DIM, fit_drive_stats, fit_profile_stats, fit_target_stats
from marsai.multimode import (UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats, N_SLOTS)
# reuse the validated edge-Doppler model + relative-gamma loss + eval
from scripts.doppler_5layer import (DopplerUnifiedMLP, step_loss, test_metrics, base_loss,
                                    slot_vec, _collate, N_OF_SLOT, N_EDGE, IN_DIM, TARGETS, HP)

WIDTHS = [32, 96, 224, 384, 512, 640, 832, 992]     # uniform [w]*4 -> ~0.15..4.1M params
N_LAYERS = 4

label_fontSize = 12
legend_fontSize = 14
def build_edge_doppler(w, ds_stats, ts, device):
    """5-layer->L=4 uniform DopplerUnifiedMLP with a FIXED edge-weighted rotation reference."""
    w_init = np.zeros(50, np.float32); w_init[-N_EDGE:] = 1.0 / N_EDGE   # edge-Doppler
    return DopplerUnifiedMLP(
        IN_DIM, rot_mean=float(ds_stats.mean[1]), rot_std=float(ds_stats.std[1]),
        omega_std_slots=slot_vec(ts, "omega_std"), n_slots=N_OF_SLOT,
        hidden=(w,) * N_LAYERS, dropout=HP["dropout"], w_init=w_init, learnable=False).to(device)


def train_one(w, ds_tr, ds_va, ds_stats, ts, device, epochs, ema_decay):
    torch.manual_seed(0); np.random.seed(0)
    model = build_edge_doppler(w, ds_stats, ts, device)
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    dl_tr = DataLoader(ds_tr, batch_size=HP["batch"], shuffle=True, collate_fn=_collate)
    dl_va = DataLoader(ds_va, batch_size=128, collate_fn=_collate)
    gm_t = torch.tensor(slot_vec(ts, "gamma_mean"), device=device)
    gs_t = torch.tensor(slot_vec(ts, "gamma_std"), device=device)
    ema = copy.deepcopy(model.state_dict()); warm = HP["warmup"]
    best_va = float("inf"); best_state = copy.deepcopy(ema)
    for ep in range(1, epochs + 1):
        if ep <= warm:
            for g in opt.param_groups:
                g["lr"] = HP["lr"] * ep / max(1, warm)
        model.train()
        for b in dl_tr:
            opt.zero_grad(); loss = step_loss(model, b, device, gm_t, gs_t)
            loss.backward(); opt.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].mul_(ema_decay).add_(v, alpha=1 - ema_decay) \
                        if v.dtype.is_floating_point else ema[k].copy_(v)
        backup = copy.deepcopy(model.state_dict()); model.load_state_dict(ema); model.eval()
        with torch.no_grad():
            vl = float(np.mean([base_loss(model({k: v.to(device) for k, v in b.items()}),
                                          {k: v.to(device) for k, v in b.items()},
                                          b["mask"].to(device)).item() for b in dl_va]))
        if ep > warm:
            sched.step(vl)
            if vl < best_va:
                best_va = vl; best_state = copy.deepcopy(ema)
        model.load_state_dict(backup)
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, best_va, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="common_split_8020,split_v1,split_v2,split_v3")
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--out", default="runs/cap_dop")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    widths = [int(x) for x in args.widths.split(",")]

    df = io.index_dataset(["dataset/Root1", "dataset/Root2"]); df = df[df["is_valid"]]
    for split in args.splits.split(","):
        tr, va, te = split_by_csv(df, f"runs/{split}.csv")
        ss, ds_, ps = fit_eq_scalar_stats(tr), fit_drive_stats(tr), fit_profile_stats(tr)
        ts = {1: fit_target_stats(tr[tr.root == "Root1"]),
              2: fit_target_stats(tr[tr.root == "Root2"])}
        mk = lambda d: UnifiedGroupDataset(d, scalar_stats=ss, drive_stats=ds_,
                                           prof_in_stats=ps, target_stats=ts)
        ds_tr, ds_va, ds_te = mk(tr), mk(va), mk(te)
        for w in widths:
            t0 = time.time()
            model, bva, npar = train_one(w, ds_tr, ds_va, ds_, ts, dev, args.epochs, args.ema)
            metrics = test_metrics(model, ds_te, ts, dev)
            allv = [metrics[f"Root{r}"][f"{t}_R2"] for r in (1, 2) for t in TARGETS]
            mean10 = float(np.nanmean(allv))
            rec = {"split": split, "width": w, "n_params": npar, "mean10_R2": round(mean10, 4),
                   "best_val_loss": bva, "wall_s": round(time.time() - t0, 1), "test": metrics}
            (out / f"{split}__w{w}.json").write_text(json.dumps(rec, indent=2))
            r1, r2_ = metrics["Root1"], metrics["Root2"]
            print(f"[{split}/w{w} ({npar/1e6:.2f}M)] {rec['wall_s']:.0f}s mean10={mean10:.4f} "
                  f"R1 g{r1['gamma_R2']:.3f} o{r1['omega_R2']:.3f} | "
                  f"R2 g{r2_['gamma_R2']:.3f} o{r2_['omega_R2']:.3f} X{r2_['X1_R2']:.3f}", flush=True)

    # aggregate per width over splits
    agg = {}
    for w in widths:
        recs = [json.loads((out / f"{s}__w{w}.json").read_text()) for s in args.splits.split(",")]
        npar = recs[0]["n_params"]
        m10 = [rc["mean10_R2"] for rc in recs]
        cells = {}
        for r in (1, 2):
            for t in TARGETS:
                v = [rc["test"][f"Root{r}"][f"{t}_R2"] for rc in recs]
                v = [x for x in v if not np.isnan(x)]
                cells[f"R{r}_{t}"] = [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
        agg[str(w)] = {"n_params": npar,
                       "mean10_R2": [round(float(np.mean(m10)), 4), round(float(np.std(m10)), 4)],
                       "cells": cells}
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print("\n=== capacity curve (4-split mean10 R2) ===")
    for w in widths:
        a = agg[str(w)]
        print(f"  w={w:>4} ({a['n_params']/1e6:.2f}M)  mean10={a['mean10_R2'][0]:.4f} ± {a['mean10_R2'][1]:.4f}")

    # plot R2 vs params
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        P = [agg[str(w)]["n_params"] / 1e6 for w in widths]
        Y = [agg[str(w)]["mean10_R2"][0] for w in widths]
        E = [agg[str(w)]["mean10_R2"][1] for w in widths]
        R2g = [agg[str(w)]["cells"]["R2_gamma"][0] for w in widths]
        R2X = [agg[str(w)]["cells"]["R2_X1"][0] for w in widths]
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.errorbar(P, Y, yerr=E, marker="o", lw=2, capsize=3, label="mean over 10 cells")
        ax.plot(P, R2g, "s--", alpha=0.7, label="Root2 $\\gamma$")
        ax.plot(P, R2X, "^--", alpha=0.7, label="Root2 X1")
        ax.set_xscale("log")
        ax.set_xlabel("parameters (M)"); ax.set_ylabel("test $R^2$")
        # ax.set_title("Capacity curve — edge-Doppler + relative-$\\gamma$, uniform [w]$\\times$4")
        ax.grid(alpha=0.3); ax.legend(fontsize=legend_fontSize)
        fig.tight_layout(); fig.savefig(out / "capacity_curve.png", dpi=140)
        print(f"\nsaved {out/'capacity_curve.png'}")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
