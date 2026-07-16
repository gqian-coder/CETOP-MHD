#!/usr/bin/env python3
"""A/B the paper's DYNAMIC Doppler head vs our (learnable / fixed) edge-Doppler, 4-split.

Three omega-reparameterization variants on the identical 5-layer + relative-gamma recipe;
all reconstruct omega_lab = omega_plasma + n * (sum_j w_j Omega_j)/sigma_omega, differing only
in how the 50 rotation weights w_j are produced:

  dynamic        paper's design: per-SAMPLE weights from a head  z -> Linear(h,64) -> ReLU ->
                 Linear(64,50) -> softmax; the final linear layer is ZERO-INIT and its bias is
                 EDGE-BIASED (bias[48] = -0.5, -5.0 elsewhere) so the softmax starts peaked at
                 the edge surface (stable startup) and then adapts, input-conditioned.
  learn_edge     ours, LEARNABLE: a single global 50-vector, edge-initialized (outer 5 = 1/5),
                 learnable=True — one shared weighting the data may adapt (not per-sample).
  edge_fixed     ours, DEPLOYED: the same global edge vector, frozen (learnable=False).

Recipe: HIDDEN=[128,1024,512,1024,512], fixarch_option2 HPs, relative-gamma (w=3,eps=0.01),
400 ep + EMA 0.99, 4 group splits. Reports per-target R2 (focus: Root1/Root2 omega) + mean10.
"""
from __future__ import annotations
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from marsai import io
from marsai.dataset import fit_drive_stats, fit_profile_stats, fit_target_stats
from marsai.multimode import UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats
from scripts.doppler_5layer import (DopplerUnifiedMLP, step_loss, base_loss, test_metrics,
                                    slot_vec, _collate, N_OF_SLOT, N_EDGE, IN_DIM, TARGETS, HP)

HIDDEN = (128, 1024, 512, 1024, 512)
EDGE_IDX = 48


class DynamicDopplerUnifiedMLP(DopplerUnifiedMLP):
    """Paper's dynamic Doppler head: per-sample softmax weights over the 50 rotation
    surfaces, from z -> Linear(h,64) -> ReLU -> Linear(64,50); final layer zero-init +
    edge-biased bias so the softmax starts peaked at EDGE_IDX (stable startup)."""

    def __init__(self, in_dim, *, rot_mean, rot_std, omega_std_slots, n_slots,
                 hidden=HIDDEN, dropout=0.0, edge_idx=EDGE_IDX):
        # parent builds the shared encoder + per-root heads + doppler buffers; doppler_w
        # (a buffer here) is unused by this subclass — the weights come from dop_head.
        super().__init__(in_dim, rot_mean=rot_mean, rot_std=rot_std,
                         omega_std_slots=omega_std_slots, n_slots=n_slots,
                         hidden=hidden, dropout=dropout, w_init=None, learnable=False)
        h = hidden[-1]
        self.dop_head = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, 50))
        last = self.dop_head[-1]
        nn.init.zeros_(last.weight)                       # stable startup: output = bias only
        with torch.no_grad():
            last.bias.fill_(-5.0); last.bias[edge_idx] = -0.5   # softmax(bias) peaks at edge

    def forward(self, batch):
        B = batch["scalars"].shape[0]
        z = self.encoder(self._flatten(batch))
        g, o, X1, Bn, Bp = [], [], [], [], []
        for r in range(self.n_roots):
            s = self.root_scalar[r](z).view(B, self.n_modes, 2)
            g.append(s[..., 0]); o.append(s[..., 1])
            X1.append(self.root_x1[r](z).view(B, self.n_modes, self.x1_len))
            Bn.append(self.root_bn[r](z).view(B, self.n_modes, self.wall_len))
            Bp.append(self.root_bp[r](z).view(B, self.n_modes, self.wall_len))
        gamma = torch.cat(g, 1); omega_plasma = torch.cat(o, 1)
        X1 = torch.cat(X1, 1); bn = torch.cat(Bn, 1); bp = torch.cat(Bp, 1)
        Bwall = torch.stack([bn, bp], dim=2)
        w = torch.softmax(self.dop_head(z), dim=-1)          # (B,50) per-sample, >=0, sum=1
        rot_phys = batch["drive"][:, 1, :] * self.rot_std + self.rot_mean
        D = (rot_phys * w).sum(dim=-1)                       # (B,)
        dop_z = self.n_slots.view(1, -1) * D.view(-1, 1) / self.omega_std_slots.view(1, -1)
        omega = omega_plasma + dop_z
        return {"gamma": gamma, "omega": omega, "omega_plasma": omega_plasma,
                "X1": X1, "Bwall": Bwall}


def build(variant, ds_stats, ts, device):
    kw = dict(rot_mean=float(ds_stats.mean[1]), rot_std=float(ds_stats.std[1]),
              omega_std_slots=slot_vec(ts, "omega_std"), n_slots=N_OF_SLOT,
              hidden=HIDDEN, dropout=HP["dropout"])
    edge = np.zeros(50, np.float32); edge[-N_EDGE:] = 1.0 / N_EDGE
    if variant == "dynamic":
        return DynamicDopplerUnifiedMLP(IN_DIM, **kw).to(device)
    if variant == "learn_edge":
        return DopplerUnifiedMLP(IN_DIM, w_init=edge, learnable=True, **kw).to(device)
    if variant == "edge_fixed":
        return DopplerUnifiedMLP(IN_DIM, w_init=edge, learnable=False, **kw).to(device)
    raise ValueError(variant)


def train_variant(variant, ds_tr, ds_va, ds_stats, ts, device, epochs, ema_decay):
    torch.manual_seed(0); np.random.seed(0)
    model = build(variant, ds_stats, ts, device)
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
    return model, sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="common_split_8020,split_v1,split_v2,split_v3")
    ap.add_argument("--variants", default="dynamic,learn_edge,edge_fixed")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--out", default="runs/dop_dynamic_ab")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    variants = args.variants.split(",")

    df = io.index_dataset(["dataset/Root1", "dataset/Root2"]); df = df[df["is_valid"]]
    for split in args.splits.split(","):
        tr, va, te = split_by_csv(df, f"runs/{split}.csv")
        ss, ds_, ps = fit_eq_scalar_stats(tr), fit_drive_stats(tr), fit_profile_stats(tr)
        ts = {1: fit_target_stats(tr[tr.root == "Root1"]), 2: fit_target_stats(tr[tr.root == "Root2"])}
        mk = lambda d: UnifiedGroupDataset(d, scalar_stats=ss, drive_stats=ds_, prof_in_stats=ps, target_stats=ts)
        ds_tr, ds_va, ds_te = mk(tr), mk(va), mk(te)
        for variant in variants:
            t0 = time.time()
            model, npar = train_variant(variant, ds_tr, ds_va, ds_, ts, dev, args.epochs, args.ema)
            metrics = test_metrics(model, ds_te, ts, dev)
            allv = [metrics[f"Root{r}"][f"{t}_R2"] for r in (1, 2) for t in TARGETS]
            rec = {"split": split, "variant": variant, "n_params": npar,
                   "mean10_R2": round(float(np.nanmean(allv)), 4), "wall_s": round(time.time() - t0, 1),
                   "test": metrics}
            (out / f"{split}__{variant}.json").write_text(json.dumps(rec, indent=2))
            r1, r2_ = metrics["Root1"], metrics["Root2"]
            print(f"[{split}/{variant}] {rec['wall_s']:.0f}s np={npar} mean10={rec['mean10_R2']:.4f} "
                  f"| R1 omega={r1['omega_R2']:.4f} | R2 omega={r2_['omega_R2']:.4f}", flush=True)

    agg = {}
    for variant in variants:
        recs = [json.loads((out / f"{s}__{variant}.json").read_text()) for s in args.splits.split(",")]
        cells = {}
        for r in (1, 2):
            for t in TARGETS:
                v = [x for x in (rc["test"][f"Root{r}"][f"{t}_R2"] for rc in recs) if not np.isnan(x)]
                cells[f"R{r}_{t}"] = [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
        m10 = [rc["mean10_R2"] for rc in recs]
        agg[variant] = {"n_params": recs[0]["n_params"],
                        "mean10_R2": [round(float(np.mean(m10)), 4), round(float(np.std(m10)), 4)],
                        "cells": cells}
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print("\n=== 4-split A/B (test R2) ===")
    print(f"{'variant':<12}{'params':<10}{'R1 omega':<18}{'R2 omega':<18}{'mean10':<16}")
    for v in variants:
        a = agg[v]
        print(f"{v:<12}{a['n_params']/1e6:.2f}M     "
              f"{a['cells']['R1_omega'][0]:.4f}±{a['cells']['R1_omega'][1]:.4f}   "
              f"{a['cells']['R2_omega'][0]:.4f}±{a['cells']['R2_omega'][1]:.4f}   "
              f"{a['mean10_R2'][0]:.4f}±{a['mean10_R2'][1]:.4f}")


if __name__ == "__main__":
    main()
