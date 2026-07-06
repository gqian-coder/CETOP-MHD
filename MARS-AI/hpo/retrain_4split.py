#!/usr/bin/env python3
"""Phase 6 — confirm the HPO Option-2 winner against the hand-tuned baseline.

Retrains the unified MLP at the FULL recipe (400 epochs, EMA 0.99, ReduceLROnPlateau,
best-val checkpoint) for two configurations, on each of the 4 group splits, and reports
per-root R2 on the untouched TEST set.

  hpo_winner : hidden [512,1024,512], lr 3.49e-3, wd 4.6e-6, dropout 0.05, batch 23, warmup 36
  baseline   : hidden [512,512,256,256], lr 2e-3, wd 1e-4, dropout 0.1, batch 64, warmup 20

Usage (run two instances on two GPUs to halve wall-time, then aggregate):
  PYTHONPATH=. python hpo/retrain_4split.py --splits common_split_8020,split_v1 --device cuda:0 --out runs/phase6
  PYTHONPATH=. python hpo/retrain_4split.py --splits split_v2,split_v3 --device cuda:1 --out runs/phase6
"""
from __future__ import annotations
import argparse, copy, json, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from marsai import io
from marsai.dataset import EQ_DIM, fit_drive_stats, fit_profile_stats, fit_target_stats
from marsai.multimode import (UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats,
                              masked_mse, N_SLOTS)
from marsai.mlp_baseline import SharedEncoderMLPUnified

IN_DIM = 2 * 50 + 3 * 50 + 2 * 50 + EQ_DIM          # 353
TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")

CONFIGS = {
    # ── §12 fixarch winners (each architecture at its own optimal training HPs) ──
    "presets_fix": dict(hidden=(1024, 512, 256, 256), lr=9.512029689475e-4, weight_decay=3.5411722444e-6,
                        dropout=0.0, batch=72, warmup=38),
    "option1_fix": dict(hidden=(1024, 1024), lr=3.1075755913488e-3, weight_decay=4.32050561518e-6,
                        dropout=0.0, batch=45, warmup=13),
    "option2_fix": dict(hidden=(128, 1024, 512, 1024, 512), lr=1.337779922714e-3, weight_decay=1.35342667e-6,
                        dropout=0.0, batch=106, warmup=19),
    "baseline":    dict(hidden=(512, 512, 256, 256), lr=2e-3, weight_decay=1e-4,
                        dropout=0.1, batch=64, warmup=20),
    # ── §13 iso-param narrowing shape scaled to 2.2M (training HPs from HP search) ──
    "isoparam_narrowing": dict(hidden=(1408, 704, 352, 352), lr=0.0, weight_decay=0.0,
                               dropout=0.0, batch=64, warmup=20),   # lr/wd filled after fixarch search
    # ── §13 capacity ladder: 2-layer uniform [k,k] at ~{0.5, 1, 2.2, 3, 4}M params ──
    # Training HPs fixed at option1_fix values (the robust reference for ~2.2M models)
    "cap_0p5M_288":  dict(hidden=(288, 288),   lr=3.1075755913488e-3, weight_decay=4.32050561518e-6,
                          dropout=0.0, batch=45, warmup=13),   # 488,866 params
    "cap_1M_576":    dict(hidden=(576, 576),   lr=3.1075755913488e-3, weight_decay=4.32050561518e-6,
                          dropout=0.0, batch=45, warmup=13),   # 1,025,410 params
    "cap_2p2M_1024": dict(hidden=(1024, 1024), lr=3.1075755913488e-3, weight_decay=4.32050561518e-6,
                          dropout=0.0, batch=45, warmup=13),   # 2,189,762 params (= option1_fix)
    "cap_3M_1280":   dict(hidden=(1280, 1280), lr=3.1075755913488e-3, weight_decay=4.32050561518e-6,
                          dropout=0.0, batch=45, warmup=13),   # 3,035,330 params
    "cap_4M_1536":   dict(hidden=(1536, 1536), lr=3.1075755913488e-3, weight_decay=4.32050561518e-6,
                          dropout=0.0, batch=45, warmup=13),   # 4,011,970 params
}
_collate = lambda items: {k: torch.stack([it[k] for it in items], 0) for k in items[0]}


def r2(g, p):
    g, p = np.asarray(g, float).ravel(), np.asarray(p, float).ravel()
    return float(1 - np.sum((g - p) ** 2) / np.sum((g - g.mean()) ** 2)) \
        if len(g) > 1 and g.std() > 0 else float("nan")


def slot_vec(ts, attr):
    return np.array([getattr(ts[1 if s < 3 else 2], attr) for s in range(N_SLOTS)], np.float32)


def step_loss(model, batch, device):
    b = {k: v.to(device) for k, v in batch.items()}; m = b["mask"]
    out = model(b)
    return (masked_mse(out["gamma"], b["gamma"], m)
            + masked_mse(out["omega"], b["omega"], m)
            + masked_mse(out["log_X1n"], b["log_X1n"], m)
            + masked_mse(out["X1"], b["X1"], m)
            + masked_mse(out["Bwall"][:, :, 0], b["Bwall"][:, :, 0], m)
            + masked_mse(out["Bwall"][:, :, 1], b["Bwall"][:, :, 1], m))


@torch.no_grad()
def test_metrics(model, ds, ts, device):
    model.eval()
    S = {t: (slot_vec(ts, f"{t}_mean"), slot_vec(ts, f"{t}_std")) for t in TARGETS}
    cells = {r: {t: {"g": [], "p": []} for t in TARGETS} for r in (1, 2)}
    for b in DataLoader(ds, batch_size=128, collate_fn=_collate):
        bd = {k: v.to(device) for k, v in b.items()}; out = model(bd)
        m = b["mask"].numpy()
        de = {"gamma": (out["gamma"].cpu().numpy(), b["gamma"].numpy()),
              "omega": (out["omega"].cpu().numpy(), b["omega"].numpy()),
              "X1": (out["X1"].cpu().numpy(), b["X1"].numpy()),
              "Bn": (out["Bwall"][:, :, 0].cpu().numpy(), b["Bwall"][:, :, 0].numpy()),
              "Bp": (out["Bwall"][:, :, 1].cpu().numpy(), b["Bwall"][:, :, 1].numpy())}
        for r in (1, 2):
            for s in range((r - 1) * 3, (r - 1) * 3 + 3):
                pres = m[:, s] > 0
                if not pres.any():
                    continue
                for t in TARGETS:
                    mean, std = S[t]
                    pp = de[t][0][pres, s] * std[s] + mean[s]
                    gg = de[t][1][pres, s] * std[s] + mean[s]
                    cells[r][t]["p"] += list(np.ravel(pp)); cells[r][t]["g"] += list(np.ravel(gg))
    out = {}
    for r in (1, 2):
        out[f"Root{r}"] = {f"{t}_R2": r2(cells[r][t]["g"], cells[r][t]["p"]) for t in TARGETS}
    return out


def train_eval(cfg, ds_tr, ds_va, ds_te, ts, device, epochs, ema_decay):
    torch.manual_seed(0); np.random.seed(0)
    model = SharedEncoderMLPUnified(IN_DIM, hidden=tuple(cfg["hidden"]),
                                    dropout=cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["batch"], shuffle=True, collate_fn=_collate)
    dl_va = DataLoader(ds_va, batch_size=128, collate_fn=_collate)
    ema = copy.deepcopy(model.state_dict())
    warm = cfg["warmup"]; best_va = float("inf"); best_state = copy.deepcopy(ema)

    for ep in range(1, epochs + 1):
        if ep <= warm:
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * ep / max(1, warm)
        model.train()
        for b in dl_tr:
            opt.zero_grad(); loss = step_loss(model, b, device); loss.backward(); opt.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].mul_(ema_decay).add_(v, alpha=1 - ema_decay) \
                        if v.dtype.is_floating_point else ema[k].copy_(v)
        # validate on EMA weights
        backup = copy.deepcopy(model.state_dict()); model.load_state_dict(ema); model.eval()
        with torch.no_grad():
            vl = float(np.mean([step_loss(model, b, device).item() for b in dl_va]))
        if ep > warm:
            sched.step(vl)
            if vl < best_va:
                best_va = vl; best_state = copy.deepcopy(ema)
        model.load_state_dict(backup)

    model.load_state_dict(best_state)
    return test_metrics(model, ds_te, ts, device), best_va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="common_split_8020,split_v1,split_v2,split_v3")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--out", default="runs/phase6")
    ap.add_argument("--configs", default=None,
                    help="comma list of CONFIGS keys to run (default: all)")
    ap.add_argument("--config-json", default=None,
                    help="path to a JSON file with a single config "
                         "{name, hidden, lr, weight_decay, dropout, batch, warmup} to run")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if args.config_json:
        cj = json.load(open(args.config_json))
        name = cj.pop("name")
        cj["hidden"] = tuple(cj["hidden"])
        active = {name: cj}
    else:
        active = {k: v for k, v in CONFIGS.items()
                  if args.configs is None or k in args.configs.split(",")}

    df = io.index_dataset(["dataset/Root1", "dataset/Root2"]); df = df[df["is_valid"]]
    for split in args.splits.split(","):
        tr, va, te = split_by_csv(df, f"runs/{split}.csv")
        ss, ds, ps = fit_eq_scalar_stats(tr), fit_drive_stats(tr), fit_profile_stats(tr)
        ts = {1: fit_target_stats(tr[tr.root == "Root1"]), 2: fit_target_stats(tr[tr.root == "Root2"])}
        mk = lambda d: UnifiedGroupDataset(d, scalar_stats=ss, drive_stats=ds,
                                           prof_in_stats=ps, target_stats=ts)
        ds_tr, ds_va, ds_te = mk(tr), mk(va), mk(te)
        for name, cfg in active.items():
            t0 = time.time()
            metrics, bva = train_eval(cfg, ds_tr, ds_va, ds_te, ts, dev, args.epochs, args.ema)
            rec = {"split": split, "config": name, "best_val_loss": bva,
                   "wall_s": round(time.time() - t0, 1), "test": metrics}
            (out / f"{split}__{name}.json").write_text(json.dumps(rec, indent=2))
            r1 = metrics["Root1"]; r2_ = metrics["Root2"]
            print(f"[{split}/{name}] {rec['wall_s']:.0f}s  "
                  f"R1 g{r1['gamma_R2']:.3f} o{r1['omega_R2']:.3f} X{r1['X1_R2']:.3f} "
                  f"Bn{r1['Bn_R2']:.3f} Bp{r1['Bp_R2']:.3f} | "
                  f"R2 g{r2_['gamma_R2']:.3f} o{r2_['omega_R2']:.3f} X{r2_['X1_R2']:.3f} "
                  f"Bn{r2_['Bn_R2']:.3f} Bp{r2_['Bp_R2']:.3f}", flush=True)


if __name__ == "__main__":
    main()
