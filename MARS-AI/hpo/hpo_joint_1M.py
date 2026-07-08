#!/usr/bin/env python3
"""Joint DeepHyper (CBO) search at a FIXED ~1M parameter budget: search the model
architecture (depth n_layers + width-distribution shape, auto-scaled to ~1M params)
AND the training hyperparameters, jointly, under the latest recipe
(edge-Doppler omega + eps-floored relative-gamma loss, linear per-root gamma, no log_X1n).

Objective: mean held-out VAL R2 over the 10 cells {gamma,omega,X1,Bn,Bp} x {Root1,Root2}
on the common 80/20 split (RAW weights during search). Test never touched during search;
the top-k configs are then retrained at the full recipe (400 ep + EMA) across the 4 group
splits and ranked on held-out test.

Run with the deephyper env:
  PYTHONPATH=. /home/qg7/qgenv/bin/python scripts/hpo_joint_1M.py \
      --max-evals 40 --search-epochs 150 --topk 3 --out runs/hpo_joint1M
"""
from __future__ import annotations
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from deephyper.hpo import HpProblem, CBO
from deephyper.evaluator import Evaluator
from deephyper.stopper import SuccessiveHalvingStopper

from marsai import io
from marsai.dataset import EQ_DIM, fit_drive_stats, fit_profile_stats, fit_target_stats
from marsai.multimode import (UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats,
                              masked_mse, N_SLOTS)
from scripts.doppler_5layer import (DopplerUnifiedMLP, N_OF_SLOT, N_EDGE, IN_DIM,
                                    GAMMA_REL_W, GAMMA_REL_EPS)

TARGET_PARAMS = 1_000_000
SPLIT_CSV = "runs/common_split_8020.csv"
ALL_SPLITS = ["common_split_8020", "split_v1", "split_v2", "split_v3"]
TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")
SHAPES = ["uniform", "narrowing", "widening", "diamond", "hourglass"]
_NGPU = torch.cuda.device_count()


# ── architecture: shape -> relative widths -> scale to ~1M params (exact formula) ──
def nparams(hidden):
    P = 356 * hidden[0]
    for k in range(1, len(hidden)):
        P += hidden[k - 1] * hidden[k] + 3 * hidden[k]
    return P + 640 * hidden[-1] + 117820          # + two-root heads (verified exact)


def ratios(L, shape):
    idx = np.arange(L)
    if shape == "uniform":     r = np.ones(L)
    elif shape == "narrowing": r = 0.6 ** idx
    elif shape == "widening":  r = 0.6 ** (L - 1 - idx)
    else:
        mid = (L - 1) / 2.0; d = np.abs(idx - mid) / max(mid, 1e-9)
        r = (1.0 - 0.5 * d) if shape == "diamond" else (0.5 + 0.5 * d)   # diamond=fat middle
    return r / r.max()


def hidden_at_1M(L, shape, target=TARGET_PARAMS):
    r = ratios(L, shape); lo, hi = 1.0, 6000.0
    for _ in range(45):
        s = (lo + hi) / 2
        hid = [max(8, int(round(s * ri / 8)) * 8) for ri in r]
        (lo, hi) = (s, hi) if nparams(hid) < target else (lo, s)
    hid = tuple(max(8, int(round(((lo + hi) / 2) * ri / 8)) * 8) for ri in r)
    return hid, nparams(hid)


# ── data + stats for the SEARCH split (fit once per process) ──
print("[setup] indexing dataset + fitting stats ...", flush=True)
_DF = io.index_dataset(["dataset/Root1", "dataset/Root2"]); _DF = _DF[_DF["is_valid"]]
_TR, _VA, _TE = split_by_csv(_DF, SPLIT_CSV)
_SS, _DS, _PS = fit_eq_scalar_stats(_TR), fit_drive_stats(_TR), fit_profile_stats(_TR)
_TS = {1: fit_target_stats(_TR[_TR.root == "Root1"]), 2: fit_target_stats(_TR[_TR.root == "Root2"])}
_mk = lambda d: UnifiedGroupDataset(d, scalar_stats=_SS, drive_stats=_DS, prof_in_stats=_PS, target_stats=_TS)
_DS_TR, _DS_VA = _mk(_TR), _mk(_VA)
_collate = lambda items: {k: torch.stack([it[k] for it in items], 0) for k in items[0]}


def slot_vec(ts, attr):
    return np.array([getattr(ts[1 if s < 3 else 2], attr) for s in range(N_SLOTS)], np.float32)


_STATS = {t: (slot_vec(_TS, f"{t}_mean"), slot_vec(_TS, f"{t}_std")) for t in TARGETS}
print(f"[setup] groups tr/va/te={len(_DS_TR)}/{len(_DS_VA)}/{len(_mk(_TE))} ngpu={_NGPU}", flush=True)


def r2(g, p):
    g, p = np.asarray(g, float).ravel(), np.asarray(p, float).ravel()
    return float(1 - np.sum((g - p) ** 2) / np.sum((g - g.mean()) ** 2)) if len(g) > 1 and g.std() > 0 else float("nan")


def build_edge_doppler(hidden, dropout, ss_mean, ss_std, omega_std_slots, device):
    w_init = np.zeros(50, np.float32); w_init[-N_EDGE:] = 1.0 / N_EDGE
    return DopplerUnifiedMLP(IN_DIM, rot_mean=ss_mean, rot_std=ss_std,
                             omega_std_slots=omega_std_slots, n_slots=N_OF_SLOT,
                             hidden=hidden, dropout=dropout, w_init=w_init, learnable=False).to(device)


def rel_gamma_loss(model, bd, m, gm_t, gs_t):
    out = model(bd)
    total = (masked_mse(out["gamma"], bd["gamma"], m) + masked_mse(out["omega"], bd["omega"], m)
             + masked_mse(out["X1"], bd["X1"], m)
             + masked_mse(out["Bwall"][:, :, 0], bd["Bwall"][:, :, 0], m)
             + masked_mse(out["Bwall"][:, :, 1], bd["Bwall"][:, :, 1], m))
    g_pr = out["gamma"] * gs_t + gm_t; g_gt = bd["gamma"] * gs_t + gm_t
    relsq = (g_pr - g_gt) ** 2 / (g_gt ** 2 + GAMMA_REL_EPS ** 2)
    return total + GAMMA_REL_W * (relsq * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def val_meanR2(model, device, ds=None):
    model.eval(); ds = ds if ds is not None else _DS_VA
    cells = {r: {t: {"g": [], "p": []} for t in TARGETS} for r in (1, 2)}
    for b in DataLoader(ds, batch_size=128, collate_fn=_collate):
        bd = {k: v.to(device) for k, v in b.items()}; out = model(bd); m = b["mask"].numpy()
        de = {"gamma": out["gamma"].cpu().numpy(), "omega": out["omega"].cpu().numpy(),
              "X1": out["X1"].cpu().numpy(), "Bn": out["Bwall"][:, :, 0].cpu().numpy(),
              "Bp": out["Bwall"][:, :, 1].cpu().numpy()}
        gt = {"gamma": b["gamma"].numpy(), "omega": b["omega"].numpy(), "X1": b["X1"].numpy(),
              "Bn": b["Bwall"][:, :, 0].numpy(), "Bp": b["Bwall"][:, :, 1].numpy()}
        for r in (1, 2):
            for s in range((r - 1) * 3, (r - 1) * 3 + 3):
                pres = m[:, s] > 0
                if not pres.any():
                    continue
                for t in TARGETS:
                    mean, std = _STATS[t]
                    cells[r][t]["p"] += list((de[t][pres, s] * std[s] + mean[s]).ravel())
                    cells[r][t]["g"] += list((gt[t][pres, s] * std[s] + mean[s]).ravel())
    per = {f"R{r}_{t}": r2(cells[r][t]["g"], cells[r][t]["p"]) for r in (1, 2) for t in TARGETS}
    vals = [v for v in per.values() if not np.isnan(v)]
    return float(np.mean(vals)), per


def make_run(search_epochs, eval_every):
    ss_mean, ss_std = float(_DS.mean[1]), float(_DS.std[1])
    omega_std_slots = slot_vec(_TS, "omega_std")
    gm_t0 = slot_vec(_TS, "gamma_mean"); gs_t0 = slot_vec(_TS, "gamma_std")

    async def run(job):
        prm = job.parameters
        dev = "cuda:0" if _NGPU else "cpu"          # serial evaluator: single worker
        torch.manual_seed(0); np.random.seed(0)
        hidden, npar = hidden_at_1M(int(prm["n_layers"]), prm["shape"])
        model = build_edge_doppler(hidden, float(prm["dropout"]), ss_mean, ss_std,
                                   omega_std_slots, dev)
        gm_t = torch.tensor(gm_t0, device=dev); gs_t = torch.tensor(gs_t0, device=dev)
        opt = torch.optim.Adam(model.parameters(), lr=float(prm["lr"]),
                               weight_decay=float(prm["weight_decay"]))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
        dl = DataLoader(_DS_TR, batch_size=int(prm["batch"]), shuffle=True, collate_fn=_collate)
        warm = int(prm["warmup_epochs"]); lr0 = float(prm["lr"]); best, bc, ep = -1.0, {}, 0
        for ep in range(1, search_epochs + 1):
            if ep <= warm:
                for g in opt.param_groups:
                    g["lr"] = lr0 * ep / max(1, warm)
            model.train()
            for b in dl:
                bd = {k: v.to(dev) for k, v in b.items()}; m = bd["mask"]
                loss = rel_gamma_loss(model, bd, m, gm_t, gs_t)
                if not torch.isfinite(loss):
                    return {"objective": -1.0, "metadata": {"failed": "nan"}}
                opt.zero_grad(); loss.backward(); opt.step()
            if ep > warm and (ep % eval_every == 0 or ep == search_epochs):
                v, cells = val_meanR2(model, dev); sched.step(-v)
                if v > best:
                    best, bc = v, cells
                job.record(budget=ep, objective=v)
                if job.stopped():
                    break
        return {"objective": best, "metadata": {"epochs_run": ep, "n_params": int(npar),
                "hidden": list(hidden), "n_layers": int(prm["n_layers"]), "shape": prm["shape"],
                **{k: round(val, 4) for k, val in bc.items()}}}
    return run


def confirm_4split(cfg, epochs, ema_decay, device):
    """Retrain a searched config at the full recipe (EMA) on all 4 splits; return test."""
    from scripts.doppler_5layer import test_metrics
    hidden = tuple(cfg["hidden"])
    per_split = []
    df = io.index_dataset(["dataset/Root1", "dataset/Root2"]); df = df[df["is_valid"]]
    for split in ALL_SPLITS:
        tr, va, te = split_by_csv(df, f"runs/{split}.csv")
        ss, ds_, ps = fit_eq_scalar_stats(tr), fit_drive_stats(tr), fit_profile_stats(tr)
        ts = {1: fit_target_stats(tr[tr.root == "Root1"]), 2: fit_target_stats(tr[tr.root == "Root2"])}
        mk = lambda d: UnifiedGroupDataset(d, scalar_stats=ss, drive_stats=ds_, prof_in_stats=ps, target_stats=ts)
        ds_tr, ds_va, ds_te = mk(tr), mk(va), mk(te)
        torch.manual_seed(0); np.random.seed(0)
        model = build_edge_doppler(hidden, cfg["dropout"], float(ds_.mean[1]), float(ds_.std[1]),
                                   slot_vec(ts, "omega_std"), device)
        gm_t = torch.tensor(slot_vec(ts, "gamma_mean"), device=device)
        gs_t = torch.tensor(slot_vec(ts, "gamma_std"), device=device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
        dl = DataLoader(ds_tr, batch_size=int(cfg["batch"]), shuffle=True, collate_fn=_collate)
        dlva = DataLoader(ds_va, batch_size=128, collate_fn=_collate)
        ema = copy.deepcopy(model.state_dict()); warm = int(cfg["warmup_epochs"])
        best_va = float("inf"); best_state = copy.deepcopy(ema)
        for ep in range(1, epochs + 1):
            if ep <= warm:
                for g in opt.param_groups:
                    g["lr"] = cfg["lr"] * ep / max(1, warm)
            model.train()
            for b in dl:
                bd = {k: v.to(device) for k, v in b.items()}; m = bd["mask"]
                loss = rel_gamma_loss(model, bd, m, gm_t, gs_t)
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        ema[k].mul_(ema_decay).add_(v, alpha=1 - ema_decay) if v.dtype.is_floating_point else ema[k].copy_(v)
            backup = copy.deepcopy(model.state_dict()); model.load_state_dict(ema); model.eval()
            with torch.no_grad():
                vl = float(np.mean([rel_gamma_loss(model, {k: v.to(device) for k, v in b.items()},
                                                   b["mask"].to(device), gm_t, gs_t).item() for b in dlva]))
            if ep > warm and vl < best_va:
                best_va = vl; best_state = copy.deepcopy(ema)
            model.load_state_dict(backup)
        model.load_state_dict(best_state)
        v, per = val_meanR2(model, device, ds=ds_te)
        per_split.append((v, per))
    m10 = [x[0] for x in per_split]
    cell_keys = per_split[0][1].keys()
    cells = {k: [round(float(np.mean([ps[1][k] for ps in per_split])), 4),
                 round(float(np.std([ps[1][k] for ps in per_split])), 4)] for k in cell_keys}
    return {"test_mean10": [round(float(np.mean(m10)), 4), round(float(np.std(m10)), 4)], "cells": cells}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-evals", type=int, default=40)
    ap.add_argument("--search-epochs", type=int, default=150)
    ap.add_argument("--min-steps", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--confirm-epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/hpo_joint1M")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    p = HpProblem()
    p.add_hyperparameter((2, 5), "n_layers", default_value=4)
    p.add_hyperparameter(SHAPES, "shape", default_value="uniform")
    p.add_hyperparameter((1e-4, 1e-2, "log-uniform"), "lr", default_value=1.5e-3)
    p.add_hyperparameter((1e-8, 1e-2, "log-uniform"), "weight_decay", default_value=1e-6)
    p.add_hyperparameter([0.0, 0.05, 0.1, 0.2], "dropout", default_value=0.0)
    p.add_hyperparameter((16, 200, "log-uniform"), "batch", default_value=106)
    p.add_hyperparameter((0, 40), "warmup_epochs", default_value=19)
    print(p, flush=True)

    run_fn = make_run(args.search_epochs, args.eval_every)
    evaluator = Evaluator.create(run_fn, method="serial")
    stopper = SuccessiveHalvingStopper(max_steps=args.search_epochs, min_steps=args.min_steps)
    search = CBO(p, evaluator, random_state=args.seed, log_dir=str(out), stopper=stopper, verbose=1)
    t0 = time.time()
    results = search.search(max_evals=args.max_evals)
    results = results.sort_values("objective", ascending=False)
    results.to_csv(out / "results.csv", index=False)
    print(f"\n[search] {len(results)} evals in {time.time()-t0:.0f}s", flush=True)

    # parse top-k unique configs from metadata columns
    def getcol(row, name, cast):
        for c in (name, f"p:{name}", f"m:{name}"):
            if c in row and row[c] == row[c]:
                return cast(row[c])
        return None
    topk = []
    for _, row in results.head(args.topk).iterrows():
        hidden = json.loads(row["m:hidden"]) if isinstance(row["m:hidden"], str) else list(row["m:hidden"])
        cfg = dict(hidden=hidden, n_layers=getcol(row, "n_layers", int), shape=getcol(row, "shape", str),
                   lr=getcol(row, "lr", float), weight_decay=getcol(row, "weight_decay", float),
                   dropout=getcol(row, "dropout", float), batch=getcol(row, "batch", int),
                   warmup_epochs=getcol(row, "warmup_epochs", int),
                   val_R2=float(row["objective"]), n_params=int(getcol(row, "n_params", int)))
        topk.append(cfg)
    (out / "topk.json").write_text(json.dumps(topk, indent=2))
    print("[search] top-k:\n" + json.dumps(topk, indent=2), flush=True)

    # confirm top-k on the 4-split test set at the full recipe
    dev = "cuda:0" if _NGPU else "cpu"
    confirmed = []
    for i, cfg in enumerate(topk):
        t1 = time.time()
        res = confirm_4split(cfg, args.confirm_epochs, 0.99, dev)
        rec = {**cfg, **res, "confirm_wall_s": round(time.time() - t1, 1)}
        confirmed.append(rec)
        print(f"[confirm {i+1}] {cfg['shape']} L{cfg['n_layers']} {cfg['hidden']} "
              f"({cfg['n_params']/1e6:.2f}M) val={cfg['val_R2']:.4f} -> "
              f"TEST mean10={res['test_mean10'][0]:.4f}±{res['test_mean10'][1]:.4f}", flush=True)
    confirmed.sort(key=lambda r: -r["test_mean10"][0])
    (out / "confirmed.json").write_text(json.dumps(confirmed, indent=2))
    print("\n=== WINNER (best 4-split test) ===")
    w = confirmed[0]
    print(json.dumps({k: w[k] for k in ("shape", "n_layers", "hidden", "n_params", "lr",
                                        "weight_decay", "dropout", "batch", "warmup_epochs",
                                        "val_R2", "test_mean10", "cells")}, indent=2))


if __name__ == "__main__":
    main()
