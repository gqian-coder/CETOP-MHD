#!/usr/bin/env python3
"""Converged-model HPO on the Root2-STRATIFIED splits: fixed ~1M budget, search
n_layers x width-shape x training-HPs (incl. the relative-gamma weights). 300 evals,
4-fold stratified-val objective, multi-fidelity, both GPUs (thread evaluator).

Recipe = converged model (HPO_DeepHyper_Plan.md §16): shared-encoder MLP, fixed edge-Doppler
omega, eps-floored relative-gamma, linear per-root gamma, no log_X1n. Every candidate is
auto-scaled to ~1M params from (n_layers, shape); shape in {uniform, narrowing, widening,
diamond, hourglass}. Objective = mean VAL R2 over the 4 stratified splits' val sets (4 models
per candidate trained in lockstep so Successive-Halving prunes on the 4-fold mean). Test never
touched during search; the top-k are retrained (400 ep + EMA) and ranked on the 4 stratified
TEST sets.

  PYTHONPATH=. /home/qg7/qgenv/bin/python scripts/hpo_stratified_1M.py \
      --max-evals 300 --min-steps 30 --max-steps 300 --eval-every 15 --workers 2 \
      --out runs/hpo_strat1M
"""
from __future__ import annotations
import argparse, copy, itertools, json, threading, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader

from deephyper.hpo import HpProblem, CBO
from deephyper.evaluator import Evaluator
from deephyper.stopper import SuccessiveHalvingStopper

from marsai import io
from marsai.dataset import fit_drive_stats, fit_profile_stats, fit_target_stats
from marsai.multimode import (UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats,
                              masked_mse, N_SLOTS)
from scripts.doppler_5layer import DopplerUnifiedMLP, N_OF_SLOT, N_EDGE, IN_DIM

TARGET_PARAMS = 1_000_000
STRAT_SPLITS = ["root2_strat_s0", "root2_strat_s1", "root2_strat_s2", "root2_strat_s3"]
STRAT_DIR = "runs/root2_stratified_splits"
TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")
SHAPES = ["uniform", "narrowing", "widening", "diamond", "hourglass"]
_NGPU = torch.cuda.device_count()
_collate = lambda items: {k: torch.stack([it[k] for it in items], 0) for k in items[0]}


# ── shape -> widths auto-scaled to ~1M params (exact formula) ──
def nparams(h):
    P = 356 * h[0]
    for k in range(1, len(h)):
        P += h[k - 1] * h[k] + 3 * h[k]
    return P + 640 * h[-1] + 117820


def ratios(L, shape):
    idx = np.arange(L)
    if shape == "uniform":     r = np.ones(L)
    elif shape == "narrowing": r = 0.6 ** idx
    elif shape == "widening":  r = 0.6 ** (L - 1 - idx)
    else:
        mid = (L - 1) / 2.0; d = np.abs(idx - mid) / max(mid, 1e-9)
        r = (1.0 - 0.5 * d) if shape == "diamond" else (0.5 + 0.5 * d)
    return r / r.max()


def hidden_at_1M(L, shape, target=TARGET_PARAMS):
    r = ratios(L, shape); lo, hi = 1.0, 6000.0
    for _ in range(45):
        s = (lo + hi) / 2
        hid = [max(8, int(round(s * ri / 8)) * 8) for ri in r]
        (lo, hi) = (s, hi) if nparams(hid) < target else (lo, s)
    return tuple(max(8, int(round(((lo + hi) / 2) * ri / 8)) * 8) for ri in r)


def slot_vec(ts, attr):
    return np.array([getattr(ts[1 if s < 3 else 2], attr) for s in range(N_SLOTS)], np.float32)


def r2(g, p):
    g, p = np.asarray(g, float).ravel(), np.asarray(p, float).ravel()
    return float(1 - np.sum((g - p) ** 2) / np.sum((g - g.mean()) ** 2)) if len(g) > 1 and g.std() > 0 else float("nan")


# ── load the 4 stratified splits once ──
print("[setup] loading 4 stratified splits ...", flush=True)
_DF = io.index_dataset(["dataset/Root1", "dataset/Root2"]); _DF = _DF[_DF["is_valid"]]
DATA = {}
for _s in STRAT_SPLITS:
    tr, va, te = split_by_csv(_DF, f"{STRAT_DIR}/{_s}.csv")
    ss, ds_, ps = fit_eq_scalar_stats(tr), fit_drive_stats(tr), fit_profile_stats(tr)
    ts = {1: fit_target_stats(tr[tr.root == "Root1"]), 2: fit_target_stats(tr[tr.root == "Root2"])}
    mk = lambda d: UnifiedGroupDataset(d, scalar_stats=ss, drive_stats=ds_, prof_in_stats=ps, target_stats=ts)
    DATA[_s] = dict(tr=mk(tr), va=mk(va), te=mk(te), ts=ts,
                    stats={t: (slot_vec(ts, f"{t}_mean"), slot_vec(ts, f"{t}_std")) for t in TARGETS},
                    gm=slot_vec(ts, "gamma_mean"), gs=slot_vec(ts, "gamma_std"),
                    omega_std=slot_vec(ts, "omega_std"),
                    rot_mean=float(ds_.mean[1]), rot_std=float(ds_.std[1]))
print(f"[setup] done ngpu={_NGPU}", flush=True)


def build(hidden, dropout, D, device):
    edge = np.zeros(50, np.float32); edge[-N_EDGE:] = 1.0 / N_EDGE
    return DopplerUnifiedMLP(IN_DIM, rot_mean=D["rot_mean"], rot_std=D["rot_std"],
                             omega_std_slots=D["omega_std"], n_slots=N_OF_SLOT,
                             hidden=hidden, dropout=dropout, w_init=edge, learnable=False).to(device)


def rel_gamma_loss(model, bd, m, gm_t, gs_t, w, eps):
    out = model(bd)
    total = (masked_mse(out["gamma"], bd["gamma"], m) + masked_mse(out["omega"], bd["omega"], m)
             + masked_mse(out["X1"], bd["X1"], m)
             + masked_mse(out["Bwall"][:, :, 0], bd["Bwall"][:, :, 0], m)
             + masked_mse(out["Bwall"][:, :, 1], bd["Bwall"][:, :, 1], m))
    g_pr = out["gamma"] * gs_t + gm_t; g_gt = bd["gamma"] * gs_t + gm_t
    relsq = (g_pr - g_gt) ** 2 / (g_gt ** 2 + eps ** 2)
    return total + w * (relsq * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def mean_r2(model, ds, D, device):
    model.eval()
    cells = {rr: {t: {"g": [], "p": []} for t in TARGETS} for rr in (1, 2)}
    for b in DataLoader(ds, batch_size=128, collate_fn=_collate):
        bd = {k: v.to(device) for k, v in b.items()}; out = model(bd); m = b["mask"].numpy()
        de = {"gamma": out["gamma"].cpu().numpy(), "omega": out["omega"].cpu().numpy(),
              "X1": out["X1"].cpu().numpy(), "Bn": out["Bwall"][:, :, 0].cpu().numpy(),
              "Bp": out["Bwall"][:, :, 1].cpu().numpy()}
        gt = {"gamma": b["gamma"].numpy(), "omega": b["omega"].numpy(), "X1": b["X1"].numpy(),
              "Bn": b["Bwall"][:, :, 0].numpy(), "Bp": b["Bwall"][:, :, 1].numpy()}
        for rr in (1, 2):
            for s in range((rr - 1) * 3, (rr - 1) * 3 + 3):
                pres = m[:, s] > 0
                if not pres.any():
                    continue
                for t in TARGETS:
                    mn, sd = D["stats"][t]
                    cells[rr][t]["p"] += list((de[t][pres, s] * sd[s] + mn[s]).ravel())
                    cells[rr][t]["g"] += list((gt[t][pres, s] * sd[s] + mn[s]).ravel())
    per = {f"R{rr}_{t}": r2(cells[rr][t]["g"], cells[rr][t]["p"]) for rr in (1, 2) for t in TARGETS}
    return float(np.nanmean(list(per.values()))), per


def make_run(min_steps, max_steps, eval_every, device_of):
    def run(job):                       # sync (thread evaluator)
        prm = job.parameters
        dev = device_of(job)
        torch.manual_seed(0); np.random.seed(0)
        hidden = hidden_at_1M(int(prm["n_layers"]), prm["shape"]); npar = nparams(hidden)
        w, eps = float(prm["gamma_rel_w"]), float(prm["gamma_rel_eps"])
        lr0, warm = float(prm["lr"]), int(prm["warmup_epochs"])
        M, O, DL, GM, GS = [], [], [], [], []
        for s in STRAT_SPLITS:
            D = DATA[s]
            m = build(hidden, float(prm["dropout"]), D, dev); M.append(m)
            O.append(torch.optim.Adam(m.parameters(), lr=lr0, weight_decay=float(prm["weight_decay"])))
            DL.append(DataLoader(D["tr"], batch_size=int(prm["batch"]), shuffle=True, collate_fn=_collate))
            GM.append(torch.tensor(D["gm"], device=dev)); GS.append(torch.tensor(D["gs"], device=dev))
        best, ep = -1.0, 0
        for ep in range(1, max_steps + 1):
            lr = lr0 * ep / max(1, warm) if ep <= warm else lr0
            for mi, opt, dl, gm_t, gs_t in zip(M, O, DL, GM, GS):
                for g in opt.param_groups:
                    g["lr"] = lr
                mi.train()
                for b in dl:
                    bd = {k: v.to(dev) for k, v in b.items()}
                    loss = rel_gamma_loss(mi, bd, bd["mask"], gm_t, gs_t, w, eps)
                    if not torch.isfinite(loss):
                        return {"objective": -1.0, "metadata": {"failed": "nan"}}
                    opt.zero_grad(); loss.backward(); opt.step()
            if ep >= min_steps and (ep % eval_every == 0 or ep == max_steps):
                mv = float(np.mean([mean_r2(M[i], DATA[s]["va"], DATA[s], dev)[0]
                                    for i, s in enumerate(STRAT_SPLITS)]))
                best = max(best, mv)
                job.record(budget=ep, objective=mv)
                if job.stopped():
                    break
        return {"objective": best, "metadata": {"epochs_run": ep, "n_params": int(npar),
                "hidden": list(hidden), "n_layers": int(prm["n_layers"]), "shape": prm["shape"]}}
    return run


def confirm_test(cfg, epochs, ema_decay, device):
    hidden = tuple(cfg["hidden"]); w, eps = cfg["gamma_rel_w"], cfg["gamma_rel_eps"]
    per, cellacc = [], {f"R{r}_{t}": [] for r in (1, 2) for t in TARGETS}
    for s in STRAT_SPLITS:
        D = DATA[s]; torch.manual_seed(0); np.random.seed(0)
        m = build(hidden, cfg["dropout"], D, device)
        gm_t = torch.tensor(D["gm"], device=device); gs_t = torch.tensor(D["gs"], device=device)
        opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        dl = DataLoader(D["tr"], batch_size=int(cfg["batch"]), shuffle=True, collate_fn=_collate)
        ema = copy.deepcopy(m.state_dict()); warm = int(cfg["warmup_epochs"]); bv = -1e9; best = copy.deepcopy(ema)
        for ep in range(1, epochs + 1):
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * ep / max(1, warm) if ep <= warm else cfg["lr"]
            m.train()
            for b in dl:
                bd = {k: v.to(device) for k, v in b.items()}
                loss = rel_gamma_loss(m, bd, bd["mask"], gm_t, gs_t, w, eps)
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for k, v in m.state_dict().items():
                        ema[k].mul_(ema_decay).add_(v, alpha=1 - ema_decay) if v.dtype.is_floating_point else ema[k].copy_(v)
            bk = copy.deepcopy(m.state_dict()); m.load_state_dict(ema)
            vv = mean_r2(m, D["va"], D, device)[0]
            if ep > warm and vv > bv:
                bv = vv; best = copy.deepcopy(ema)
            m.load_state_dict(bk)
        m.load_state_dict(best)
        v, pc = mean_r2(m, D["te"], D, device); per.append(v)
        for k in cellacc:
            cellacc[k].append(pc[k])
    cells = {k: [round(float(np.nanmean(vv)), 4), round(float(np.nanstd(vv)), 4)] for k, vv in cellacc.items()}
    return {"test_mean": [round(float(np.mean(per)), 4), round(float(np.std(per)), 4)],
            "per_split": {s: round(v, 4) for s, v in zip(STRAT_SPLITS, per)}, "cells": cells}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-evals", type=int, default=300)
    ap.add_argument("--min-steps", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--workers", type=int, default=min(2, _NGPU) or 1)
    ap.add_argument("--n-initial-points", type=int, default=24)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--confirm-epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/hpo_strat1M")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    p = HpProblem()
    p.add_hyperparameter((2, 5), "n_layers", default_value=2)
    p.add_hyperparameter(SHAPES, "shape", default_value="uniform")
    p.add_hyperparameter((3e-4, 5e-3, "log-uniform"), "lr", default_value=3.3e-3)
    p.add_hyperparameter((1e-8, 1e-3, "log-uniform"), "weight_decay", default_value=3e-8)
    p.add_hyperparameter([0.0, 0.05, 0.1], "dropout", default_value=0.0)
    p.add_hyperparameter((16, 160, "log-uniform"), "batch", default_value=71)
    p.add_hyperparameter((0, 40), "warmup_epochs", default_value=13)
    p.add_hyperparameter((1.0, 6.0), "gamma_rel_w", default_value=4.0)
    p.add_hyperparameter((3e-3, 3e-2, "log-uniform"), "gamma_rel_eps", default_value=0.015)
    print(p, flush=True)

    _ctr = itertools.count(); _lk = threading.Lock()
    def device_of(job):
        if not _NGPU:
            return "cpu"
        with _lk:
            return f"cuda:{next(_ctr) % _NGPU}"

    run_fn = make_run(args.min_steps, args.max_steps, args.eval_every, device_of)
    method = "serial" if args.workers <= 1 else "thread"
    mk = {} if method == "serial" else {"num_workers": args.workers}
    evaluator = Evaluator.create(run_fn, method=method, method_kwargs=mk)
    stopper = SuccessiveHalvingStopper(min_steps=args.min_steps, max_steps=args.max_steps)
    search = CBO(p, evaluator, random_state=args.seed, log_dir=str(out), stopper=stopper,
                 n_initial_points=args.n_initial_points, verbose=1)
    t0 = time.time()
    results = search.search(max_evals=args.max_evals).sort_values("objective", ascending=False)
    results.to_csv(out / "results.csv", index=False)
    print(f"\n[search] {len(results)} evals in {time.time()-t0:.0f}s", flush=True)

    top = []
    for _, row in results.head(args.topk).iterrows():
        hid = json.loads(row["m:hidden"]) if isinstance(row["m:hidden"], str) else list(row["m:hidden"])
        top.append(dict(hidden=hid, n_layers=int(row["m:n_layers"]), shape=str(row["m:shape"]),
                        n_params=int(row["m:n_params"]), val_R2=round(float(row["objective"]), 4),
                        lr=float(row["p:lr"]), weight_decay=float(row["p:weight_decay"]),
                        dropout=float(row["p:dropout"]), batch=int(row["p:batch"]),
                        warmup_epochs=int(row["p:warmup_epochs"]),
                        gamma_rel_w=float(row["p:gamma_rel_w"]), gamma_rel_eps=float(row["p:gamma_rel_eps"])))
    (out / "topk.json").write_text(json.dumps(top, indent=2))
    dev = "cuda:0" if _NGPU else "cpu"
    confirmed = []
    for i, cfg in enumerate(top):
        t1 = time.time()
        res = confirm_test(cfg, args.confirm_epochs, 0.99, dev)
        confirmed.append({**cfg, **res, "confirm_s": round(time.time() - t1, 1)})
        print(f"[confirm {i+1}] {cfg['shape']} L{cfg['n_layers']} {cfg['hidden']} "
              f"({cfg['n_params']/1e6:.2f}M) val={cfg['val_R2']:.4f} -> TEST "
              f"{res['test_mean'][0]:.4f}±{res['test_mean'][1]:.4f} (R2Bn={res['cells']['R2_Bn'][0]:.3f})", flush=True)
    confirmed.sort(key=lambda r: -r["test_mean"][0])
    (out / "confirmed.json").write_text(json.dumps(confirmed, indent=2))
    w = confirmed[0]
    print("\n=== WINNER (best 4-stratified-split test) ===")
    print(json.dumps({k: w[k] for k in ("shape", "n_layers", "hidden", "n_params", "lr",
                                        "weight_decay", "dropout", "batch", "warmup_epochs",
                                        "gamma_rel_w", "gamma_rel_eps", "val_R2", "test_mean")}, indent=2))
    print("cells:", json.dumps(w["cells"]))


if __name__ == "__main__":
    main()
