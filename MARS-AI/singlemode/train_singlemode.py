"""Conventional per-mode surrogate: mode number n is an INPUT (one-hot appended to
the equilibrium scalars), and the model predicts the outputs for that single n-mode.

This trains ONE model per root with a RANDOM per-row shuffle+split across all n's
(n=1,2,3), which the MARS-dataset author confirmed is acceptable. It supports two
architectures on the SAME inputs/targets/recipe for a controlled comparison:

  --arch mlp   -> SharedEncoderMLP, preset hidden [512,512,256,256]  (~0.9M params)
  --arch conv  -> MARSFSurrogate,  conv-encoder latent_dim=1024      (~5-6x params)

Both output {gamma, omega, X1, Bwall=(Bn,Bp)}; log_X1n is dropped from the loss for a
fair, identical objective.

    PYTHONPATH=. python scripts/train_singlemode.py \
        --arch mlp --root Root1 --seed 0 --out runs/sm_mlp_root1_s0 --device cuda:0
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marsai import io
from marsai.dataset import fit_drive_stats, fit_profile_stats, fit_target_stats
from marsai.multimode import (
    fit_eq_scalar_stats,
    _case_inputs,
    _norm_targets,
    EQ_SCALARS,
)
from marsai.mlp_baseline import SharedEncoderMLP, count_params
from marsai.model import MARSFSurrogate, SurrogateConfig

TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")


class FlatSingleMode(Dataset):
    """One sample per (shot,n,ke,km,kr) row; structured inputs (+ n one-hot) and
    z-scored targets, shared by both architectures."""

    def __init__(self, df, ss, ds, pis, ts):
        self.rows = df.reset_index(drop=True)
        self.ss, self.ds, self.pis, self.ts = ss, ds, pis, ts

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        c = io.load_case(r["path"])
        n = int(r["n"])
        inp = _case_inputs(c, eq_scalars=EQ_SCALARS, scalar_stats=self.ss,
                           drive_stats=self.ds, prof_in_stats=self.pis)
        onehot = torch.zeros(3)
        onehot[n - 1] = 1.0
        inp["scalars"] = torch.cat([inp["scalars"], onehot])       # eq(3)+n(3)=6
        g, o, lx, X1, Bn, Bp = _norm_targets(c, self.ts, n=n)
        inp["gamma"] = torch.tensor(g, dtype=torch.float32)
        inp["omega"] = torch.tensor(o, dtype=torch.float32)
        inp["X1"] = torch.from_numpy(X1).float()
        inp["Bwall"] = torch.stack([torch.from_numpy(Bn), torch.from_numpy(Bp)]).float()
        inp["n"] = n
        return inp


def collate(items):
    out = {}
    for k in items[0]:
        if k == "n":
            out[k] = torch.tensor([it[k] for it in items])
        else:
            out[k] = torch.stack([it[k] for it in items], 0)
    return out


def r2(gt, pr):
    gt, pr = np.asarray(gt, float).ravel(), np.asarray(pr, float).ravel()
    return float(1 - ((gt - pr) ** 2).sum() / ((gt - gt.mean()) ** 2).sum())


def mse(gt, pr):
    gt, pr = np.asarray(gt, float).ravel(), np.asarray(pr, float).ravel()
    return float(((gt - pr) ** 2).mean())


def build_model(arch, in_dim, dropout, dev):
    if arch == "mlp":
        model = SharedEncoderMLP(in_dim, hidden=(512, 512, 256, 256), dropout=dropout)
    elif arch == "conv":
        cfg = SurrogateConfig(
            scalar_dim=6, latent_dim=1024, prof_in_dim=3, dropout=dropout,
            use_two_encoders=False, use_layer_norm=False, x1_len=100, wall_len=50,
        )
        model = MARSFSurrogate(cfg)
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return model.to(dev)


def random_split(df, seed, frac_val=0.10, frac_test=0.20):
    """RANDOM per-row shuffle+split across all n's (author-sanctioned leaky split)."""
    idx = np.arange(len(df))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n = len(idx)
    n_test = int(round(frac_test * n))
    n_val = int(round(frac_val * n))
    te_idx = idx[:n_test]
    va_idx = idx[n_test:n_test + n_val]
    tr_idx = idx[n_test + n_val:]
    d = df.reset_index(drop=True)
    return d.iloc[tr_idx], d.iloc[va_idx], d.iloc[te_idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mlp", "conv"], required=True)
    p.add_argument("--root", default="Root1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--frac-val", type=float, default=0.10)
    p.add_argument("--frac-test", type=float, default=0.20)
    p.add_argument("--out", default="runs/sm_mlp_root1_s0")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device

    df = io.index_dataset([f"dataset/{args.root}"])
    df = df[df["is_valid"]]
    tr, va, te = random_split(df, args.seed, args.frac_val, args.frac_test)
    print(f"[{args.arch}|{args.root}|seed{args.seed}] "
          f"{len(tr)} train / {len(va)} val / {len(te)} test rows "
          f"(random shuffle across n)", flush=True)

    # stats fit on TRAIN only
    ss = fit_eq_scalar_stats(tr)
    ds = fit_drive_stats(tr)
    pis = fit_profile_stats(tr)
    ts = fit_target_stats(tr)

    mk = lambda d: FlatSingleMode(d, ss, ds, pis, ts)
    dl_tr = DataLoader(mk(tr), batch_size=args.batch, shuffle=True, collate_fn=collate)
    ds_va = mk(va)
    ds_te = mk(te)

    in_dim = 100 + 150 + 100 + 6      # bound(2x50)+prof(3x50)+drive(2x50)+scalars(6)
    model = build_model(args.arch, in_dim, args.dropout, dev)
    npar = count_params(model)
    print(f"  arch={args.arch}  in_dim={in_dim}  params={npar:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    ema = copy.deepcopy(model.state_dict())

    def step_loss(b):
        out = model({k: v.to(dev) for k, v in b.items() if k != "n"})
        L = ((out["gamma"] - b["gamma"].to(dev)) ** 2).mean() \
            + ((out["omega"] - b["omega"].to(dev)) ** 2).mean() \
            + ((out["X1"] - b["X1"].to(dev)) ** 2).mean() \
            + ((out["Bwall"] - b["Bwall"].to(dev)) ** 2).mean()
        return L

    Path(args.out).mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    for ep in range(1, args.epochs + 1):
        # linear LR warmup over the first `warmup` epochs
        if ep <= args.warmup:
            for grp in opt.param_groups:
                grp["lr"] = args.lr * ep / args.warmup
        model.train()
        for b in dl_tr:
            opt.zero_grad()
            loss = step_loss(b)
            loss.backward()
            opt.step()
            for k, v in model.state_dict().items():
                ema[k].mul_(0.99).add_(v.detach(), alpha=0.01)
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([
                step_loss(collate([ds_va[i] for i in range(j, min(j + 128, len(ds_va)))])).item()
                for j in range(0, len(ds_va), 128)]))
        if ep > args.warmup:
            sched.step(vl)
        if vl < best:
            best = vl
            torch.save({"ema": ema, "in_dim": in_dim, "arch": args.arch}, f"{args.out}/best.pt")
        history.append({"ep": ep, "train": float(loss.item()), "val": vl, "best": best})
        if ep % 25 == 0 or ep == args.epochs:
            print(f"  ep {ep:4d}  train {loss.item():.4f}  val {vl:.4f}  best {best:.4f}", flush=True)

    # ---- evaluate best (EMA) checkpoint on TEST ----
    ck = torch.load(f"{args.out}/best.pt", map_location=dev)
    model.load_state_dict(ck["ema"])
    model.eval()
    acc = {k: {"gt": [], "pr": []} for k in TARGETS}
    with torch.no_grad():
        for j in range(0, len(ds_te), 128):
            items = [ds_te[i] for i in range(j, min(j + 128, len(ds_te)))]
            b = collate(items)
            out = model({k: v.to(dev) for k, v in b.items() if k != "n"})
            gp = out["gamma"].cpu().numpy() * ts.gamma_std + ts.gamma_mean
            gg = b["gamma"].numpy() * ts.gamma_std + ts.gamma_mean
            op = out["omega"].cpu().numpy() * ts.omega_std + ts.omega_mean
            og = b["omega"].numpy() * ts.omega_std + ts.omega_mean
            acc["gamma"]["gt"].append(gg); acc["gamma"]["pr"].append(gp)
            acc["omega"]["gt"].append(og); acc["omega"]["pr"].append(op)
            for k, std, mean, key, idx in [
                ("X1", ts.X1_std, ts.X1_mean, "X1", None),
                ("Bn", ts.Bn_std, ts.Bn_mean, "Bwall", 0),
                ("Bp", ts.Bp_std, ts.Bp_mean, "Bwall", 1),
            ]:
                pr = (out[key] if idx is None else out[key][:, idx]).cpu().numpy() * std + mean
                gt = (b[key] if idx is None else b[key][:, idx]).numpy() * std + mean
                acc[k]["gt"].append(gt.ravel()); acc[k]["pr"].append(pr.ravel())

    metrics = {
        "arch": args.arch, "root": args.root, "seed": args.seed,
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "params": npar, "best_val": best,
        "r2": {}, "mse": {},
    }
    print(f"\n=== {args.arch} | {args.root} | seed {args.seed} — test R2 / MSE ===", flush=True)
    for k in TARGETS:
        gt = np.concatenate([np.atleast_1d(x) for x in acc[k]["gt"]])
        pr = np.concatenate([np.atleast_1d(x) for x in acc[k]["pr"]])
        metrics["r2"][k] = r2(gt, pr)
        metrics["mse"][k] = mse(gt, pr)
        print(f"  {k:6s}  R2 {metrics['r2'][k]:.4f}   MSE {metrics['mse'][k]:.3e}", flush=True)
    metrics["r2_mean"] = float(np.mean(list(metrics["r2"].values())))
    json.dump(metrics, open(f"{args.out}/test_metrics.json", "w"), indent=2)
    json.dump(history, open(f"{args.out}/history.json", "w"))
    print(f"  mean R2 {metrics['r2_mean']:.4f}", flush=True)
    print(f"saved {args.out}/test_metrics.json", flush=True)


if __name__ == "__main__":
    main()
