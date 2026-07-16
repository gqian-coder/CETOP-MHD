#!/usr/bin/env python3
"""Production + single with a DYNAMIC DOPPLER HEAD BRANCH that PREDICTS the sensitivity
weights per case from the shared-encoder features:  z -> Linear(h,64) -> ReLU -> Linear(64,50)
-> softmax  (edge-biased init). Unlike the learnable-global vector (one m for all cases), here
m depends on the input, m^(b) = softmax(head(z^(b))), so D^(b) = sum_j m_j^(b) Omega_j^(b).

Same widening [144,240,400,664], winner HPs, optimal loss (relative-gamma + Doppler omega),
4-fold 80/20 stratified, 400 ep + EMA. production = 5-seed ensemble, (b) = single seed 0.

  ... production_dynhead_ab.py --folds root2_strat_s0,root2_strat_s1 --device cuda:0 &
  ... production_dynhead_ab.py --folds root2_strat_s2,root2_strat_s3 --device cuda:1 &
  ... production_dynhead_ab.py --final
"""
from __future__ import annotations
import argparse, copy, json, time
from pathlib import Path
import numpy as np, torch, pandas as pd
from torch.utils.data import DataLoader

from marsai import io
from marsai.dataset import fit_drive_stats, fit_profile_stats, fit_target_stats
from marsai.multimode import (UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats,
                              masked_mse, N_SLOTS)
from scripts.doppler_5layer import N_OF_SLOT, IN_DIM
from scripts.doppler_dynamic_ab import DynamicDopplerUnifiedMLP

HIDDEN = (144, 240, 400, 664)
HP = dict(lr=3.678e-4, weight_decay=1.930e-5, batch=45, grelW=3.255, grelEps=0.0287)
ALL_FOLDS = ["root2_strat_s0", "root2_strat_s1", "root2_strat_s2", "root2_strat_s3"]
TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")
N_SEEDS = 5
OUT = Path("runs/prod_dynhead"); OUT.mkdir(parents=True, exist_ok=True)
_collate = lambda items: {k: torch.stack([it[k] for it in items], 0) for k in items[0]}

# ── path resolution ─────────────────────────────────────────────────────────
# Checkpoints and fold split CSVs are found relative to THIS file first (the
# co-located `prod_dynhead/` archive — e.g. doppler/prod_dynhead/ in the CETOP-MHD
# repo), falling back to the MARS-AI project-tree locations. This lets the same code
# load weights whether it sits next to its `prod_dynhead/` folder or is run from the
# project root. An explicit `override` (CLI flag) always wins.
HERE = Path(__file__).resolve().parent


def _resolve_dir(fname, candidates):
    """First candidate dir that actually contains `fname`; else the last (canonical)."""
    for d in candidates:
        if d is not None and (Path(d) / fname).exists():
            return Path(d)
    return Path(candidates[-1])


def ckpt_dir(fold, prefix="production-dynHead", override=None):
    """Locate the checkpoint dir for `fold`: override → <here>/prod_dynhead → runs/prod_dynhead."""
    return _resolve_dir(f"{prefix}_{fold}.pt",
                        [override, HERE / "prod_dynhead", Path("runs/prod_dynhead")])


def splits_dir(fold, override=None):
    """Locate the split-CSV dir for `fold`: override → <here>/prod_dynhead → runs/root2_stratified_splits."""
    return _resolve_dir(f"{fold}.csv",
                        [override, HERE / "prod_dynhead", Path("runs/root2_stratified_splits")])


def slot_vec(ts, attr):
    return np.array([getattr(ts[1 if s < 3 else 2], attr) for s in range(N_SLOTS)], np.float32)


def prepare_fold(s, df, *, splits=None):
    tr, va, te = split_by_csv(df, str(splits_dir(s, splits) / f"{s}.csv"))
    tr80 = pd.concat([tr, va])
    ss, ds_, ps = fit_eq_scalar_stats(tr80), fit_drive_stats(tr80), fit_profile_stats(tr80)
    ts = {1: fit_target_stats(tr80[tr80.root == "Root1"]), 2: fit_target_stats(tr80[tr80.root == "Root2"])}
    mk = lambda d: UnifiedGroupDataset(d, scalar_stats=ss, drive_stats=ds_, prof_in_stats=ps, target_stats=ts)
    return dict(tr=mk(tr80), te=mk(te),
                stats={t: (slot_vec(ts, f"{t}_mean"), slot_vec(ts, f"{t}_std")) for t in TARGETS},
                gm=slot_vec(ts, "gamma_mean"), gs=slot_vec(ts, "gamma_std"),
                omega_std=slot_vec(ts, "omega_std"), rot_mean=float(ds_.mean[1]), rot_std=float(ds_.std[1]))


def build(D, dev):
    return DynamicDopplerUnifiedMLP(IN_DIM, rot_mean=D["rot_mean"], rot_std=D["rot_std"],
                                    omega_std_slots=D["omega_std"], n_slots=N_OF_SLOT,
                                    hidden=HIDDEN, dropout=0.0).to(dev)


def loss_fn(model, bd, m, gm_t, gs_t):
    out = model(bd)
    base = (masked_mse(out["gamma"], bd["gamma"], m) + masked_mse(out["omega"], bd["omega"], m)
            + masked_mse(out["X1"], bd["X1"], m)
            + masked_mse(out["Bwall"][:, :, 0], bd["Bwall"][:, :, 0], m)
            + masked_mse(out["Bwall"][:, :, 1], bd["Bwall"][:, :, 1], m))
    g_pr = out["gamma"] * gs_t + gm_t; g_gt = bd["gamma"] * gs_t + gm_t
    relsq = (g_pr - g_gt) ** 2 / (g_gt ** 2 + HP["grelEps"] ** 2)
    return base + HP["grelW"] * (relsq * m).sum() / m.sum().clamp(min=1.0)


def train(D, seed, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    m = build(D, dev)
    gm_t = torch.tensor(D["gm"], device=dev); gs_t = torch.tensor(D["gs"], device=dev)
    opt = torch.optim.Adam(m.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    dl = DataLoader(D["tr"], batch_size=HP["batch"], shuffle=True, collate_fn=_collate)
    ema = copy.deepcopy(m.state_dict())
    for ep in range(1, 401):
        m.train()
        for b in dl:
            bd = {k: v.to(dev) for k, v in b.items()}
            l = loss_fn(m, bd, bd["mask"], gm_t, gs_t)
            opt.zero_grad(); l.backward(); opt.step()
            with torch.no_grad():
                for k, v in m.state_dict().items():
                    ema[k].mul_(0.99).add_(v, alpha=0.01) if v.dtype.is_floating_point else ema[k].copy_(v)
    m.load_state_dict(ema)
    return m


@torch.no_grad()
def collect(models, ds, D, dev):
    for m in models:
        m.eval()
    S = D["stats"]; cells = {f"R{r}_{t}": {"t": [], "p": []} for r in (1, 2) for t in TARGETS}
    for b in DataLoader(ds, batch_size=128, collate_fn=_collate):
        bd = {k: v.to(dev) for k, v in b.items()}; mask = b["mask"].numpy()
        outs = [m(bd) for m in models]
        de = {"gamma": np.mean([o["gamma"].cpu().numpy() for o in outs], 0),
              "omega": np.mean([o["omega"].cpu().numpy() for o in outs], 0),
              "X1": np.mean([o["X1"].cpu().numpy() for o in outs], 0),
              "Bn": np.mean([o["Bwall"][:, :, 0].cpu().numpy() for o in outs], 0),
              "Bp": np.mean([o["Bwall"][:, :, 1].cpu().numpy() for o in outs], 0)}
        gt = {"gamma": b["gamma"].numpy(), "omega": b["omega"].numpy(), "X1": b["X1"].numpy(),
              "Bn": b["Bwall"][:, :, 0].numpy(), "Bp": b["Bwall"][:, :, 1].numpy()}
        for r in (1, 2):
            for sl in range((r - 1) * 3, (r - 1) * 3 + 3):
                pres = mask[:, sl] > 0
                if not pres.any():
                    continue
                for t in TARGETS:
                    mn, sd = S[t]
                    cells[f"R{r}_{t}"]["p"].append(np.ravel(de[t][pres, sl] * sd[sl] + mn[sl]))
                    cells[f"R{r}_{t}"]["t"].append(np.ravel(gt[t][pres, sl] * sd[sl] + mn[sl]))
    return {k: (np.concatenate(v["t"]), np.concatenate(v["p"])) for k, v in cells.items() if v["t"]}


def r2(t, p): return float(1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2))
def relL2(t, p): return float(np.linalg.norm(p - t) / np.linalg.norm(t))
def metrics(cells):
    R2 = {k: r2(*v) for k, v in cells.items()}; RL = {k: relL2(*v) for k, v in cells.items()}
    R2["mean10"] = float(np.mean(list(R2.values()))); RL["mean10"] = float(np.mean(list(RL.values())))
    return R2, RL


def run_folds(folds, dev):
    df = io.index_dataset(["dataset/Root1", "dataset/Root2"]); df = df[df["is_valid"]]
    for s in folds:
        t0 = time.time(); D = prepare_fold(s, df)
        models = [train(D, seed, dev) for seed in range(N_SEEDS)]
        torch.save({"hidden": HIDDEN, "doppler": "dynamic_head", "fold": s,
                    "state_dicts": [m.state_dict() for m in models]}, OUT / f"production-dynHead_{s}.pt")
        torch.save({"hidden": HIDDEN, "doppler": "dynamic_head", "fold": s,
                    "state_dict": models[0].state_dict()}, OUT / f"b-dynHead_{s}.pt")
        pR2, pRL = metrics(collect(models, D["te"], D, dev))
        bR2, bRL = metrics(collect([models[0]], D["te"], D, dev))
        json.dump({"fold": s, "production": {"R2": pR2, "relL2": pRL}, "b": {"R2": bR2, "relL2": bRL}},
                  open(OUT / f"{s}.json", "w"), indent=2)
        print(f"[{s}] {time.time()-t0:.0f}s ({dev}) prod: mean10={pR2['mean10']:.4f} "
              f"R2omega(R2)={pR2['R2_omega']:.4f} | b: mean10={bR2['mean10']:.4f}", flush=True)


def final():
    CELLS = [f"R{r}_{t}" for r in (1, 2) for t in TARGETS] + ["mean10"]
    def load(src, key):
        recs = [json.load(open(f"{src}/{s}.json")) for s in ALL_FOLDS]
        return {mt: {c: round(float(np.mean([(r[key] if key else r)[mt][c] for r in recs])), 4) for c in CELLS}
                for mt in ("R2", "relL2")}
    dynhead = load("runs/prod_dynhead", "production")            # dynamic HEAD + ensemble
    prod = load("runs/prod_dyndoppler", "production")            # learnable-global + ensemble
    for metric in ("R2", "relL2"):
        print(f"\n=== {metric} (4-fold mean) — A/B: dynamic HEAD vs learnable-GLOBAL (both +ensemble) ===")
        print(f"{'cell':<10}{'dynamic-head':<16}{'learnable-global (prod)':<24}{'delta':<10}")
        for c in CELLS:
            print(f"{c:<10}{dynhead[metric][c]:<16.4f}{prod[metric][c]:<24.4f}{dynhead[metric][c]-prod[metric][c]:+.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=",".join(ALL_FOLDS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    if args.final:
        final(); return
    run_folds(args.folds.split(","), args.device if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
