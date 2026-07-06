#!/usr/bin/env python3
"""DeepHyper hyperparameter + architecture search for the unified MLP surrogate
(SharedEncoderMLPUnified), implementing HPO_DeepHyper_Plan.md.

Three architecture-search modes (``--phase``), all sharing the Tier-1 optimization
hyperparameters (lr, weight_decay, dropout, batch, warmup):

  presets  Phase 2  — categorical over hand-designed architectures (Model A-E)
  option1           — parametric depth (n_layers) x first width (width0) x shrink
  option2           — independent per-layer widths with ConfigSpace conditions

The validation objective is the mean held-out (VAL) R2 over the 10 cells
{gamma, omega, X1, Bn, Bp} x {Root1, Root2}. RAW (non-EMA) weights are evaluated
during the search (EMA-caveat mitigation #1); the test split is never touched.

Usage (from the MARS-AI repo root, with the QHDB dataset under dataset/):
  PYTHONPATH=. python hpo/hpo_mlp_deephyper.py --phase presets \
      --max-evals 16 --epochs 100 --out runs/hpo_presets
  PYTHONPATH=. python hpo/hpo_mlp_deephyper.py --phase all --max-evals 16
"""
from __future__ import annotations
import argparse, itertools, json, threading, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import ConfigSpace as cs
from deephyper.hpo import HpProblem, CBO
from deephyper.evaluator import Evaluator
from deephyper.stopper import SuccessiveHalvingStopper

from marsai import io
from marsai.dataset import EQ_DIM, fit_drive_stats, fit_profile_stats, fit_target_stats
from marsai.multimode import (UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats,
                              masked_mse, N_SLOTS)
from marsai.mlp_baseline import SharedEncoderMLPUnified

IN_DIM = 2 * 50 + 3 * 50 + 2 * 50 + EQ_DIM          # 353 (n-free)
SPLIT_CSV = "runs/common_split_8020.csv"
ARCHS = {"A": (256, 128), "B": (512, 256), "C": (512, 256, 128),
         "D": (512, 512, 256, 256), "E": (1024, 512, 256, 256)}   # paper Model A-D (+E)
MAX_LAYERS = 5
FIXED_HIDDEN = None    # set by --fixed-hidden for phase='fixed' (training-params-only search)

# round-robin GPU assignment (thread/serial safe)
_NGPU = torch.cuda.device_count()
_gpu_counter = itertools.count()
_lock = threading.Lock()


def _device():
    if _NGPU == 0:
        return "cpu"
    with _lock:
        return f"cuda:{next(_gpu_counter) % _NGPU}"


# ── data + normalisation fitted ONCE per process ────────────────────────────
print("[setup] indexing dataset + fitting stats ...", flush=True)
_t0 = time.time()
_DF = io.index_dataset(["dataset/Root1", "dataset/Root2"]); _DF = _DF[_DF["is_valid"]]
_TR, _VA, _TE = split_by_csv(_DF, SPLIT_CSV)
_SS, _DS, _PS = fit_eq_scalar_stats(_TR), fit_drive_stats(_TR), fit_profile_stats(_TR)
_TS = {1: fit_target_stats(_TR[_TR.root == "Root1"]),
       2: fit_target_stats(_TR[_TR.root == "Root2"])}
_mk = lambda d: UnifiedGroupDataset(d, scalar_stats=_SS, drive_stats=_DS,
                                    prof_in_stats=_PS, target_stats=_TS)
_DS_TR, _DS_VA = _mk(_TR), _mk(_VA)
_collate = lambda items: {k: torch.stack([it[k] for it in items], 0) for k in items[0]}


def _slot_vec(attr):
    return np.array([getattr(_TS[1 if s < 3 else 2], attr) for s in range(N_SLOTS)], np.float32)


_STATS = {t: (_slot_vec(f"{t}_mean"), _slot_vec(f"{t}_std"))
          for t in ("gamma", "omega", "X1", "Bn", "Bp")}
print(f"[setup] done in {time.time()-_t0:.0f}s  "
      f"groups tr/va/te = {len(_DS_TR)}/{len(_DS_VA)}/{len(_mk(_TE))}  ngpu={_NGPU}", flush=True)


def _r2(g, p):
    g, p = np.asarray(g, float).ravel(), np.asarray(p, float).ravel()
    return float(1 - np.sum((g - p) ** 2) / np.sum((g - g.mean()) ** 2)) \
        if len(g) > 1 and g.std() > 0 else float("nan")


@torch.no_grad()
def val_objective(model, device):
    """Mean held-out R2 over {gamma,omega,X1,Bn,Bp} x {Root1,Root2} (10 cells)."""
    model.eval()
    dl = DataLoader(_DS_VA, batch_size=128, collate_fn=_collate)
    cells = {r: {t: {"g": [], "p": []} for t in _STATS} for r in (1, 2)}
    for b in dl:
        bd = {k: v.to(device) for k, v in b.items()}
        out = model(bd)
        m = b["mask"].numpy()                                  # (B, 6)
        gm, gs = _STATS["gamma"]; om, os_ = _STATS["omega"]
        xm, xs = _STATS["X1"]; bnm, bns = _STATS["Bn"]; bpm, bps = _STATS["Bp"]
        gp = out["gamma"].cpu().numpy() * gs + gm; gg = b["gamma"].numpy() * gs + gm
        op = out["omega"].cpu().numpy() * os_ + om; og = b["omega"].numpy() * os_ + om
        xp = out["X1"].cpu().numpy() * xs[:, None] + xm[:, None]
        xg = b["X1"].numpy() * xs[:, None] + xm[:, None]
        bnp = out["Bwall"][:, :, 0].cpu().numpy() * bns[:, None] + bnm[:, None]
        bng = b["Bwall"][:, :, 0].numpy() * bns[:, None] + bnm[:, None]
        bpp = out["Bwall"][:, :, 1].cpu().numpy() * bps[:, None] + bpm[:, None]
        bpg = b["Bwall"][:, :, 1].numpy() * bps[:, None] + bpm[:, None]
        for r in (1, 2):
            for s in range((r - 1) * 3, (r - 1) * 3 + 3):
                present = m[:, s] > 0
                if not present.any():
                    continue
                C = cells[r]
                C["gamma"]["g"] += list(gg[present, s]); C["gamma"]["p"] += list(gp[present, s])
                C["omega"]["g"] += list(og[present, s]); C["omega"]["p"] += list(op[present, s])
                C["X1"]["g"] += list(xg[present, s].ravel()); C["X1"]["p"] += list(xp[present, s].ravel())
                C["Bn"]["g"] += list(bng[present, s].ravel()); C["Bn"]["p"] += list(bnp[present, s].ravel())
                C["Bp"]["g"] += list(bpg[present, s].ravel()); C["Bp"]["p"] += list(bpp[present, s].ravel())
    per_cell = {f"R{r}_{t}": _r2(cells[r][t]["g"], cells[r][t]["p"])
                for r in (1, 2) for t in _STATS}
    vals = [v for v in per_cell.values() if not np.isnan(v)]
    return float(np.mean(vals)), per_cell


# ── architecture search spaces ──────────────────────────────────────────────
def add_common(p):
    p.add_hyperparameter((1e-4, 1e-2, "log-uniform"), "lr", default_value=2e-3)
    p.add_hyperparameter((1e-8, 1e-2, "log-uniform"), "weight_decay", default_value=1e-4)
    p.add_hyperparameter([0.0, 0.05, 0.1, 0.2, 0.3], "dropout", default_value=0.1)
    p.add_hyperparameter((16, 256, "log-uniform"), "batch", default_value=64)
    p.add_hyperparameter((0, 40), "warmup_epochs", default_value=20)


def build_problem(phase):
    p = HpProblem()
    add_common(p)
    if phase == "fixed":          # only the training HPs; architecture held fixed
        pass
    elif phase == "presets":
        p.add_hyperparameter(list(ARCHS), "arch", default_value="D")
    elif phase == "option1":
        p.add_hyperparameter((2, MAX_LAYERS), "n_layers", default_value=4)
        p.add_hyperparameter([128, 256, 512, 1024], "width0", default_value=512)
        p.add_hyperparameter([1.0, 0.5], "width_decay", default_value=0.5)
    elif phase == "option2":
        nl = p.add_hyperparameter((2, MAX_LAYERS), "n_layers", default_value=4)
        for k in range(1, MAX_LAYERS + 1):
            wk = p.add_hyperparameter([128, 256, 512, 1024], f"width_{k}", default_value=512)
            if k > 2:                                          # layers 1-2 always present
                p.add_condition(cs.GreaterThanCondition(wk, nl, k - 1))
    else:
        raise ValueError(phase)
    return p


def hidden_from(phase, prm):
    if phase == "fixed":
        return tuple(FIXED_HIDDEN)
    if phase == "presets":
        return ARCHS[prm["arch"]]
    if phase == "option1":
        w, hid = prm["width0"], []
        for _ in range(int(prm["n_layers"])):
            hid.append(int(w)); w = max(64, int(w * prm["width_decay"]))
        return tuple(hid)
    if phase == "option2":
        nl = int(prm["n_layers"])
        return tuple(int(prm[f"width_{k}"]) for k in range(1, nl + 1))


# ── run-function ────────────────────────────────────────────────────────────
def make_run(phase, epochs, eval_every):
    async def run(job):
        prm = job.parameters
        dev = _device()
        torch.manual_seed(0); np.random.seed(0)
        hidden = hidden_from(phase, prm)
        model = SharedEncoderMLPUnified(IN_DIM, hidden=hidden,
                                        dropout=float(prm["dropout"])).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=float(prm["lr"]),
                               weight_decay=float(prm["weight_decay"]))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
        dl = DataLoader(_DS_TR, batch_size=int(prm["batch"]), shuffle=True, collate_fn=_collate)
        warm = int(prm["warmup_epochs"]); lr0 = float(prm["lr"])

        best, best_cells, ep = -1.0, {}, 0
        for ep in range(1, epochs + 1):
            if ep <= warm:
                for g in opt.param_groups:
                    g["lr"] = lr0 * ep / max(1, warm)
            model.train()
            for b in dl:
                bd = {k: v.to(dev) for k, v in b.items()}; m = bd["mask"]
                out = model(bd)
                loss = (masked_mse(out["gamma"], bd["gamma"], m)
                        + masked_mse(out["omega"], bd["omega"], m)
                        + masked_mse(out["log_X1n"], bd["log_X1n"], m)
                        + masked_mse(out["X1"], bd["X1"], m)
                        + masked_mse(out["Bwall"][:, :, 0], bd["Bwall"][:, :, 0], m)
                        + masked_mse(out["Bwall"][:, :, 1], bd["Bwall"][:, :, 1], m))
                if not torch.isfinite(loss):
                    return {"objective": -1.0, "metadata": {"failed": "nan_loss"}}
                opt.zero_grad(); loss.backward(); opt.step()
            if ep > warm and (ep % eval_every == 0 or ep == epochs):
                v, cells = val_objective(model, dev)
                sched.step(-v)
                if v > best:
                    best, best_cells = v, cells
                job.record(budget=ep, objective=v)             # multi-fidelity
                if job.stopped():
                    break
        return {"objective": best,
                "metadata": {"epochs_run": ep, "n_params": sum(p.numel() for p in model.parameters()),
                             "hidden": list(hidden), **{k: round(val, 4) for k, val in best_cells.items()}}}
    return run


def run_phase(phase, args):
    out = Path(args.out or f"runs/hpo_{phase}"); out.mkdir(parents=True, exist_ok=True)
    problem = build_problem(phase)
    print(f"\n===== PHASE {phase} =====\n{problem}", flush=True)
    run_fn = make_run(phase, args.epochs, args.eval_every)
    method = args.method
    mk = {"num_workers": args.workers} if method != "serial" else {}
    evaluator = Evaluator.create(run_fn, method=method, method_kwargs=mk)
    stopper = (SuccessiveHalvingStopper(max_steps=args.epochs, min_steps=args.min_steps)
               if args.multi_fidelity else None)
    cbo_kwargs = dict(random_state=args.seed, log_dir=str(out), stopper=stopper, verbose=1)
    if args.n_initial_points:
        cbo_kwargs["n_initial_points"] = args.n_initial_points
    search = CBO(problem, evaluator, **cbo_kwargs)
    t0 = time.time()
    results = search.search(max_evals=args.max_evals)
    dt = time.time() - t0
    results = results.sort_values("objective", ascending=False)
    best = results.iloc[0]
    summary = {"phase": phase, "n_evals": len(results), "wall_time_s": round(dt, 1),
               "best_objective": float(best["objective"]),
               "best_config": {c[2:]: best[c] for c in results.columns if c.startswith("p:")},
               "best_metadata": {c[2:]: best[c] for c in results.columns
                                 if c.startswith("m:") and c not in ("m:timestamp_submit", "m:timestamp_gather")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n[{phase}] best val-R2 = {summary['best_objective']:.4f}  "
          f"({summary['n_evals']} evals, {dt:.0f}s)\n"
          f"  config: {summary['best_config']}\n"
          f"  hidden: {summary['best_metadata'].get('hidden')}  "
          f"params: {summary['best_metadata'].get('n_params')}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="presets",
                    help="presets | option1 | option2 | all (comma list allowed)")
    ap.add_argument("--max-evals", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--multi-fidelity", action="store_true", default=True)
    ap.add_argument("--no-multi-fidelity", dest="multi_fidelity", action="store_false")
    ap.add_argument("--min-steps", type=int, default=20)
    ap.add_argument("--n-initial-points", type=int, default=0,
                    help="size of the random initial design before BO (0 = CBO default)")
    ap.add_argument("--method", default="serial", choices=["serial", "thread", "process"])
    ap.add_argument("--workers", type=int, default=max(1, _NGPU))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fixed-hidden", default=None,
                    help="comma-separated layer widths for --phase fixed "
                         "(training-params-only search on this architecture)")
    args = ap.parse_args()

    if args.fixed_hidden:
        globals()["FIXED_HIDDEN"] = [int(x) for x in args.fixed_hidden.split(",")]

    phases = ["presets", "option1", "option2"] if args.phase == "all" \
        else args.phase.split(",")
    all_sum = {}
    for ph in phases:
        all_sum[ph] = run_phase(ph, args)
    if len(phases) > 1:
        print("\n===== SUMMARY (val-R2, best) =====")
        for ph, s in all_sum.items():
            print(f"  {ph:9s}  {s['best_objective']:.4f}  "
                  f"hidden={s['best_metadata'].get('hidden')}  "
                  f"params={s['best_metadata'].get('n_params')}")
        Path("runs/hpo_all_summary.json").write_text(json.dumps(all_sum, indent=2, default=str))


if __name__ == "__main__":
    main()
