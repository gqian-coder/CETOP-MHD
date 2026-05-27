"""Train the MARS-F surrogate on the QHDB dataset (Sprint-6 A7 frozen config).

This is the production training script. Sprint-6 A7 defaults
(`--use-unet-wall --omega-scale-ref 0.003 --omega-weight 30`) are the
best-performing setting across Sprints 1-11 (see IMPROVEMENT_PLAN.md
scoreboard: 1/33 sign-flip, γ p95 6.98%, Bn NRMSE 1.69, X1 NRMSE 0.27).

The optional `--spectral-loss` (A2) is kept because it occasionally helps
the Bn FFT-3 metric at the cost of Bn NRMSE; do not enable by default.

Abandoned training flags removed (see IMPROVEMENT_PLAN.md root-cause sections):
    --uncertainty-loss          (A3, Sprint 2/3 — log_var clamp boundary)
    --rotation-profile          (B1, Sprint 3 — degraded Bn)
    --complex-head              (A4, Sprint 3 — degraded scalars)
    --omega-sign-loss           (A5/A6, Sprints 4/5 — too weak to matter)
    --sign-head, --sign-bce-w   (A8, Sprint 7 — every variant failed)
    --omega-weight-end          (A10, Sprint 9 — degraded sMAPE)

Run from the project root::

    PYTHONPATH=. python3 scripts/train.py --root Root1 --epochs 200

Multi-shot dataset (recommended)::

    PYTHONPATH=. python3 scripts/train.py --root Root1 \\
        --epochs 200 --fold 0 --n-folds 5 \\
        --use-unet-wall --omega-scale-ref 0.003 --omega-weight 30 \\
        --normalise-prof-in
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from marsai import io
from marsai.dataset import (QHDBDataset, EQ_DIM, SCALAR_DIM, by_shot_split,
                            fit_scalar_stats, fit_drive_stats,
                            fit_profile_stats,
                            kfold_stratified_split,
                            leave_one_shot_out_split)
from marsai.model import MARSFSurrogate, SurrogateConfig, n_parameters


def make_loaders(args):
    df = io.index_dataset(["dataset/Root1", "dataset/Root2"])
    df = df[df["is_valid"]]
    if args.root != "all":
        df = df[df["root"] == args.root].reset_index(drop=True)
    print(f"Total cases for training: {len(df)} (root={args.root})  "
          f"shots={df['shot'].nunique()}")

    args.out.mkdir(parents=True, exist_ok=True)

    if args.split == "kfold":
        folds, annotated = kfold_stratified_split(df, n_folds=args.n_folds,
                                                  seed=args.seed)
        annotated[["path", "ke", "km", "kr", "n", "shot", "fold"]].to_csv(
            args.out / "fold_assignments.csv", index=False)
        train_val_df, test_df = folds[args.fold]
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(train_val_df))
        n_val = max(1, int(round(0.15 * len(train_val_df))))
        val_df   = train_val_df.iloc[idx[:n_val]].reset_index(drop=True)
        train_df = train_val_df.iloc[idx[n_val:]].reset_index(drop=True)
        print(f"  split=kfold fold={args.fold}/{args.n_folds}  "
              f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    elif args.split == "loso":
        folds, annotated = leave_one_shot_out_split(df, seed=args.seed)
        annotated[["path", "ke", "km", "kr", "n", "shot", "fold"]].to_csv(
            args.out / "fold_assignments.csv", index=False)
        train_val_df, test_df = folds[args.fold]
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(train_val_df))
        n_val = max(1, int(round(0.15 * len(train_val_df))))
        val_df   = train_val_df.iloc[idx[:n_val]].reset_index(drop=True)
        train_df = train_val_df.iloc[idx[n_val:]].reset_index(drop=True)
        test_shot = sorted(df["shot"].unique())[args.fold]
        print(f"  split=loso held-out shot={test_shot} (fold {args.fold}/{len(folds)})"
              f"  train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    else:  # shot
        train_df, val_df, test_df = by_shot_split(df, val_frac=0.15,
                                                  seed=args.seed)
        print(f"  split=shot  train={len(train_df)} val={len(val_df)} "
              f"test={len(test_df)}")

    stats = fit_scalar_stats(train_df)
    print("  Fitting drive profile stats...")
    drive_stats = fit_drive_stats(train_df)
    prof_in_stats = None
    if args.normalise_prof_in:
        print("  Fitting prof_in (equilibrium profile) stats...")
        prof_in_stats = fit_profile_stats(train_df)

    train_ds = QHDBDataset(train_df, scalar_stats=stats,
                           profile_stats=drive_stats,
                           prof_in_stats=prof_in_stats)
    val_ds   = QHDBDataset(val_df,   scalar_stats=stats,
                           profile_stats=drive_stats,
                           prof_in_stats=prof_in_stats)
    test_ds  = QHDBDataset(test_df,  scalar_stats=stats,
                           profile_stats=drive_stats,
                           prof_in_stats=prof_in_stats)

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                          num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=args.batch, shuffle=False,
                          num_workers=0)
    return train_dl, val_dl, test_dl, stats, drive_stats, prof_in_stats


# Small epsilon for log-space γ loss to avoid log(0).
_LOG_GAMMA_EPS = 1e-5
# Default weight of the log-gamma supplement (overridden by --gamma-supp-w).
# v4: 0.02. v5: 0.05 (stronger penalty for bad-γ seeds in val_loss selection).
_LOG_GAMMA_SUPP_W = 0.02


def compute_loss(pred, batch, weights, *,
                 spectral_lambda: float = 0.0,
                 omega_scale_ref: float = 0.0,
                 gamma_log_loss: bool = False,
                 gamma_supp_w: float = _LOG_GAMMA_SUPP_W,
                 gamma_supp_delay: int = 0,
                 epoch: int = 0):
    huber = nn.HuberLoss(delta=0.05)
    mse = nn.MSELoss()
    # A7: per-sample scale-invariant omega Huber.
    # weight_i = ref / (|omega_gt_i| + ref) in (0, 1].
    # Concentrates gradient on near-zero ω cases (sign-flip prone).
    if omega_scale_ref > 0.0:
        ref = omega_scale_ref
        scale = batch["omega"].abs().detach() + ref
        per_sample_huber = F.huber_loss(
            pred["omega"], batch["omega"], delta=0.05, reduction='none')
        omega_loss = ((ref / scale) * per_sample_huber).mean()
    else:
        omega_loss = huber(pred["omega"], batch["omega"])
    # Sprint 15.8 v3: hybrid γ loss.
    # Base: raw Huber (same as S15) — dominates early training, keeps
    #   Bwall/ω stable and val-loss selection balanced.
    # Supplement (gamma_log_loss=True): log-Huber × 0.01 added on top.
    #   Negligible early (< 1% of total); 10× larger than raw for
    #   near-marginal γ<0.01 at convergence → proportional-error gradient
    #   without disturbing Bwall quality.
    gamma_loss = huber(pred["gamma"], batch["gamma"])
    log_gamma_supp = torch.zeros(1, device=pred["gamma"].device)
    if gamma_log_loss:
        log_pred = torch.log(pred["gamma"].abs() + _LOG_GAMMA_EPS)
        log_gt   = torch.log(batch["gamma"].abs() + _LOG_GAMMA_EPS)
        # Sprint 15.8 v5: epoch-gated supplement.
        # gamma_supp_delay > 0 suppresses the log term for the first N epochs,
        # preventing log-scale dominance during early (poorly-fitted) training.
        # At convergence, gamma_supp_w=0.05 penalises bad-γ seeds in val_loss
        # strongly enough to outweigh any Bwall advantage (~2.4× larger).
        if epoch >= gamma_supp_delay:
            log_gamma_supp = gamma_supp_w * F.huber_loss(log_pred, log_gt, delta=0.5)
    # Sprint 15.6: per-case std-normalized Bwall Huber loss.
    # Each case (Bn, Bp) is normalized by its own per-channel GT std before
    # Huber, so ALL cases contribute equally regardless of amplitude.
    # This directly matches the evaluate.py nrmse() metric and forces the
    # model to predict near-zero Bwall for stability-boundary cases (GT≈0).
    # Bwall weight reduced from 1.0 → 0.01 to compensate the ~100× scale
    # increase of the normalized loss vs raw MSE at random initialization.
    pred_B = pred["Bwall"]   # [batch, 2, n_theta]
    gt_B   = batch["Bwall"]  # [batch, 2, n_theta]
    # Per-case, per-channel std normalization: gt_std shape [batch, 2, 1]
    gt_std = gt_B.std(dim=-1, keepdim=True).clamp(min=1e-4)
    bwall_loss = F.huber_loss(pred_B / gt_std, gt_B / gt_std, delta=0.05)
    raw = {
        "gamma"  : gamma_loss,
        "omega"  : omega_loss,
        "log_X1n": huber(pred["log_X1n"], batch["log_X1n"]),
        "X1"     : mse(pred["X1"],        batch["X1"]),
        "Bwall"  : bwall_loss,
    }
    # A2: spectral loss on the wall profiles (off by default).
    if spectral_lambda > 0.0:
        fft_gt = torch.fft.rfft(batch["Bwall"], dim=-1)
        fft_pr = torch.fft.rfft(pred["Bwall"],  dim=-1)
        raw["Bwall"] = raw["Bwall"] + spectral_lambda * F.mse_loss(
            fft_pr.abs(), fft_gt.abs())
    parts = {k: weights[k] * raw[k] for k in raw}
    parts["log_gamma_supp"] = log_gamma_supp
    parts["total"] = sum(parts.values())
    return parts


def metrics(pred, batch):
    out = {}
    for k in ("gamma", "omega", "log_X1n"):
        e = (pred[k] - batch[k]).detach().cpu().numpy()
        out[f"{k}_rmse"] = float(np.sqrt(np.mean(e ** 2)))
    for k in ("X1", "Bwall"):
        e = (pred[k] - batch[k]).detach().cpu().numpy()
        out[f"{k}_nrmse"] = float(np.sqrt(np.mean(e ** 2))
                                  / max(float(np.std(batch[k].cpu().numpy())),
                                        1e-8))
    return out


def run_epoch(model, dl, opt, weights, device, train: bool,
              spectral_lambda: float = 0.0,
              omega_scale_ref: float = 0.0,
              gamma_log_loss: bool = False,
              gamma_supp_w: float = _LOG_GAMMA_SUPP_W,
              gamma_supp_delay: int = 0,
              epoch: int = 0):
    model.train(mode=train)
    agg = {}
    n = 0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        if train:
            opt.zero_grad()
        pred = model(batch)
        parts = compute_loss(pred, batch, weights,
                             spectral_lambda=spectral_lambda,
                             omega_scale_ref=omega_scale_ref,
                             gamma_log_loss=gamma_log_loss,
                             gamma_supp_w=gamma_supp_w,
                             gamma_supp_delay=gamma_supp_delay,
                             epoch=epoch)
        if train:
            parts["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        m = metrics(pred, batch)
        bsz = batch["gamma"].shape[0]
        for k, v in parts.items():
            agg[k] = agg.get(k, 0.0) + float(v.detach()) * bsz
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + v * bsz
        n += bsz
    return {k: v / max(n, 1) for k, v in agg.items()}


def train_once(args, train_dl, val_dl, test_dl, stats, drive_stats,
               prof_in_stats, *, seed: int, cfg: SurrogateConfig):
    """Train one model instance with a fixed random seed.

    Returns (best_val_loss, best_ckpt_dict, history_list, test_metrics_dict).
    Called once per seed in multi-seed mode; once total in single-seed mode.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MARSFSurrogate(cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Sprint 15.9 V1: optional linear LR warmup followed by cosine annealing.
    # start_factor=1e-2 ramps from lr/100 → lr over warmup_epochs, then
    # cosine decays lr → 0 over the remaining epochs.
    # Default warmup_epochs=0 keeps the original plain cosine schedule.
    if args.lr_warmup_epochs > 0:
        _warmup = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1e-2, end_factor=1.0,
            total_iters=args.lr_warmup_epochs)
        _cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.epochs - args.lr_warmup_epochs))
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, schedulers=[_warmup, _cosine],
            milestones=[args.lr_warmup_epochs])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # Sprint 15.9 V5: EMA of model weights.
    # ema_state: CPU float32 shadow of model parameters, updated each epoch.
    # best_ema: snapshot of ema_state at the best-val epoch.
    # decay=0.99 is appropriate for 200-epoch training (0.99^200=0.13 →
    # EMA is 87% weighted toward the running average after all epochs).
    # decay=0.999 is better for 1000+ epoch runs.
    ema_state: dict | None = None
    best_ema: dict | None = None
    if args.ema_decay > 0.0:
        ema_state = {k: v.clone().cpu().float()
                     for k, v in model.state_dict().items()}
    # Sprint 15.8: log-scale γ loss has ~100× larger magnitude than raw Huber
    # at typical convergence.  Auto-reduce gamma_weight so γ contributes ~2% of
    # total loss (rather than dominating it at weight=10).
    _gamma_w = 10.0  # always 10.0; raw Huber base same as S15
    # Sprint 15.6: per-case-normalized Huber has ~100× larger magnitude than
    # raw MSE at random init. Weight 0.01 compensates; v5 uses 0.02 to push
    # more seeds into the Bwall-learning basin (--bwall-weight 0.02).
    weights = dict(gamma=_gamma_w, omega=args.omega_weight,
                   log_X1n=0.5, X1=1.0, Bwall=args.bwall_weight)

    history = []
    best_val = float("inf")
    best_ckpt: dict | None = None
    for ep in range(1, args.epochs + 1):
        _epoch_kwargs = dict(spectral_lambda=args.spectral_loss,
                             omega_scale_ref=args.omega_scale_ref,
                             gamma_log_loss=args.gamma_log_loss,
                             gamma_supp_w=args.gamma_supp_w,
                             gamma_supp_delay=args.gamma_supp_delay,
                             epoch=ep)
        tr = run_epoch(model, train_dl, opt, weights, args.device,
                       train=True, **_epoch_kwargs)
        with torch.no_grad():
            va = run_epoch(model, val_dl, opt, weights, args.device,
                           train=False, **_epoch_kwargs)
        sched.step()
        # Sprint 15.9 V5: update EMA weights after each epoch's optimizer step.
        if ema_state is not None:
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema_state[k].mul_(args.ema_decay).add_(
                        v.float().cpu(), alpha=1.0 - args.ema_decay)
        history.append({"epoch": ep,
                        **{f"tr_{k}": v for k, v in tr.items()},
                        **{f"va_{k}": v for k, v in va.items()}})
        if ep % max(1, args.epochs // 20) == 0 or ep == 1 or ep == args.epochs:
            print(f"  [s{seed}] ep {ep:3d}  tr={tr['total']:.4f}  "
                  f"va={va['total']:.4f}  "
                  f"\u03b3={va['gamma_rmse']:.4f}  \u03c9={va['omega_rmse']:.4f}  "
                  f"X1={va['X1_nrmse']:.3f}  B={va['Bwall_nrmse']:.3f}")
        if va["total"] < best_val:
            best_val = va["total"]
            # Sprint 15.9 V5: snapshot EMA state at this best-val epoch.
            if ema_state is not None:
                best_ema = {k: v.clone() for k, v in ema_state.items()}
            best_ckpt = {
                "model": model.state_dict(),
                "cfg":   cfg.__dict__,
                "stats": {"mean": stats.mean.tolist(),
                          "std":  stats.std.tolist()},
                "drive_stats": {"mean": drive_stats.mean.tolist(),
                                "std":  drive_stats.std.tolist()},
                "omega_scale_ref": args.omega_scale_ref,
                "omega_weight":    args.omega_weight,
                "spectral_lambda": args.spectral_loss,
                "split":           args.split,
                "fold":            args.fold,
                "seed":            seed,
            }
            if prof_in_stats is not None:
                best_ckpt["prof_in_stats"] = {
                    "mean": prof_in_stats.mean.tolist(),
                    "std":  prof_in_stats.std.tolist(),
                }
    # Sprint 15.9 V5: if EMA is enabled, swap in EMA weights for test eval
    # and update the saved checkpoint so best.pt contains EMA weights.
    if best_ema is not None and best_ckpt is not None:
        dtype_map = {k: v.dtype for k, v in model.state_dict().items()}
        ema_on_device = {k: best_ema[k].to(device=args.device,
                                           dtype=dtype_map[k])
                         for k in best_ema}
        model.load_state_dict(ema_on_device)
        best_ckpt["model"] = {k: v.cpu() for k, v in ema_on_device.items()}
    with torch.no_grad():
        te = run_epoch(model, test_dl, opt, weights, args.device, train=False,
                       spectral_lambda=args.spectral_loss,
                       omega_scale_ref=args.omega_scale_ref,
                       gamma_log_loss=args.gamma_log_loss,
                       gamma_supp_w=args.gamma_supp_w,
                       gamma_supp_delay=0,  # always eval with full supplement
                       epoch=args.epochs)
    return best_val, best_ckpt, history, te


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="Root1", choices=["Root1", "Root2", "all"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    # Split strategy
    p.add_argument("--split", choices=["kfold", "loso", "shot"],
                   default="kfold",
                   help="Cross-validation strategy: "
                        "'kfold' = stratified (ke,km,kr) folds (in-distribution), "
                        "'loso'  = leave-one-shot-out (cross-equilibrium OOD), "
                        "'shot'  = single random shot split.")
    p.add_argument("--fold", type=int, default=0,
                   help="Fold index for kfold/loso splits (0-based).")
    p.add_argument("--n-folds", type=int, default=5)
    # Architecture (Sprint-6 frozen)
    p.add_argument("--use-unet-wall", action="store_true", default=True,
                   help="Sprint 2 (A1): use UNetWallDecoder. Frozen ON.")
    # Loss tuning
    p.add_argument("--spectral-loss", type=float, default=0.0,
                   help="A2: spectral loss weight λ on Bwall (0=off). "
                        "0.02 improves FFT-3 but hurts Bn NRMSE — off by default.")
    p.add_argument("--omega-scale-ref", type=float, default=0.003,
                   help="A7: per-sample scale-invariant ω Huber reference. "
                        "Each sample is weighted by ref/(|ω_gt|+ref). "
                        "Sprint-6 best: 0.003 (≈ median |ω_gt| in QHDB).")
    p.add_argument("--omega-weight", type=float, default=30.0,
                   help="Loss weight for the ω Huber term. "
                        "Sprint-6 best with --omega-scale-ref 0.003: 30.")
    # Input preprocessing
    p.add_argument("--normalise-prof-in", action="store_true",
                   help="z-score the equilibrium profile inputs (pprime, ffprime, "
                        "ne, te/te0, ti/ti0). Recommended for multi-shot data; "
                        "no effect in single-shot data where these are constant.")
    # Architecture capacity
    p.add_argument("--latent-dim", type=int, default=256,
                   help="Width of the fused latent representation. "
                        "A7 baseline: 256.  Sprint 14+: 1024.")
    p.add_argument("--n-seeds", type=int, default=1,
                   help="Number of random seeds to train. The seed with the lowest "
                        "validation loss is saved as best.pt. Per-seed history is "
                        "stored under {--out}/seed{N}/. Default 1 (single run "
                        "using --seed). Multi-seed re-seeds model weights only; "
                        "the data split is fixed by args.seed / make_loaders.")
    # Sprint 15 architecture options
    p.add_argument("--use-two-encoders", action="store_true",
                   help="Sprint 15: split scalar inputs into separate equilibrium "
                        "(first EQ_DIM=21 dims) and control (remaining 7 dims) "
                        "sub-encoders. Replaces the single enc_scalar MLP.")
    p.add_argument("--use-layer-norm", action="store_true",
                   help="Sprint 15: add LayerNorm after each encoder output for "
                        "OOD robustness across varying-equilibrium data.")
    p.add_argument("--gamma-log-loss", action="store_true",
                   help="Sprint 15.8: replace Huber(\u03b3_pred, \u03b3_GT) with "
                        "Huber(log|\u03b3_pred|, log|\u03b3_GT|) to train proportional "
                        "errors.  Reduces \u03b3 p95 rel-err for near-marginal cases.")
    # Sprint 15.8 v5: configurable log-gamma supplement weight and delay.
    p.add_argument("--gamma-supp-w", type=float, default=_LOG_GAMMA_SUPP_W,
                   help="Sprint 15.8 v5: weight of the log-gamma supplement. "
                        "v4 default=0.02; v5 uses 0.05 so that seeds with bad "
                        "gamma p95 are penalised more strongly in val_loss.")
    p.add_argument("--gamma-supp-delay", type=int, default=0,
                   help="Sprint 15.8 v5: suppress log-gamma supplement for the "
                        "first N epochs to prevent early-training log dominance. "
                        "v5 uses 20. 0 = supplement active from epoch 1 (v4).")
    p.add_argument("--bwall-weight", type=float, default=0.01,
                   help="Sprint 15.8 v5: loss weight for per-case normalised "
                        "Bwall Huber. v4=0.01; v5=0.02 (doubles Bwall gradient "
                        "to help more seeds escape the constant-prediction basin).")
    # Sprint 15.9 V1: LR warmup.
    p.add_argument("--lr-warmup-epochs", type=int, default=0,
                   help="Sprint 15.9 V1: number of epochs for linear LR warmup "
                        "from lr/100 to lr before cosine annealing. 0 = off.")
    # Sprint 15.9 V5: EMA of model weights.
    p.add_argument("--ema-decay", type=float, default=0.0,
                   help="Sprint 15.9 V5: EMA decay for model weight averaging. "
                        "0.0 = off. 0.99 is recommended for 200-epoch training "
                        "(0.999 is too slow; EMA barely converges in 200 epochs.)")
    p.add_argument("--out", type=Path, default=Path("runs/best"))
    p.add_argument("--device",
                   default=("cuda:1" if torch.cuda.is_available()
                             and torch.cuda.device_count() > 1
                             else "cuda:0" if torch.cuda.is_available()
                             else "cpu"))
    args = p.parse_args()

    # Seed numpy/random for data-split reproducibility.
    # Model weights are re-seeded per trial inside train_once().
    np.random.seed(args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    (train_dl, val_dl, test_dl, stats, drive_stats,
     prof_in_stats) = make_loaders(args)

    cfg = SurrogateConfig(
        scalar_dim=SCALAR_DIM,
        latent_dim=args.latent_dim,
        use_two_encoders=args.use_two_encoders,
        eq_dim=EQ_DIM,
        use_layer_norm=args.use_layer_norm,
    )
    with torch.no_grad():
        _m = MARSFSurrogate(cfg)
        print(f"Model parameters: {n_parameters(_m):,}  "
              f"scalar_dim={SCALAR_DIM}  latent_dim={args.latent_dim}")
        del _m

    t0 = time.time()
    loaders = (train_dl, val_dl, test_dl, stats, drive_stats, prof_in_stats)

    if args.n_seeds == 1:
        best_val, best_ckpt, history, te = train_once(
            args, *loaders, seed=args.seed, cfg=cfg)
        torch.save(best_ckpt, args.out / "best.pt")
    else:
        print(f"Multi-seed training: {args.n_seeds} seeds, "
              f"keeping the one with the lowest val loss.")
        overall_best = float("inf")
        best_ckpt = None
        history = None
        te = None
        for s in range(args.n_seeds):
            print(f"\n{'='*60}\n  Seed {s + 1}/{args.n_seeds}\n{'='*60}")
            val, ckpt, hist, test_m = train_once(
                args, *loaders, seed=s, cfg=cfg)
            seed_dir = args.out / f"seed{s}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            (seed_dir / "history.json").write_text(json.dumps(hist, indent=2))
            (seed_dir / "test_metrics.json").write_text(
                json.dumps(test_m, indent=2))
            marker = "  *** best so far ***" if val < overall_best else ""
            print(f"  Seed {s}: best_val={val:.4f}{marker}")
            if val < overall_best:
                overall_best = val
                best_ckpt = ckpt
                history = hist
                te = test_m
        torch.save(best_ckpt, args.out / "best.pt")
        print(f"\nWinning seed: {best_ckpt['seed']}  "
              f"best_val={overall_best:.4f}")

    print(f"\nTEST  loss={te['total']:.4f}  γ_rmse={te['gamma_rmse']:.4f}  "
          f"ω_rmse={te['omega_rmse']:.4f}  X1_nrmse={te['X1_nrmse']:.3f}  "
          f"B_nrmse={te['Bwall_nrmse']:.3f}")
    (args.out / "history.json").write_text(json.dumps(history, indent=2))
    (args.out / "test_metrics.json").write_text(json.dumps(te, indent=2))
    print(f"Wall time: {time.time() - t0:.1f}s. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
