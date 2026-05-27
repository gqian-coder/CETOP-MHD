"""Canonical evaluation harness for the MARS-F surrogate (all sprints).

Produces a standardised set of artefacts in --out/:
  metrics.json          -- scalar scoreboard (all tracked metrics)
  error_heatmap.png     -- mean |rel-err| on a (seta × srot) grid, faceted by
                           (n, krot)
  scalar_error_by_case.png -- per-case γ/ω relative error coloured by split
  corner_report.txt     -- worst-5 cases for each key metric

Usage
-----
    # evaluate the Sprint-1 fold-0 checkpoint on its test split
    PYTHONPATH=. python3 scripts/evaluate.py \\
        --checkpoint runs/sprint1_fold0/best.pt \\
        --fold-csv   runs/sprint1_fold0/fold_assignments.csv \\
        --fold 0 \\
        --root Root1 \\
        --out  audit/eval/sprint1_fold0

    # evaluate the baseline on all Root1 cases (no split filtering)
    PYTHONPATH=. python3 scripts/evaluate.py \\
        --checkpoint runs/root1_gpu1/best.pt \\
        --root Root1 \\
        --out  audit/eval/baseline
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from marsai import io
from marsai.dataset import (SCALAR_DIM, FeatureStats, ProfileStats,
                             QHDBDataset, build_inputs, fit_scalar_stats)
from marsai.io import PSI_100_X1, WALL_THETA_DEG
from marsai.model import MARSFSurrogate, SurrogateConfig

_EPS = 1e-10


# ── checkpoint loading ─────────────────────────────────────────────────────

def load_model(ckpt_path: Path, device: str):
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = SurrogateConfig(**{k: v for k, v in ck["cfg"].items()
                              if k in SurrogateConfig.__dataclass_fields__})
    model = MARSFSurrogate(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    scalar_stats = FeatureStats(
        mean=np.array(ck["stats"]["mean"], dtype=np.float32),
        std=np.array(ck["stats"]["std"],  dtype=np.float32),
    )
    drive_stats = None
    if "drive_stats" in ck:
        drive_stats = ProfileStats(
            mean=np.array(ck["drive_stats"]["mean"], dtype=np.float32),
            std=np.array(ck["drive_stats"]["std"],  dtype=np.float32),
        )
    prof_in_stats = None
    if "prof_in_stats" in ck:
        prof_in_stats = ProfileStats(
            mean=np.array(ck["prof_in_stats"]["mean"], dtype=np.float32),
            std=np.array(ck["prof_in_stats"]["std"],  dtype=np.float32),
        )
    return model, scalar_stats, drive_stats, prof_in_stats


# ── inference ──────────────────────────────────────────────────────────────

def predict_all(model, df, scalar_stats, drive_stats, device, *,
                prof_in_stats: ProfileStats | None = None) -> list[dict]:
    results = []
    with torch.no_grad():
        for _, row in df.iterrows():
            case = io.load_case(row["path"])
            inp  = build_inputs(case, scalar_stats=scalar_stats,
                                 profile_stats=drive_stats, row=row,
                                 prof_in_stats=prof_in_stats)
            batch = {k: v.unsqueeze(0).to(device)
                     for k, v in inp.items() if isinstance(v, torch.Tensor)}
            pred = model(batch)
            results.append({
                "key"       : case["key"],
                "gt_gamma"  : float(case["growth_rate"]),
                "gt_omega"  : float(case["frequency"]),
                "pr_gamma"  : float(pred["gamma"].cpu()),
                "pr_omega"  : float(pred["omega"].cpu()),
                "gt_X1"     : case["X1"].copy(),
                "pr_X1"     : pred["X1"].squeeze(0).cpu().numpy(),
                "gt_Bn"     : case["Bn"].copy(),
                "pr_Bn"     : pred["Bwall"].squeeze(0)[0].cpu().numpy(),
                "gt_Bp"     : case["Bp"].copy(),
                "pr_Bp"     : pred["Bwall"].squeeze(0)[1].cpu().numpy(),
            })
    return results


# ── metric helpers ─────────────────────────────────────────────────────────

def smape(pr: float, gt: float) -> float:
    """Symmetric mean absolute percentage error (0-100 scale)."""
    return abs(pr - gt) / (abs(pr) + abs(gt) + _EPS) * 100.0


def fft3_rel_error(pr: np.ndarray, gt: np.ndarray) -> float:
    """Relative error in the first 3 non-DC Fourier amplitudes."""
    Fpr = np.abs(np.fft.rfft(pr))[1:4]
    Fgt = np.abs(np.fft.rfft(gt))[1:4]
    denom = Fgt + _EPS
    return float(np.mean(np.abs(Fpr - Fgt) / denom) * 100.0)


def peak_amp_rel_error(pr: np.ndarray, gt: np.ndarray) -> float:
    return abs(pr.max() - gt.max()) / (gt.max() + _EPS) * 100.0


def nrmse(pr: np.ndarray, gt: np.ndarray) -> float:
    return float(np.linalg.norm(pr - gt) / max(float(np.std(gt)), _EPS))


# ── compute per-case records ───────────────────────────────────────────────

def build_records(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        k = r["key"]
        rows.append({
            "root" : k.root, "shot": k.shot,
            "n": k.n, "ke": k.ke, "km": k.km, "kr": k.kr,
            "seta": k.seta, "srot": k.srot, "krot": k.krot,
            # scalars
            "gt_gamma": r["gt_gamma"], "pr_gamma": r["pr_gamma"],
            "gt_omega": r["gt_omega"], "pr_omega": r["pr_omega"],
            "gamma_rel_err": (r["pr_gamma"] - r["gt_gamma"])
                             / (abs(r["gt_gamma"]) + _EPS) * 100,
            "omega_smape"  : smape(r["pr_omega"], r["gt_omega"]),
            "omega_sign_ok": int(np.sign(r["pr_omega"])
                                 == np.sign(r["gt_omega"])),
            # profiles
            "X1_nrmse"         : nrmse(r["pr_X1"], r["gt_X1"]),
            "Bn_nrmse"         : nrmse(r["pr_Bn"], r["gt_Bn"]),
            "Bp_nrmse"         : nrmse(r["pr_Bp"], r["gt_Bp"]),
            "Bn_fft3_rel_err"  : fft3_rel_error(r["pr_Bn"], r["gt_Bn"]),
            "Bp_fft3_rel_err"  : fft3_rel_error(r["pr_Bp"], r["gt_Bp"]),
            "Bn_peak_amp_rerr" : peak_amp_rel_error(r["pr_Bn"], r["gt_Bn"]),
            "Bp_peak_amp_rerr" : peak_amp_rel_error(r["pr_Bp"], r["gt_Bp"]),
            "X1_peak_psi_err"  : (PSI_100_X1[int(np.argmax(r["pr_X1"]))]
                                  - PSI_100_X1[int(np.argmax(r["gt_X1"]))]),
        })
    return pd.DataFrame(rows)


# ── aggregate metrics JSON ─────────────────────────────────────────────────

def aggregate_metrics(df: pd.DataFrame, run: str = "", fold: int = -1) -> dict:
    g_abs = (df["pr_gamma"] - df["gt_gamma"]).abs()
    return {
        "run"                    : run,
        "fold"                   : fold,
        "n_cases"                : len(df),
        # gamma
        "gamma_rmse"             : float(np.sqrt((g_abs ** 2).mean())),
        "gamma_rel_err_p95"      : float(df["gamma_rel_err"].abs().quantile(0.95)),
        "gamma_rel_err_median"   : float(df["gamma_rel_err"].abs().median()),
        # omega
        "omega_smape_median"     : float(df["omega_smape"].median()),
        "omega_smape_p95"        : float(df["omega_smape"].quantile(0.95)),
        "omega_sign_flip_rate"   : float(1.0 - df["omega_sign_ok"].mean()),
        # X1
        "X1_nrmse_mean"          : float(df["X1_nrmse"].mean()),
        "X1_nrmse_p95"           : float(df["X1_nrmse"].quantile(0.95)),
        # Bn
        "Bn_nrmse_mean"          : float(df["Bn_nrmse"].mean()),
        "Bn_nrmse_p95"           : float(df["Bn_nrmse"].quantile(0.95)),
        "Bn_nrmse_n1_mean"       : float(df[df["n"] == 1]["Bn_nrmse"].mean()),
        "Bn_fft3_rel_err_mean"   : float(df["Bn_fft3_rel_err"].mean()),
        "Bn_peak_amp_rerr_mean"  : float(df["Bn_peak_amp_rerr"].mean()),
        # Bp
        "Bp_nrmse_mean"          : float(df["Bp_nrmse"].mean()),
        "Bp_nrmse_p95"           : float(df["Bp_nrmse"].quantile(0.95)),
    }


# ── plots ──────────────────────────────────────────────────────────────────

def plot_error_heatmap(df: pd.DataFrame) -> plt.Figure:
    """2-D heatmap of mean |Bn_NRMSE| on (seta × srot) grid, faceted by (n, krot)."""
    ns    = sorted(df["n"].unique())
    krots = sorted(df["krot"].unique())
    setas = sorted(df["seta"].unique())
    srots = sorted(df["srot"].unique())

    ncols = len(ns)
    nrows = len(krots)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows),
                              squeeze=False)

    vmax = df["Bn_nrmse"].quantile(0.95)
    for ri, kr in enumerate(krots):
        for ci, n in enumerate(ns):
            sub = df[(df["n"] == n) & (df["krot"] == kr)]
            grid = np.full((len(srots), len(setas)), np.nan)
            for _, row in sub.iterrows():
                xi = setas.index(row["seta"])
                yi = srots.index(row["srot"])
                grid[yi, xi] = row["Bn_nrmse"]
            ax = axes[ri, ci]
            im = ax.imshow(grid, aspect="auto", origin="lower",
                           vmin=0, vmax=vmax, cmap="YlOrRd",
                           extent=[-0.5, len(setas) - 0.5,
                                   -0.5, len(srots) - 0.5])
            ax.set_xticks(range(len(setas)))
            ax.set_xticklabels([f"{s:.1f}" for s in setas], fontsize=7,
                                rotation=45, ha="right")
            ax.set_yticks(range(len(srots)))
            ax.set_yticklabels([f"{r:.2f}" for r in srots], fontsize=7)
            ax.set_xlabel("seta (η mult.)")
            ax.set_ylabel("srot")
            ax.set_title(f"n={n}, krot={kr}")
            # annotate cells with value
            for yi in range(len(srots)):
                for xi in range(len(setas)):
                    v = grid[yi, xi]
                    if not np.isnan(v):
                        ax.text(xi, yi, f"{v:.1f}", ha="center", va="center",
                                fontsize=6,
                                color="white" if v > 0.6 * vmax else "black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         label="|δBn| NRMSE")
    fig.suptitle("Wall |δBn| NRMSE heatmap  (seta × srot)", fontsize=12)
    fig.tight_layout()
    return fig


def plot_scalar_error_by_case(df: pd.DataFrame) -> plt.Figure:
    """Per-case γ/ω relative error scatter, sorted by γ truth."""
    sort_idx = np.argsort(df["gt_gamma"].values)
    gamma_rel = df["gamma_rel_err"].values[sort_idx]
    omega_smp = (np.where(df["omega_sign_ok"].values == 1, 1, -1)
                 * df["omega_smape"].values)[sort_idx]
    ns = df["n"].values[sort_idx]
    cmap = plt.cm.viridis
    norm_c = plt.Normalize(vmin=1, vmax=3)
    x = np.arange(len(df))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sc0 = axes[0].scatter(x, gamma_rel, c=ns, cmap=cmap, norm=norm_c,
                          s=25, edgecolor="k", lw=0.3, zorder=3)
    axes[0].axhline(0, color="k", lw=0.8, ls="--")
    axes[0].set_xlabel("case index (sorted by γ truth)")
    axes[0].set_ylabel("γ rel. error [%]")
    axes[0].set_title(r"$\gamma\tau_A$ relative error per case")
    axes[0].grid(alpha=0.3)
    fig.colorbar(sc0, ax=axes[0], label="n")

    sc1 = axes[1].scatter(x, omega_smp, c=ns, cmap=cmap, norm=norm_c,
                          s=25, edgecolor="k", lw=0.3, zorder=3)
    axes[1].axhline(0, color="k", lw=0.8, ls="--")
    axes[1].set_xlabel("case index (sorted by γ truth)")
    axes[1].set_ylabel("ω sMAPE [%]  (negative = sign flip)")
    axes[1].set_title(r"$\omega\tau_A$ sMAPE per case")
    axes[1].grid(alpha=0.3)
    fig.colorbar(sc1, ax=axes[1], label="n")

    fig.suptitle("Scalar prediction error by case", fontsize=12)
    fig.tight_layout()
    return fig


def plot_gamma_omega_parity(df: pd.DataFrame) -> plt.Figure:
    """Truth vs predicted parity for γ and ω coloured by n."""
    ns = df["n"].values
    cmap = plt.cm.viridis
    norm_c = plt.Normalize(vmin=1, vmax=3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, gt_col, pr_col, lbl in [
        (axes[0], "gt_gamma", "pr_gamma", r"$\gamma\tau_A$"),
        (axes[1], "gt_omega", "pr_omega", r"$\omega\tau_A$"),
    ]:
        gt = df[gt_col].values
        pr = df[pr_col].values
        sc = ax.scatter(gt, pr, c=ns, cmap=cmap, norm=norm_c, s=30,
                        edgecolor="k", lw=0.3, zorder=3)
        lo, hi = min(gt.min(), pr.min()), max(gt.max(), pr.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        rmse = float(np.sqrt(np.mean((pr - gt) ** 2)))
        ax.set_xlabel(f"truth  {lbl}")
        ax.set_ylabel(f"predicted  {lbl}")
        ax.set_title(f"{lbl}   RMSE={rmse:.5f}")
        ax.grid(alpha=0.3)
        fig.colorbar(sc, ax=ax, label="n")
    fig.suptitle("Parity plot: scalar stability outputs")
    fig.tight_layout()
    return fig


# ── corner report ──────────────────────────────────────────────────────────

def write_corner_report(df: pd.DataFrame, path: Path) -> None:
    lines = ["CORNER REPORT — worst cases per metric\n", "=" * 60 + "\n"]
    checks = [
        ("Bn_nrmse",       "|δBn| NRMSE",             5),
        ("gamma_rel_err",  "γ rel-err [%]",            5),
        ("omega_smape",    "ω sMAPE [%]",              5),
        ("X1_nrmse",       "X1 NRMSE",                 5),
        ("Bn_fft3_rel_err","Bn FFT-3 rel-err [%]",     5),
    ]
    for col, label, top in checks:
        sub = df.reindex(df[col].abs().sort_values(ascending=False).index).head(top)
        lines.append(f"\n{label}  (top {top})\n")
        lines.append(sub[["n", "seta", "srot", "krot", col]].to_string(index=False))
        lines.append("\n")
    path.write_text("".join(lines))


# ── main ───────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path,
                   default=Path("runs/root1_gpu1/best.pt"))
    p.add_argument("--root", default="Root1",
                   help="Root1, Root2, or 'all'")
    p.add_argument("--fold", type=int, default=-1,
                   help="Evaluate only the test split of this fold index. "
                        "-1 = evaluate all cases.")
    p.add_argument("--fold-csv", type=Path, default=None,
                   help="Path to fold_assignments.csv produced by train.py.")
    p.add_argument("--out", type=Path, default=Path("audit/eval/run"))
    p.add_argument("--device",
                   default=("cuda:1" if torch.cuda.is_available()
                             and torch.cuda.device_count() > 1
                             else "cuda:0" if torch.cuda.is_available()
                             else "cpu"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # ── load data
    roots = (["dataset/Root1", "dataset/Root2"] if args.root == "all"
             else [f"dataset/{args.root}"])
    df = io.index_dataset(roots)
    df = df[df["is_valid"]].reset_index(drop=True)

    # optional fold filter
    if args.fold >= 0 and args.fold_csv is not None:
        fold_df = pd.read_csv(args.fold_csv)
        test_paths = set(fold_df[fold_df["fold"] == args.fold]["path"].astype(str))
        df = df[df["path"].astype(str).isin(test_paths)].reset_index(drop=True)
        print(f"Fold {args.fold} test set: {len(df)} cases")
    print(f"Evaluating {len(df)} cases  ({args.root})")

    # ── load model
    model, scalar_stats, drive_stats, prof_in_stats = load_model(
        args.checkpoint, args.device)
    print(f"Checkpoint: {args.checkpoint}  device={args.device}")
    if drive_stats is not None:
        print(f"  drive_stats loaded  (mean={drive_stats.mean})")
    else:
        print("  No drive_stats in checkpoint — drive profiles not normalised.")
    if prof_in_stats is not None:
        print("  prof_in_stats present (equilibrium profile z-scoring)")

    # ── run inference
    results = predict_all(model, df, scalar_stats, drive_stats, args.device,
                          prof_in_stats=prof_in_stats)

    # ── per-case records
    rec = build_records(results)
    rec.to_csv(args.out / "eval_records.csv", index=False)

    # ── aggregate metrics
    m = aggregate_metrics(rec, run=str(args.checkpoint), fold=args.fold)
    (args.out / "metrics.json").write_text(json.dumps(m, indent=2))

    # ── pretty-print summary
    print("\n=== EVALUATION METRICS ===")
    print(f"  n_cases              = {m['n_cases']}")
    print(f"  gamma  RMSE          = {m['gamma_rmse']:.5f}")
    print(f"  gamma  rel-err p95   = {m['gamma_rel_err_p95']:.2f} %")
    print(f"  omega  sMAPE median  = {m['omega_smape_median']:.2f} %")
    print(f"  omega  sMAPE p95     = {m['omega_smape_p95']:.2f} %")
    print(f"  omega  sign-flip     = {m['omega_sign_flip_rate']*100:.1f} %"
          f"  ({int(m['omega_sign_flip_rate']*m['n_cases'])}/{m['n_cases']})")
    print(f"  X1     NRMSE mean    = {m['X1_nrmse_mean']:.4f}")
    print(f"  Bn     NRMSE mean    = {m['Bn_nrmse_mean']:.4f}")
    print(f"  Bn     NRMSE p95     = {m['Bn_nrmse_p95']:.4f}")
    print(f"  Bn     NRMSE n=1     = {m['Bn_nrmse_n1_mean']:.4f}")
    print(f"  Bn     FFT-3 rerr    = {m['Bn_fft3_rel_err_mean']:.2f} %")
    print(f"  Bn     peak-amp rerr = {m['Bn_peak_amp_rerr_mean']:.2f} %")
    print(f"  Bp     NRMSE mean    = {m['Bp_nrmse_mean']:.4f}")

    # ── plots
    fig = plot_error_heatmap(rec)
    fig.savefig(args.out / "error_heatmap.png", dpi=130)
    plt.close(fig)

    fig = plot_scalar_error_by_case(rec)
    fig.savefig(args.out / "scalar_error_by_case.png", dpi=130)
    plt.close(fig)

    fig = plot_gamma_omega_parity(rec)
    fig.savefig(args.out / "parity.png", dpi=130)
    plt.close(fig)

    # ── corner report
    write_corner_report(rec, args.out / "corner_report.txt")

    print(f"\nAll artefacts → {args.out.resolve()}")


if __name__ == "__main__":
    main()
