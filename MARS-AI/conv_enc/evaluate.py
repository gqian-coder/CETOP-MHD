#!/usr/bin/env python3
"""Evaluate the unified conv multi-encoder surrogate (the deployed conv_enc model).

Loads ``best.pt`` (portable: plain state-dict + normalisation stats), rebuilds the
``UnifiedPerRootHeadSurrogate`` from ``model.py``, runs inference over the common 80/20
group split, and reports per-root R2 / MAE for gamma, omega, X1, Bn, Bp — reproducing
the numbers in the README results table.

Self-contained: depends only on ``torch``, ``numpy`` and ``scipy`` (the MARS-F .mat
loader is vendored below). It needs the QHDB dataset on disk:

    <data-root>/Root1/QHDB_*.mat
    <data-root>/Root2/QHDB_*.mat

Usage:
    python evaluate.py --data-root /path/to/dataset            # full test-split metrics
    python evaluate.py --data-root /path/to/dataset --split val
    python evaluate.py --data-root /path/to/dataset --device cuda:0 --json out.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

from model import SurrogateConfig, UnifiedPerRootHeadSurrogate

HERE = Path(__file__).resolve().parent
NN = [1, 2, 3]                       # toroidal mode number per kn index
GROWTH_FLOOR, ITER_CAP = 1e-6, 100.0
_FNAME_RE = re.compile(
    r"^QHDB_(?P<shot>\d+\.\d+)_(?P<kn>\d+)_(?P<ke>\d+)_(?P<km>\d+)_(?P<kr>\d+)\.mat$")


# ── minimal MARS-F .mat loader (vendored from marsai.io) ────────────────────
def load_case(path: Path) -> dict:
    raw = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    qh = raw["QHDB"]
    d = {f: getattr(qh, f) for f in qh._fieldnames}
    res = np.asarray(d["RESULT"], dtype=float)
    out = {
        "bound": np.asarray(d["bound"], dtype=float),
        "pprime": np.asarray(d["pprime"], dtype=float),
        "ffprime": np.asarray(d["ffprime"], dtype=float),
        "ne": np.asarray(d["ne"], dtype=float),
        "resistivity": np.asarray(d["resistivity"], dtype=float),
        "rot": np.asarray(d["rot"], dtype=float),
        "X1": np.asarray(d["X1"], dtype=float),
        "Bn": np.asarray(d["Bn"], dtype=float),
        "Bp": np.asarray(d["Bp"], dtype=float),
        "X1normfac": float(d["X1normfac"]),
        "R0EXP": float(d["R0EXP"]),
        "QPSI95": float(d["QPSI95"]),
        "BETAN": float(d["BETAN"]),
        "ASPECT": float(d["ASPECT"]),
        "growth_rate": float(res[-2]),
        "frequency": float(res[-1]),
    }
    out["is_valid"] = bool(res[0] < ITER_CAP and res[-2] > GROWTH_FLOOR)
    return out


# ── input construction (must match training: marsai.multimode._case_inputs) ──
def build_input(case: dict, eq_scalars, ss, ds, ps) -> dict:
    vals = np.array([float(case[c]) for c in eq_scalars], dtype=np.float32)
    scalars = (vals - ss["mean"]) / np.maximum(ss["std"], 1e-8)

    R0 = case["R0EXP"]
    b = case["bound"].astype(np.float32)
    Z0 = (b[:, 1].max() + b[:, 1].min()) / 2.0
    bound = np.stack([(b[:, 0] - R0) / R0, (b[:, 1] - Z0) / R0], axis=0)

    prof = np.stack([case["pprime"], case["ffprime"], case["ne"]], axis=0).astype(np.float32)
    prof = (prof - ps["mean"][:, None]) / np.maximum(ps["std"][:, None], 1e-8)

    drive = np.stack([np.log10(np.clip(np.abs(case["resistivity"]), 1e-30, None)),
                      case["rot"]], axis=0).astype(np.float32)
    drive = (drive - ds["mean"][:, None]) / np.maximum(ds["std"][:, None], 1e-8)

    return {"scalars": torch.from_numpy(scalars).float()[None],
            "bound": torch.from_numpy(bound).float()[None],
            "prof_in": torch.from_numpy(prof).float()[None],
            "drive": torch.from_numpy(drive).float()[None]}


# ── dataset grouping by the shared (shot,ke,km,kr) split ─────────────────────
def gkey(shot, ke, km, kr) -> str:
    return f"{shot}_{int(ke)}_{int(km)}_{int(kr)}"


def collect_groups(data_root: Path, split_csv: Path, split: str):
    assign = {r["gkey"]: r["split"] for r in csv.DictReader(open(split_csv))}
    groups: dict = {}
    for root_dir, root_int in (("Root1", 1), ("Root2", 2)):
        for f in sorted((data_root / root_dir).glob("QHDB_*.mat")):
            m = _FNAME_RE.match(f.name)
            if not m:
                continue
            shot = m.group("shot"); ke = int(m.group("ke"))
            km = int(m.group("km")); kr = int(m.group("kr"))
            n = NN[int(m.group("kn")) - 1]
            gk = (shot, ke, km, kr)
            if assign.get(gkey(*gk), "train") != split:
                continue
            groups.setdefault(gk, {})[(root_int, n)] = f
    return groups


def r2(g, p):
    g, p = np.asarray(g, float).ravel(), np.asarray(p, float).ravel()
    return float(1 - np.sum((g - p) ** 2) / np.sum((g - g.mean()) ** 2)) \
        if len(g) > 1 and g.std() > 0 else float("nan")


def mae(g, p):
    g, p = np.asarray(g, float).ravel(), np.asarray(p, float).ravel()
    return float(np.mean(np.abs(g - p))) if len(g) else float("nan")


def build_model(ck, device):
    c = ck["cfg"]
    cfg = SurrogateConfig(
        scalar_dim=int(c["scalar_dim"]), latent_dim=int(c["latent_dim"]),
        prof_in_dim=int(c["prof_in_dim"]), dropout=float(c["dropout"]),
        use_two_encoders=bool(c["use_two_encoders"]),
        use_layer_norm=bool(c["use_layer_norm"]),
        x1_len=int(c["x1_len"]), wall_len=int(c["wall_len"]))
    model = UnifiedPerRootHeadSurrogate(cfg, n_roots=ck["n_roots"],
                                        n_modes_per_root=ck["n_modes"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(HERE / "best.pt"))
    ap.add_argument("--data-root", default=None,
                    help="dir containing Root1/ and Root2/ (auto-detected if omitted)")
    ap.add_argument("--split-csv", default=str(HERE / "common_split_8020.csv"))
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    data_root = Path(args.data_root) if args.data_root else None
    if data_root is None:
        for c in (HERE / "dataset", HERE.parent / "dataset", HERE.parent.parent / "dataset"):
            if (c / "Root1").is_dir():
                data_root = c; break
    if data_root is None or not (data_root / "Root1").is_dir():
        raise SystemExit("dataset not found; pass --data-root /path/to/dataset "
                         "(must contain Root1/ and Root2/)")

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    ck = torch.load(args.checkpoint, weights_only=False)
    model = build_model(ck, device)
    n_par = sum(p.numel() for p in model.parameters())
    eq_scalars = ck["eq_scalars"]
    ss, ds, ps = ck["scalar_stats"], ck["drive_stats"], ck["prof_in_stats"]
    ts = {int(r): v for r, v in ck["target_stats"].items()}

    groups = collect_groups(data_root, Path(args.split_csv), args.split)
    print(f"conv_enc unified  params={n_par:,}  device={device}  "
          f"split={args.split}  groups={len(groups)}")

    acc = {1: {k: [] for k in ("g_g", "g_p", "o_g", "o_p", "x_g", "x_p",
                               "bn_g", "bn_p", "bp_g", "bp_p")},
           2: {k: [] for k in ("g_g", "g_p", "o_g", "o_p", "x_g", "x_p",
                               "bn_g", "bn_p", "bp_g", "bp_p")}}
    with torch.no_grad():
        for gk, members in groups.items():
            base = load_case(next(iter(members.values())))
            batch = {k: v.to(device) for k, v in
                     build_input(base, eq_scalars, ss, ds, ps).items()}
            out = model(batch)
            for (root, n), path in members.items():
                case = load_case(path)
                if not case["is_valid"]:
                    continue
                s = (root - 1) * 3 + (n - 1)
                T = ts[root]; A = acc[root]
                A["g_p"].append(float(out["gamma"][0, s]) * T["gamma_std"] + T["gamma_mean"])
                A["g_g"].append(case["growth_rate"])
                A["o_p"].append(float(out["omega"][0, s]) * T["omega_std"] + T["omega_mean"])
                A["o_g"].append(case["frequency"])
                A["x_p"].append(out["X1"][0, s].cpu().numpy() * T["X1_std"] + T["X1_mean"])
                A["x_g"].append(case["X1"])
                A["bn_p"].append(out["Bwall"][0, s, 0].cpu().numpy() * T["Bn_std"] + T["Bn_mean"])
                A["bn_g"].append(case["Bn"])
                A["bp_p"].append(out["Bwall"][0, s, 1].cpu().numpy() * T["Bp_std"] + T["Bp_mean"])
                A["bp_g"].append(case["Bp"])

    report = {"split": args.split, "n_groups": len(groups), "params": n_par, "per_root": {}}
    print(f"\n{'root':>6} {'count':>6} {'gamma_R2':>9} {'gamma_MAE':>10} "
          f"{'omega_R2':>9} {'X1_R2':>8} {'Bn_R2':>8} {'Bp_R2':>8}")
    for root in (1, 2):
        A = acc[root]
        cat = lambda k: np.concatenate([np.ravel(v) for v in A[k]]) if A[k] else np.array([0.])
        m = {"count": len(A["g_g"]),
             "gamma_R2": r2(A["g_g"], A["g_p"]), "gamma_MAE": mae(A["g_g"], A["g_p"]),
             "omega_R2": r2(A["o_g"], A["o_p"]), "omega_MAE": mae(A["o_g"], A["o_p"]),
             "X1_R2": r2(cat("x_g"), cat("x_p")),
             "Bn_R2": r2(cat("bn_g"), cat("bn_p")),
             "Bp_R2": r2(cat("bp_g"), cat("bp_p"))}
        report["per_root"][f"Root{root}"] = m
        print(f"{('Root'+str(root)):>6} {m['count']:>6} {m['gamma_R2']:>9.4f} "
              f"{m['gamma_MAE']:>10.2e} {m['omega_R2']:>9.4f} {m['X1_R2']:>8.4f} "
              f"{m['Bn_R2']:>8.4f} {m['Bp_R2']:>8.4f}")

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
