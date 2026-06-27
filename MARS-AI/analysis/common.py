"""Shared utilities for the analysis / plotting / stability scripts.

Self-contained: depends only on ``torch``, ``numpy``, ``scipy`` (and ``matplotlib``
in the plotting scripts). It loads the portable ``best.pt`` checkpoints shipped in
``../MLP`` and ``../conv_enc`` and reproduces the exact input pipeline used in
training, so every figure / metric is computed from the deployed model weights.

The MARS-F QHDB dataset must be available on disk:
    <data-root>/Root1/QHDB_*.mat
    <data-root>/Root2/QHDB_*.mat
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

HERE = Path(__file__).resolve().parent

# ── scan axes (identical to MacQH_MAIN.m / marsai.io) ───────────────────────
NN = [1, 2, 3]                              # toroidal mode number per kn index
SETA = np.logspace(0.0, 2.0, 5)            # resistivity multiplier, ke=1..5
SROT = np.linspace(0.0, 1.25, 6)           # rotation amplitude, kr=1..6
GMARG = 1e-6                                # marginal-stability growth rate
ITER_CAP = 100.0
# plotting meshes
PSI_100_X1 = np.linspace(0.0, 1.0, 100) ** 0.125    # X1 radial mesh
WALL_THETA_DEG = np.linspace(-180.0, 180.0, 50)     # wall poloidal angle

_FNAME_RE = re.compile(
    r"^QHDB_(?P<shot>\d+\.\d+)_(?P<kn>\d+)_(?P<ke>\d+)_(?P<km>\d+)_(?P<kr>\d+)\.mat$")

MODEL_DIRS = {"mlp": HERE.parent / "MLP", "conv": HERE.parent / "conv_enc"}


# ── MARS-F .mat loader (vendored from marsai.io) ────────────────────────────
def load_case(path: Path) -> dict:
    path = Path(path)
    m = _FNAME_RE.match(path.name)
    if not m:
        raise ValueError(f"not a QHDB file: {path.name}")
    raw = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    qh = raw["QHDB"]
    d = {f: getattr(qh, f) for f in qh._fieldnames}
    res = np.asarray(d["RESULT"], dtype=float)
    ke, kr, kn, km = (int(m["ke"]), int(m["kr"]), int(m["kn"]), int(m["km"]))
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
        "shot": m["shot"], "ke": ke, "kr": kr, "km": km, "n": NN[kn - 1],
        "seta": float(SETA[ke - 1]), "srot": float(SROT[kr - 1]),
        "path": str(path),
    }
    out["is_valid"] = bool(res[0] < ITER_CAP and res[-2] > GMARG)
    return out


# ── input construction (matches training: marsai.multimode._case_inputs) ────
def build_input(case: dict, ck: dict) -> dict:
    ss, ds, ps = ck["scalar_stats"], ck["drive_stats"], ck["prof_in_stats"]
    vals = np.array([float(case[c]) for c in ck["eq_scalars"]], dtype=np.float32)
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


# ── model loading (portable checkpoint + local model.py) ────────────────────
def _import_model_module(model_dir: Path):
    import sys
    name = f"_model_{model_dir.name}"
    spec = importlib.util.spec_from_file_location(name, model_dir / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # required so @dataclass type resolution works
    spec.loader.exec_module(mod)
    return mod


def resolve_model(name: str):
    """name -> (model_dir, checkpoint_path)."""
    key = name.lower()
    if key not in MODEL_DIRS:
        raise SystemExit(f"--model must be one of {list(MODEL_DIRS)} (got {name!r})")
    mdir = MODEL_DIRS[key]
    return mdir, mdir / "best.pt"


def load_model(name: str, device: str, checkpoint: str | None = None):
    """Returns (model, checkpoint_dict). Works for both 'mlp' and 'conv'."""
    mdir, default_ckpt = resolve_model(name)
    ck = torch.load(checkpoint or default_ckpt, weights_only=False)
    mod = _import_model_module(mdir)
    cfg = ck["cfg"]
    if ck["model_type"] == "mlp_unified":
        net = mod.SharedEncoderMLPUnified(
            in_dim=int(cfg["in_dim"]), n_roots=ck["n_roots"], n_modes=ck["n_modes"],
            wall_len=int(cfg["wall_len"]), x1_len=int(cfg["x1_len"]),
            hidden=tuple(cfg["hidden"]), dropout=float(cfg["dropout"]))
    else:
        sc = mod.SurrogateConfig(
            scalar_dim=int(cfg["scalar_dim"]), latent_dim=int(cfg["latent_dim"]),
            prof_in_dim=int(cfg["prof_in_dim"]), dropout=float(cfg["dropout"]),
            use_two_encoders=bool(cfg["use_two_encoders"]),
            use_layer_norm=bool(cfg["use_layer_norm"]),
            x1_len=int(cfg["x1_len"]), wall_len=int(cfg["wall_len"]))
        net = mod.UnifiedPerRootHeadSurrogate(
            sc, n_roots=ck["n_roots"], n_modes_per_root=ck["n_modes"])
    net.load_state_dict(ck["state_dict"])
    return net.to(device).eval(), ck


def slot_index(root: int, n: int) -> int:
    return (root - 1) * 3 + (n - 1)


def target_stats(ck: dict, root: int) -> dict:
    ts = ck["target_stats"]
    return ts[root] if root in ts else ts[str(root)]


# ── forward passes ──────────────────────────────────────────────────────────
def forward(model, case: dict, ck: dict, device: str,
            res_scale: float = 1.0, rot_scale: float = 1.0) -> dict:
    """Raw (normalised) model output for one case, with optional drive scaling."""
    c = case
    if res_scale != 1.0 or rot_scale != 1.0:
        c = dict(case)
        c["resistivity"] = case["resistivity"] * res_scale
        c["rot"] = case["rot"] * rot_scale
    batch = {k: v.to(device) for k, v in build_input(c, ck).items()}
    with torch.no_grad():
        return model(batch)


def predict_scalar(model, case, ck, device, root, n, key="gamma",
                   res_scale=1.0, rot_scale=1.0) -> float:
    out = forward(model, case, ck, device, res_scale, rot_scale)
    T = target_stats(ck, root)
    s = slot_index(root, n)
    return float(out[key][0, s].cpu()) * T[f"{key}_std"] + T[f"{key}_mean"]


# ── dataset organisation ────────────────────────────────────────────────────
def root_int(root_name: str) -> int:
    return 1 if root_name.endswith("1") else 2


def find_data_root(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        if (p / "Root1").is_dir():
            return p
        raise SystemExit(f"--data-root {arg} has no Root1/ subdir")
    for c in (HERE / "dataset", HERE.parent / "dataset", HERE.parent.parent / "dataset"):
        if (c / "Root1").is_dir():
            return c
    raise SystemExit("dataset not found; pass --data-root /path/to/dataset")


def read_split(split_csv: Path) -> dict:
    import csv
    return {r["gkey"]: r["split"] for r in csv.DictReader(open(split_csv))}


def gkey(shot, ke, km, kr) -> str:
    return f"{shot}_{int(ke)}_{int(km)}_{int(kr)}"


def iter_split_groups(data_root: Path, split_csv: Path, split: str,
                      roots=("Root1", "Root2")):
    """Yield {(root_int, n): path} groups for a given split (group = shot,ke,km,kr)."""
    assign = read_split(split_csv)
    groups: dict = {}
    for rname in roots:
        ri = root_int(rname)
        for f in sorted((data_root / rname).glob("QHDB_*.mat")):
            m = _FNAME_RE.match(f.name)
            if not m:
                continue
            shot, ke = m["shot"], int(m["ke"])
            km, kr, n = int(m["km"]), int(m["kr"]), NN[int(m["kn"]) - 1]
            if split is not None and assign.get(gkey(shot, ke, km, kr), "train") != split:
                continue
            groups.setdefault((shot, ke, km, kr), {})[(ri, n)] = f
    return groups


def spitzer_families(data_root: Path, root_name: str):
    """Families keyed (shot,n,km,kr) -> {ke: path}, for the Spitzer ke=1 label."""
    fam: dict = {}
    for f in sorted((data_root / root_name).glob("QHDB_*.mat")):
        m = _FNAME_RE.match(f.name)
        if not m:
            continue
        shot, ke = m["shot"], int(m["ke"])
        km, kr, n = int(m["km"]), int(m["kr"]), NN[int(m["kn"]) - 1]
        fam.setdefault((shot, n, km, kr), {})[ke] = f
    return fam


def r2(g, p):
    g, p = np.asarray(g, float).ravel(), np.asarray(p, float).ravel()
    return float(1 - np.sum((g - p) ** 2) / np.sum((g - g.mean()) ** 2)) \
        if len(g) > 1 and g.std() > 0 else float("nan")
