"""PyTorch dataset wrapping the QHDB .mat files.

Per-case tensors handed to the model::

    inputs
        scalars : (SCALAR_DIM,) float32   — equilibrium + control + onehot
        bound   : (2, 50)       float32   — (R, Z) re-centred & scaled by R0
        prof_in : (5, 50)       float32   — pprime, ffprime, ne, te, ti
        drive   : (2, 50)       float32   — log10(resistivity), rot
    targets
        gamma   : float32                 — growth rate, gamma * tau_A
        omega   : float32                 — frequency,   omega * tau_A
        log_X1n : float32                 — log(X1normfac)
        X1      : (100,) float32
        Bwall   : (2, 50) float32         — Bn, Bp at the wall

Equilibrium-feature design (post-Sprint-11 cleanup):
- All available QHDB equilibrium scalars are included as `EQ_SCALARS` so
  the multi-shot dataset can leverage them (these channels were de-facto
  constant when only one shot was available and are now meaningful).
- Abandoned features removed:
    * B1 rotation-shape drive channel (rotation_profile=True).
    * A11 srot×krot2 interaction, A12 orthogonal srot_co/counter projections.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import io


# ---- scalar feature definitions --------------------------------------------
# All equilibrium scalars present in the QHDB struct that are not
#   (a) string identifiers (shot)
#   (b) targets (X1normfac)
#   (c) already onehot-encoded controls (n)
# are included here. The new multi-shot dataset (19 distinct equilibria)
# activates every channel — they are no longer constant.
EQ_SCALARS = [
    # Geometry / global
    "R0EXP", "B0EXP", "I0EXP", "ASPECT", "IWALL",
    # Safety-factor family (computed and GFILE values both kept — they
    # disagree slightly per shot and the network can pick the useful subset).
    "QZERO", "QPSI95", "QEDGE", "QZEROG", "QPSI95G", "QEDGEG",
    # Pressure / kinetic
    "BETAN", "ne0", "te0", "ti0",
    # Rotation / time scales
    "rot0", "TAUA", "OMEGACI0",
    # Resistivity (both raw and normalised — analogous to QXX/QXXG pair)
    "ETA", "eta0", "ROTE",
]
LOG_SCALARS = {
    "I0EXP", "ne0", "te0", "ti0", "TAUA", "OMEGACI0",
    "ETA", "eta0", "ROTE",
}
CTRL_SCALARS = ["seta"]                    # continuous controls
N_ONEHOT = 3                               # n in {1,2,3}
KROT_ONEHOT = 2                            # krot in {1,2}
SROT_DIM = 1                               # srot magnitude (continuous)
EQ_DIM = len(EQ_SCALARS)          # 21 — index boundary between eq/ctrl scalars
SCALAR_DIM = (EQ_DIM + len(CTRL_SCALARS)
              + N_ONEHOT + KROT_ONEHOT + SROT_DIM)


@dataclass
class FeatureStats:
    mean: np.ndarray
    std: np.ndarray

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / np.maximum(self.std, 1e-8)


@dataclass
class ProfileStats:
    """Per-channel z-score statistics for a (C, L) profile.

    mean / std have shape (C,) so they broadcast across the spatial axis.
    """
    mean: np.ndarray   # (n_channels,)
    std: np.ndarray    # (n_channels,)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean[:, None]) / np.maximum(self.std[:, None], 1e-8)


def fit_drive_stats(df: pd.DataFrame) -> ProfileStats:
    """Compute per-channel mean/std for the drive profile over *df* rows."""
    drive_list = []
    for _, row in df.iterrows():
        case = io.load_case(row["path"])
        chans = [
            np.log10(np.clip(np.abs(case["resistivity"]), 1e-30, None)),
            case["rot"],
        ]
        drive_list.append(np.stack(chans, axis=0).astype(np.float32))
    D = np.stack(drive_list, axis=0)   # (N, C, L)
    mean = D.mean(axis=(0, 2))
    std  = D.std(axis=(0, 2)) + 1e-8
    return ProfileStats(mean=mean, std=std)


def fit_profile_stats(df: pd.DataFrame) -> ProfileStats:
    """Compute per-channel mean/std for prof_in (5 channels) over *df* rows.

    Needed in the multi-shot regime where the equilibrium profiles
    (pprime, ffprime, ne, te/te0, ti/ti0) actually vary across cases.
    """
    prof_list = []
    for _, row in df.iterrows():
        case = io.load_case(row["path"])
        chans = np.stack([
            case["pprime"], case["ffprime"], case["ne"],
            case["te"] / max(case["te0"], 1.0),
            case["ti"] / max(case["ti0"], 1.0),
        ], axis=0).astype(np.float32)
        prof_list.append(chans)
    P = np.stack(prof_list, axis=0)
    mean = P.mean(axis=(0, 2))
    std  = P.std(axis=(0, 2)) + 1e-8
    return ProfileStats(mean=mean, std=std)


def fit_scalar_stats(df: pd.DataFrame) -> FeatureStats:
    rows = [_scalar_vector_from_row(r) for _, r in df.iterrows()]
    X = np.stack(rows)
    return FeatureStats(mean=X.mean(0), std=X.std(0) + 1e-8)


def _scalar_vector_from_row(row) -> np.ndarray:
    vals = []
    for c in EQ_SCALARS:
        v = float(row[c])
        if c in LOG_SCALARS:
            v = np.log10(max(abs(v), 1e-30))
        vals.append(v)
    for c in CTRL_SCALARS:
        v = float(row[c])
        if c == "seta":
            v = np.log10(max(v, 1e-30))
        vals.append(v)
    n_oh = np.zeros(N_ONEHOT)
    n_oh[int(row["n"]) - 1] = 1.0
    kr_oh = np.zeros(KROT_ONEHOT)
    kr_oh[int(row["krot"]) - 1] = 1.0
    srot = np.array([float(row["srot"])], dtype=np.float32)
    return np.concatenate([np.array(vals, dtype=np.float32),
                           n_oh.astype(np.float32),
                           kr_oh.astype(np.float32),
                           srot])


def build_inputs(case: dict, *,
                 scalar_stats: FeatureStats | None = None,
                 profile_stats: ProfileStats | None = None,
                 prof_in_stats: ProfileStats | None = None,
                 row=None) -> dict:
    """Convert one loaded case dict into the model input/target tensors."""
    if row is None:
        row = {c: case[c] for c in EQ_SCALARS}
        row["n"] = case["key"].n
        row["krot"] = case["key"].krot
        row["seta"] = case["key"].seta
        row["srot"] = case["key"].srot
    scalars = _scalar_vector_from_row(row)
    if scalar_stats is not None:
        scalars = scalar_stats.normalize(scalars)

    R0 = float(case["R0EXP"])
    bound = case["bound"].astype(np.float32)
    Z0 = (bound[:, 1].max() + bound[:, 1].min()) / 2.0
    bound = np.stack([(bound[:, 0] - R0) / R0,
                      (bound[:, 1] - Z0) / R0], axis=0)  # (2, 50)

    prof_in = np.stack([
        case["pprime"], case["ffprime"], case["ne"],
        case["te"] / max(case["te0"], 1.0),
        case["ti"] / max(case["ti0"], 1.0),
    ], axis=0).astype(np.float32)                          # (5, 50)
    if prof_in_stats is not None:
        prof_in = prof_in_stats.normalize(prof_in)

    drive = np.stack([
        np.log10(np.clip(np.abs(case["resistivity"]), 1e-30, None)),
        case["rot"],
    ], axis=0).astype(np.float32)                          # (2, 50)
    if profile_stats is not None:
        drive = profile_stats.normalize(drive)

    out = {
        "scalars": torch.from_numpy(scalars).float(),
        "bound":   torch.from_numpy(bound).float(),
        "prof_in": torch.from_numpy(prof_in).float(),
        "drive":   torch.from_numpy(drive).float(),
    }
    out.update({
        "gamma":   torch.tensor(float(case["growth_rate"]), dtype=torch.float32),
        "omega":   torch.tensor(float(case["frequency"]),   dtype=torch.float32),
        "log_X1n": torch.tensor(float(np.log(max(case["X1normfac"], 1e-30))),
                                dtype=torch.float32),
        "X1":      torch.from_numpy(case["X1"].astype(np.float32)),
        "Bwall":   torch.from_numpy(np.stack([case["Bn"], case["Bp"]], axis=0)
                                    .astype(np.float32)),
    })
    return out


class QHDBDataset(Dataset):
    """Lazily loads each .mat case the first time it is requested."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        scalar_stats: FeatureStats | None = None,
        profile_stats: ProfileStats | None = None,
        prof_in_stats: ProfileStats | None = None,
        cache: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.scalar_stats = scalar_stats
        self.profile_stats = profile_stats
        self.prof_in_stats = prof_in_stats
        self._cache: dict[int, dict] = {} if cache else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        if self._cache is not None and idx in self._cache:
            return self._cache[idx]
        row = self.df.iloc[idx]
        case = io.load_case(row["path"])
        item = build_inputs(case, scalar_stats=self.scalar_stats,
                            profile_stats=self.profile_stats,
                            prof_in_stats=self.prof_in_stats, row=row)
        if self._cache is not None:
            self._cache[idx] = item
        return item


def kfold_stratified_split(
    df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 0,
) -> tuple[list[tuple[pd.DataFrame, pd.DataFrame]], pd.DataFrame]:
    """Stratified k-fold split holding out complete (ke, km, kr) parameter
    cells across all (n, shot) values simultaneously.

    Useful for in-distribution generalisation tests across the rotation /
    resistivity scan. For cross-shot generalisation use
    :func:`leave_one_shot_out_split`.
    """
    rng = np.random.default_rng(seed)
    cells = df[["ke", "km", "kr"]].drop_duplicates().copy()
    perm  = rng.permutation(len(cells))
    cells = cells.iloc[perm].reset_index(drop=True)
    cells["fold"] = np.arange(len(cells)) % n_folds

    annotated = df.merge(cells, on=["ke", "km", "kr"], how="left")

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for k in range(n_folds):
        test_df  = (annotated[annotated["fold"] == k]
                    .drop(columns="fold").reset_index(drop=True))
        train_df = (annotated[annotated["fold"] != k]
                    .drop(columns="fold").reset_index(drop=True))
        folds.append((train_df, test_df))
    return folds, annotated


def leave_one_shot_out_split(
    df: pd.DataFrame,
    seed: int = 0,
) -> tuple[list[tuple[pd.DataFrame, pd.DataFrame]], pd.DataFrame]:
    """Leave-one-shot-out cross-validation for cross-equilibrium tests.

    Each fold holds out *all* cases from a single shot. Fold index follows
    the sorted shot order so results are reproducible across runs.
    """
    shots = sorted(df["shot"].unique())
    annotated = df.copy()
    shot_to_fold = {s: i for i, s in enumerate(shots)}
    annotated["fold"] = annotated["shot"].map(shot_to_fold)
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for k, _shot in enumerate(shots):
        test_df  = (annotated[annotated["fold"] == k]
                    .drop(columns="fold").reset_index(drop=True))
        train_df = (annotated[annotated["fold"] != k]
                    .drop(columns="fold").reset_index(drop=True))
        folds.append((train_df, test_df))
    return folds, annotated


def by_shot_split(df: pd.DataFrame, *, test_shots: Sequence[str] | None = None,
                  val_frac: float = 0.15, seed: int = 0):
    """Split the indexed DataFrame by shot.

    With only one shot in the dataset we fall back to a random within-shot
    split so the training pipeline can still be exercised. With many shots,
    a fraction is held out as test (or pass ``test_shots`` explicitly) and
    a further fraction as validation.
    """
    rng = np.random.default_rng(seed)
    shots = sorted(df["shot"].unique())
    if len(shots) > 1:
        if test_shots is None:
            n_test = max(1, int(round(0.2 * len(shots))))
            test_shots = list(rng.choice(shots, size=n_test, replace=False))
        train_val_shots = [s for s in shots if s not in set(test_shots)]
        n_val = max(1, int(round(val_frac * len(train_val_shots))))
        val_shots = list(rng.choice(train_val_shots, size=n_val, replace=False))
        train_shots = [s for s in train_val_shots if s not in set(val_shots)]
        train_df = df[df["shot"].isin(train_shots)]
        val_df = df[df["shot"].isin(val_shots)]
        test_df = df[df["shot"].isin(test_shots)]
    else:
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_test = int(round(0.15 * len(df)))
        n_val = int(round(0.15 * len(df)))
        test_idx = idx[:n_test]
        val_idx = idx[n_test:n_test + n_val]
        train_idx = idx[n_test + n_val:]
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        test_df = df.iloc[test_idx]
    return (train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True))


__all__ = [
    "EQ_SCALARS", "LOG_SCALARS", "CTRL_SCALARS",
    "N_ONEHOT", "KROT_ONEHOT", "SROT_DIM", "EQ_DIM", "SCALAR_DIM",
    "FeatureStats", "ProfileStats",
    "fit_scalar_stats", "fit_drive_stats", "fit_profile_stats",
    "build_inputs", "QHDBDataset",
    "by_shot_split", "kfold_stratified_split", "leave_one_shot_out_split",
]
