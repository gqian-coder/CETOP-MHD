"""Loader + indexer for the QHDB MARS-F .mat database.

The on-disk filename convention (decoded from
``dataset/Matlab-scripts/MacQH_MAIN.m``) is::

    QHDB_<SHOT>.<TIME>_<kn>_<ke>_<km>_<kr>.mat

with the parameter-scan axes::

    nn   = [1, 2, 3]                       # toroidal mode number
    veta = numpy.logspace(0, 2, 5)         # resistivity multiplier (kn index)
    mrot = [1, 2]                          # 1=fluid flow, 2=ExB flow
    vrot = numpy.linspace(0, 1.25, 6)      # rotation amplitude

Note that ``(km=2, kr=1)`` is intentionally skipped in the MATLAB driver
(zero ExB flow is redundant with ``km=1, kr=1``).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.io as sio

# Parameter-scan axes (kept identical to MacQH_MAIN.m so that derived physical
# values match MATLAB exactly).
NN = np.array([1, 2, 3], dtype=int)
VETA = np.logspace(0.0, 2.0, 5)
VROT = np.linspace(0.0, 1.25, 6)
MROT = np.array([1, 2], dtype=int)

# X1 is sampled on a psiN^4-uniform mesh ``linspace(0,1,100)**0.125`` (MacQH_X1.m);
# all other 50-pt profiles are sampled on a psiN^2-uniform mesh
# ``linspace(0,1,50)**0.25`` (MacQH_PROF.m / MacQH_EXPEQ.m).
PSI_50 = np.linspace(0.0, 1.0, 50) ** 0.25  # s = sqrt(psiN_grid)
PSI_100_X1 = np.linspace(0.0, 1.0, 100) ** 0.125
WALL_THETA_DEG = np.linspace(-180.0, 180.0, 50)

# Validity criterion replicating ``MacQH_MAIN.m`` kstep=5: a case is moved to
# trash if RESULT(1) >= 100 (iteration cap) or RESULT(end-1) <= 1e-6
# (vanishing growth rate).
GROWTH_RATE_FLOOR = 1e-6
ITER_CAP = 100.0

_FNAME_RE = re.compile(
    r"^QHDB_(?P<shot>\d+\.\d+)_(?P<kn>\d+)_(?P<ke>\d+)_(?P<km>\d+)_(?P<kr>\d+)\.mat$"
)


@dataclass(frozen=True)
class CaseKey:
    shot: str
    kn: int
    ke: int
    km: int
    kr: int
    root: str  # "Root1" / "Root2"

    @property
    def n(self) -> int:
        return int(NN[self.kn - 1])

    @property
    def seta(self) -> float:
        return float(VETA[self.ke - 1])

    @property
    def srot(self) -> float:
        return float(VROT[self.kr - 1])

    @property
    def krot(self) -> int:
        return int(MROT[self.km - 1])


def parse_filename(path: str | os.PathLike) -> CaseKey:
    p = Path(path)
    m = _FNAME_RE.match(p.name)
    if not m:
        raise ValueError(f"Not a QHDB file name: {p.name}")
    root = p.parent.name  # "Root1" or "Root2"
    return CaseKey(
        shot=m.group("shot"),
        kn=int(m.group("kn")),
        ke=int(m.group("ke")),
        km=int(m.group("km")),
        kr=int(m.group("kr")),
        root=root,
    )


# Fields stored as plain numpy scalars / arrays in the QHDB struct.
_SCALAR_FIELDS = (
    "shot R0EXP B0EXP I0EXP QZEROG QPSI95G QEDGEG ASPECT n "
    "QZERO QPSI95 QEDGE BETAN IWALL ne0 ti0 te0 rot0 TAUA "
    "OMEGACI0 ROTE eta0 ETA X1normfac"
).split()
_PROFILE_FIELDS = ("pprime", "ffprime", "ne", "ti", "te", "resistivity", "rot")
_OUTPUT_PROFILE_FIELDS = ("X1", "Bn", "Bp")
_ARRAY_FIELDS = ("bound", "RESULT", *_PROFILE_FIELDS, *_OUTPUT_PROFILE_FIELDS)


def load_case(path: str | os.PathLike) -> dict:
    """Load one .mat file and return a flat dict of numpy values.

    The dict additionally contains:
        ``key``        : :class:`CaseKey`
        ``path``       : original file path
        ``growth_rate``: RESULT[-2]   (gamma * tau_A)
        ``frequency``  : RESULT[-1]   (omega * tau_A)
        ``n_iter``     : RESULT[0]
        ``is_valid``   : the kstep=5 trash filter
    """
    path = Path(path)
    raw = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    qh = raw["QHDB"]
    data: dict = {f: getattr(qh, f) for f in qh._fieldnames}
    # cast scalars to Python floats for cleanliness.
    for f in _SCALAR_FIELDS:
        if f in data:
            v = data[f]
            if np.ndim(v) == 0:
                data[f] = float(v) if not isinstance(v, str) else v
    for f in _ARRAY_FIELDS:
        if f in data:
            data[f] = np.asarray(data[f], dtype=float)
    res = data["RESULT"]
    n_iter = float(res[0])
    growth = float(res[-2])
    freq = float(res[-1])
    data["n_iter"] = n_iter
    data["growth_rate"] = growth
    data["frequency"] = freq
    data["is_valid"] = bool(n_iter < ITER_CAP and growth > GROWTH_RATE_FLOOR)
    data["key"] = parse_filename(path)
    data["path"] = str(path)
    return data


def iter_files(root_dirs: Iterable[str | os.PathLike]) -> list[Path]:
    out: list[Path] = []
    for r in root_dirs:
        out.extend(sorted(Path(r).glob("QHDB_*.mat")))
    return out


def index_dataset(
    root_dirs: Iterable[str | os.PathLike],
    *,
    load_outputs: bool = True,
) -> pd.DataFrame:
    """Index every .mat case under ``root_dirs`` into a DataFrame.

    Each row contains the parsed case key, the scalar QHDB fields, and the
    physics outputs (growth_rate, frequency, n_iter, is_valid). Profile arrays
    are not stored in the DataFrame; load them lazily via :func:`load_case`.
    """
    rows = []
    for fpath in iter_files(root_dirs):
        try:
            d = load_case(fpath)
        except Exception as exc:  # pragma: no cover - logged not raised
            print(f"[index_dataset] skipping {fpath.name}: {exc}")
            continue
        key = d["key"]
        row = {
            "path": d["path"],
            "root": key.root,
            "shot": key.shot,
            "kn": key.kn,
            "ke": key.ke,
            "km": key.km,
            "kr": key.kr,
            "n": key.n,
            "seta": key.seta,
            "srot": key.srot,
            "krot": key.krot,
            "n_iter": d["n_iter"],
            "growth_rate": d["growth_rate"],
            "frequency": d["frequency"],
            "is_valid": d["is_valid"],
        }
        for f in _SCALAR_FIELDS:
            if f in d and not isinstance(d[f], str):
                row[f] = d[f]
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


__all__ = [
    "CaseKey",
    "NN",
    "VETA",
    "VROT",
    "MROT",
    "PSI_50",
    "PSI_100_X1",
    "WALL_THETA_DEG",
    "parse_filename",
    "load_case",
    "iter_files",
    "index_dataset",
]
