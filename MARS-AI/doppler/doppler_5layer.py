#!/usr/bin/env python3
"""Differentiable Doppler layer on the 5-layer optimal architecture
[128,1024,512,1024,512], with the eps-floored relative-gamma loss and that
architecture's HPO-searched training parameters (runs/fixarch_option2).

Physics.  In the lab frame the EHO frequency is Doppler-shifted by the toroidal
plasma rotation Omega(psi):

    omega_lab = omega_plasma + n * sum_j w_j * rot_j            (Doppler relation)

The `doppler` variant embeds this **in the forward pass**: the scalar head is
re-interpreted as the plasma-frame omega (z-scored with the per-root lab stats),
and the lab-frame prediction is reconstructed by adding n * D / sigma_omega in
z-space, where D = sum_j w_j * rot_j is a learnable weighted average over the raw
(un-normalised) 50-point rotation profile.  Initialising w_j = 1/50 reproduces the
mean-Doppler reference exactly, so the layer is a strict, physically-grounded
generalisation of predicting omega directly.

    omega_lab_z = omega_plasma_z + n * (sum_j w_j rot_j^phys) / sigma_omega

The `direct` variant is the current model: the head predicts omega_lab directly.

Both variants use the identical recipe (relative-gamma loss w=3 eps=0.01, HP from
fixarch_option2, 400 ep + EMA 0.99) and are compared on the 4 group splits.

    PYTHONPATH=. python scripts/doppler_5layer.py \
        --splits common_split_8020,split_v1 --variants direct,doppler \
        --device cuda:0 --out runs/doppler5
"""
from __future__ import annotations
import argparse, copy, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from marsai import io
from marsai.dataset import (EQ_DIM, fit_drive_stats, fit_profile_stats,
                            fit_target_stats)
from marsai.multimode import (UnifiedGroupDataset, split_by_csv, fit_eq_scalar_stats,
                              masked_mse, N_SLOTS)
from marsai.mlp_baseline import SharedEncoderMLPUnified

IN_DIM = 2 * 50 + 3 * 50 + 2 * 50 + EQ_DIM          # 353, n-free
TARGETS = ("gamma", "omega", "X1", "Bn", "Bp")
HIDDEN = (128, 1024, 512, 1024, 512)               # 5-layer iso-encoder optimum
# best training HPs for this architecture (runs/fixarch_option2/summary.json)
HP = dict(lr=1.337779922714e-3, weight_decay=1.353426669969825e-6,
          dropout=0.0, batch=106, warmup=19)
# both variants train with the eps-floored relative-gamma loss
GAMMA_REL_W = 3.0
GAMMA_REL_EPS = 0.01
# slot s (0..5) -> toroidal mode number n (Root1: n=1,2,3 ; Root2: n=1,2,3)
N_OF_SLOT = np.array([1, 2, 3, 1, 2, 3], np.float32)


N_EDGE = 5           # fixed edge-Doppler reference: mean of the outer 5 psi points (psi>~0.96)


class DopplerUnifiedMLP(SharedEncoderMLPUnified):
    """Unified MLP whose scalar head predicts the *plasma-frame* omega; the
    lab-frame omega is reconstructed in the forward pass via the Doppler
    relation omega_lab = omega_plasma + n * sum_j w_j rot_j.

    The rotation-profile weighting w_j is either **learnable** (init 1/50 =
    mean-Doppler) or a **fixed** profile (e.g. an edge-weighted reference), set
    by `w_init` / `learnable`."""

    def __init__(self, in_dim, *, rot_mean, rot_std, omega_std_slots, n_slots,
                 hidden=HIDDEN, dropout=0.0, w_init=None, learnable=True):
        super().__init__(in_dim, hidden=hidden, dropout=dropout)
        w0 = (torch.full((50,), 1.0 / 50.0) if w_init is None
              else torch.as_tensor(np.asarray(w_init), dtype=torch.float32))
        if learnable:                       # learnable weighting, init 1/50 -> D = mean(rot)
            self.doppler_w = nn.Parameter(w0)
        else:                               # fixed weighting (ablation), not optimised
            self.register_buffer("doppler_w", w0)
        self.register_buffer("rot_mean", torch.tensor(float(rot_mean)))
        self.register_buffer("rot_std", torch.tensor(float(rot_std)))
        self.register_buffer("omega_std_slots",
                             torch.as_tensor(np.asarray(omega_std_slots), dtype=torch.float32))
        self.register_buffer("n_slots",
                             torch.as_tensor(np.asarray(n_slots), dtype=torch.float32))

    def forward(self, batch: dict) -> dict:
        out = super().forward(batch)                       # out["omega"] := omega_plasma_z
        rot_z = batch["drive"][:, 1, :]                    # (B,50) z-scored rotation
        rot_phys = rot_z * self.rot_std + self.rot_mean    # un-normalise to physical Omega
        D = (rot_phys * self.doppler_w).sum(dim=-1)        # (B,)  sum_j w_j rot_j
        # Doppler shift in z-space: n * D / sigma_omega, per (root,n) slot
        dop_z = self.n_slots.view(1, -1) * D.view(-1, 1) / self.omega_std_slots.view(1, -1)
        out["omega_plasma"] = out["omega"]
        out["omega"] = out["omega"] + dop_z                # -> omega_lab_z
        return out


def _collate(items):
    return {k: torch.stack([it[k] for it in items], 0) for k in items[0]}


def r2(g, p):
    g, p = np.asarray(g, float).ravel(), np.asarray(p, float).ravel()
    return float(1 - np.sum((g - p) ** 2) / np.sum((g - g.mean()) ** 2)) \
        if len(g) > 1 and g.std() > 0 else float("nan")


def slot_vec(ts, attr):
    return np.array([getattr(ts[1 if s < 3 else 2], attr) for s in range(N_SLOTS)], np.float32)


def base_loss(out, b, m):
    """Data + omega MSE used for validation/checkpoint selection (no gamma-relative term).
    For the Doppler models out["omega"] is already the edge-Doppler-reconstructed lab-frame
    omega, so this transparently scores the reconstructed frequency."""
    return (masked_mse(out["gamma"], b["gamma"], m)
            + masked_mse(out["omega"], b["omega"], m)
            + masked_mse(out["X1"], b["X1"], m)
            + masked_mse(out["Bwall"][:, :, 0], b["Bwall"][:, :, 0], m)
            + masked_mse(out["Bwall"][:, :, 1], b["Bwall"][:, :, 1], m))


def loss_terms(model, batch, device, gm_t, gs_t):
    """Total training objective, written as three explicit components:

        L_total  =  L_data   +   L_edgeDoppler_omega   +   w * L_gamma_rel

    (1) L_data            — masked MSE on growth rate + spatial structure (gamma, logX1n, X1, Bn, Bp)
    (2) L_edgeDoppler_om  — masked MSE on the frequency, where the *prediction* is the Doppler
                            reconstruction  omega_lab = omega_plasma + n * (sum_j w_j rot_j)/sigma_omega.
                            The edge-Doppler physics enters the objective *here*: it is not a
                            separate penalty but reparameterises the omega prediction, so the omega
                            data term becomes a Doppler-consistency term. (For the `direct` model
                            out["omega"] is a plain head and this reduces to a raw-omega MSE.)
    (3) L_gamma_rel       — eps-floored relative-gamma MSE (physical units), weight GAMMA_REL_W.

    Returns (total, {"data", "edge_doppler_omega", "gamma_rel"}).
    """
    b = {k: v.to(device) for k, v in batch.items()}
    m = b["mask"]
    out = model(b)          # Doppler models: out["omega"] already = omega_lab_z (reconstructed)

    # (1) data loss — everything except the frequency
    L_data = (masked_mse(out["gamma"], b["gamma"], m)
              + masked_mse(out["X1"], b["X1"], m)
              + masked_mse(out["Bwall"][:, :, 0], b["Bwall"][:, :, 0], m)
              + masked_mse(out["Bwall"][:, :, 1], b["Bwall"][:, :, 1], m))

    # (2) edge-Doppler omega loss — MSE on the Doppler-reconstructed lab-frame frequency
    L_doppler = masked_mse(out["omega"], b["omega"], m)

    # (3) gamma-relative loss — eps-floored relative error on gamma
    g_pr = out["gamma"] * gs_t + gm_t
    g_gt = b["gamma"] * gs_t + gm_t
    relsq = (g_pr - g_gt) ** 2 / (g_gt ** 2 + GAMMA_REL_EPS ** 2)
    L_grel = GAMMA_REL_W * (relsq * m).sum() / m.sum().clamp(min=1.0)

    total = L_data + L_doppler + L_grel
    return total, {"data": L_data, "edge_doppler_omega": L_doppler, "gamma_rel": L_grel}


def step_loss(model, batch, device, gm_t, gs_t):
    return loss_terms(model, batch, device, gm_t, gs_t)[0]



@torch.no_grad()
def test_metrics(model, ds, ts, device):
    model.eval()
    S = {t: (slot_vec(ts, f"{t}_mean"), slot_vec(ts, f"{t}_std")) for t in TARGETS}
    cells = {r: {t: {"g": [], "p": []} for t in TARGETS} for r in (1, 2)}
    for b in DataLoader(ds, batch_size=128, collate_fn=_collate):
        bd = {k: v.to(device) for k, v in b.items()}; out = model(bd)
        m = b["mask"].numpy()
        de = {"gamma": (out["gamma"].cpu().numpy(), b["gamma"].numpy()),
              "omega": (out["omega"].cpu().numpy(), b["omega"].numpy()),
              "X1": (out["X1"].cpu().numpy(), b["X1"].numpy()),
              "Bn": (out["Bwall"][:, :, 0].cpu().numpy(), b["Bwall"][:, :, 0].numpy()),
              "Bp": (out["Bwall"][:, :, 1].cpu().numpy(), b["Bwall"][:, :, 1].numpy())}
        for r in (1, 2):
            for s in range((r - 1) * 3, (r - 1) * 3 + 3):
                pres = m[:, s] > 0
                if not pres.any():
                    continue
                for t in TARGETS:
                    mean, std = S[t]
                    pp = de[t][0][pres, s] * std[s] + mean[s]
                    gg = de[t][1][pres, s] * std[s] + mean[s]
                    cells[r][t]["p"] += list(np.ravel(pp)); cells[r][t]["g"] += list(np.ravel(gg))
    res = {}
    for r in (1, 2):
        def _agg(t, fn):
            g = np.array(cells[r][t]["g"], float); p = np.array(cells[r][t]["p"], float)
            return float(fn(g, p)) if len(g) > 0 else float("nan")
        res[f"Root{r}"] = {f"{t}_R2": _agg(t, r2) for t in TARGETS}
        res[f"Root{r}"].update({f"{t}_MAE": _agg(t, lambda g, p: np.mean(np.abs(g - p)))
                                for t in TARGETS})
    return res


def build_model(variant, ds_stats, ts, device):
    if variant == "direct":
        return SharedEncoderMLPUnified(IN_DIM, hidden=HIDDEN, dropout=HP["dropout"]).to(device)
    if variant in ("doppler", "doppler_edge"):
        if variant == "doppler_edge":       # fixed edge reference: uniform over outer N_EDGE points
            w_init = np.zeros(50, np.float32); w_init[-N_EDGE:] = 1.0 / N_EDGE
            learnable = False
        else:                                # learnable weighting, init uniform (mean-Doppler)
            w_init = None; learnable = True
        return DopplerUnifiedMLP(
            IN_DIM, rot_mean=float(ds_stats.mean[1]), rot_std=float(ds_stats.std[1]),
            omega_std_slots=slot_vec(ts, "omega_std"), n_slots=N_OF_SLOT,
            hidden=HIDDEN, dropout=HP["dropout"], w_init=w_init, learnable=learnable).to(device)
    raise ValueError(variant)


def train_variant(variant, ds_tr, ds_va, ds_stats, ts, device, epochs, ema_decay):
    torch.manual_seed(0); np.random.seed(0)
    model = build_model(variant, ds_stats, ts, device)
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    dl_tr = DataLoader(ds_tr, batch_size=HP["batch"], shuffle=True, collate_fn=_collate)
    dl_va = DataLoader(ds_va, batch_size=128, collate_fn=_collate)
    gm_t = torch.tensor(slot_vec(ts, "gamma_mean"), device=device)
    gs_t = torch.tensor(slot_vec(ts, "gamma_std"), device=device)
    ema = copy.deepcopy(model.state_dict()); warm = HP["warmup"]
    best_va = float("inf"); best_state = copy.deepcopy(ema)
    for ep in range(1, epochs + 1):
        if ep <= warm:
            for g in opt.param_groups:
                g["lr"] = HP["lr"] * ep / max(1, warm)
        model.train()
        for b in dl_tr:
            opt.zero_grad()
            loss = step_loss(model, b, device, gm_t, gs_t)
            loss.backward(); opt.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].mul_(ema_decay).add_(v, alpha=1 - ema_decay) \
                        if v.dtype.is_floating_point else ema[k].copy_(v)
        backup = copy.deepcopy(model.state_dict()); model.load_state_dict(ema); model.eval()
        with torch.no_grad():
            vl = float(np.mean([base_loss(model({k: v.to(device) for k, v in b.items()}),
                                          {k: v.to(device) for k, v in b.items()},
                                          b["mask"].to(device)).item() for b in dl_va]))
        if ep > warm:
            sched.step(vl)
            if vl < best_va:
                best_va = vl; best_state = copy.deepcopy(ema)
        model.load_state_dict(backup)
    model.load_state_dict(best_state)
    return model, best_va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="common_split_8020,split_v1,split_v2,split_v3")
    ap.add_argument("--variants", default="direct,doppler")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--out", default="runs/doppler5")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    variants = args.variants.split(",")

    df = io.index_dataset(["dataset/Root1", "dataset/Root2"]); df = df[df["is_valid"]]
    for split in args.splits.split(","):
        tr, va, te = split_by_csv(df, f"runs/{split}.csv")
        ss, ds_, ps = fit_eq_scalar_stats(tr), fit_drive_stats(tr), fit_profile_stats(tr)
        ts = {1: fit_target_stats(tr[tr.root == "Root1"]),
              2: fit_target_stats(tr[tr.root == "Root2"])}
        mk = lambda d: UnifiedGroupDataset(d, scalar_stats=ss, drive_stats=ds_,
                                           prof_in_stats=ps, target_stats=ts)
        ds_tr, ds_va, ds_te = mk(tr), mk(va), mk(te)
        for variant in variants:
            t0 = time.time()
            model, bva = train_variant(variant, ds_tr, ds_va, ds_, ts, dev, args.epochs, args.ema)
            metrics = test_metrics(model, ds_te, ts, dev)
            rec = {"split": split, "variant": variant, "best_val_loss": bva,
                   "wall_s": round(time.time() - t0, 1), "test": metrics}
            if variant == "doppler":
                rec["doppler_w"] = model.doppler_w.detach().cpu().numpy().tolist()
            if variant in ("doppler", "doppler_edge"):
                rec["doppler_w"] = model.doppler_w.detach().cpu().numpy().tolist()
            (out / f"{split}__{variant}.json").write_text(json.dumps(rec, indent=2))
            r1 = metrics["Root1"]; r2_ = metrics["Root2"]
            print(f"[{split}/{variant}] {rec['wall_s']:.0f}s  "
                  f"R1 g{r1['gamma_R2']:.3f} o{r1['omega_R2']:.3f} X{r1['X1_R2']:.3f} "
                  f"Bn{r1['Bn_R2']:.3f} Bp{r1['Bp_R2']:.3f} | "
                  f"R2 g{r2_['gamma_R2']:.3f} o{r2_['omega_R2']:.3f} X{r2_['X1_R2']:.3f} "
                  f"Bn{r2_['Bn_R2']:.3f} Bp{r2_['Bp_R2']:.3f}", flush=True)


if __name__ == "__main__":
    main()
