"""Multi-encoder, multi-head MARS-F surrogate model — Sprint-6 (A7) frozen architecture.

This is the architecture that produced the best overall results across
Sprints 1-11 (see IMPROVEMENT_PLAN.md scoreboard):

    bound (B,2,50) ─► CircularConv1D encoder ─┐
    prof_in (B,5,50) ─► Conv1D encoder ──────┤
    drive   (B,2,50) ─► Conv1D encoder ──────┤  concat
    scalars (B,Ns)   ─► MLP encoder ─────────┘
                                              │
                                              ▼
                                          latent z
                                              │
                       ┌──────────────────────┼─────────────────────┐
                       ▼                      ▼                     ▼
                 head_scalar              head_X1               head_Bwall
              (gamma, omega,           MLP -> (100,)         UNetWallDecoder
               log_X1normfac)                                  -> (2, 50) cyclic

Both the boundary encoder and the wall decoder use circular padding so
the predicted (R,Z) inputs / (Bn,Bp) outputs are continuous functions of
poloidal angle.

Abandoned features removed during the post-Sprint-11 cleanup:
  * A3 UncertaintyWeightedLoss (Kendall-Gal) — collapses to log_var clamps.
  * A4 ComplexEigenvalueHead          — degraded all scalar metrics.
  * A8 sign-classification head       — every variant (v1/v2/v3) hurt OOD.
  * B1 rotation-shape drive channel   — regressed Bn (rotation shape is
                                        constant in QHDB single-shot data).
  * Legacy WallDecoder (non-UNet)     — strictly dominated by UNet head.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CircPad1d(nn.Module):
    def __init__(self, pad: int) -> None:
        super().__init__()
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, (self.pad, self.pad), mode="circular")


def _circular_conv(in_ch: int, out_ch: int, k: int = 5) -> nn.Module:
    """Conv1d with circular padding so that x[..., 0] connects to x[..., -1]."""
    pad = k // 2
    return nn.Sequential(
        _CircPad1d(pad),
        nn.Conv1d(in_ch, out_ch, kernel_size=k),
        nn.GELU(),
    )


class Conv1DEncoder(nn.Module):
    """Stack of (Conv1d -> GELU) blocks ending in global average pooling."""

    def __init__(self, in_ch: int, channels=(32, 64, 128), *,
                 circular: bool = False, kernel: int = 5) -> None:
        super().__init__()
        layers = []
        prev = in_ch
        for c in channels:
            if circular:
                layers.append(_circular_conv(prev, c, kernel))
            else:
                layers.append(nn.Sequential(
                    nn.Conv1d(prev, c, kernel, padding=kernel // 2),
                    nn.GELU(),
                ))
            prev = c
        self.blocks = nn.Sequential(*layers)
        self.out_dim = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(x)
        return h.mean(dim=-1)  # global-average-pool -> (B, C)


class MLP(nn.Module):
    def __init__(self, dims, *, dropout: float = 0.0) -> None:
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FiLM(nn.Module):
    """Feature-wise linear modulation: y = gamma(z) * x + beta(z)."""

    def __init__(self, latent_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(latent_dim, 2 * channels)
        self.channels = channels

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        ab = self.proj(z)
        a, b = ab.chunk(2, dim=-1)
        return x * a.unsqueeze(-1) + b.unsqueeze(-1)


class UNetWallDecoder(nn.Module):
    """3-level circular U-Net decoder with Fourier positional encoding.

    Sprint 2 (A1) — produced the breakthrough Bn improvement and remained
    in every subsequent best-config checkpoint.

    Architecture (for out_len=50)::

      z ──► fc ──► (B, C, 13) ──► FiLM ──► conv+PE ──► upsample
                                                              │
      (B, C, 25) ◄────────────────────────────────────────────┘
            │──► FiLM ──► conv+PE ──► upsample
                                              │
      (B, C, 50) ◄────────────────────────────┘
            └──► FiLM ──► conv+PE ──► head ──► (B, 2, 50)
    """

    N_FOURIER = 8  # k = 1..8  →  16 PE channels

    def __init__(self, latent_dim: int, channels: int = 64,
                 out_len: int = 50) -> None:
        super().__init__()
        n_pe = 2 * self.N_FOURIER   # 16
        self.channels = channels
        self.out_len = out_len
        self.L13 = out_len // 4 + 1  # 13 for out_len=50
        self.L25 = out_len // 2      # 25

        # Fixed Fourier positional encoding (16, out_len)
        theta = torch.linspace(-math.pi, math.pi, out_len)
        pe = torch.cat(
            [torch.stack([torch.sin((k + 1) * theta),
                          torch.cos((k + 1) * theta)])
             for k in range(self.N_FOURIER)], dim=0)
        self.register_buffer("pe_full", pe)   # (16, out_len)

        # Coarse level
        self.fc_c   = nn.Linear(latent_dim, channels * self.L13)
        self.film_c = FiLM(latent_dim, channels)
        self.conv_c = nn.Sequential(
            _CircPad1d(2), nn.Conv1d(channels + n_pe, channels, 5), nn.GELU())

        # Medium level
        self.film_m = FiLM(latent_dim, channels)
        self.conv_m = nn.Sequential(
            _CircPad1d(2), nn.Conv1d(channels + n_pe, channels, 5), nn.GELU(),
            _CircPad1d(2), nn.Conv1d(channels, channels, 5), nn.GELU())

        # Fine level
        self.film_f = FiLM(latent_dim, channels)
        self.conv_f = nn.Sequential(
            _CircPad1d(2), nn.Conv1d(channels + n_pe, channels, 5), nn.GELU(),
            _CircPad1d(2), nn.Conv1d(channels, channels, 5), nn.GELU())

        self.head = nn.Conv1d(channels, 2, kernel_size=1)

    def _pe(self, length: int, B: int) -> torch.Tensor:
        if length == self.out_len:
            pe = self.pe_full.unsqueeze(0)
        else:
            pe = F.interpolate(self.pe_full.unsqueeze(0), size=length,
                               mode="linear", align_corners=False)
        return pe.expand(B, -1, -1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        # Coarse
        h = self.fc_c(z).view(B, self.channels, self.L13)
        h = self.film_c(h, z)
        h = self.conv_c(torch.cat([h, self._pe(self.L13, B)], dim=1))
        # Medium
        h = F.interpolate(h, self.L25, mode="linear", align_corners=False)
        h = self.film_m(h, z)
        h = self.conv_m(torch.cat([h, self._pe(self.L25, B)], dim=1))
        # Fine
        h = F.interpolate(h, self.out_len, mode="linear", align_corners=False)
        h = self.film_f(h, z)
        h = self.conv_f(torch.cat([h, self._pe(self.out_len, B)], dim=1))
        return self.head(h)   # (B, 2, out_len)


@dataclass
class SurrogateConfig:
    """Sprint-6 (A7) base config; Sprint 14 adds latent scaling;
    Sprint 15 adds two-encoder split and optional LayerNorm.

    The optimiser-side controls (omega_scale_ref, omega_weight, spectral_loss)
    are training hyperparameters and live in scripts/train.py, not here.
    """
    scalar_dim: int
    latent_dim: int = 256
    prof_in_dim: int = 3             # prof_in channels: pprime, ffprime, ne
    bound_channels: tuple = (32, 64, 128)
    prof_channels: tuple = (32, 64, 128)
    drive_channels: tuple = (32, 64, 128)
    # Single scalar encoder (Sprint ≤6 / backward-compat when use_two_encoders=False)
    scalar_hidden: tuple = (128, 128)
    # Two-encoder split (Sprint 15+, active when use_two_encoders=True)
    use_two_encoders: bool = False   # if True, split scalars into eq/ctrl sub-encoders
    eq_dim: int = 21                 # number of EQ_SCALAR features (first eq_dim dims)
    eq_hidden: tuple = (128, 128)    # equilibrium sub-encoder hidden dims
    ctrl_hidden: tuple = (64, 64)    # control sub-encoder hidden dims
    # Optional output normalisation for OOD robustness
    use_layer_norm: bool = False     # LayerNorm after each encoder output
    head_hidden: tuple = (256, 128)
    head_x1_hidden: Optional[tuple] = None
    x1_len: int = 100
    wall_len: int = 50
    dropout: float = 0.0
    head_x1_dropout: Optional[float] = None
    scalar_feature_dropout: float = 0.0
    # Sprint 16 ω-1: auxiliary sign classification head.
    # When True, head_scalar outputs 4 values: (gamma, omega, omega_sign_logit,
    # log_X1n).  The sign logit is trained with BCE and used at inference to
    # correct the sign of the MSE-trained omega output.
    omega_sign_head: bool = False
    # Sprint 16 R-1: Doppler-frame ω auxiliary supervised head.
    # When True, head_scalar gains an extra output for omega_plasma
    # (= omega_lab - n * rot_mean).  At inference, omega_lab is returned as
    # pred["omega"]; omega_plasma is an auxiliary output only used in training.
    omega_plasma_head: bool = False


class MARSFSurrogate(nn.Module):
    def __init__(self, cfg: SurrogateConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.enc_bound = Conv1DEncoder(2, cfg.bound_channels, circular=True)
        self.enc_prof  = Conv1DEncoder(cfg.prof_in_dim, cfg.prof_channels)
        self.enc_drive = Conv1DEncoder(2, cfg.drive_channels)

        if cfg.use_two_encoders:
            ctrl_dim = cfg.scalar_dim - cfg.eq_dim
            self.enc_eq   = MLP((cfg.eq_dim, *cfg.eq_hidden), dropout=cfg.dropout)
            self.enc_ctrl = MLP((ctrl_dim, *cfg.ctrl_hidden), dropout=cfg.dropout)
            enc_scalar_out = cfg.eq_hidden[-1] + cfg.ctrl_hidden[-1]
        else:
            self.enc_scalar = MLP(
                (cfg.scalar_dim, *cfg.scalar_hidden), dropout=cfg.dropout)
            enc_scalar_out = cfg.scalar_hidden[-1]

        if cfg.use_layer_norm:
            self.ln_bound = nn.LayerNorm(self.enc_bound.out_dim)
            self.ln_prof  = nn.LayerNorm(self.enc_prof.out_dim)
            self.ln_drive = nn.LayerNorm(self.enc_drive.out_dim)
            if cfg.use_two_encoders:
                self.ln_eq   = nn.LayerNorm(cfg.eq_hidden[-1])
                self.ln_ctrl = nn.LayerNorm(cfg.ctrl_hidden[-1])
            else:
                self.ln_scalar = nn.LayerNorm(cfg.scalar_hidden[-1])

        fused = (self.enc_bound.out_dim + self.enc_prof.out_dim
                 + self.enc_drive.out_dim + enc_scalar_out)
        self.fuse = MLP((fused, cfg.latent_dim, cfg.latent_dim),
                        dropout=cfg.dropout)

        _n_scalar = 3 + int(cfg.omega_sign_head) + int(cfg.omega_plasma_head)
        self.head_scalar = MLP(
            (cfg.latent_dim, *cfg.head_hidden, _n_scalar),
            dropout=cfg.dropout)
        x1_dropout = cfg.dropout if cfg.head_x1_dropout is None else cfg.head_x1_dropout
        x1_hidden = cfg.head_hidden if cfg.head_x1_hidden is None else cfg.head_x1_hidden
        self.head_x1 = MLP(
            (cfg.latent_dim, *x1_hidden, cfg.x1_len), dropout=x1_dropout)
        self.head_wall = UNetWallDecoder(
            cfg.latent_dim, channels=96, out_len=cfg.wall_len)

    def _regularize_scalars(self, scalars: torch.Tensor) -> torch.Tensor:
        p = self.cfg.scalar_feature_dropout
        if not self.training or p <= 0.0 or self.cfg.eq_dim <= 0:
            return scalars
        eq = scalars[..., :self.cfg.eq_dim]
        ctrl = scalars[..., self.cfg.eq_dim:]
        keep = torch.rand_like(eq) >= p
        eq = eq * keep.to(eq.dtype)
        return torch.cat([eq, ctrl], dim=-1)

    def encode(self, batch: dict) -> torch.Tensor:
        z_b = self.enc_bound(batch["bound"])
        z_p = self.enc_prof(batch["prof_in"])
        z_d = self.enc_drive(batch["drive"])
        scalars = self._regularize_scalars(batch["scalars"])
        if self.cfg.use_two_encoders:
            z_eq   = self.enc_eq(scalars[..., :self.cfg.eq_dim])
            z_ctrl = self.enc_ctrl(scalars[..., self.cfg.eq_dim:])
            if self.cfg.use_layer_norm:
                z_b    = self.ln_bound(z_b)
                z_p    = self.ln_prof(z_p)
                z_d    = self.ln_drive(z_d)
                z_eq   = self.ln_eq(z_eq)
                z_ctrl = self.ln_ctrl(z_ctrl)
            return self.fuse(torch.cat([z_b, z_p, z_d, z_eq, z_ctrl], dim=-1))
        else:
            z_s = self.enc_scalar(scalars)
            if self.cfg.use_layer_norm:
                z_b = self.ln_bound(z_b)
                z_p = self.ln_prof(z_p)
                z_d = self.ln_drive(z_d)
                z_s = self.ln_scalar(z_s)
            return self.fuse(torch.cat([z_b, z_p, z_d, z_s], dim=-1))

    def forward(self, batch: dict) -> dict:
        z = self.encode(batch)
        scalar_out = self.head_scalar(z)
        result = {
            "gamma": scalar_out[..., 0],
            "omega": scalar_out[..., 1],
            "X1":    self.head_x1(z),
            "Bwall": self.head_wall(z),
        }
        i = 2
        if self.cfg.omega_sign_head:
            result["omega_sign_logit"] = scalar_out[..., i]; i += 1
        if self.cfg.omega_plasma_head:
            result["omega_plasma"] = scalar_out[..., i]; i += 1
        result["log_X1n"] = scalar_out[..., i]
        return result


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class UnifiedPerRootHeadSurrogate(MARSFSurrogate):
    """Unified Root1+Root2 forward surrogate (the deployed conv_enc model).

    A single shared multi-encoder (the ``MARSFSurrogate`` encoder above) is fed
    the n-free structured input, and a SEPARATE head branch per root emits that
    root's 3-mode (n=1,2,3) spectrum. Output is concatenated to a 6-slot layout:
    slots 0-2 = Root1 (n=1,2,3), slots 3-5 = Root2 (n=1,2,3).

    The per-root heads (vs one shared 6-slot head) let each root's scalar/X1/wall
    decoders fully specialise — Root1 and Root2 are the two unstable eigenmodes of
    the same eigenproblem and live on different target scales.

    forward(batch) -> {
        "gamma":   (B, 6),  "omega":  (B, 6),  "log_X1n": (B, 6),
        "X1":      (B, 6, x1_len),
        "Bwall":   (B, 6, 2, wall_len),   # channel 0 = Bn, channel 1 = Bp
    }
    """

    def __init__(self, cfg: SurrogateConfig, n_roots: int = 2,
                 n_modes_per_root: int = 3) -> None:
        super().__init__(cfg)
        self.n_roots = n_roots
        self.n_modes_per_root = n_modes_per_root
        x1_hidden = cfg.head_x1_hidden if cfg.head_x1_hidden is not None else cfg.head_hidden
        x1_dropout = cfg.dropout if cfg.head_x1_dropout is None else cfg.head_x1_dropout
        del self.head_scalar, self.head_x1, self.head_wall   # drop base heads (unused)
        M = n_modes_per_root
        self.root_scalar = nn.ModuleList()
        self.root_x1 = nn.ModuleList()
        self.root_wall = nn.ModuleList()
        for _ in range(n_roots):
            self.root_scalar.append(MLP((cfg.latent_dim, *cfg.head_hidden, 3 * M),
                                        dropout=cfg.dropout))
            self.root_x1.append(MLP((cfg.latent_dim, *x1_hidden, cfg.x1_len * M),
                                    dropout=x1_dropout))
            w = UNetWallDecoder(cfg.latent_dim, channels=96, out_len=cfg.wall_len)
            w.head = nn.Conv1d(96, 2 * M, kernel_size=1)
            self.root_wall.append(w)

    def forward(self, batch: dict) -> dict:
        z = self.encode(batch)
        M = self.n_modes_per_root
        g, o, lx, x1, bw = [], [], [], [], []
        for r in range(self.n_roots):
            s = self.root_scalar[r](z).view(-1, M, 3)
            xx = self.root_x1[r](z).view(-1, M, self.cfg.x1_len)
            ww = self.root_wall[r](z).view(-1, M, 2, self.cfg.wall_len)
            g.append(s[..., 0]); o.append(s[..., 1]); lx.append(s[..., 2])
            x1.append(xx); bw.append(ww)
        return {"gamma": torch.cat(g, 1), "omega": torch.cat(o, 1),
                "log_X1n": torch.cat(lx, 1), "X1": torch.cat(x1, 1),
                "Bwall": torch.cat(bw, 1)}


__all__ = ["SurrogateConfig", "MARSFSurrogate", "UnifiedPerRootHeadSurrogate",
           "UNetWallDecoder", "Conv1DEncoder", "MLP", "FiLM", "n_parameters"]
