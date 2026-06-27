"""Fully-connected 'Shared Encoder' MLP forward surrogate (Madireddy et al., output-3.pdf
Model D). Drop-in alternative to the multi-encoder conv MARSFSurrogate: same batch
interface {bound, prof_in, drive, scalars}, flattened internally.

Shared encoder [512, 512, 256, 256] (Linear -> LayerNorm -> ReLU -> Dropout), then four
task heads (scalar 2, Bn 50, Bp 50, X1 100).
"""
from __future__ import annotations
import torch
import torch.nn as nn


def _enc_block(d_in, d_out, dropout):
    return nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out),
                         nn.ReLU(), nn.Dropout(dropout))


def _head(d_in, d_hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out))


class SharedEncoderMLP(nn.Module):
    def __init__(self, in_dim: int, wall_len: int = 50, x1_len: int = 100,
                 hidden=(512, 512, 256, 256), dropout: float = 0.1):
        super().__init__()
        self.wall_len, self.x1_len = wall_len, x1_len
        dims = [in_dim, *hidden]
        self.encoder = nn.Sequential(*[_enc_block(dims[i], dims[i + 1], dropout)
                                       for i in range(len(hidden))])
        h = hidden[-1]
        self.head_scalar = _head(h, 64, 2)            # gamma, omega
        self.head_bn = _head(h, 64, wall_len)
        self.head_bp = _head(h, 64, wall_len)
        self.head_x1 = _head(h, 128, x1_len)

    def _flatten(self, batch: dict) -> torch.Tensor:
        B = batch["scalars"].shape[0]
        return torch.cat([batch["bound"].reshape(B, -1),
                          batch["prof_in"].reshape(B, -1),
                          batch["drive"].reshape(B, -1),
                          batch["scalars"].reshape(B, -1)], dim=1)

    def forward(self, batch: dict) -> dict:
        z = self.encoder(self._flatten(batch))
        s = self.head_scalar(z)
        bn = self.head_bn(z); bp = self.head_bp(z)
        return {"gamma": s[:, 0], "omega": s[:, 1],
                "X1": self.head_x1(z),
                "Bwall": torch.stack([bn, bp], dim=1)}     # (B, 2, wall_len)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class _Cfg:
    def __init__(self, x1_len, wall_len): self.x1_len = x1_len; self.wall_len = wall_len


class SharedEncoderMLPUnified(nn.Module):
    """Multi-mode / multi-root (unified) MLP: Model D shared encoder + per-root heads that
    emit 2 roots x 3 modes = 6 slots. n-free input. Drop-in for scripts/train_unified.py
    (forward returns gamma/omega/log_X1n (B,6), X1 (B,6,100), Bwall (B,6,2,50))."""

    def __init__(self, in_dim: int, n_roots: int = 2, n_modes: int = 3,
                 wall_len: int = 50, x1_len: int = 100,
                 hidden=(512, 512, 256, 256), dropout: float = 0.1):
        super().__init__()
        self.n_roots, self.n_modes = n_roots, n_modes
        self.wall_len, self.x1_len = wall_len, x1_len
        self.cfg = _Cfg(x1_len, wall_len)
        dims = [in_dim, *hidden]
        self.encoder = nn.Sequential(*[_enc_block(dims[i], dims[i + 1], dropout)
                                       for i in range(len(hidden))])
        h = hidden[-1]
        # one head branch per root; each emits all 3 modes
        self.root_scalar = nn.ModuleList([_head(h, 64, n_modes * 3) for _ in range(n_roots)])
        self.root_bn = nn.ModuleList([_head(h, 64, n_modes * wall_len) for _ in range(n_roots)])
        self.root_bp = nn.ModuleList([_head(h, 64, n_modes * wall_len) for _ in range(n_roots)])
        self.root_x1 = nn.ModuleList([_head(h, 128, n_modes * x1_len) for _ in range(n_roots)])

    def _flatten(self, batch):
        B = batch["scalars"].shape[0]
        return torch.cat([batch["bound"].reshape(B, -1), batch["prof_in"].reshape(B, -1),
                          batch["drive"].reshape(B, -1), batch["scalars"].reshape(B, -1)], dim=1)

    def forward(self, batch: dict) -> dict:
        B = batch["scalars"].shape[0]
        z = self.encoder(self._flatten(batch))
        g, o, lx, X1, Bn, Bp = [], [], [], [], [], []
        for r in range(self.n_roots):
            s = self.root_scalar[r](z).view(B, self.n_modes, 3)
            g.append(s[..., 0]); o.append(s[..., 1]); lx.append(s[..., 2])
            X1.append(self.root_x1[r](z).view(B, self.n_modes, self.x1_len))
            Bn.append(self.root_bn[r](z).view(B, self.n_modes, self.wall_len))
            Bp.append(self.root_bp[r](z).view(B, self.n_modes, self.wall_len))
        gamma = torch.cat(g, 1); omega = torch.cat(o, 1); log_X1n = torch.cat(lx, 1)
        X1 = torch.cat(X1, 1)                                   # (B, 6, x1_len)
        bn = torch.cat(Bn, 1); bp = torch.cat(Bp, 1)           # (B, 6, wall_len)
        Bwall = torch.stack([bn, bp], dim=2)                   # (B, 6, 2, wall_len)
        return {"gamma": gamma, "omega": omega, "log_X1n": log_X1n, "X1": X1, "Bwall": Bwall}
