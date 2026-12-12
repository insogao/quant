"""Neural network architectures for L7 HOP Phase 1-lite (E066 / I078-I079).

Spec: `research_reframe/l7_design/L7_HOP_SYNTHESIS_v0.2.md` §4 & §10 (Amendment A1).

All NN arms share:
- Identical causal `TemporalStem` operating on `(B, L=40, C_raw=7)` -> `(B, L, d=64)`.
- Trunk parameter count matched within ±10% (enforced by `assert_trunk_params_matched`).
- Identical linear prediction head `Linear(d, 1)`.

Arms:
  - `A1_param` : ResMLP depth 2 on `[h_last, h_mean]`
  - `A1_depth` : Unshared-weight 2-round temporal mixer (same effective depth as A2)
  - `A1_GRU`   : 1-layer GRU scanning along L=40
  - `A2`       : Loop-2 (shared temporal mixer block run 2 rounds with gated write-back; descriptive only)
  - `A1_bhat`  : Same as A1_param + causal `bhat_grid` (9 dims) concatenated into trunk input
"""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution (left-padded so step t depends only on <= t)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class TemporalStem(nn.Module):
    """Shared causal temporal stem: (B, L, C_raw) -> (B, L, d)."""

    def __init__(self, in_dim: int = 7, d_model: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.conv = CausalConv1d(d_model, d_model, kernel_size=3, dilation=1, groups=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln(self.proj(x)))
        h = F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        return h


class TemporalMixerBlock(nn.Module):
    """Multi-scale causal temporal mixing + channel MLP + gated residual write-back.

    Receptive field per block: dilations (1, 4, 8) with k=5 -> 1 + 4*8 = 33 steps;
    2 rounds cover 65 steps > L=40.
    """

    def __init__(self, d_model: int = 64, mlp_hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.dw1 = CausalConv1d(d_model, d_model, kernel_size=5, dilation=1, groups=d_model)
        self.dw4 = CausalConv1d(d_model, d_model, kernel_size=5, dilation=4, groups=d_model)
        self.dw8 = CausalConv1d(d_model, d_model, kernel_size=5, dilation=8, groups=d_model)
        self.mix = nn.Linear(3 * d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, d_model)
        self.gate = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.ln1(h)
        ut = u.transpose(1, 2)
        c1 = self.dw1(ut)
        c4 = self.dw4(ut)
        c8 = self.dw8(ut)
        t_out = self.mix(torch.cat([c1, c4, c8], dim=1).transpose(1, 2))
        m_out = self.fc2(self.drop(F.gelu(self.fc1(self.ln2(u + t_out)))))
        g = torch.sigmoid(self.gate(u))
        return h + g * self.drop(m_out)


class ResMLPBlock(nn.Module):
    def __init__(self, d_model: int = 64, hidden: int = 160, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.ln(x))))))


class HopNet(nn.Module):
    """Unified wrapper for all 5 Phase 1-lite NN arms with explicit `.stem`, `.trunk`, `.head`."""

    def __init__(
        self,
        arm: str,
        *,
        in_dim: int = 7,
        d_model: int = 64,
        bhat_dim: int = 9,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.arm = arm
        self.d_model = d_model
        self.stem = TemporalStem(in_dim=in_dim, d_model=d_model)

        if arm == "A1_param":
            self.trunk = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                ResMLPBlock(d_model, hidden=160, dropout=dropout),
                ResMLPBlock(d_model, hidden=160, dropout=dropout),
            )
        elif arm == "A1_bhat":
            self.trunk = nn.Sequential(
                nn.Linear(2 * d_model + bhat_dim, d_model),
                nn.GELU(),
                ResMLPBlock(d_model, hidden=160, dropout=dropout),
                ResMLPBlock(d_model, hidden=160, dropout=dropout),
            )
        elif arm == "A2":
            # Loop-2: 1 shared block run twice (descriptive only)
            self.trunk = TemporalMixerBlock(d_model=d_model, mlp_hidden=256, dropout=dropout)
        elif arm == "A1_depth":
            # Unshared 2-round version of A2 with trunk params matched within +-10%
            self.trunk = nn.ModuleList(
                [
                    TemporalMixerBlock(d_model=d_model, mlp_hidden=64, dropout=dropout),
                    TemporalMixerBlock(d_model=d_model, mlp_hidden=64, dropout=dropout),
                ]
            )
        elif arm == "A1_GRU":
            self.trunk = nn.ModuleDict(
                {
                    "gru": nn.GRU(input_size=d_model, hidden_size=92, num_layers=1, batch_first=True),
                    "ln": nn.LayerNorm(92),
                    "proj": nn.Linear(92, d_model),
                }
            )
        else:
            raise ValueError(f"Unknown NN arm={arm!r}")

        self.head = nn.Linear(d_model, 1)

    def trunk_num_params(self) -> int:
        return sum(p.numel() for p in self.trunk.parameters())

    def forward(self, x_win: torch.Tensor, bhat: torch.Tensor | None = None) -> torch.Tensor:
        # x_win: (B, L, C_raw); bhat: (B, bhat_dim) for A1_bhat
        h = self.stem(x_win)  # (B, L, d)
        if self.arm == "A1_param":
            z = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)
            out = self.trunk(z)
        elif self.arm == "A1_bhat":
            if bhat is None:
                raise ValueError("A1_bhat requires bhat tensor")
            z = torch.cat([h[:, -1, :], h.mean(dim=1), bhat], dim=-1)
            out = self.trunk(z)
        elif self.arm == "A2":
            h = self.trunk(h)
            h = self.trunk(h)
            out = h[:, -1, :]
        elif self.arm == "A1_depth":
            h = self.trunk[0](h)
            h = self.trunk[1](h)
            out = h[:, -1, :]
        elif self.arm == "A1_GRU":
            seq_out, _ = self.trunk["gru"](h)
            out = F.gelu(self.trunk["proj"](self.trunk["ln"](seq_out[:, -1, :])))
        else:
            raise AssertionError(self.arm)
        return self.head(out).squeeze(-1)


NN_ARMS: tuple[str, ...] = ("A1_param", "A1_depth", "A1_GRU", "A2", "A1_bhat")


def build_all_nn_arms(*, in_dim: int = 7, d_model: int = 64, bhat_dim: int = 9, dropout: float = 0.1) -> dict[str, HopNet]:
    return {a: HopNet(a, in_dim=in_dim, d_model=d_model, bhat_dim=bhat_dim, dropout=dropout) for a in NN_ARMS}


def assert_trunk_params_matched(models: Mapping[str, HopNet], tol: float = 0.10) -> dict[str, int]:
    counts = {k: m.trunk_num_params() for k, m in models.items()}
    ref = counts.get("A2", next(iter(counts.values())))
    for name, c in counts.items():
        rel = abs(c - ref) / max(ref, 1)
        if rel > tol:
            raise AssertionError(f"Trunk param mismatch: {name}={c} vs ref={ref} (rel={rel:.4f} > {tol})")
    return counts
