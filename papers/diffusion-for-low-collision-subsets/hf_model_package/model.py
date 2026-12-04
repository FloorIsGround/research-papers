"""Minimal self-contained implementation of SmallJumpDiffusion for integer-subset generation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

FFTMode = Literal["both", "single", "none"]


def compute_fft_collision_pressures(x_soft: Tensor) -> tuple[Tensor, Tensor]:
    """O(M log M) aperiodic triple-correlation pressure via length-2M rFFT.

    Note: `sum_p` and `diff_p` are algebraically identical in exact arithmetic.
    Both channels are preserved when `fft_mode="both"` for exact compatibility
    with the faithful 70,945-parameter reproduction checkpoint.
    """
    _, M = x_soft.shape
    n_fft = 2 * M
    fx = torch.fft.rfft(x_soft.float(), n=n_fft)
    conv = torch.fft.irfft(fx * fx, n=n_fft)
    fc = torch.fft.rfft(conv, n=n_fft)
    sum_p = torch.fft.irfft(fc * torch.conj(fx), n=n_fft)[:, :M]
    corr = torch.fft.irfft(fx * torch.conj(fx), n=n_fft)
    fd = torch.fft.rfft(corr, n=n_fft)
    diff_p = torch.fft.irfft(fd * fx, n=n_fft)[:, :M]
    return sum_p / 20.0, diff_p / 20.0


class SmallJumpDiffusion(nn.Module):
    """1D residual ConvNet + FFT collision-pressure masked discrete subset sampler."""

    def __init__(self, M: int = 512, channels: int = 48, fft_mode: FFTMode = "both"):
        super().__init__()
        self.M = M
        self.channels = channels
        self.fft_mode = fft_mode
        in_ch = {"both": 6, "single": 5, "none": 4}[fft_mode]
        self.in_proj = nn.Conv1d(in_ch, channels, kernel_size=5, padding=2)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(channels, channels, kernel_size=5, padding=2),
                    nn.GELU(),
                    nn.Conv1d(channels, channels, kernel_size=5, padding=2),
                )
                for _ in range(3)
            ]
        )
        self.out_proj = nn.Conv1d(channels, 1, kernel_size=1)
        pos = torch.linspace(0.0, 1.0, M).view(1, 1, M)
        self.register_buffer("pos_grid", pos)

    def forward(self, x_t: Tensor, is_masked: Tensor, t_norm: Tensor) -> Tensor:
        B, M = x_t.shape
        pos = (
            self.pos_grid.expand(B, 1, M)
            if M == self.M
            else torch.linspace(0.0, 1.0, M, device=x_t.device, dtype=x_t.dtype).view(1, 1, M).expand(B, 1, M)
        )
        t_ch = t_norm.view(B, 1, 1).expand(B, 1, M)
        if self.fft_mode == "both":
            sum_p, diff_p = compute_fft_collision_pressures(x_t * (1.0 - is_masked))
            feats = torch.cat((torch.stack((x_t, is_masked, sum_p, diff_p), dim=1), pos, t_ch), dim=1)
        elif self.fft_mode == "single":
            sum_p, _ = compute_fft_collision_pressures(x_t * (1.0 - is_masked))
            feats = torch.cat((torch.stack((x_t, is_masked, sum_p), dim=1), pos, t_ch), dim=1)
        else:
            feats = torch.cat((torch.stack((x_t, is_masked), dim=1), pos, t_ch), dim=1)
        h = F.gelu(self.in_proj(feats))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_proj(h).squeeze(1)

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        J: int = 48,
        steps: int = 16,
        temp: float = 0.6,
        *,
        M_override: int | None = None,
        generator: torch.Generator | None = None,
    ) -> np.ndarray:
        """Iteratively unmask J distinct integers in {1, ..., M} via Gumbel-top-k."""
        device = self.pos_grid.device
        M = self.M if M_override is None else int(M_override)
        x = torch.zeros((batch_size, M), device=device)
        is_masked = torch.ones((batch_size, M), device=device)
        per_step = [J // steps + (1 if s < (J % steps) else 0) for s in range(steps)]
        for s_idx, k_add in enumerate(per_step):
            if k_add == 0:
                continue
            t_val = torch.full((batch_size,), 1.0 - s_idx / steps, device=device)
            logits = self(x, is_masked, t_val).masked_fill(is_masked < 0.5, -1e9)
            u = torch.rand(logits.shape, generator=generator, device=device).clamp(1e-6, 1.0 - 1e-6)
            scores = logits / max(1e-3, temp) - torch.log(-torch.log(u))
            topk = scores.topk(k_add, dim=-1).indices
            x.scatter_(1, topk, 1.0)
            is_masked.scatter_(1, topk, 0.0)
        idx = torch.topk(x, J, dim=-1).indices + 1
        return idx.sort(dim=-1).values.cpu().numpy().astype(np.int64)
