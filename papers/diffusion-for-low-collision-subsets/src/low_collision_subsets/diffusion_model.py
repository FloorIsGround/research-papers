"""Discrete masked-denoising-inspired subset sampler (`SmallJumpDiffusion`) and ablations.

Faithfully reproduces the exact architecture from `diffusion_jump_amortization.py`
(70,945 parameters at channels=48, 3 residual Conv1d blocks) plus controlled ablations:
  - fft_mode='both' (original 6-channel input with redundant sum_p and diff_p)
  - fft_mode='single' (5-channel input removing duplicate diff_p)
  - fft_mode='none' (4-channel input removing FFT collision pressure altogether)
  - dynamic length support so zero-shot transfer to unseen domain sizes M' can be tested cleanly.
"""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

FFTMode = Literal["both", "single", "none"]


def compute_fft_collision_pressures(x_soft: Tensor) -> tuple[Tensor, Tensor]:
    """Exact reproduction of `_collision_pressures` from `diffusion_jump_amortization.py`.

    Returns `(sum_p / 20.0, diff_p / 20.0)`. As proved in the manuscript,
    `sum_p == diff_p` identically in exact arithmetic because
    `rfft(irfft(fx * fx)) * conj(fx) == fx^2 * conj(fx) == (fx * conj(fx)) * fx`.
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


def direct_triple_correlation_pressure(x: np.ndarray) -> np.ndarray:
    """Independent O(M^3) direct triple sum P(i) = sum_{j,a,b} x[j]*x[a]*x[b] * 1[i+j == a+b]."""
    x_arr = np.asarray(x, dtype=np.float64)
    M = x_arr.size
    # Linear autoconvolution C[s] = sum_{a+b=s} x[a]*x[b] for s in 0..2M-2
    conv = np.zeros(2 * M - 1, dtype=np.float64)
    for a in range(M):
        xa = x_arr[a]
        if xa == 0.0:
            continue
        for b in range(M):
            conv[a + b] += xa * x_arr[b]
    out = np.zeros(M, dtype=np.float64)
    for i in range(M):
        acc = 0.0
        for j in range(M):
            acc += x_arr[j] * conv[i + j]
        out[i] = acc
    return out


class SmallJumpDiffusion(nn.Module):
    """1D residual ConvNet + optional FFT collision-pressure discrete masked sampler."""

    def __init__(self, M: int, channels: int = 48, fft_mode: FFTMode = "both"):
        super().__init__()
        self.M = M
        self.channels = channels
        self.fft_mode: FFTMode = fft_mode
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

    def _collision_pressures(self, x_soft: Tensor) -> tuple[Tensor, Tensor]:
        return compute_fft_collision_pressures(x_soft)

    def forward(self, x_t: Tensor, is_masked: Tensor, t_norm: Tensor) -> Tensor:
        B, M = x_t.shape
        if M == self.M:
            pos = self.pos_grid.expand(B, 1, M)
        else:
            pos = torch.linspace(0.0, 1.0, M, device=x_t.device, dtype=x_t.dtype).view(1, 1, M).expand(B, 1, M)
        t_ch = t_norm.view(B, 1, 1).expand(B, 1, M)

        if self.fft_mode == "both":
            active = x_t * (1.0 - is_masked)
            sum_p, diff_p = self._collision_pressures(active)
            feats = torch.cat(
                (torch.stack((x_t, is_masked, sum_p, diff_p), dim=1), pos, t_ch),
                dim=1,
            )
        elif self.fft_mode == "single":
            active = x_t * (1.0 - is_masked)
            sum_p, _ = self._collision_pressures(active)
            feats = torch.cat(
                (torch.stack((x_t, is_masked, sum_p), dim=1), pos, t_ch),
                dim=1,
            )
        else:
            feats = torch.cat(
                (torch.stack((x_t, is_masked), dim=1), pos, t_ch),
                dim=1,
            )

        h = F.gelu(self.in_proj(feats))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_proj(h).squeeze(1)

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        J: int,
        steps: int = 16,
        temp: float = 0.8,
        *,
        M_override: int | None = None,
        generator: torch.Generator | None = None,
    ) -> np.ndarray:
        """Iterative Gumbel-top-k unmasking projecting to exact cardinality J."""
        device = self.pos_grid.device
        M = self.M if M_override is None else int(M_override)
        if not (0 <= J <= M):
            raise ValueError(f"Require 0 <= J <= M, got J={J}, M={M}.")
        if steps <= 0:
            raise ValueError(f"Require steps > 0, got steps={steps}.")

        x = torch.zeros((batch_size, M), device=device)
        is_masked = torch.ones((batch_size, M), device=device)

        per_step = [J // steps + (1 if s < (J % steps) else 0) for s in range(steps)]
        for s_idx, k_add in enumerate(per_step):
            if k_add == 0:
                continue
            t_val = torch.full((batch_size,), 1.0 - s_idx / steps, device=device)
            logits = self(x, is_masked, t_val)
            logits = logits.masked_fill(is_masked < 0.5, -1e9)
            u = torch.rand(logits.shape, generator=generator, device=device).clamp(1e-6, 1.0 - 1e-6)
            g = -torch.log(-torch.log(u))
            scores = logits / max(1e-3, temp) + g
            topk = scores.topk(k_add, dim=-1).indices
            x.scatter_(1, topk, 1.0)
            is_masked.scatter_(1, topk, 0.0)

        idx = torch.topk(x, J, dim=-1).indices + 1
        return idx.sort(dim=-1).values.cpu().numpy().astype(np.int64)


def train_jump_diffusion(
    train_sets: list[np.ndarray],
    M: int,
    J: int,
    *,
    device: torch.device,
    seed: int = 202612,
    channels: int = 48,
    fft_mode: FFTMode = "both",
    train_steps: int = 400,
    batch_size: int = 32,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[SmallJumpDiffusion, dict[str, float]]:
    """Train SmallJumpDiffusion with explicit CUDA synchronization around wall-clock timing."""
    n_train = len(train_sets)
    X_train = torch.zeros((n_train, M), dtype=torch.float32, device=device)
    for i, s in enumerate(train_sets):
        X_train[i, s - 1] = 1.0

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SmallJumpDiffusion(M=M, channels=channels, fft_mode=fft_mode).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos_w = torch.tensor([(M - J) / max(1.0, J * 0.5)], device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    final_loss = 0.0
    for _ in range(train_steps):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        x0 = X_train[idx]
        t_u = torch.rand((batch_size,), device=device)
        keep_prob = (1.0 - t_u).view(batch_size, 1)
        keep_pos = (torch.rand_like(x0) < keep_prob) & (x0 > 0.5)
        x_t = keep_pos.float()
        is_masked = 1.0 - x_t
        logits = model(x_t, is_masked, t_u)
        target = x0 * is_masked
        loss = (
            F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_w, reduction="none") * is_masked
        ).sum() / is_masked.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    model.eval()

    return model, {
        "n_params": int(n_params),
        "train_s": float(train_s),
        "final_loss": float(final_loss),
        "train_steps": int(train_steps),
        "fft_mode": fft_mode,
        "seed": int(seed),
    }
