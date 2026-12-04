"""Minimal load and inference example for SmallJumpDiffusion (safetensors)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from model import SmallJumpDiffusion


def score_subset(xs: np.ndarray, M: int = 512) -> dict[str, float]:
    xs = np.sort(np.asarray(xs, dtype=np.int64))
    J = xs.size
    iu = np.triu_indices(J, k=0)
    sum_counts = np.bincount((xs[:, None] + xs[None, :])[iu], minlength=2 * M + 2)
    sum_4cyc = int(np.sum(sum_counts * (sum_counts - 1) // 2))
    iu_s = np.triu_indices(J, k=1)
    diff_counts = np.bincount(xs[iu_s[1]] - xs[iu_s[0]], minlength=M + 1)
    diff_4cyc = int(np.sum(diff_counts * (diff_counts - 1) // 2))
    mean_x = float(np.mean(xs))
    ov = float(np.mean(xs.astype(np.float64) ** 2)) / max(1e-9, mean_x * mean_x)
    energy = float(sum_4cyc + diff_4cyc) + 120.0 * (ov - 1.0) + 80.0 * ((mean_x - 0.5 * M) / M) ** 2
    return {"sum_4cyc": sum_4cyc, "diff_4cyc": diff_4cyc, "total_4cyc": sum_4cyc + diff_4cyc, "overshoot": ov, "energy": energy}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("small_jump_diffusion_m512_j48_repro.safetensors"))
    parser.add_argument("--fft-mode", choices=["both", "single"], default="both")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--temp", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallJumpDiffusion(M=512, channels=48, fft_mode=args.fft_mode).to(device)
    model.load_state_dict(load_file(str(args.weights), device=str(device)))
    model.eval()

    gen = torch.Generator(device=device).manual_seed(args.seed)
    subsets = model.sample_batch(batch_size=args.batch_size, J=48, steps=args.steps, temp=args.temp, generator=gen)
    for i, s in enumerate(subsets):
        assert len(s) == 48 and len(np.unique(s)) == 48 and s[0] >= 1 and s[-1] <= 512
        sc = score_subset(s, M=512)
        print(f"Sample {i}: total_4cyc={sc['total_4cyc']} | overshoot={sc['overshoot']:.4f} | energy={sc['energy']:.2f}")


if __name__ == "__main__":
    main()
