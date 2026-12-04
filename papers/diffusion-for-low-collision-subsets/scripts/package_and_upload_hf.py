"""Package the masked diffusion integer-subset generator into `hf_model_package/` using safetensors.

Includes ONLY the masked diffusion integer-subset generator checkpoints (`SmallJumpDiffusion`)
plus exact config, metrics distinguishing retrained vs original run, provenance, model card,
and a self-contained minimal load/inference example (`model.py`, `example_inference.py`).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "hf_model_package"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    PKG_DIR.mkdir(parents=True, exist_ok=True)

    repro_json = json.loads((ROOT / "data" / "reproduction_original.json").read_text())
    audit_json = json.loads((ROOT / "data" / "full_audit_results.json").read_text())
    source_json = json.loads((ROOT / "provenance" / "source_diffusion_jump_amortization.json").read_text())

    ckpt_2fft_pt = ROOT / "checkpoints" / "small_jump_diffusion_m512_j48_repro.pt"
    ckpt_1fft_pt = ROOT / "checkpoints" / "small_jump_diffusion_m512_j48_1fft.pt"
    assert ckpt_2fft_pt.exists(), f"Missing {ckpt_2fft_pt}; run scripts/reproduce_original.py first."
    assert ckpt_1fft_pt.exists(), f"Missing {ckpt_1fft_pt}; run scripts/run_full_audit.py first."

    # 1. Convert both checkpoints to safetensors (contiguous CPU float32 tensors)
    st_2fft_path = PKG_DIR / "small_jump_diffusion_m512_j48_repro.safetensors"
    st_1fft_path = PKG_DIR / "small_jump_diffusion_m512_j48_1fft.safetensors"

    blob_2fft = torch.load(ckpt_2fft_pt, map_location="cpu", weights_only=True)
    blob_1fft = torch.load(ckpt_1fft_pt, map_location="cpu", weights_only=True)

    save_file({k: v.contiguous().cpu() for k, v in blob_2fft["state_dict"].items()}, str(st_2fft_path))
    save_file({k: v.contiguous().cpu() for k, v in blob_1fft["state_dict"].items()}, str(st_1fft_path))

    # 2. Write exact config.json
    config = {
        "model_type": "small_jump_diffusion_subset_generator",
        "primary_checkpoint": st_2fft_path.name,
        "variants": {
            "faithful_2fft_repro": {
                "filename": st_2fft_path.name,
                "sha256": sha256_file(st_2fft_path),
                "M": 512,
                "J": 48,
                "channels": 48,
                "num_res_blocks": 3,
                "kernel_size": 5,
                "fft_mode": "both",
                "in_channels": 6,
                "num_parameters": 70945,
                "default_sampling_steps": 16,
                "default_sampling_temp": 0.6,
                "training_seed": 202612,
                "teacher_dataset": "120 SA-1200 subsets (seeds 1000..1119), w_overshoot=120.0, w_mean=80.0",
                "train_steps": 400,
                "batch_size": 32,
                "optimizer": "AdamW(lr=3e-3, weight_decay=1e-4)",
                "note": "Exact architectural reproduction of source SmallJumpDiffusion; sum_p and diff_p FFT channels are algebraically identical.",
            },
            "deduplicated_1fft": {
                "filename": st_1fft_path.name,
                "sha256": sha256_file(st_1fft_path),
                "M": 512,
                "J": 48,
                "channels": 48,
                "num_res_blocks": 3,
                "kernel_size": 5,
                "fft_mode": "single",
                "in_channels": 5,
                "num_parameters": 70705,
                "default_sampling_steps": 16,
                "default_sampling_temp": 0.6,
                "training_seed": 202612,
                "teacher_dataset": "120 SA-1200 subsets (seeds 1000..1119), w_overshoot=120.0, w_mean=80.0",
                "train_steps": 400,
                "batch_size": 32,
                "optimizer": "AdamW(lr=3e-3, weight_decay=1e-4)",
                "note": "Clean ablation removing the algebraically duplicate diff_p FFT input channel.",
            },
        },
        "objective": {
            "domain": "{1, ..., M}",
            "cardinality": 48,
            "M": 512,
            "collision_term": "total_4cyc = sum_4cyc + diff_4cyc = 3*Q4_unordered + 2*T3_ap (aperiodic over Z)",
            "overshoot_ratio": "E[X^2] / (E[X])^2",
            "composite_energy": "total_4cyc + 120.0*(overshoot_ratio - 1.0) + 80.0*(mean(X)/M - 0.5)^2",
        },
    }
    (PKG_DIR / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    # 3. Write metrics.json explicitly separating original reported run vs retrained reproduction vs multi-seed audit
    metrics = {
        "weights_provenance_notice": (
            "The original research run (`runs/new_math/diffusion_jump_amortization.json`) did not save model weights. "
            "All safetensors checkpoints in this repository are reproducibly retrained checkpoints trained with the "
            "exact same seed (202612), hyperparameters, and SA-1200 teacher generation protocol."
        ),
        "original_reported_run_no_weights_saved": {
            "source_artifact": "runs/new_math/diffusion_jump_amortization.json",
            "model_params": source_json["model_params"],
            "offline_data_gen_s": source_json["offline_data_gen_s"],
            "offline_train_s": source_json["offline_train_s"],
            "small_diffusion_16step": source_json["methods"]["small_diffusion_16step"],
            "sa_1200_oracle": source_json["methods"]["sa_1200_oracle"],
            "random_uniform": source_json["methods"]["random_uniform"],
        },
        "retrained_faithful_reproduction_seed_202612": {
            "checkpoint": st_2fft_path.name,
            "hardware": repro_json["hardware"],
            "offline_data_gen_s": repro_json["offline_data_gen_s"],
            "offline_train_s": repro_json["offline_train_s"],
            "train_final_loss": repro_json["train_final_loss"],
            "eval_n": 24,
            "temp": 0.6,
            "steps": 16,
            "mean_4cycles": repro_json["methods"]["small_diffusion_16step"]["mean_4cycles"],
            "std_4cycles": repro_json["methods"]["small_diffusion_16step"]["std_4cycles"],
            "mean_overshoot_ratio": repro_json["methods"]["small_diffusion_16step"]["mean_overshoot_ratio"],
            "mean_energy": repro_json["methods"]["small_diffusion_16step"]["mean_energy"],
            "std_energy": repro_json["methods"]["small_diffusion_16step"]["std_energy"],
            "unique_rate": repro_json["methods"]["small_diffusion_16step"]["diversity"]["unique_rate"],
            "exact_train_matches": repro_json["methods"]["small_diffusion_16step"]["diversity"]["exact_train_matches"],
            "nn_train_jaccard_mean": round(
                repro_json["methods"]["small_diffusion_16step"]["diversity"]["nn_train_jaccard_mean"], 4
            ),
        },
        "multi_seed_audit_summary_3seeds_72eval": {
            "diffusion_2fft_orig": {
                "energy_mean": audit_json["methods"]["diffusion_2fft_orig"]["energy_mean"],
                "energy_ci95": audit_json["methods"]["diffusion_2fft_orig"]["energy_ci95"],
                "total_4cyc_mean": audit_json["methods"]["diffusion_2fft_orig"]["total_4cyc_mean"],
                "gpu_b24_median_ms_per_table": round(
                    audit_json["methods"]["diffusion_2fft_orig"]["timing_b24"]["median_ms"], 4
                ),
                "gpu_b1_latency_median_ms": round(
                    audit_json["batch_size_timing_sweep"]["B=1"]["diffusion_2fft_gpu_ms_per_table"]["median_ms"], 4
                ),
                "cpu_b1_latency_median_ms": round(
                    audit_json["batch_size_timing_sweep"]["B=1"]["diffusion_2fft_cpu_ms_per_table"]["median_ms"], 4
                ),
            },
            "diffusion_1fft_dedup": {
                "energy_mean": audit_json["methods"]["diffusion_1fft_dedup"]["energy_mean"],
                "energy_ci95": audit_json["methods"]["diffusion_1fft_dedup"]["energy_ci95"],
                "total_4cyc_mean": audit_json["methods"]["diffusion_1fft_dedup"]["total_4cyc_mean"],
                "gpu_b24_median_ms_per_table": round(
                    audit_json["methods"]["diffusion_1fft_dedup"]["timing_b24"]["median_ms"], 4
                ),
            },
            "strong_baselines_context": {
                "cached_teacher_best_energy": audit_json["methods"]["cached_teacher_best"]["energy_mean"],
                "fft_greedy_0param_energy": audit_json["methods"]["fft_greedy_16step_0param"]["energy_mean"],
                "fft_greedy_0param_gpu_b24_ms": round(
                    audit_json["methods"]["fft_greedy_16step_0param"]["timing_b24"]["median_ms"], 4
                ),
                "sa_1200_python_cpu_energy": audit_json["methods"]["sa_1200_python_cpu"]["energy_mean"],
                "random_uniform_energy": audit_json["methods"]["random_uniform"]["energy_mean"],
            },
        },
    }
    (PKG_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # 4. Self-contained minimal model.py (no external repo dependencies)
    (PKG_DIR / "model.py").write_text(
        '''"""Minimal self-contained implementation of SmallJumpDiffusion for integer-subset generation."""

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
'''
    )

    # 5. Minimal standalone inference example
    (PKG_DIR / "example_inference.py").write_text(
        '''"""Minimal load and inference example for SmallJumpDiffusion (safetensors)."""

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
'''
    )

    # 6. Minimal requirements.txt for Hub users
    (PKG_DIR / "requirements.txt").write_text("torch>=2.4\nnumpy>=2.0\nsafetensors>=0.4\nhuggingface-hub>=0.25\n")

    # 7. PROVENANCE.md
    (PKG_DIR / "PROVENANCE.md").write_text(
        f"""# Checkpoint Provenance

- **Original Source Script:** `diffusion_jump_amortization.py` (commit `54ae69f6597e47c746beab677618de7b84293531`).
- **Original Reported Metrics:** `diffusion_jump_amortization.json` (original run did **not** serialize model weights).
- **Retrained Checkpoints Packaged Here:**
  1. `small_jump_diffusion_m512_j48_repro.safetensors` (`70,945` parameters, `fft_mode="both"`, SHA-256: `{config['variants']['faithful_2fft_repro']['sha256']}`): faithful architectural and seed (`202612`) reproduction trained on 120 SA-1200 integer subsets (`M=512, J=48`, seeds `1000..1119`).
  2. `small_jump_diffusion_m512_j48_1fft.safetensors` (`70,705` parameters, `fft_mode="single"`, SHA-256: `{config['variants']['deduplicated_1fft']['sha256']}`): deduplicated ablation removing the algebraically identical `diff_p` FFT input channel.
- **Training Environment:** Python `{repro_json['hardware']['python']}`, PyTorch `{repro_json['hardware']['torch']}`, NumPy `{repro_json['hardware']['numpy']}`, GPU `{repro_json['hardware']['gpu_name']}`.
- **Scope:** Standalone combinatorial integer-subset generator only (finite subsets `A` of `{{1, ..., M}}` with cardinality `J`).
- **Related Paper:** *When Does Diffusion Amortize Combinatorial Subset Design? A Mathematical Analysis and Empirical Audit of Low-Collision Integer Subsets*
"""
    )

    # 8. HF Model Card (README.md) with clean YAML front matter and zero invented author details
    r_m = metrics["retrained_faithful_reproduction_seed_202612"]
    o_m = metrics["original_reported_run_no_weights_saved"]
    a_m = metrics["multi_seed_audit_summary_3seeds_72eval"]

    model_card = f"""---
library_name: pytorch
tags:
  - combinatorial-optimization
  - discrete-diffusion
  - sidon-sets
  - additive-combinatorics
  - safetensors
---

# SmallJumpDiffusion: Masked Discrete Diffusion Generator for Low-Collision Integer Subsets

## Model Summary

This private repository hosts reproducibly retrained `safetensors` checkpoints of **`SmallJumpDiffusion`**, a compact 1D residual convolutional masked-unmasking generator conditioned on `O(M log M)` FFT triple-correlation collision pressure, trained to sample low-collision finite integer subsets `A` of `{{1, ..., 512}}` with fixed cardinality `J = 48`. These checkpoints accompany the technical paper *When Does Diffusion Amortize Combinatorial Subset Design? A Mathematical Analysis and Empirical Audit of Low-Collision Integer Subsets*.

> **Important Provenance Note:** The original exploratory script (`diffusion_jump_amortization.py`) recorded aggregate metrics in `diffusion_jump_amortization.json` without saving model weights. The weights packaged here are **reproducibly retrained checkpoints** (training seed `202612`, 120 SA-1200 teacher subsets, 400 AdamW steps), and their measured metrics are reported separately from the original run below.

> **Important Scientific Scope & Limitation:** This model is released as a reproducible research artifact for an empirical audit of diffusion amortization on finite integer subsets. Our controlled audit finds that: (i) when a single reusable subset suffices for fixed `(M, J)`, reusing the **best cached teacher subset** (energy `{a_m['strong_baselines_context']['cached_teacher_best_energy']}`) strictly dominates generative sampling; (ii) the model's two FFT pressure channels (`sum_p`, `diff_p`) are algebraically identical; and (iii) a **0-parameter GPU FFT-Greedy heuristic** using the same FFT primitive achieves lower energy (`{a_m['strong_baselines_context']['fft_greedy_0param_energy']}` vs. `{a_m['diffusion_2fft_orig']['energy_mean']}`) at lower latency with zero training data.

## Packaged Files

| File | Description | Parameters |
|---|---|---:|
| `small_jump_diffusion_m512_j48_repro.safetensors` | Faithful reproduction checkpoint (`fft_mode="both"`, 6 input channels) | `70,945` |
| `small_jump_diffusion_m512_j48_1fft.safetensors` | Deduplicated ablation checkpoint (`fft_mode="single"`, 5 input channels) | `70,705` |
| `config.json` | Exact architecture, training, and objective configuration + SHA-256 checksums | N/A |
| `metrics.json` | Original reported metrics vs. retrained reproduction & 3-seed audit metrics | N/A |
| `model.py` | Self-contained PyTorch module (`SmallJumpDiffusion`) | N/A |
| `example_inference.py` | Minimal load, sampling, and exact collision-scoring script | N/A |
| `PROVENANCE.md` | Source provenance and exact checksums | N/A |
| `requirements.txt` | Minimal runtime dependencies (`torch`, `numpy`, `safetensors`, `huggingface-hub`) | N/A |

## Objective

For a subset `A` of `{{1, ..., M}}` with `|A| = J`, let `Q_4(A)` denote unordered 4-distinct additive quadruples (`a + b = c + d`) and `T_3(A)` denote 3-term arithmetic progressions (`a + b = 2c`). The aperiodic collision count is:

```text
C_tot(A) = C_sum(A) + C_diff(A) = 3 * Q_4(A) + 2 * T_3(A)
```

and the composite objective is:

```text
E(A) = C_tot(A) + 120 * (E[X^2] / E[X]^2 - 1) + 80 * (E[X] / M - 0.5)^2
```

## Evaluation Results (Original Reported vs. Retrained Checkpoints vs. Baselines)

Evaluated at `M = 512`, `J = 48`, `steps = 16`, `temp = 0.6`:

| Run / Method | Weights Saved | Mean `total_4cyc` | Mean Composite Energy | Notes |
|---|---:|---:|---:|---|
| Original reported run (`diffusion_jump_amortization.json`, `n=24`) | No | `{o_m['small_diffusion_16step']['mean_4cycles']}` | `{o_m['small_diffusion_16step']['mean_energy']}` | Historical baseline (no saved checkpoint) |
| **Retrained `faithful_2fft_repro` (`seed=202612`, `n=24`)** | **Yes** | **`{r_m['mean_4cycles']}` ± `{r_m['std_4cycles']}`** | **`{r_m['mean_energy']}` ± `{r_m['std_energy']}`** | `24/24` unique, `0` exact train matches |
| Multi-seed audit `2-FFT` (3 seeds, `n=72`) | Seed 0 saved | `{a_m['diffusion_2fft_orig']['total_4cyc_mean']}` | `{a_m['diffusion_2fft_orig']['energy_mean']}` ± `{a_m['diffusion_2fft_orig']['energy_ci95']}` | GPU `B=24`: `{a_m['diffusion_2fft_orig']['gpu_b24_median_ms_per_table']} ms/tbl`; `B=1`: `{a_m['diffusion_2fft_orig']['gpu_b1_latency_median_ms']} ms` |
| Multi-seed audit `1-FFT` dedup (3 seeds, `n=72`) | Seed 0 saved | `{a_m['diffusion_1fft_dedup']['total_4cyc_mean']}` | `{a_m['diffusion_1fft_dedup']['energy_mean']}` ± `{a_m['diffusion_1fft_dedup']['energy_ci95']}` | Removes redundant FFT channel (`70,705` params) |
| Uniform random baseline (`n=72`) | N/A | `2406.31` | `{a_m['strong_baselines_context']['random_uniform_energy']}` | Analytical expectation: `2388.48` 4-cycles |
| SA-1200 teacher baseline (`n=72`) | N/A | `1643.60` | `{a_m['strong_baselines_context']['sa_1200_python_cpu_energy']}` | Compiled 1-core C99 `-O3`: `0.185 ms/tbl` |
| 0-param GPU FFT-Greedy (`n=72`) | N/A | `1610.93` | `{a_m['strong_baselines_context']['fft_greedy_0param_energy']}` | Zero training; GPU `B=24`: `{a_m['strong_baselines_context']['fft_greedy_0param_gpu_b24_ms']} ms/tbl` |
| Best cached teacher subset (`n=72`) | N/A | `1600.00` | `{a_m['strong_baselines_context']['cached_teacher_best_energy']}` | Zero marginal search cost when 1 subset suffices |

## Quickstart Usage

```bash
pip install -r requirements.txt
python example_inference.py \\
  --weights small_jump_diffusion_m512_j48_repro.safetensors \\
  --fft-mode both \\
  --batch-size 4 --steps 16 --temp 0.6 --seed 42
```

Or load directly from the Hugging Face Hub (pinned to a commit revision):

```python
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from model import SmallJumpDiffusion

weights_path = hf_hub_download(
    repo_id="FloorIsAwake/diffusion-for-low-collision-subsets",
    filename="small_jump_diffusion_m512_j48_repro.safetensors",
    revision="<COMMIT_SHA>",
)
model = SmallJumpDiffusion(M=512, channels=48, fft_mode="both").eval()
model.load_state_dict(load_file(weights_path))
subsets = model.sample_batch(batch_size=4, J=48, steps=16, temp=0.6)
print(subsets.shape)  # (4, 48)
```

## Limitations & Intended Use

- Trained solely on fixed `(M=512, J=48)` subsets under one composite objective. Zero-shot transfer to sparser cardinalities (e.g., `J=24`) degrades substantially (`9.1%` gap capture).
- Not intended to supersede cached optimal tables or training-free FFT-greedy / compiled classical solvers on fixed instances; provided for full experimental reproducibility and ablation auditing.
"""
    (PKG_DIR / "README.md").write_text(model_card)
    print(f"Packaged {len(list(PKG_DIR.iterdir()))} files in {PKG_DIR}", flush=True)


if __name__ == "__main__":
    main()
