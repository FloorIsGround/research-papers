"""Faithful standalone reproduction of `diffusion_jump_amortization.py` (M=512, J=48).

Uses the exact same problem parameters, seeds, SA schedule, architecture (70,945 params),
and sampling hyperparameters as the source script, adds explicit CUDA synchronization,
per-sample statistics, diversity metrics, and saves the reproducibly retrained weights
for local verification and private Hugging Face model packaging.

Saves results to `data/reproduction_original.json` and checkpoint weights to
`checkpoints/small_jump_diffusion_m512_j48_repro.pt`.
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from low_collision_subsets.baselines import (  # noqa: E402
    cached_teacher_best,
    greedy_sidon_subset,
    sa_optimize_subset,
)
from low_collision_subsets.diffusion_model import (  # noqa: E402
    train_jump_diffusion,
)
from low_collision_subsets.metrics import (  # noqa: E402
    diversity_and_memorization,
    summarize_scores,
)
from low_collision_subsets.objectives import (  # noqa: E402
    cyclic_collision_counts,
    subset_energy,
)


def main() -> None:
    print("=== Faithful Standalone Reproduction of diffusion_jump_amortization.py ===", flush=True)
    M = 512
    J = 48
    n_train = 120
    n_eval = 24
    sa_swaps_teacher = 1200

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    # 1. Generate exact offline SA-1200 teacher tables (seeds 1000..1119)
    t_data0 = time.perf_counter()
    train_sets = [sa_optimize_subset(M, J, n_swaps=sa_swaps_teacher, seed=1000 + i) for i in range(n_train)]
    data_gen_s = time.perf_counter() - t_data0
    print(f"  Generated {n_train} SA-1200 teacher tables in {data_gen_s:.3f}s", flush=True)

    best_teacher, best_teacher_score = cached_teacher_best(train_sets, M)
    teacher_summary = summarize_scores(train_sets, M)
    print(
        f"  Teacher pool: mean_energy={teacher_summary['energy']['mean']:.2f} "
        f"| BEST cached teacher energy={best_teacher_score['energy']:.2f} "
        f"(total_4cyc={best_teacher_score['total_4cyc']})",
        flush=True,
    )

    # 2. Train SmallJumpDiffusion (exact seed 202612, 400 steps, batch 32, lr 3e-3, channels=48, 2-FFT)
    model, train_info = train_jump_diffusion(
        train_sets,
        M,
        J,
        device=device,
        seed=202612,
        channels=48,
        fft_mode="both",
        train_steps=400,
        batch_size=32,
        lr=3e-3,
        weight_decay=1e-4,
    )
    train_s = train_info["train_s"]
    n_params = train_info["n_params"]
    print(f"  Trained SmallJumpDiffusion ({n_params:,} params) in {train_s:.3f}s (loss={train_info['final_loss']:.4f})", flush=True)

    # Save reproducible PyTorch checkpoint locally (safetensors packaging handled separately)
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "small_jump_diffusion_m512_j48_repro.pt"
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "config": {"M": M, "J": J, "channels": 48, "fft_mode": "both", "steps_default": 16, "temp_default": 0.6},
            "train_info": train_info,
        },
        ckpt_path,
    )

    # 3. Benchmark the exact 6 methods from the original script + explicit CUDA sync + cached teacher
    t0 = time.perf_counter()
    rng = np.random.default_rng(777)
    rand_sets = [np.sort(rng.choice(np.arange(1, M + 1, dtype=np.int64), size=J, replace=False)) for _ in range(n_eval)]
    dt_rand = (time.perf_counter() - t0) * 1000.0 / n_eval

    t0 = time.perf_counter()
    greedy_sets = [greedy_sidon_subset(M, J, seed=3000 + i) for i in range(n_eval)]
    dt_greedy = (time.perf_counter() - t0) * 1000.0 / n_eval

    t0 = time.perf_counter()
    sa_sets = [sa_optimize_subset(M, J, n_swaps=sa_swaps_teacher, seed=4000 + i) for i in range(n_eval)]
    dt_sa = (time.perf_counter() - t0) * 1000.0 / n_eval

    # Warmup diffusion
    _ = model.sample_batch(n_eval, J=J, steps=16, temp=0.6)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_diff = torch.Generator(device=device).manual_seed(20261201)
    t0 = time.perf_counter()
    diff_raw_arr = model.sample_batch(n_eval, J=J, steps=16, temp=0.6, generator=gen_diff)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_diff = (time.perf_counter() - t0) * 1000.0 / n_eval
    diff_sets = [row for row in diff_raw_arr]

    # Diffusion + 100-swap SA polish (with explicit CUDA sync!)
    gen_pol = torch.Generator(device=device).manual_seed(20261202)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    diff_raw_pol = model.sample_batch(n_eval, J=J, steps=16, temp=0.6, generator=gen_pol)
    if device.type == "cuda":
        torch.cuda.synchronize()
    diff_pol_sets = [
        sa_optimize_subset(M, J, n_swaps=100, seed=5000 + i, init_subset=diff_raw_pol[i])
        for i in range(n_eval)
    ]
    dt_diff_pol = (time.perf_counter() - t0) * 1000.0 / n_eval

    t0 = time.perf_counter()
    sa100_sets = [sa_optimize_subset(M, J, n_swaps=100, seed=6000 + i) for i in range(n_eval)]
    dt_sa100 = (time.perf_counter() - t0) * 1000.0 / n_eval

    # Cached teacher best lookup timing (24 copies of best teacher)
    t0 = time.perf_counter()
    cached_sets = [best_teacher.copy() for _ in range(n_eval)]
    dt_cached = (time.perf_counter() - t0) * 1000.0 / n_eval

    source_ref = json.loads((ROOT / "provenance" / "source_diffusion_jump_amortization.json").read_text())

    methods: dict[str, Any] = {}
    for label, sets, ms_per in [
        ("random_uniform", rand_sets, dt_rand),
        ("greedy_sidon", greedy_sets, dt_greedy),
        ("sa_100_matched_budget", sa100_sets, dt_sa100),
        ("sa_1200_oracle", sa_sets, dt_sa),
        ("small_diffusion_16step", diff_sets, dt_diff),
        ("small_diffusion_plus_100swap", diff_pol_sets, dt_diff_pol),
        ("cached_teacher_best", cached_sets, dt_cached),
    ]:
        summary = summarize_scores(sets, M)
        div = diversity_and_memorization(sets, train_sets)
        cyc_e = [cyclic_collision_counts(s, M)["cyclic_additive_energy"] for s in sets]
        aper_e = [subset_energy(s, M)["additive_energy"] for s in sets]
        methods[label] = {
            "ms_per_table": round(ms_per, 4),
            "mean_4cycles": round(summary["total_4cyc"]["mean"], 2),
            "std_4cycles": round(summary["total_4cyc"]["std"], 2),
            "mean_sum_4cyc": round(summary["sum_4cyc"]["mean"], 2),
            "mean_diff_4cyc": round(summary["diff_4cyc"]["mean"], 2),
            "mean_q4_unordered": round(summary["q4_unordered"]["mean"], 2),
            "mean_t3_ap": round(summary["t3_ap"]["mean"], 2),
            "mean_overshoot_ratio": round(summary["overshoot_ratio"]["mean"], 4),
            "mean_frac": round(summary["mean_frac"]["mean"], 4),
            "mean_energy": round(summary["energy"]["mean"], 2),
            "std_energy": round(summary["energy"]["std"], 2),
            "min_energy": round(summary["energy"]["min"], 2),
            "max_energy": round(summary["energy"]["max"], 2),
            "mean_additive_energy": round(float(np.mean(aper_e)), 2),
            "mean_cyclic_additive_energy": round(float(np.mean(cyc_e)), 2),
            "diversity": div,
            "source_json_ref": source_ref["methods"].get(label),
        }
        print(
            f"  {label:30s}: 4cyc={summary['total_4cyc']['mean']:6.1f}±{summary['total_4cyc']['std']:4.1f} | "
            f"ov={summary['overshoot_ratio']['mean']:.4f} | E={summary['energy']['mean']:6.1f}±{summary['energy']['std']:4.1f} | "
            f"{ms_per:6.3f} ms/tbl | uniq={div['n_unique']}/{div['n']} | nn_train_J={div['nn_train_jaccard_mean']:.3f}",
            flush=True,
        )

    offline_overhead_ms = (data_gen_s + train_s) * 1000.0
    ms_saved_pol = max(0.0, dt_sa - dt_diff_pol)
    breakeven_pol = int(math.ceil(offline_overhead_ms / ms_saved_pol)) if ms_saved_pol > 0 else None

    out = {
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
        "problem": {"M": M, "J": J, "n_train": n_train, "n_eval": n_eval, "sa_teacher_swaps": sa_swaps_teacher},
        "model_params": n_params,
        "offline_data_gen_s": round(data_gen_s, 3),
        "offline_train_s": round(train_s, 3),
        "train_final_loss": round(train_info["final_loss"], 4),
        "teacher_pool_summary": {
            "mean_energy": round(teacher_summary["energy"]["mean"], 2),
            "std_energy": round(teacher_summary["energy"]["std"], 2),
            "min_energy": round(teacher_summary["energy"]["min"], 2),
            "max_energy": round(teacher_summary["energy"]["max"], 2),
            "best_teacher_subset": [int(x) for x in best_teacher],
            "best_teacher_score": best_teacher_score,
        },
        "methods": methods,
        "amortization_breakeven_tables_vs_sa1200_polished": breakeven_pol,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)),
    }

    out_path = ROOT / "data" / "reproduction_original.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
