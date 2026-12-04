"""Comprehensive experimental audit of diffusion amortization for low-collision subsets.

Covers:
  1. Multi-seed (3 independent training seeds x 24 eval subsets = 72 eval sets) comparison across:
     - Uniform random & matched-cost Best-of-K random (CPU and batched GPU)
     - Best cached teacher subset, cached teacher pool, and cheap cached+perturbation+polish
     - Original randomized greedy (96 cands), full-domain exact greedy, and 0-param FFT GPU greedy
     - Pure-Python CPU SA (100, 1200 swaps), vectorized NumPy CPU SA (1200 swaps),
       and hardware-fair batched PyTorch GPU SA (100, 400, 1200, 3000 swaps)
     - SmallJumpDiffusion ablations: 2-FFT (original), 1-FFT (deduplicated), 0-FFT (ConvNet only),
       plus 0-neural-param Empirical Positional-Marginal Gumbel-top-k sampler
     - Hybrid Diffusion + fast GPU 100-swap polish vs Random + GPU 100-swap polish vs FFT-Greedy + GPU 100-swap polish
  2. Strict CUDA-synchronized timing audit:
     - Single-sample latency (B=1) vs batched throughput (B in {1, 4, 16, 24, 64, 256}) on GPU and CPU
     - Honest amortization break-even vs pure-Python SA AND vs hardware-fair GPU SA
  3. Diversity & memorization audit across temperatures (temp in {0.2, 0.4, 0.6, 0.8, 1.0}) and B=256
  4. Collision vs overshoot Pareto sweep (w_overshoot in {0, 120, 1000, 5000, 20000})
  5. Instance generalization (zero-shot unseen J and unseen M) vs fresh sampling seeds on fixed (512, 48).

Saves results to `data/full_audit_results.json` and `data/environment_snapshot.json`.
"""

from __future__ import annotations

import json
import math
import os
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
    best_of_k_random_gpu,
    best_of_k_random_subsets,
    cached_teacher_best,
    empirical_marginal_sample,
    fft_greedy_batched_gpu,
    greedy_full_domain_subset,
    greedy_sidon_subset,
    perturb_subset_k_swaps,
    random_uniform_subsets,
    sa_optimize_batched_torch,
    sa_optimize_subset,
    sa_optimize_vectorized_numpy,
)
from low_collision_subsets.diffusion_model import (  # noqa: E402
    train_jump_diffusion,
)
from low_collision_subsets.metrics import (  # noqa: E402
    diversity_and_memorization,
    summarize_scores,
    time_callable,
)
from low_collision_subsets.objectives import subset_energy  # noqa: E402


def collect_environment_snapshot(device: torch.device) -> dict[str, Any]:
    snap: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "torch_num_threads": torch.get_num_threads(),
        "device_used": str(device),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        snap["gpu"] = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
            "total_memory_mib": round(props.total_memory / (1024 * 1024), 1),
        }
    return snap


def main() -> None:
    print("=== Comprehensive Low-Collision Subset Amortization Audit ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_dev = torch.device("cpu")
    env_snap = collect_environment_snapshot(device)
    (ROOT / "data" / "environment_snapshot.json").write_text(json.dumps(env_snap, indent=2) + "\n")
    print(f"  Hardware: {env_snap.get('gpu', {}).get('name', 'CPU')} | PyTorch {torch.__version__}", flush=True)

    M = 512
    J = 48
    n_train = 120
    n_eval = 24
    sa_swaps_teacher = 1200

    # === Section 1: Multi-seed training & full baseline comparison (3 independent seeds) ===
    print("\n[1/5] Running multi-seed training (3 seeds) & full baseline matrix...", flush=True)
    train_seeds = [202612, 202613, 202614]
    teacher_seed_offsets = [1000, 11000, 21000]

    # Collect per-method pooled subsets across the 3 seeds (3 * 24 = 72 eval subsets)
    pooled_sets: dict[str, list[np.ndarray]] = {}
    per_seed_energies: dict[str, list[float]] = {}
    upfront_costs: list[dict[str, float]] = []

    def _add(name: str, subsets: list[np.ndarray] | np.ndarray) -> None:
        arr_list = [np.asarray(s, dtype=np.int64) for s in subsets]
        pooled_sets.setdefault(name, []).extend(arr_list)
        mean_e = float(np.mean([subset_energy(s, M)["energy"] for s in arr_list]))
        per_seed_energies.setdefault(name, []).append(mean_e)

    # Keep seed-0 artifacts for detailed diversity, timing, and generalization sweeps
    primary_model_2fft = None
    primary_model_1fft = None
    primary_model_0fft = None
    primary_train_sets: list[np.ndarray] = []

    for s_idx, (tr_seed, t_off) in enumerate(zip(train_seeds, teacher_seed_offsets)):
        t0 = time.perf_counter()
        train_sets = [sa_optimize_subset(M, J, n_swaps=sa_swaps_teacher, seed=t_off + i) for i in range(n_train)]
        data_gen_py_s = time.perf_counter() - t0

        # Also time generating 120 teacher tables with batched GPU SA-1200!
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = sa_optimize_batched_torch(M, J, batch_size=n_train, n_swaps=sa_swaps_teacher, seed=t_off + 500, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        data_gen_gpu_s = time.perf_counter() - t0

        m_2fft, info_2fft = train_jump_diffusion(train_sets, M, J, device=device, seed=tr_seed, fft_mode="both")
        m_1fft, info_1fft = train_jump_diffusion(train_sets, M, J, device=device, seed=tr_seed, fft_mode="single")
        m_0fft, info_0fft = train_jump_diffusion(train_sets, M, J, device=device, seed=tr_seed, fft_mode="none")

        upfront_costs.append(
            {
                "seed": tr_seed,
                "data_gen_python_cpu_s": round(data_gen_py_s, 4),
                "data_gen_batched_gpu_s": round(data_gen_gpu_s, 4),
                "train_2fft_s": round(info_2fft["train_s"], 4),
                "train_1fft_s": round(info_1fft["train_s"], 4),
                "train_0fft_s": round(info_0fft["train_s"], 4),
                "params_2fft": info_2fft["n_params"],
                "params_1fft": info_1fft["n_params"],
                "params_0fft": info_0fft["n_params"],
            }
        )

        if s_idx == 0:
            primary_model_2fft = m_2fft
            primary_model_1fft = m_1fft
            primary_model_0fft = m_0fft
            primary_train_sets = train_sets
            # Save the clean deduplicated 1-FFT checkpoint locally too
            ckpt_1fft = ROOT / "checkpoints" / "small_jump_diffusion_m512_j48_1fft.pt"
            ckpt_1fft.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in m_1fft.state_dict().items()},
                    "config": {"M": M, "J": J, "channels": 48, "fft_mode": "single", "steps_default": 16, "temp_default": 0.6},
                    "train_info": info_1fft,
                },
                ckpt_1fft,
            )

        ev_off = 30000 + s_idx * 1000
        # 1. Random & Best-of-K random
        _add("random_uniform", random_uniform_subsets(M, J, n_eval, seed=ev_off + 1))
        _add("best_of_64_random_gpu", best_of_k_random_gpu(M, J, n_eval, 64, seed=ev_off + 2, device=device))
        _add("best_of_256_random_gpu", best_of_k_random_gpu(M, J, n_eval, 256, seed=ev_off + 3, device=device))
        _add("best_of_1024_random_gpu", best_of_k_random_gpu(M, J, n_eval, 1024, seed=ev_off + 4, device=device))

        # 2. Cached teacher reuse & perturbations
        best_t, _ = cached_teacher_best(train_sets, M)
        _add("cached_teacher_best", [best_t.copy() for _ in range(n_eval)])
        _add("cached_teacher_pool_24", [train_sets[i].copy() for i in range(n_eval)])
        # Perturb cached teachers (12 random swaps) + quick 100-swap GPU polish -> diverse low-energy sets from cache!
        pert_init = np.stack(
            [perturb_subset_k_swaps(train_sets[i % n_train], M, 12, seed=ev_off + 100 + i) for i in range(n_eval)],
            axis=0,
        )
        pert_pol = sa_optimize_batched_torch(M, J, n_eval, 100, seed=ev_off + 200, device=device, init_subsets=pert_init)
        _add("cached_perturb12_plus_sa100", pert_pol)

        # 3. Empirical positional marginal (0 neural params)
        _add("empirical_marginal_gumbel", empirical_marginal_sample(train_sets, M, J, n_eval, seed=ev_off + 5, temp=0.6))

        # 4. Greedy variants
        _add("greedy_sidon_96cand", [greedy_sidon_subset(M, J, seed=ev_off + 300 + i) for i in range(n_eval)])
        _add("greedy_full_domain", [greedy_full_domain_subset(M, J, seed=ev_off + 400 + i) for i in range(n_eval)])
        fft_g = fft_greedy_batched_gpu(M, J, n_eval, steps=16, temp=0.6, seed=ev_off + 500, device=device)
        _add("fft_greedy_16step_0param", fft_g)
        fft_g_pol = sa_optimize_batched_torch(M, J, n_eval, 100, seed=ev_off + 550, device=device, init_subsets=fft_g)
        _add("fft_greedy_plus_sa100", fft_g_pol)

        # 5. SA baselines (CPU Python, CPU NumPy, GPU batched)
        _add("sa_100_python_cpu", [sa_optimize_subset(M, J, 100, seed=ev_off + 600 + i) for i in range(n_eval)])
        _add("sa_1200_python_cpu", [sa_optimize_subset(M, J, 1200, seed=ev_off + 700 + i) for i in range(n_eval)])
        _add(
            "sa_1200_numpy_cpu",
            [sa_optimize_vectorized_numpy(M, J, 1200, seed=ev_off + 750 + i) for i in range(n_eval)],
        )
        _add("sa_100_batched_gpu", sa_optimize_batched_torch(M, J, n_eval, 100, seed=ev_off + 800, device=device))
        _add("sa_400_batched_gpu", sa_optimize_batched_torch(M, J, n_eval, 400, seed=ev_off + 810, device=device))
        _add("sa_1200_batched_gpu", sa_optimize_batched_torch(M, J, n_eval, 1200, seed=ev_off + 820, device=device))
        _add("sa_3000_batched_gpu", sa_optimize_batched_torch(M, J, n_eval, 3000, seed=ev_off + 830, device=device))

        # 6. Diffusion ablations (2-FFT, 1-FFT, 0-FFT) + polish
        g2 = torch.Generator(device=device).manual_seed(ev_off + 901)
        d_2fft = m_2fft.sample_batch(n_eval, J=J, steps=16, temp=0.6, generator=g2)
        _add("diffusion_2fft_orig", d_2fft)
        d_2fft_pol_py = [sa_optimize_subset(M, J, 100, seed=ev_off + 910 + i, init_subset=d_2fft[i]) for i in range(n_eval)]
        _add("diffusion_2fft_plus_sa100_py", d_2fft_pol_py)
        d_2fft_pol_gpu = sa_optimize_batched_torch(M, J, n_eval, 100, seed=ev_off + 920, device=device, init_subsets=d_2fft)
        _add("diffusion_2fft_plus_sa100_gpu", d_2fft_pol_gpu)

        g1 = torch.Generator(device=device).manual_seed(ev_off + 902)
        _add("diffusion_1fft_dedup", m_1fft.sample_batch(n_eval, J=J, steps=16, temp=0.6, generator=g1))

        g0 = torch.Generator(device=device).manual_seed(ev_off + 903)
        _add("diffusion_0fft_conv_only", m_0fft.sample_batch(n_eval, J=J, steps=16, temp=0.6, generator=g0))

    assert primary_model_2fft is not None and primary_model_1fft is not None and primary_model_0fft is not None

    # === Section 2: Strict Timing Audit (warmed, CUDA-synced, B=1 latency vs B=24/64/256 throughput, CPU vs GPU) ===
    print("\n[2/5] Running strict CUDA-synchronized timing audit (latency vs throughput, CPU vs GPU)...", flush=True)
    # Prepare CPU copy of primary model for CPU-vs-CPU fairness
    model_2fft_cpu = type(primary_model_2fft)(M=M, channels=48, fft_mode="both").to(cpu_dev)
    model_2fft_cpu.load_state_dict({k: v.cpu() for k, v in primary_model_2fft.state_dict().items()})
    model_2fft_cpu.eval()

    timing_b24: dict[str, Any] = {}
    timing_b24["random_uniform"] = time_callable(
        lambda: random_uniform_subsets(M, J, n_eval, seed=11), reps=11, warmup=2, divisor=n_eval
    )
    timing_b24["cached_teacher_best"] = time_callable(
        lambda: [primary_train_sets[0].copy() for _ in range(n_eval)], reps=11, warmup=2, divisor=n_eval
    )
    timing_b24["empirical_marginal_gumbel"] = time_callable(
        lambda: empirical_marginal_sample(primary_train_sets, M, J, n_eval, seed=12, temp=0.6),
        reps=11,
        warmup=2,
        divisor=n_eval,
    )
    timing_b24["best_of_64_random_gpu"] = time_callable(
        lambda: best_of_k_random_gpu(M, J, n_eval, 64, seed=13, device=device),
        reps=11,
        warmup=3,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["best_of_256_random_gpu"] = time_callable(
        lambda: best_of_k_random_gpu(M, J, n_eval, 256, seed=14, device=device),
        reps=11,
        warmup=3,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["best_of_1024_random_gpu"] = time_callable(
        lambda: best_of_k_random_gpu(M, J, n_eval, 1024, seed=15, device=device),
        reps=9,
        warmup=2,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["greedy_sidon_96cand"] = time_callable(
        lambda: [greedy_sidon_subset(M, J, seed=100 + i) for i in range(n_eval)], reps=7, warmup=1, divisor=n_eval
    )
    timing_b24["greedy_full_domain"] = time_callable(
        lambda: [greedy_full_domain_subset(M, J, seed=200 + i) for i in range(n_eval)], reps=7, warmup=1, divisor=n_eval
    )
    timing_b24["fft_greedy_16step_0param"] = time_callable(
        lambda: fft_greedy_batched_gpu(M, J, n_eval, steps=16, temp=0.6, seed=21, device=device),
        reps=11,
        warmup=3,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["sa_100_python_cpu"] = time_callable(
        lambda: [sa_optimize_subset(M, J, 100, seed=300 + i) for i in range(n_eval)], reps=7, warmup=1, divisor=n_eval
    )
    timing_b24["sa_1200_python_cpu"] = time_callable(
        lambda: [sa_optimize_subset(M, J, 1200, seed=400 + i) for i in range(n_eval)], reps=5, warmup=1, divisor=n_eval
    )
    timing_b24["sa_1200_numpy_cpu"] = time_callable(
        lambda: [sa_optimize_vectorized_numpy(M, J, 1200, seed=450 + i) for i in range(n_eval)],
        reps=5,
        warmup=1,
        divisor=n_eval,
    )
    timing_b24["sa_100_batched_gpu"] = time_callable(
        lambda: sa_optimize_batched_torch(M, J, n_eval, 100, seed=500, device=device),
        reps=9,
        warmup=2,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["sa_400_batched_gpu"] = time_callable(
        lambda: sa_optimize_batched_torch(M, J, n_eval, 400, seed=501, device=device),
        reps=7,
        warmup=2,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["sa_1200_batched_gpu"] = time_callable(
        lambda: sa_optimize_batched_torch(M, J, n_eval, 1200, seed=502, device=device),
        reps=7,
        warmup=2,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["sa_3000_batched_gpu"] = time_callable(
        lambda: sa_optimize_batched_torch(M, J, n_eval, 3000, seed=503, device=device),
        reps=5,
        warmup=1,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["diffusion_2fft_orig"] = time_callable(
        lambda: primary_model_2fft.sample_batch(n_eval, J=J, steps=16, temp=0.6),
        reps=11,
        warmup=3,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["diffusion_1fft_dedup"] = time_callable(
        lambda: primary_model_1fft.sample_batch(n_eval, J=J, steps=16, temp=0.6),
        reps=11,
        warmup=3,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["diffusion_0fft_conv_only"] = time_callable(
        lambda: primary_model_0fft.sample_batch(n_eval, J=J, steps=16, temp=0.6),
        reps=11,
        warmup=3,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["diffusion_2fft_plus_sa100_py"] = time_callable(
        lambda: [
            sa_optimize_subset(M, J, 100, seed=600 + i, init_subset=row)
            for i, row in enumerate(primary_model_2fft.sample_batch(n_eval, J=J, steps=16, temp=0.6))
        ],
        reps=7,
        warmup=2,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["diffusion_2fft_plus_sa100_gpu"] = time_callable(
        lambda: sa_optimize_batched_torch(
            M,
            J,
            n_eval,
            100,
            seed=610,
            device=device,
            init_subsets=primary_model_2fft.sample_batch(n_eval, J=J, steps=16, temp=0.6),
        ),
        reps=9,
        warmup=2,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    timing_b24["fft_greedy_plus_sa100"] = time_callable(
        lambda: sa_optimize_batched_torch(
            M,
            J,
            n_eval,
            100,
            seed=620,
            device=device,
            init_subsets=fft_greedy_batched_gpu(M, J, n_eval, steps=16, temp=0.6, seed=21, device=device),
        ),
        reps=9,
        warmup=2,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )
    pert_init_bench = np.stack(
        [perturb_subset_k_swaps(primary_train_sets[i], M, 12, seed=700 + i) for i in range(n_eval)], axis=0
    )
    timing_b24["cached_perturb12_plus_sa100"] = time_callable(
        lambda: sa_optimize_batched_torch(M, J, n_eval, 100, seed=710, device=device, init_subsets=pert_init_bench),
        reps=9,
        warmup=2,
        use_cuda_sync=(device.type == "cuda"),
        divisor=n_eval,
    )

    # Batch-size sweep: latency (B=1) vs amortized throughput (B=4, 16, 24, 64, 256) on GPU & CPU!
    batch_sweep: dict[str, dict[str, Any]] = {}
    for B in (1, 4, 16, 24, 64, 256):
        b_key = f"B={B}"
        batch_sweep[b_key] = {
            "diffusion_2fft_gpu_ms_per_table": time_callable(
                lambda B=B: primary_model_2fft.sample_batch(B, J=J, steps=16, temp=0.6),
                reps=11,
                warmup=3,
                use_cuda_sync=(device.type == "cuda"),
                divisor=B,
            ),
            "diffusion_2fft_gpu_total_batch_ms": time_callable(
                lambda B=B: primary_model_2fft.sample_batch(B, J=J, steps=16, temp=0.6),
                reps=11,
                warmup=3,
                use_cuda_sync=(device.type == "cuda"),
                divisor=1,
            ),
            "diffusion_2fft_cpu_ms_per_table": time_callable(
                lambda B=B: model_2fft_cpu.sample_batch(B, J=J, steps=16, temp=0.6),
                reps=7 if B <= 64 else 3,
                warmup=1,
                use_cuda_sync=False,
                divisor=B,
            ),
            "fft_greedy_0param_gpu_ms_per_table": time_callable(
                lambda B=B: fft_greedy_batched_gpu(M, J, B, steps=16, temp=0.6, seed=88, device=device),
                reps=11,
                warmup=3,
                use_cuda_sync=(device.type == "cuda"),
                divisor=B,
            ),
            "sa_1200_batched_gpu_ms_per_table": time_callable(
                lambda B=B: sa_optimize_batched_torch(M, J, B, 1200, seed=99, device=device),
                reps=5,
                warmup=1,
                use_cuda_sync=(device.type == "cuda"),
                divisor=B,
            ),
            "sa_1200_batched_gpu_total_batch_ms": time_callable(
                lambda B=B: sa_optimize_batched_torch(M, J, B, 1200, seed=99, device=device),
                reps=5,
                warmup=1,
                use_cuda_sync=(device.type == "cuda"),
                divisor=1,
            ),
        }
        print(
            f"  Batch {b_key:5s}: diff_GPU={batch_sweep[b_key]['diffusion_2fft_gpu_ms_per_table']['median_ms']:6.3f} ms/tbl "
            f"(batch={batch_sweep[b_key]['diffusion_2fft_gpu_total_batch_ms']['median_ms']:6.2f} ms) | "
            f"diff_CPU={batch_sweep[b_key]['diffusion_2fft_cpu_ms_per_table']['median_ms']:6.3f} ms/tbl | "
            f"fft_greedy_GPU={batch_sweep[b_key]['fft_greedy_0param_gpu_ms_per_table']['median_ms']:6.3f} ms/tbl | "
            f"SA1200_GPU={batch_sweep[b_key]['sa_1200_batched_gpu_ms_per_table']['median_ms']:6.3f} ms/tbl",
            flush=True,
        )

    # === Section 3: Diversity & Memorization Temperature Sweep (B=256) ===
    print("\n[3/5] Running diversity & memorization sweep (B=256 across temperatures)...", flush=True)
    temp_sweep: list[dict[str, Any]] = []
    for temp in (0.2, 0.4, 0.6, 0.8, 1.0):
        gen_t = torch.Generator(device=device).manual_seed(int(temp * 10000))
        samples_256 = primary_model_2fft.sample_batch(256, J=J, steps=16, temp=temp, generator=gen_t)
        sc_sum = summarize_scores(samples_256, M)
        div = diversity_and_memorization(samples_256, primary_train_sets)
        row = {
            "temp": temp,
            "batch_size": 256,
            "mean_4cycles": round(sc_sum["total_4cyc"]["mean"], 2),
            "std_4cycles": round(sc_sum["total_4cyc"]["std"], 2),
            "mean_energy": round(sc_sum["energy"]["mean"], 2),
            "std_energy": round(sc_sum["energy"]["std"], 2),
            "min_energy": round(sc_sum["energy"]["min"], 2),
            "diversity": div,
        }
        temp_sweep.append(row)
        print(
            f"  temp={temp:.1f} (B=256): E={row['mean_energy']:6.1f}±{row['std_energy']:4.1f} | "
            f"unique={div['n_unique']}/256 | pair_J={div['pairwise_jaccard_mean']:.3f} | "
            f"nn_train_J={div['nn_train_jaccard_mean']:.3f} (exact={div['exact_train_matches']})",
            flush=True,
        )

    # Also compute held-out teacher-to-teacher diversity baseline (SA-1200 eval vs 120 train teachers)
    sa_eval_ref = pooled_sets["sa_1200_python_cpu"][:24]
    teacher_vs_eval_div = diversity_and_memorization(sa_eval_ref, primary_train_sets)
    rand_eval_ref = pooled_sets["random_uniform"][:24]
    rand_vs_train_div = diversity_and_memorization(rand_eval_ref, primary_train_sets)

    # === Section 4: Collision-vs-Overshoot Pareto Sweep ===
    print("\n[4/5] Running collision-vs-overshoot Pareto sweep (w_overshoot)...", flush=True)
    pareto_rows: list[dict[str, Any]] = []
    for w_ov in (0.0, 120.0, 1000.0, 5000.0, 20000.0):
        sets_w = sa_optimize_batched_torch(
            M, J, batch_size=24, n_swaps=1200, seed=42000 + int(w_ov), device=device, w_overshoot=w_ov
        )
        # Measure both raw collisions, overshoot, AND original w_ov=120 composite energy
        sc_raw = summarize_scores(sets_w, M, w_overshoot=120.0)
        # Endpoint concentration fraction: fraction of elements in bottom 20% or top 20% of [1..M]
        edge_frac = float(np.mean([(np.sum((s <= 0.2 * M) | (s >= 0.8 * M)) / J) for s in sets_w]))
        pareto_rows.append(
            {
                "w_overshoot": w_ov,
                "mean_total_4cyc": round(sc_raw["total_4cyc"]["mean"], 2),
                "mean_overshoot_ratio": round(sc_raw["overshoot_ratio"]["mean"], 4),
                "mean_frac": round(sc_raw["mean_frac"]["mean"], 4),
                "edge_40pct_occupancy": round(edge_frac, 4),
                "mean_orig_energy_w120": round(sc_raw["energy"]["mean"], 2),
            }
        )
        print(
            f"  w_ov={w_ov:7.1f}: 4cyc={sc_raw['total_4cyc']['mean']:6.1f} | "
            f"ov={sc_raw['overshoot_ratio']['mean']:.4f} | edge40%_occ={edge_frac:.3f} (unif=0.400)",
            flush=True,
        )

    # === Section 5: Instance Generalization (Unseen J and Unseen M) vs Fresh Sampling Seeds ===
    print("\n[5/5] Running instance generalization test (unseen J, unseen M)...", flush=True)
    gen_rows: list[dict[str, Any]] = []
    test_instances = [
        (512, 48, "in_dist_fixed_instance"),
        (512, 24, "unseen_J_smaller"),
        (512, 32, "unseen_J_medium"),
        (512, 64, "unseen_J_larger"),
        (512, 80, "unseen_J_dense"),
        (256, 32, "unseen_M_smaller"),
        (384, 36, "unseen_M_384"),
        (768, 64, "unseen_M_768"),
        (1024, 64, "unseen_M_larger"),
    ]
    for Mi, Ji, tag in test_instances:
        r_sets = random_uniform_subsets(Mi, Ji, 24, seed=55000 + Mi + Ji)
        fg_sets = fft_greedy_batched_gpu(Mi, Ji, 24, steps=16, temp=0.6, seed=56000 + Mi + Ji, device=device)
        sa_sets = sa_optimize_batched_torch(Mi, Ji, 24, 1200, seed=57000 + Mi + Ji, device=device)
        gen_i = torch.Generator(device=device).manual_seed(58000 + Mi + Ji)
        diff_sets = primary_model_2fft.sample_batch(24, J=Ji, steps=16, temp=0.6, M_override=Mi, generator=gen_i)

        e_rand = summarize_scores(r_sets, Mi)["energy"]["mean"]
        e_fg = summarize_scores(fg_sets, Mi)["energy"]["mean"]
        e_sa = summarize_scores(sa_sets, Mi)["energy"]["mean"]
        e_diff = summarize_scores(diff_sets, Mi)["energy"]["mean"]
        # Normalized reduction fraction relative to [SA, random]: (rand - method) / (rand - SA)
        denom = max(1e-9, e_rand - e_sa)
        gen_rows.append(
            {
                "tag": tag,
                "M": Mi,
                "J": Ji,
                "random_energy": round(e_rand, 2),
                "fft_greedy_0param_energy": round(e_fg, 2),
                "sa_1200_gpu_energy": round(e_sa, 2),
                "diffusion_zeroshot_energy": round(e_diff, 2),
                "diffusion_gap_capture_pct": round(100.0 * (e_rand - e_diff) / denom, 2),
                "fft_greedy_gap_capture_pct": round(100.0 * (e_rand - e_fg) / denom, 2),
            }
        )
        print(
            f"  ({Mi:4d}, {Ji:2d}) [{tag:22s}]: rand={e_rand:7.1f} | diff={e_diff:7.1f} ({100*(e_rand-e_diff)/denom:5.1f}%) | "
            f"fft_greedy={e_fg:7.1f} ({100*(e_rand-e_fg)/denom:5.1f}%) | SA1200={e_sa:7.1f}",
            flush=True,
        )

    # Assemble consolidated method summary table
    method_summary: dict[str, Any] = {}
    for name, sets in pooled_sets.items():
        sc = summarize_scores(sets, M)
        # Measure diversity on first seed's 24 subsets against seed-0 train set
        div_24 = diversity_and_memorization(sets[:24], primary_train_sets)
        t_rec = timing_b24.get(name)
        method_summary[name] = {
            "n_pooled": sc["n"],
            "per_seed_mean_energies": [round(x, 2) for x in per_seed_energies[name]],
            "total_4cyc_mean": round(sc["total_4cyc"]["mean"], 2),
            "total_4cyc_std": round(sc["total_4cyc"]["std"], 2),
            "total_4cyc_ci95": round(sc["total_4cyc"]["ci95_half"], 2),
            "sum_4cyc_mean": round(sc["sum_4cyc"]["mean"], 2),
            "diff_4cyc_mean": round(sc["diff_4cyc"]["mean"], 2),
            "overshoot_mean": round(sc["overshoot_ratio"]["mean"], 4),
            "mean_frac_mean": round(sc["mean_frac"]["mean"], 4),
            "energy_mean": round(sc["energy"]["mean"], 2),
            "energy_std": round(sc["energy"]["std"], 2),
            "energy_ci95": round(sc["energy"]["ci95_half"], 2),
            "energy_min": round(sc["energy"]["min"], 2),
            "energy_max": round(sc["energy"]["max"], 2),
            "diversity_seed0_24": div_24,
            "timing_b24": t_rec,
        }

    # Compute honest break-even matrix (comparing upfront offline costs against multiple references)
    mean_upfront_py_ms = float(np.mean([u["data_gen_python_cpu_s"] + u["train_2fft_s"] for u in upfront_costs])) * 1000.0
    mean_upfront_gpu_ms = float(np.mean([u["data_gen_batched_gpu_s"] + u["train_2fft_s"] for u in upfront_costs])) * 1000.0
    t_sa1200_py = timing_b24["sa_1200_python_cpu"]["median_ms"]
    t_sa1200_gpu = timing_b24["sa_1200_batched_gpu"]["median_ms"]
    t_sa400_gpu = timing_b24["sa_400_batched_gpu"]["median_ms"]
    t_diff_raw = timing_b24["diffusion_2fft_orig"]["median_ms"]
    t_diff_pol_py = timing_b24["diffusion_2fft_plus_sa100_py"]["median_ms"]
    t_diff_pol_gpu = timing_b24["diffusion_2fft_plus_sa100_gpu"]["median_ms"]
    t_fft_greedy = timing_b24["fft_greedy_16step_0param"]["median_ms"]

    def _be(overhead_ms: float, t_ref: float, t_cand: float) -> int | None:
        saved = t_ref - t_cand
        return int(math.ceil(overhead_ms / saved)) if saved > 0 else None

    breakeven_audit = {
        "upfront_py_teacher_plus_train_ms": round(mean_upfront_py_ms, 1),
        "upfront_gpu_teacher_plus_train_ms": round(mean_upfront_gpu_ms, 1),
        "raw_diff_vs_sa1200_python_cpu_tables": _be(mean_upfront_py_ms, t_sa1200_py, t_diff_raw),
        "pol_py_diff_vs_sa1200_python_cpu_tables": _be(mean_upfront_py_ms, t_sa1200_py, t_diff_pol_py),
        "raw_diff_vs_sa1200_batched_gpu_tables": _be(mean_upfront_gpu_ms, t_sa1200_gpu, t_diff_raw),
        "pol_gpu_diff_vs_sa1200_batched_gpu_tables": _be(mean_upfront_gpu_ms, t_sa1200_gpu, t_diff_pol_gpu),
        "raw_diff_vs_sa400_batched_gpu_tables": _be(mean_upfront_gpu_ms, t_sa400_gpu, t_diff_raw),
        "raw_diff_vs_fft_greedy_0param_tables": _be(mean_upfront_gpu_ms, t_fft_greedy, t_diff_raw),
        "speedup_ratio_raw_diff_vs_sa1200_python_cpu": round(t_sa1200_py / t_diff_raw, 2),
        "speedup_ratio_raw_diff_vs_sa1200_batched_gpu": round(t_sa1200_gpu / t_diff_raw, 2),
        "speedup_ratio_raw_diff_b1_gpu_vs_sa1200_b1_gpu": round(
            batch_sweep["B=1"]["sa_1200_batched_gpu_ms_per_table"]["median_ms"]
            / batch_sweep["B=1"]["diffusion_2fft_gpu_ms_per_table"]["median_ms"],
            2,
        ),
        "speedup_ratio_raw_diff_b256_gpu_vs_sa1200_b256_gpu": round(
            batch_sweep["B=256"]["sa_1200_batched_gpu_ms_per_table"]["median_ms"]
            / batch_sweep["B=256"]["diffusion_2fft_gpu_ms_per_table"]["median_ms"],
            2,
        ),
    }

    print("\n=== Key Summary Highlights ===", flush=True)
    for k in [
        "random_uniform",
        "best_of_1024_random_gpu",
        "empirical_marginal_gumbel",
        "diffusion_0fft_conv_only",
        "diffusion_1fft_dedup",
        "diffusion_2fft_orig",
        "fft_greedy_16step_0param",
        "diffusion_2fft_plus_sa100_gpu",
        "fft_greedy_plus_sa100",
        "greedy_sidon_96cand",
        "greedy_full_domain",
        "sa_100_batched_gpu",
        "sa_400_batched_gpu",
        "sa_1200_batched_gpu",
        "sa_1200_python_cpu",
        "sa_3000_batched_gpu",
        "cached_perturb12_plus_sa100",
        "cached_teacher_best",
    ]:
        m = method_summary[k]
        tm = m["timing_b24"]["median_ms"] if m["timing_b24"] else float("nan")
        print(
            f"  {k:30s}: E={m['energy_mean']:6.1f}±{m['energy_ci95']:4.1f} | "
            f"4cyc={m['total_4cyc_mean']:6.1f} | ov={m['overshoot_mean']:.4f} | "
            f"t(B=24)={tm:7.3f} ms/tbl | pair_J={m['diversity_seed0_24']['pairwise_jaccard_mean']:.3f}",
            flush=True,
        )

    out = {
        "environment": env_snap,
        "problem": {"M": M, "J": J, "n_train": n_train, "n_eval_per_seed": n_eval, "train_seeds": train_seeds},
        "upfront_costs_per_seed": upfront_costs,
        "methods": method_summary,
        "batch_size_timing_sweep": batch_sweep,
        "breakeven_audit": breakeven_audit,
        "diversity_temp_sweep_b256": temp_sweep,
        "diversity_reference_baselines": {
            "sa_eval_vs_train": teacher_vs_eval_div,
            "random_eval_vs_train": rand_vs_train_div,
        },
        "pareto_overshoot_sweep": pareto_rows,
        "instance_generalization": gen_rows,
    }

    out_path = ROOT / "data" / "full_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved full audit to {out_path}", flush=True)


if __name__ == "__main__":
    main()
