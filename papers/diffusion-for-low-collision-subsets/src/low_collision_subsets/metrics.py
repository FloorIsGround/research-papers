"""Diversity, memorization, statistical summaries, and CUDA-synchronized timing utilities."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch

from .objectives import subset_energy


def summarize_scores(
    subsets: list[np.ndarray] | np.ndarray,
    M: int,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
) -> dict[str, Any]:
    """Compute mean, std, 95% normal/t CI, min, median, max across a collection of subsets."""
    arr_list = [np.asarray(s, dtype=np.int64) for s in subsets]
    metrics = [subset_energy(s, M, w_overshoot=w_overshoot, w_mean=w_mean) for s in arr_list]
    n = len(metrics)

    def _stats(key: str) -> dict[str, float]:
        vals = np.array([m[key] for m in metrics], dtype=np.float64)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        se = std / math.sqrt(n) if n > 1 else 0.0
        # t-multiplier ~ 2.069 for n=24, 1.994 for n=72; use 1.96 asymptotically or exact small-n t
        t_crit = 2.0687 if n == 24 else (1.9939 if n == 72 else 1.96)
        return {
            "mean": mean,
            "std": std,
            "se": se,
            "ci95_half": t_crit * se,
            "min": float(np.min(vals)),
            "median": float(np.median(vals)),
            "max": float(np.max(vals)),
        }

    return {
        "n": n,
        "sum_4cyc": _stats("sum_4cyc"),
        "diff_4cyc": _stats("diff_4cyc"),
        "total_4cyc": _stats("total_4cyc"),
        "q4_unordered": _stats("q4_unordered"),
        "t3_ap": _stats("t3_ap"),
        "additive_energy": _stats("additive_energy"),
        "overshoot_ratio": _stats("overshoot_ratio"),
        "mean_frac": _stats("mean_frac"),
        "energy": _stats("energy"),
    }


def diversity_and_memorization(
    generated: list[np.ndarray] | np.ndarray,
    reference_train: list[np.ndarray] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure exact uniqueness, pairwise Jaccard / symmetric difference, and training-set overlap."""
    gen_sets = [frozenset(int(x) for x in s) for s in generated]
    n = len(gen_sets)
    n_unique = len(set(gen_sets))
    unique_rate = n_unique / max(1, n)

    pair_jaccards: list[float] = []
    pair_overlaps: list[int] = []
    pair_symdiff: list[int] = []
    for i in range(n):
        si = gen_sets[i]
        for j in range(i + 1, n):
            sj = gen_sets[j]
            inter = len(si & sj)
            union = len(si | sj)
            pair_jaccards.append(inter / max(1, union))
            pair_overlaps.append(inter)
            pair_symdiff.append(len(si ^ sj))

    out: dict[str, Any] = {
        "n": n,
        "n_unique": n_unique,
        "unique_rate": unique_rate,
        "pairwise_jaccard_mean": float(np.mean(pair_jaccards)) if pair_jaccards else 0.0,
        "pairwise_jaccard_std": float(np.std(pair_jaccards, ddof=1)) if len(pair_jaccards) > 1 else 0.0,
        "pairwise_jaccard_max": float(np.max(pair_jaccards)) if pair_jaccards else 0.0,
        "pairwise_overlap_mean": float(np.mean(pair_overlaps)) if pair_overlaps else 0.0,
        "pairwise_symdiff_mean": float(np.mean(pair_symdiff)) if pair_symdiff else 0.0,
        "pairwise_symdiff_min": int(np.min(pair_symdiff)) if pair_symdiff else 0,
    }

    if reference_train is not None and len(reference_train) > 0:
        ref_sets = [frozenset(int(x) for x in s) for s in reference_train]
        ref_lookup = set(ref_sets)
        exact_train_matches = sum(1 for g in gen_sets if g in ref_lookup)
        nn_jaccards: list[float] = []
        nn_overlaps: list[int] = []
        for g in gen_sets:
            best_j = 0.0
            best_o = 0
            for r in ref_sets:
                inter = len(g & r)
                jac = inter / max(1, len(g | r))
                if jac > best_j:
                    best_j = jac
                    best_o = inter
            nn_jaccards.append(best_j)
            nn_overlaps.append(best_o)
        out["exact_train_matches"] = exact_train_matches
        out["nn_train_jaccard_mean"] = float(np.mean(nn_jaccards))
        out["nn_train_jaccard_max"] = float(np.max(nn_jaccards))
        out["nn_train_overlap_mean"] = float(np.mean(nn_overlaps))
        out["nn_train_overlap_max"] = int(np.max(nn_overlaps))

    return out


def time_callable(
    fn: Callable[[], Any],
    *,
    reps: int = 9,
    warmup: int = 2,
    use_cuda_sync: bool = False,
    divisor: int = 1,
) -> dict[str, float]:
    """Warm, synchronize CUDA explicitly if requested, and return median/mean/std ms per item."""
    for _ in range(warmup):
        fn()
        if use_cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(reps):
        if use_cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if use_cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, divisor)
        times_ms.append(dt_ms)

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "reps": int(reps),
        "divisor": int(divisor),
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if reps > 1 else 0.0,
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }
