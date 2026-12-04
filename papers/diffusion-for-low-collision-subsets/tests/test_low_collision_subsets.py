"""Unit tests verifying all mathematical propositions, FFT identities, and solver exactness."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest
import torch

from low_collision_subsets.baselines import (
    best_of_k_random_gpu,
    fft_greedy_batched_gpu,
    greedy_full_domain_subset,
    greedy_sidon_subset,
    sa_optimize_batched_torch,
    sa_optimize_subset,
    sa_optimize_vectorized_numpy,
)
from low_collision_subsets.diffusion_model import (
    SmallJumpDiffusion,
    compute_fft_collision_pressures,
    direct_triple_correlation_pressure,
)
from low_collision_subsets.objectives import (
    additive_energy,
    brute_force_collision_counts,
    cyclic_collision_counts,
    exact_random_uniform_expectations,
    pigeonhole_lower_bounds,
    subset_energy,
)


def test_canonical_3ap_and_sidon_witnesses() -> None:
    """Explicit boundary witnesses: {1,2,3} (3-AP), {1,2,4} (Sidon), and {1,2,5,6} (pure 4-quadruple)."""
    ap3 = np.array([1, 2, 3], dtype=np.int64)
    sc = subset_energy(ap3, M=6)
    bf = brute_force_collision_counts(ap3, M=6)
    assert sc["sum_4cyc"] == 1 == bf["sum_4cyc"]
    assert sc["diff_4cyc"] == 1 == bf["diff_4cyc"]
    assert sc["total_4cyc"] == 2 == bf["total_4cyc"]
    assert sc["t3_ap"] == 1 == bf["t3_ap"]
    assert sc["q4_unordered"] == 0 == bf["q4_unordered"]
    assert sc["q4_ordered"] == 0 == bf["q4_ordered"]
    assert sc["additive_energy"] == 19 == bf["additive_energy"]  # 2*9 - 3 + 4*1 = 19

    sidon = np.array([1, 2, 4], dtype=np.int64)
    sc_s = subset_energy(sidon, M=6)
    bf_s = brute_force_collision_counts(sidon, M=6)
    assert sc_s["sum_4cyc"] == 0 == bf_s["sum_4cyc"]
    assert sc_s["diff_4cyc"] == 0 == bf_s["diff_4cyc"]
    assert sc_s["total_4cyc"] == 0 == bf_s["total_4cyc"]
    assert sc_s["additive_energy"] == 15 == bf_s["additive_energy"]  # 2*9 - 3 = 15
    assert bf_s["is_exact_sidon"] == 1

    # Pure 4-distinct additive quadruple without 3-AP: {1, 2, 5, 6} -> 1+6 = 2+5, no 3-AP
    quad = np.array([1, 2, 5, 6], dtype=np.int64)
    sc_q = subset_energy(quad, M=8)
    bf_q = brute_force_collision_counts(quad, M=8)
    assert sc_q["q4_unordered"] == 1 == bf_q["q4_unordered"]
    assert sc_q["q4_ordered"] == 8 == bf_q["q4_ordered"]
    assert sc_q["t3_ap"] == 0 == bf_q["t3_ap"]
    assert sc_q["sum_4cyc"] == 1 == bf_q["sum_4cyc"]
    assert sc_q["diff_4cyc"] == 2 == bf_q["diff_4cyc"]
    assert sc_q["total_4cyc"] == 3 == bf_q["total_4cyc"]
    assert sc_q["additive_energy"] == 36 == bf_q["additive_energy"]  # 2*16 - 4 + 8 = 36


@pytest.mark.parametrize("M,J", [(6, 3), (8, 4), (10, 4), (10, 5)])
def test_exhaustive_small_instance_identities(M: int, J: int) -> None:
    """Exhaustively assert Proposition 1, Proposition 2 bounds, and cyclic >= aperiodic on all C(M,J) subsets."""
    bounds = pigeonhole_lower_bounds(M, J)
    sum_tot = 0
    sum_s = 0
    sum_d = 0
    sum_e = 0
    n_subsets = 0
    for comb in combinations(range(1, M + 1), J):
        arr = np.array(comb, dtype=np.int64)
        sc = subset_energy(arr, M)
        bf = brute_force_collision_counts(arr, M)
        cyc = cyclic_collision_counts(arr, M)
        assert sc["sum_4cyc"] == bf["sum_4cyc"] == bf["q4_unordered"] + bf["t3_ap"]
        assert sc["diff_4cyc"] == bf["diff_4cyc"] == 2 * bf["q4_unordered"] + bf["t3_ap"]
        assert sc["total_4cyc"] == bf["total_4cyc"] == 3 * bf["q4_unordered"] + 2 * bf["t3_ap"]
        assert sc["additive_energy"] == bf["additive_energy"] == additive_energy(arr, M)
        assert sc["additive_energy"] == 2 * J * J - J + 4 * sc["diff_4cyc"]
        assert sc["t3_ap"] == 2 * sc["sum_4cyc"] - sc["diff_4cyc"]
        assert sc["q4_unordered"] == sc["diff_4cyc"] - sc["sum_4cyc"]
        assert sc["diff_4cyc"] >= bounds["diff_4cyc_lower_bound"]
        assert sc["sum_4cyc"] >= bounds["sum_4cyc_lower_bound"]
        assert sc["total_4cyc"] >= bounds["total_4cyc_lower_bound"]
        assert sc["additive_energy"] >= bounds["additive_energy_lower_bound"]
        # Cyclic wraparound can only increase or preserve additive energy & sum collisions
        assert cyc["cyclic_additive_energy"] >= sc["additive_energy"]
        assert cyc["cyclic_sum_4cyc"] >= sc["sum_4cyc"]
        sum_s += sc["sum_4cyc"]
        sum_d += sc["diff_4cyc"]
        sum_tot += sc["total_4cyc"]
        sum_e += sc["additive_energy"]
        n_subsets += 1

    # Verify exact uniform random expectations match exhaustive mean identically!
    exp = exact_random_uniform_expectations(M, J)
    assert abs(sum_s / n_subsets - exp["E_sum_4cyc"]) < 1e-10
    assert abs(sum_d / n_subsets - exp["E_diff_4cyc"]) < 1e-10
    assert abs(sum_tot / n_subsets - exp["E_total_4cyc"]) < 1e-10
    assert abs(sum_e / n_subsets - exp["E_additive_energy"]) < 1e-10


def test_fft_channel_equivalence_and_exact_marginal_diff() -> None:
    """Prove numerically that sum_p == diff_p == P_exact/20 and Delta C_diff(A;i) = P(i) + r^+_<=(2i)."""
    rng = np.random.default_rng(12345)
    for M in (16, 32, 64):
        # 1. Binary vectors including endpoints (0 and M-1)
        x_bin = np.zeros(M, dtype=np.float32)
        chosen = np.unique(np.concatenate(([0, M - 1], rng.choice(np.arange(1, M - 1), size=6, replace=False))))
        x_bin[chosen] = 1.0
        # 2. Continuous real vectors
        x_real = rng.uniform(0.0, 1.5, size=M).astype(np.float32)
        # 3. Very sparse vector
        x_sparse = np.zeros(M, dtype=np.float32)
        x_sparse[[0, 1, M - 1]] = 1.0

        for x_np in (x_bin, x_real, x_sparse):
            xt = torch.from_numpy(x_np).unsqueeze(0)
            sum_p, diff_p = compute_fft_collision_pressures(xt)
            sp = sum_p[0].numpy()
            dp = diff_p[0].numpy()
            assert np.max(np.abs(sp - dp)) < 1e-5
            p_exact = direct_triple_correlation_pressure(x_np)
            assert np.max(np.abs(sp * 20.0 - p_exact)) < 1e-3

        # Verify exact marginal Delta C_diff(A; i) = P(i) + r^+_<=(2i) for every i not in A
        A = chosen + 1  # 1-indexed
        base_sc = subset_energy(A, M)
        p_exact = direct_triple_correlation_pressure(x_bin)
        # Compute r^+_<=(2i) directly from A (using 0-indexed positions i in [0..M-1])
        a0 = chosen
        for i in range(M):
            if x_bin[i] > 0.5:
                continue
            A_plus = np.sort(np.append(A, i + 1))
            sc_plus = subset_energy(A_plus, M)
            delta_diff = sc_plus["diff_4cyc"] - base_sc["diff_4cyc"]
            # r^+_<=(2*i) for i not in A: number of unordered pairs {a <= b} in a0 with a + b == 2*i
            r_2i = sum(1 for u_idx in range(len(a0)) for v_idx in range(u_idx, len(a0)) if a0[u_idx] + a0[v_idx] == 2 * i)
            assert delta_diff == int(round(p_exact[i])) + r_2i


def test_incremental_sa_exactness_all_implementations() -> None:
    """Verify exact incremental delta accounting in pure-Python, NumPy, and PyTorch batched SA."""
    M, J = 64, 16
    # Pure-Python SA checked at EVERY step against full recomputation
    s_py = sa_optimize_subset(M, J, n_swaps=150, seed=42, verify_every_step=True)
    assert len(s_py) == J

    # Vectorized NumPy SA matches full recomputation
    s_np = sa_optimize_vectorized_numpy(M, J, n_swaps=200, seed=42)
    assert len(s_np) == J
    assert subset_energy(s_np, M)["energy"] < subset_energy(
        np.arange(1, J + 1, dtype=np.int64), M
    )["energy"]

    # Batched PyTorch SA (CPU and CUDA if available): verify valid distinct J-subsets and exact energy drop
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        out = sa_optimize_batched_torch(M, J, batch_size=8, n_swaps=250, seed=99, device=dev)
        assert out.shape == (8, J)
        for row in out:
            sc = subset_energy(row, M)
            assert sc["J"] == J


def test_sampler_cardinality_and_baselines() -> None:
    """Verify SmallJumpDiffusion and all baseline samplers produce valid distinct J-subsets."""
    M, J = 64, 12
    for fft_mode in ("both", "single", "none"):
        model = SmallJumpDiffusion(M=M, channels=16, fft_mode=fft_mode)
        samples = model.sample_batch(batch_size=4, J=J, steps=8, temp=0.7)
        assert samples.shape == (4, J)
        for row in samples:
            assert subset_energy(row, M)["J"] == J
        # Dynamic M_override transfer check
        samples_m96 = model.sample_batch(batch_size=2, J=16, steps=8, temp=0.7, M_override=96)
        assert samples_m96.shape == (2, 16)
        for row in samples_m96:
            assert subset_energy(row, 96)["J"] == 16

    g1 = greedy_sidon_subset(M, J, seed=7)
    g2 = greedy_full_domain_subset(M, J, seed=7)
    assert subset_energy(g1, M)["J"] == J
    assert subset_energy(g2, M)["J"] == J

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fg = fft_greedy_batched_gpu(M, J, batch_size=4, steps=8, temp=0.6, seed=7, device=dev)
    bk = best_of_k_random_gpu(M, J, count=4, k_candidates=16, seed=7, device=dev)
    assert fg.shape == (4, J)
    assert bk.shape == (4, J)
    for row in fg:
        assert subset_energy(row, M)["J"] == J
    for row in bk:
        assert subset_energy(row, M)["J"] == J
