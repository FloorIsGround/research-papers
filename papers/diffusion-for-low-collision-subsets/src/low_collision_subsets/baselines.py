"""Classical, cached, and GPU-vectorized baselines for low-collision integer subset design.

All solvers operate strictly on finite integer subsets A subset {1, ..., M} of size J.
Includes:
  - Uniform random sampling & matched-cost best-of-K random sampling
  - Original randomized 96-candidate greedy & full-domain exact greedy
  - 0-parameter FFT-accelerated batched GPU greedy (same FFT primitive as SmallJumpDiffusion)
  - Empirical positional-marginal sampler (0-neural-param Gumbel-top-k baseline)
  - Original pure-Python incremental SA (exact faithful copy for reproduction)
  - Vectorized batched PyTorch SA (runs on CPU or GPU for hardware-fair comparison)
  - Cached teacher reuse & low-cost teacher perturbation baselines
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .objectives import subset_energy


def random_uniform_subsets(M: int, J: int, count: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    domain = np.arange(1, M + 1, dtype=np.int64)
    return [np.sort(rng.choice(domain, size=J, replace=False)) for _ in range(count)]


def best_of_k_random_subsets(
    M: int,
    J: int,
    count: int,
    k_candidates: int,
    seed: int,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
) -> list[np.ndarray]:
    """Generate `count` subsets, each the minimum-energy draw among `k_candidates` uniform draws."""
    rng = np.random.default_rng(seed)
    domain = np.arange(1, M + 1, dtype=np.int64)
    out: list[np.ndarray] = []
    for _ in range(count):
        best_s: np.ndarray | None = None
        best_e = float("inf")
        for _ in range(k_candidates):
            cand = np.sort(rng.choice(domain, size=J, replace=False))
            e = subset_energy(cand, M, w_overshoot=w_overshoot, w_mean=w_mean, validate=False)["energy"]
            if e < best_e:
                best_e = e
                best_s = cand
        assert best_s is not None
        out.append(best_s)
    return out


@torch.no_grad()
def best_of_k_random_gpu(
    M: int,
    J: int,
    count: int,
    k_candidates: int,
    seed: int,
    device: torch.device,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
) -> np.ndarray:
    """Batched GPU best-of-K uniform random sampling using exact FFT additive energy + exact 4-cycle scoring."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    total = count * k_candidates
    # Sample `total` random J-subsets via topk of uniform noise
    noise = torch.rand((total, M), generator=gen, device=device)
    idx0 = noise.topk(J, dim=-1).indices  # 0-indexed in [0..M-1]
    xs = (idx0 + 1).to(torch.float32)  # 1-indexed in [1..M]

    # Exact batch scoring via indicator vectors + FFT autoconvolution
    x_bin = torch.zeros((total, M), dtype=torch.float32, device=device)
    x_bin.scatter_(1, idx0, 1.0)
    n_fft = 2 * M
    fx = torch.fft.rfft(x_bin, n=n_fft)
    # Linear autoconvolution C[s] = r_+(s) (ordered pairs) for s in 0..2M-2
    conv = torch.fft.irfft(fx * fx, n=n_fft).round()
    # Exact additive energy E(A) = sum_s C[s]^2 = 2 J^2 - J + 4 * diff_4cyc
    e_add = (conv * conv).sum(dim=-1)
    diff_4cyc = (e_add - (2 * J * J - J)) * 0.25
    # Exact 3-AP count T3 = sum_{a in A} (C[2*a] - 1) / 2
    diag_vals = conv.gather(1, 2 * idx0)  # C[2*a] = 1 + 2*(number of {x<y} with x+y=2a)
    t3 = ((diag_vals - 1.0) * 0.5).sum(dim=-1)
    # Exact total_4cyc = (3 * diff_4cyc + t3) / 2
    total_4cyc = (3.0 * diff_4cyc + t3) * 0.5

    mean_x = xs.mean(dim=-1)
    rms2 = (xs * xs).mean(dim=-1)
    ov = rms2 / (mean_x * mean_x).clamp_min(1e-9)
    mean_pen = w_mean * ((mean_x - 0.50 * M) / M) ** 2
    energy = total_4cyc + w_overshoot * (ov - 1.0) + mean_pen

    energy_2d = energy.view(count, k_candidates)
    best_k = energy_2d.argmin(dim=-1)
    best_flat = torch.arange(count, device=device) * k_candidates + best_k
    best_idx = (idx0[best_flat] + 1).sort(dim=-1).values
    return best_idx.cpu().numpy().astype(np.int64)


def greedy_sidon_subset(M: int, J: int, seed: int, n_cands: int = 96) -> np.ndarray:
    """Faithful reproduction of original randomized greedy heuristic (safe against duplicate draws)."""
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    chosen_set: set[int] = set()
    sum_cnt = np.zeros(2 * M + 2, dtype=np.int32)
    diff_cnt = np.zeros(M + 1, dtype=np.int32)

    for _ in range(J):
        cands = rng.integers(1, M + 1, size=n_cands)
        best_c = -1
        best_cost = 1e18
        for ch in cands:
            c = int(ch)
            if c in chosen_set:
                continue
            col = int(sum_cnt[2 * c])
            for x in chosen:
                col += int(sum_cnt[c + x]) + int(diff_cnt[abs(c - x)])
            cost = col + 0.02 * abs(c - 0.5 * M) / M
            if cost < best_cost:
                best_cost = cost
                best_c = c
        if best_c < 0:
            # Fallback if all sampled candidates collided with chosen_set
            for c in range(1, M + 1):
                if c not in chosen_set:
                    best_c = c
                    break
        assert best_c > 0
        sum_cnt[2 * best_c] += 1
        for x in chosen:
            sum_cnt[best_c + x] += 1
            diff_cnt[abs(best_c - x)] += 1
        chosen.append(best_c)
        chosen_set.add(best_c)
    return np.array(sorted(chosen), dtype=np.int64)


def greedy_full_domain_subset(
    M: int,
    J: int,
    seed: int,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
) -> np.ndarray:
    """Full-domain exact greedy optimizing the composite objective (vectorized over all M candidates)."""
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    in_set = np.zeros(M + 1, dtype=bool)
    sum_cnt = np.zeros(2 * M + 2, dtype=np.int32)
    diff_cnt = np.zeros(M + 1, dtype=np.int32)
    cands = np.arange(1, M + 1, dtype=np.int64)
    cands_f = cands.astype(np.float64)
    cands_f2 = cands_f * cands_f

    # Pick first element randomly near center or uniformly to allow diverse seeds
    first = int(rng.integers(1, M + 1))
    chosen.append(first)
    in_set[first] = True
    sum_cnt[2 * first] += 1
    s1 = float(first)
    s2 = float(first * first)

    for k in range(1, J):
        # Vectorized marginal collision cost for all c in 1..M
        col = sum_cnt[2 * cands].astype(np.float64)
        for x in chosen:
            col += sum_cnt[cands + x] + diff_cnt[np.abs(cands - x)]
        # Exact composite auxiliary delta at current prefix size (k + 1)
        nk = float(k + 1)
        m_new = (s1 + cands_f) / nk
        ov_new = ((s2 + cands_f2) / nk) / np.maximum(1e-9, m_new * m_new)
        aux = w_overshoot * (ov_new - 1.0) + w_mean * ((m_new - 0.50 * M) / M) ** 2
        total_cost = col + aux
        total_cost[in_set[1:]] = 1e18
        # Tie-break with tiny jitter
        best_idx = int(np.argmin(total_cost + rng.uniform(0.0, 1e-6, size=M)))
        best_c = best_idx + 1
        sum_cnt[2 * best_c] += 1
        for x in chosen:
            sum_cnt[best_c + x] += 1
            diff_cnt[abs(best_c - x)] += 1
        chosen.append(best_c)
        in_set[best_c] = True
        s1 += float(best_c)
        s2 += float(best_c * best_c)
    return np.array(sorted(chosen), dtype=np.int64)


@torch.no_grad()
def fft_greedy_batched_gpu(
    M: int,
    J: int,
    batch_size: int,
    steps: int = 16,
    temp: float = 0.6,
    seed: int = 7000,
    device: torch.device | None = None,
) -> np.ndarray:
    """0-parameter classical GPU baseline using the EXACT same FFT collision pressure as SmallJumpDiffusion.

    Requires zero training data and zero learned weights. Uses exact marginal difference-collision
    pressure Delta C_diff(A; i) = P(i) + C[2i]/2 via a single length-2M rFFT per step, with
    Gumbel-top-k selection of J/steps elements per iteration.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    x = torch.zeros((batch_size, M), dtype=torch.float32, device=device)
    is_masked = torch.ones((batch_size, M), dtype=torch.float32, device=device)
    pos = torch.arange(1, M + 1, dtype=torch.float32, device=device).view(1, M)
    n_fft = 2 * M

    per_step = [J // steps + (1 if s < (J % steps) else 0) for s in range(steps)]
    for s_idx, k_add in enumerate(per_step):
        if k_add == 0:
            continue
        if s_idx == 0:
            # No active elements yet: mild symmetric boundary preference or uniform random start
            logits = torch.zeros((batch_size, M), dtype=torch.float32, device=device)
        else:
            fx = torch.fft.rfft(x, n=n_fft)
            conv = torch.fft.irfft(fx * fx, n=n_fft)
            # Exact P(i) = irfft(fx^2 * conj(fx))[:M]
            pressure = torch.fft.irfft(fx * fx * torch.conj(fx), n=n_fft)[:, :M]
            # Exact 3-AP midpoint collision term r^+_<=(2i) = conv[2i] / 2 (for i not in A)
            even_conv = conv[:, 0 : 2 * M : 2] * 0.5
            # Exact marginal Delta C_diff = pressure + even_conv; approximate Delta C_tot ~ 1.5 * Delta C_diff
            marg_col = 1.5 * (pressure + even_conv)
            logits = -marg_col
        logits = logits.masked_fill(is_masked < 0.5, -1e9)
        u = torch.rand(logits.shape, generator=gen, device=device).clamp(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
        scores = logits / max(1e-3, temp) + g
        topk = scores.topk(k_add, dim=-1).indices
        x.scatter_(1, topk, 1.0)
        is_masked.scatter_(1, topk, 0.0)

    idx = torch.topk(x, J, dim=-1).indices + 1
    return idx.sort(dim=-1).values.cpu().numpy().astype(np.int64)


def sa_optimize_subset(
    M: int,
    J: int,
    n_swaps: int,
    seed: int,
    init_subset: np.ndarray | None = None,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
    verify_every_step: bool = False,
) -> np.ndarray:
    """Faithful incremental O(J)-per-swap simulated annealing (pure-Python CPU baseline)."""
    rng = np.random.default_rng(seed)
    if init_subset is None:
        cur = rng.choice(np.arange(1, M + 1, dtype=np.int64), size=J, replace=False)
    else:
        cur = np.array(init_subset, dtype=np.int64).copy()
    in_set = np.zeros(M + 1, dtype=bool)
    in_set[cur] = True

    sum_cnt = np.zeros(2 * M + 2, dtype=np.int32)
    diff_cnt = np.zeros(M + 1, dtype=np.int32)
    cur_4cyc = 0
    for i in range(J):
        xi = int(cur[i])
        cur_4cyc += int(sum_cnt[2 * xi])
        sum_cnt[2 * xi] += 1
        for j in range(i + 1, J):
            xj = int(cur[j])
            s = xi + xj
            d = abs(xi - xj)
            cur_4cyc += int(sum_cnt[s]) + int(diff_cnt[d])
            sum_cnt[s] += 1
            diff_cnt[d] += 1

    s1 = float(np.sum(cur))
    s2 = float(np.sum(cur.astype(np.float64) ** 2))
    target_mean = 0.50 * M

    def calc_aux(sum1: float, sum2: float) -> float:
        m = sum1 / J
        ov = (sum2 / J) / max(1e-9, m * m)
        return w_overshoot * (ov - 1.0) + w_mean * ((m - target_mean) / M) ** 2

    cur_e = float(cur_4cyc) + calc_aux(s1, s2)
    best_cur = cur.copy()
    best_e = cur_e

    for step in range(n_swaps):
        pos = int(rng.integers(0, J))
        old_x = int(cur[pos])
        new_x = int(rng.integers(1, M + 1))
        if in_set[new_x]:
            continue

        delta = 0
        sum_cnt[2 * old_x] -= 1
        delta -= int(sum_cnt[2 * old_x])
        for k in range(J):
            if k == pos:
                continue
            xk = int(cur[k])
            s = old_x + xk
            d = abs(old_x - xk)
            sum_cnt[s] -= 1
            diff_cnt[d] -= 1
            delta -= int(sum_cnt[s]) + int(diff_cnt[d])

        delta += int(sum_cnt[2 * new_x])
        sum_cnt[2 * new_x] += 1
        for k in range(J):
            if k == pos:
                continue
            xk = int(cur[k])
            s = new_x + xk
            d = abs(new_x - xk)
            delta += int(sum_cnt[s]) + int(diff_cnt[d])
            sum_cnt[s] += 1
            diff_cnt[d] += 1

        new_4cyc = cur_4cyc + delta
        ns1 = s1 - old_x + new_x
        ns2 = s2 - float(old_x * old_x) + float(new_x * new_x)
        new_e = float(new_4cyc) + calc_aux(ns1, ns2)

        if verify_every_step:
            cand = cur.copy()
            cand[pos] = new_x
            ref = subset_energy(cand, M, w_overshoot=w_overshoot, w_mean=w_mean)
            assert ref["total_4cyc"] == new_4cyc, f"Delta mismatch: {ref['total_4cyc']} vs {new_4cyc}"
            assert abs(ref["energy"] - new_e) < 1e-6, f"Energy mismatch: {ref['energy']} vs {new_e}"

        temp = max(0.05, 6.0 * (1.0 - step / max(1, n_swaps)))
        if new_e <= cur_e or rng.random() < math.exp((cur_e - new_e) / temp):
            in_set[old_x] = False
            in_set[new_x] = True
            cur[pos] = new_x
            cur_4cyc = new_4cyc
            s1, s2 = ns1, ns2
            cur_e = new_e
            if cur_e < best_e:
                best_e = cur_e
                best_cur = cur.copy()
        else:
            sum_cnt[2 * new_x] -= 1
            for k in range(J):
                if k == pos:
                    continue
                xk = int(cur[k])
                sum_cnt[new_x + xk] -= 1
                diff_cnt[abs(new_x - xk)] -= 1
            sum_cnt[2 * old_x] += 1
            for k in range(J):
                if k == pos:
                    continue
                xk = int(cur[k])
                sum_cnt[old_x + xk] += 1
                diff_cnt[abs(old_x - xk)] += 1

        if verify_every_step:
            ref_cur = subset_energy(cur, M, w_overshoot=w_overshoot, w_mean=w_mean)
            assert ref_cur["total_4cyc"] == cur_4cyc, f"State mismatch after step {step}"

    return np.sort(best_cur)


def sa_optimize_vectorized_numpy(
    M: int,
    J: int,
    n_swaps: int,
    seed: int,
    init_subset: np.ndarray | None = None,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
) -> np.ndarray:
    """NumPy-vectorized incremental SA on CPU (eliminates Python inner O(J) loops)."""
    rng = np.random.default_rng(seed)
    if init_subset is None:
        cur = rng.choice(np.arange(1, M + 1, dtype=np.int64), size=J, replace=False)
    else:
        cur = np.array(init_subset, dtype=np.int64).copy()
    in_set = np.zeros(M + 1, dtype=bool)
    in_set[cur] = True

    s_mat = cur[:, None] + cur[None, :]
    iu = np.triu_indices(J, k=0)
    sum_cnt = np.bincount(s_mat[iu], minlength=2 * M + 2).astype(np.int32)
    iu_s = np.triu_indices(J, k=1)
    diff_cnt = np.bincount(np.abs(cur[iu_s[1]] - cur[iu_s[0]]), minlength=M + 1).astype(np.int32)
    cur_4cyc = int(np.sum(sum_cnt * (sum_cnt - 1) // 2) + np.sum(diff_cnt * (diff_cnt - 1) // 2))

    s1 = float(np.sum(cur))
    s2 = float(np.sum(cur.astype(np.float64) ** 2))
    target_mean = 0.50 * M

    def calc_aux(sum1: float, sum2: float) -> float:
        m = sum1 / J
        ov = (sum2 / J) / max(1e-9, m * m)
        return w_overshoot * (ov - 1.0) + w_mean * ((m - target_mean) / M) ** 2

    cur_e = float(cur_4cyc) + calc_aux(s1, s2)
    best_cur = cur.copy()
    best_e = cur_e

    # Pre-draw random proposals in bulk for lower Python overhead
    pos_arr = rng.integers(0, J, size=n_swaps)
    new_arr = rng.integers(1, M + 1, size=n_swaps)
    u_arr = rng.random(size=n_swaps)
    idx_all = np.arange(J)

    for step in range(n_swaps):
        pos = int(pos_arr[step])
        new_x = int(new_arr[step])
        if in_set[new_x]:
            continue
        old_x = int(cur[pos])
        others = cur[idx_all != pos]

        # Remove old_x (note: all old_x + others are distinct, all |old_x - others| can repeat at most twice!
        # Use np.add.at for exact handling when old_x - a == b - old_x, i.e., 3-AP centered at old_x!)
        old_sums = old_x + others
        old_diffs = np.abs(old_x - others)
        # Compute exact delta before/after removing old_x:
        # Since all old_sums are distinct and != 2*old_x, sum_cnt[old_sums] decreases by 1 each.
        # For old_diffs, at most two entries can share a value d (when old_x - d and old_x + d are both in others).
        # Compute exact change in sum C(cnt, 2) using updated counts:
        delta = -(int(sum_cnt[2 * old_x]) - 1)
        sum_cnt[2 * old_x] -= 1
        sum_cnt[old_sums] -= 1
        delta -= int(np.sum(sum_cnt[old_sums]))

        # Exact difference decrement (handles 3-AP centered at old_x safely)
        u_od, c_od = np.unique(old_diffs, return_counts=True)
        before_d = diff_cnt[u_od]
        after_d = before_d - c_od
        delta -= int(np.sum(before_d * (before_d - 1) // 2 - after_d * (after_d - 1) // 2))
        diff_cnt[u_od] = after_d

        # Add new_x
        new_sums = new_x + others
        new_diffs = np.abs(new_x - others)
        delta += int(sum_cnt[2 * new_x])
        sum_cnt[2 * new_x] += 1
        delta += int(np.sum(sum_cnt[new_sums]))
        sum_cnt[new_sums] += 1

        u_nd, c_nd = np.unique(new_diffs, return_counts=True)
        before_nd = diff_cnt[u_nd]
        after_nd = before_nd + c_nd
        delta += int(np.sum(after_nd * (after_nd - 1) // 2 - before_nd * (before_nd - 1) // 2))
        diff_cnt[u_nd] = after_nd

        new_4cyc = cur_4cyc + delta
        ns1 = s1 - old_x + new_x
        ns2 = s2 - float(old_x * old_x) + float(new_x * new_x)
        new_e = float(new_4cyc) + calc_aux(ns1, ns2)

        temp = max(0.05, 6.0 * (1.0 - step / max(1, n_swaps)))
        if new_e <= cur_e or u_arr[step] < math.exp((cur_e - new_e) / temp):
            in_set[old_x] = False
            in_set[new_x] = True
            cur[pos] = new_x
            cur_4cyc = new_4cyc
            s1, s2 = ns1, ns2
            cur_e = new_e
            if cur_e < best_e:
                best_e = cur_e
                best_cur = cur.copy()
        else:
            sum_cnt[2 * new_x] -= 1
            sum_cnt[new_sums] -= 1
            diff_cnt[u_nd] -= c_nd
            sum_cnt[2 * old_x] += 1
            sum_cnt[old_sums] += 1
            diff_cnt[u_od] += c_od

    return np.sort(best_cur)


@torch.no_grad()
def sa_optimize_batched_torch(
    M: int,
    J: int,
    batch_size: int,
    n_swaps: int,
    seed: int,
    device: torch.device,
    init_subsets: np.ndarray | None = None,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
) -> np.ndarray:
    """Hardware-fair batched PyTorch SA (runs identically on GPU or CPU for B parallel chains).

    Uses exact incremental O(J) vectorized tensor updates per step across all B chains in parallel.
    Handles duplicate differences (3-AP centered at old_x or new_x) exactly via scatter_add_.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if init_subsets is None:
        noise = torch.rand((batch_size, M), generator=gen, device=device)
        cur = (noise.topk(J, dim=-1).indices + 1).to(torch.long)  # [B, J] in 1..M
    else:
        cur = torch.as_tensor(init_subsets, dtype=torch.long, device=device).clone()

    in_set = torch.zeros((batch_size, M + 1), dtype=torch.bool, device=device)
    in_set.scatter_(1, cur, True)

    # Initial sum_cnt [B, 2M+2] and diff_cnt [B, M+1]
    sum_cnt = torch.zeros((batch_size, 2 * M + 2), dtype=torch.int32, device=device)
    diff_cnt = torch.zeros((batch_size, M + 1), dtype=torch.int32, device=device)

    iu0, iu1 = torch.triu_indices(J, J, offset=0, device=device)
    init_sums = cur[:, iu0] + cur[:, iu1]
    sum_cnt.scatter_add_(1, init_sums, torch.ones_like(init_sums, dtype=torch.int32))

    is0, is1 = torch.triu_indices(J, J, offset=1, device=device)
    init_diffs = (cur[:, is1] - cur[:, is0]).abs()
    diff_cnt.scatter_add_(1, init_diffs, torch.ones_like(init_diffs, dtype=torch.int32))

    cur_4cyc = (
        (sum_cnt * (sum_cnt - 1) // 2).sum(dim=-1) + (diff_cnt * (diff_cnt - 1) // 2).sum(dim=-1)
    ).to(torch.int64)

    cur_f = cur.to(torch.float64)
    s1 = cur_f.sum(dim=-1)
    s2 = (cur_f * cur_f).sum(dim=-1)
    target_mean = 0.50 * M

    def calc_aux(sum1: Tensor, sum2: Tensor) -> Tensor:
        m = sum1 / J
        ov = (sum2 / J) / (m * m).clamp_min(1e-9)
        return w_overshoot * (ov - 1.0) + w_mean * ((m - target_mean) / M) ** 2

    cur_e = cur_4cyc.to(torch.float64) + calc_aux(s1, s2)
    best_cur = cur.clone()
    best_e = cur_e.clone()

    batch_idx = torch.arange(batch_size, device=device)
    ones_j1 = torch.ones((batch_size, J - 1), dtype=torch.int32, device=device)
    neg_ones_j1 = -ones_j1
    j_grid = torch.arange(J, device=device).view(1, J)

    # Pre-generate proposals
    pos_all = torch.randint(0, J, (n_swaps, batch_size), generator=gen, device=device)
    new_all = torch.randint(1, M + 1, (n_swaps, batch_size), generator=gen, device=device)
    u_all = torch.rand((n_swaps, batch_size), generator=gen, device=device, dtype=torch.float64)

    for step in range(n_swaps):
        pos = pos_all[step]  # [B]
        new_x = new_all[step]  # [B]
        valid = ~in_set[batch_idx, new_x]  # [B]
        if not bool(valid.any()):
            continue

        old_x = cur[batch_idx, pos]  # [B]
        # Gather the J-1 other elements per chain
        mask_other = j_grid != pos.view(batch_size, 1)
        others = cur[mask_other].view(batch_size, J - 1)  # [B, J-1]

        old_sums = old_x.view(batch_size, 1) + others  # [B, J-1], all distinct and != 2*old_x
        old_diffs = (old_x.view(batch_size, 1) - others).abs()  # [B, J-1], may have 1 repeat
        new_sums = new_x.view(batch_size, 1) + others  # [B, J-1], all distinct and != 2*new_x
        new_diffs = (new_x.view(batch_size, 1) - others).abs()  # [B, J-1], may have 1 repeat

        # Compute exact delta WITHOUT mutating counts for invalid chains yet:
        # Actually, compute exact delta by reading current counts before mutating!
        # For sums (distinct within each chain for old_x and new_x):
        # Removal of old_x removes: (sum_cnt[2*old_x] - 1) + sum(sum_cnt[old_sums] - 1)
        c_2old = sum_cnt[batch_idx, 2 * old_x].to(torch.int64)
        c_old_s = sum_cnt.gather(1, old_sums).to(torch.int64)
        rem_sum = (c_2old - 1) + (c_old_s - 1).sum(dim=-1)

        # For old_diffs: each d in old_diffs appears 1 or 2 times.
        # Sum of (cnt[d] - 1) over all entries, minus 1 for each pair of equal entries in old_diffs!
        # Note: equal entries in old_diffs occur iff old_x - d and old_x + d are both in others (sum == 2*old_x)!
        # How many such pairs? Literally (c_2old - 1) pairs!! Wait: CHECK THAT!!
        # If a < old_x < b with old_x - a = b - old_x = d, then a + b = 2 * old_x!
        # So the exact number of duplicate difference pairs in old_diffs IS literally (sum_cnt[2*old_x] - 1)!!
        c_old_d = diff_cnt.gather(1, old_diffs).to(torch.int64)
        rem_diff = (c_old_d - 1).sum(dim=-1) - (c_2old - 1)

        # Now for adding new_x AFTER removing old_x:
        # Note: which sum buckets changed when removing old_x? 2*old_x and old_sums.
        # Can 2*new_x equal 2*old_x? No (valid => new_x != old_x).
        # Can 2*new_x equal old_x + xk for some xk in others? Yes, iff 2*new_x - old_x in others!
        # Can new_x + xj equal 2*old_x? Yes, iff 2*old_x - new_x in others!
        # Can new_x + xj equal old_x + xk? Yes, iff xk - xj = new_x - old_x!
        # Instead of case-splitting cross-terms, simply apply the exact temporary update on valid chains
        # and roll back rejected chains (using scatter_add_, 100% exact and super fast on GPU!).
        v_i32 = valid.to(torch.int32)
        v_j1 = v_i32.view(batch_size, 1)

        # 1. Remove old_x from sum_cnt and diff_cnt on valid chains
        # Compute exact delta via sum_cnt and diff_cnt BEFORE/AFTER at touched indices
        sum_cnt.scatter_add_(1, (2 * old_x).view(batch_size, 1), -v_i32.view(batch_size, 1))
        sum_cnt.scatter_add_(1, old_sums, -v_j1.expand_as(old_sums))
        diff_cnt.scatter_add_(1, old_diffs, -v_j1.expand_as(old_diffs))

        # Now sum_cnt and diff_cnt reflect the (J-1)-element set `others`!
        # Read counts for adding new_x:
        c_2new = sum_cnt[batch_idx, 2 * new_x].to(torch.int64)
        c_new_s = sum_cnt.gather(1, new_sums).to(torch.int64)
        add_sum = c_2new + c_new_s.sum(dim=-1)
        # Duplicate difference pairs in new_diffs: exact count is c_2new (number of {a,b} in others with a+b=2*new_x)!
        c_new_d = diff_cnt.gather(1, new_diffs).to(torch.int64)
        add_diff = c_new_d.sum(dim=-1) + c_2new

        delta = (add_sum + add_diff) - (rem_sum + rem_diff)
        new_4cyc = cur_4cyc + delta
        old_f = old_x.to(torch.float64)
        new_f = new_x.to(torch.float64)
        ns1 = s1 - old_f + new_f
        ns2 = s2 - old_f * old_f + new_f * new_f
        new_e = new_4cyc.to(torch.float64) + calc_aux(ns1, ns2)

        temp = max(0.05, 6.0 * (1.0 - step / max(1, n_swaps)))
        accept = valid & ((new_e <= cur_e) | (u_all[step] < torch.exp((cur_e - new_e) / temp)))
        reject_valid = valid & (~accept)

        # Apply new_x for accepted chains, restore old_x for rejected-valid chains
        acc_i32 = accept.to(torch.int32)
        acc_j1 = acc_i32.view(batch_size, 1)
        rej_i32 = reject_valid.to(torch.int32)
        rej_j1 = rej_i32.view(batch_size, 1)

        sum_cnt.scatter_add_(1, (2 * new_x).view(batch_size, 1), acc_i32.view(batch_size, 1))
        sum_cnt.scatter_add_(1, new_sums, acc_j1.expand_as(new_sums))
        diff_cnt.scatter_add_(1, new_diffs, acc_j1.expand_as(new_diffs))

        sum_cnt.scatter_add_(1, (2 * old_x).view(batch_size, 1), rej_i32.view(batch_size, 1))
        sum_cnt.scatter_add_(1, old_sums, rej_j1.expand_as(old_sums))
        diff_cnt.scatter_add_(1, old_diffs, rej_j1.expand_as(old_diffs))

        # Update accepted state
        if bool(accept.any()):
            acc_b = batch_idx[accept]
            in_set[acc_b, old_x[accept]] = False
            in_set[acc_b, new_x[accept]] = True
            cur[acc_b, pos[accept]] = new_x[accept]
            cur_4cyc = torch.where(accept, new_4cyc, cur_4cyc)
            s1 = torch.where(accept, ns1, s1)
            s2 = torch.where(accept, ns2, s2)
            cur_e = torch.where(accept, new_e, cur_e)

            improved = accept & (cur_e < best_e)
            if bool(improved.any()):
                best_e = torch.where(improved, cur_e, best_e)
                best_cur[improved] = cur[improved]

    return best_cur.sort(dim=-1).values.cpu().numpy().astype(np.int64)


def empirical_marginal_sample(
    train_sets: list[np.ndarray],
    M: int,
    J: int,
    count: int,
    seed: int,
    temp: float = 1.0,
) -> list[np.ndarray]:
    """0-neural-parameter baseline: Gumbel-top-k from empirical positional frequencies of teacher sets."""
    rng = np.random.default_rng(seed)
    counts = np.zeros(M, dtype=np.float64)
    for s in train_sets:
        counts[s - 1] += 1.0
    # Laplace smoothing so every position has positive probability
    probs = (counts + 0.5) / (len(train_sets) + 1.0)
    logits = np.log(probs / (1.0 - probs))
    out: list[np.ndarray] = []
    for _ in range(count):
        u = np.clip(rng.random(M), 1e-9, 1.0 - 1e-9)
        g = -np.log(-np.log(u))
        scores = logits / max(1e-3, temp) + g
        top_idx = np.argpartition(scores, -J)[-J:] + 1
        out.append(np.sort(top_idx.astype(np.int64)))
    return out


def cached_teacher_best(
    train_sets: list[np.ndarray],
    M: int,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select the single lowest-energy subset from the already-generated teacher dataset."""
    best_s = train_sets[0]
    best_m = subset_energy(best_s, M, w_overshoot=w_overshoot, w_mean=w_mean)
    for s in train_sets[1:]:
        m = subset_energy(s, M, w_overshoot=w_overshoot, w_mean=w_mean)
        if m["energy"] < best_m["energy"]:
            best_s = s
            best_m = m
    return best_s.copy(), best_m


def perturb_subset_k_swaps(subset: np.ndarray, M: int, k_random_swaps: int, seed: int) -> np.ndarray:
    """Apply `k_random_swaps` random distinct element replacements to diversify a cached subset."""
    rng = np.random.default_rng(seed)
    cur = subset.copy()
    in_set = np.zeros(M + 1, dtype=bool)
    in_set[cur] = True
    J = len(cur)
    for _ in range(k_random_swaps):
        pos = int(rng.integers(0, J))
        cand = int(rng.integers(1, M + 1))
        while in_set[cand]:
            cand = int(rng.integers(1, M + 1))
        in_set[cur[pos]] = False
        cur[pos] = cand
        in_set[cand] = True
    return np.sort(cur)
