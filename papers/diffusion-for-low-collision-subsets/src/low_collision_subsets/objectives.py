"""Exact combinatorial collision metrics, additive energy, and theoretical bounds.

All definitions operate strictly on finite integer subsets A subset {1, ..., M}
of cardinality J = |A| with distinct elements.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SubsetScore:
    M: int
    J: int
    sum_4cyc: int
    diff_4cyc: int
    total_4cyc: int
    q4_unordered: int
    q4_ordered: int
    t3_ap: int
    additive_energy: int
    overshoot_ratio: float
    mean_frac: float
    mean_penalty: float
    overshoot_penalty: float
    energy: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_subset(subset: np.ndarray, M: int) -> np.ndarray:
    """Validate that `subset` is a nonempty set of distinct integers in {1..M}."""
    arr = np.asarray(subset, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Subset must be a nonempty 1D integer array.")
    xs = np.sort(arr)
    if xs[0] < 1 or xs[-1] > M:
        raise ValueError(f"Subset elements must lie in [1, {M}], got [{xs[0]}, {xs[-1]}].")
    if xs.size > 1 and np.any(xs[1:] == xs[:-1]):
        raise ValueError("Subset elements must be strictly distinct.")
    return xs


def subset_energy(
    mask_indices: np.ndarray,
    M: int,
    *,
    w_overshoot: float = 120.0,
    w_mean: float = 80.0,
    target_mean_frac: float = 0.50,
    validate: bool = True,
) -> dict[str, Any]:
    """Compute exact aperiodic collision counts, additive energy, and composite objective.

    Matches the exact formula in the source `diffusion_jump_amortization.py`:
        sum_4cyc  = sum_s C(r^+_<= (s), 2) = Q4_unord + T3
        diff_4cyc = sum_{d>=1} C(r^-(d), 2) = 2 * Q4_unord + T3
        total_4cyc = sum_4cyc + diff_4cyc = 3 * Q4_unord + 2 * T3
        E(A) = 2 J^2 - J + 4 * diff_4cyc
        overshoot_ratio = E[X^2] / (E[X])^2
        energy = total_4cyc + w_overshoot * (overshoot_ratio - 1) + w_mean * (mean/M - target_mean_frac)^2
    """
    xs = validate_subset(mask_indices, M) if validate else np.sort(np.asarray(mask_indices, dtype=np.int64))
    J = int(xs.size)

    s_mat = xs[:, None] + xs[None, :]
    iu = np.triu_indices(J, k=0)
    sums = s_mat[iu]
    sum_counts = np.bincount(sums, minlength=2 * M + 2)
    sum_4cyc = int(np.sum(sum_counts * (sum_counts - 1) // 2))

    iu_strict = np.triu_indices(J, k=1)
    diffs = xs[iu_strict[1]] - xs[iu_strict[0]]
    diff_counts = np.bincount(diffs, minlength=M + 1)
    diff_4cyc = int(np.sum(diff_counts * (diff_counts - 1) // 2))

    total_4cyc = sum_4cyc + diff_4cyc
    t3_ap = 2 * sum_4cyc - diff_4cyc
    q4_unordered = diff_4cyc - sum_4cyc
    q4_ordered = 8 * q4_unordered
    e_add = 2 * J * J - J + 4 * diff_4cyc

    mean_x = float(np.mean(xs))
    rms2 = float(np.mean(xs.astype(np.float64) ** 2))
    overshoot_ratio = rms2 / max(1e-9, mean_x * mean_x)
    target_mean = target_mean_frac * M
    mean_pen = float(w_mean * ((mean_x - target_mean) / M) ** 2)
    ov_pen = float(w_overshoot * (overshoot_ratio - 1.0))
    energy = float(total_4cyc) + ov_pen + mean_pen

    return SubsetScore(
        M=int(M),
        J=J,
        sum_4cyc=sum_4cyc,
        diff_4cyc=diff_4cyc,
        total_4cyc=total_4cyc,
        q4_unordered=q4_unordered,
        q4_ordered=q4_ordered,
        t3_ap=t3_ap,
        additive_energy=e_add,
        overshoot_ratio=overshoot_ratio,
        mean_frac=mean_x / M,
        mean_penalty=mean_pen,
        overshoot_penalty=ov_pen,
        energy=energy,
    ).to_dict()


def additive_energy(subset: np.ndarray, M: int) -> int:
    """Direct O(J^2) calculation of additive energy E(A) = |{(a,b,c,d) in A^4 : a+b=c+d}|."""
    xs = validate_subset(subset, M)
    s_mat = (xs[:, None] + xs[None, :]).ravel()
    counts = np.bincount(s_mat, minlength=2 * M + 2)
    return int(np.sum(counts.astype(np.int64) ** 2))


def brute_force_collision_counts(subset: np.ndarray, M: int) -> dict[str, int]:
    """Independent O(J^4) brute-force enumeration of additive quadruples, 3-APs, and collisions.

    Used purely for exact small-instance verification without sharing code with `subset_energy`.
    """
    xs = [int(v) for v in validate_subset(subset, M)]
    J = len(xs)

    e_add = 0
    q4_ordered = 0
    for a in xs:
        for b in xs:
            s = a + b
            for c in xs:
                for d in xs:
                    if c + d == s:
                        e_add += 1
                        if len({a, b, c, d}) == 4:
                            q4_ordered += 1

    q4_unordered = 0
    for a, c, d, b in combinations(xs, 4):
        if a + b == c + d:
            q4_unordered += 1

    t3_ap = 0
    for a, c, b in combinations(xs, 3):
        if a + b == 2 * c:
            t3_ap += 1

    # Unordered pairs with repetition for sums
    sum_pairs = [(xs[i], xs[j]) for i in range(J) for j in range(i, J)]
    sum_4cyc = 0
    for idx1 in range(len(sum_pairs)):
        s1 = sum_pairs[idx1][0] + sum_pairs[idx1][1]
        for idx2 in range(idx1 + 1, len(sum_pairs)):
            if sum_pairs[idx2][0] + sum_pairs[idx2][1] == s1:
                sum_4cyc += 1

    # Strictly ordered pairs (a < b) for positive differences
    diff_pairs = [(xs[i], xs[j]) for i in range(J) for j in range(i + 1, J)]
    diff_4cyc = 0
    for idx1 in range(len(diff_pairs)):
        d1 = diff_pairs[idx1][1] - diff_pairs[idx1][0]
        for idx2 in range(idx1 + 1, len(diff_pairs)):
            if diff_pairs[idx2][1] - diff_pairs[idx2][0] == d1:
                diff_4cyc += 1

    return {
        "sum_4cyc": sum_4cyc,
        "diff_4cyc": diff_4cyc,
        "total_4cyc": sum_4cyc + diff_4cyc,
        "q4_unordered": q4_unordered,
        "q4_ordered": q4_ordered,
        "t3_ap": t3_ap,
        "additive_energy": e_add,
        "is_exact_sidon": int(sum_4cyc == 0 and diff_4cyc == 0),
    }


def cyclic_collision_counts(subset: np.ndarray, M: int) -> dict[str, int]:
    """Compute cyclic (mod M) sum collisions, difference collisions, and additive energy."""
    xs = validate_subset(subset, M)
    xs_mod = (xs - 1) % M  # canonical residues in {0, ..., M-1}
    J = int(xs_mod.size)

    # Cyclic additive energy E_{Z/MZ}(A) = sum_r (r_+(r))^2
    s_all = (xs_mod[:, None] + xs_mod[None, :]) % M
    s_all_cnt = np.bincount(s_all.ravel(), minlength=M)
    e_cyc = int(np.sum(s_all_cnt.astype(np.int64) ** 2))

    # Unordered pairs with repetition mod M
    iu = np.triu_indices(J, k=0)
    s_unord = s_all[iu]
    s_u_cnt = np.bincount(s_unord, minlength=M)
    sum_cyc = int(np.sum(s_u_cnt * (s_u_cnt - 1) // 2))

    # Ordered nonzero differences (b - a) mod M for a != b
    d_all = (xs_mod[:, None] - xs_mod[None, :]) % M
    off_diag = d_all[~np.eye(J, dtype=bool)]
    d_cnt = np.bincount(off_diag, minlength=M)
    # Note: for unordered positive differences in Z/MZ, (a-b) and (b-a) are distinct unless 2d = 0 mod M.
    # For a direct counterpart to ordered-difference collisions, count unordered pairs of ordered pairs:
    # sum_{d != 0} C(r^-(d), 2) = (E_{Z/MZ}(A) - (2J^2 - J)) / 2? Wait: compute directly:
    diff_ord_pairs = int(np.sum(d_cnt * (d_cnt - 1) // 2))

    # Also compute unordered positive-half distance min(d, M-d) in {1..floor(M/2)}
    iu_strict = np.triu_indices(J, k=1)
    raw_d = (xs_mod[iu_strict[1]] - xs_mod[iu_strict[0]]) % M
    fold_d = np.minimum(raw_d, M - raw_d)
    fold_cnt = np.bincount(fold_d, minlength=M // 2 + 1)
    diff_folded_cyc = int(np.sum(fold_cnt * (fold_cnt - 1) // 2))

    return {
        "cyclic_sum_4cyc": sum_cyc,
        "cyclic_diff_ordered_pairs": diff_ord_pairs,
        "cyclic_diff_folded": diff_folded_cyc,
        "cyclic_additive_energy": e_cyc,
    }


def pigeonhole_lower_bounds(M: int, J: int) -> dict[str, Any]:
    """Exact elementary pigeonhole/convexity lower bounds on collisions and additive energy."""
    n_pos_diffs = J * (J - 1) // 2
    n_diff_bins = M - 1
    q_d, r_d = divmod(n_pos_diffs, n_diff_bins)
    diff_lb = r_d * (q_d + 1) * q_d // 2 + (n_diff_bins - r_d) * q_d * (q_d - 1) // 2

    n_unord_sums = J * (J + 1) // 2
    n_sum_bins = 2 * M - 1
    q_s, r_s = divmod(n_unord_sums, n_sum_bins)
    sum_lb_bins = r_s * (q_s + 1) * q_s // 2 + (n_sum_bins - r_s) * q_s * (q_s - 1) // 2

    # Since C_sum = (C_diff + T_3)/2 >= ceil(C_diff / 2) and C_tot = (3*C_diff + T_3)/2 >= ceil(3*C_diff/2):
    sum_lb = max(sum_lb_bins, (diff_lb + 1) // 2)
    total_lb = (3 * diff_lb + 1) // 2
    energy_lb = 2 * J * J - J + 4 * diff_lb

    lindstrom_max_j = math.floor(math.sqrt(M) + (M ** 0.25) + 1.0)
    exact_sidon_possible_by_diff_count = n_pos_diffs <= n_diff_bins

    return {
        "M": M,
        "J": J,
        "n_pos_diffs": n_pos_diffs,
        "n_diff_bins": n_diff_bins,
        "exact_sidon_possible_by_diff_count": exact_sidon_possible_by_diff_count,
        "lindstrom_sidon_upper_bound_J": lindstrom_max_j,
        "diff_4cyc_lower_bound": diff_lb,
        "sum_4cyc_lower_bound": sum_lb,
        "total_4cyc_lower_bound": total_lb,
        "additive_energy_lower_bound": energy_lb,
    }


def exact_random_uniform_expectations(M: int, J: int) -> dict[str, float]:
    """Exact closed-form expected collision counts for a uniform random J-subset of {1..M}.

    Derived by linearity of expectation over all 3-APs and 4-distinct additive quadruples in {1..M}:
      - Total 3-APs in {1..M}: T_3({1..M}) = floor(M/2) * floor((M-1)/2) = (M^2 - 2M + (M mod 2)) / 4?
        Check: for M=3: {1,2,3} -> 1. floor(3/2)*floor(2/2)=1*1=1.
        For M=4: {1,2,3},{2,3,4} -> 2. floor(4/2)*floor(3/2)=2*1=2.
        For M=5: {1,2,3},{2,3,4},{3,4,5},{1,3,5} -> 4. floor(5/2)*floor(4/2)=2*2=4.
      - Total unordered 4-distinct additive quadruples Q_4({1..M}):
        Counted exactly from sum-representation counts r^+_<(s) on {1..M}.
    """
    # Exact count of unordered strict pairs in {1..M} with sum s in {3..2M-1}
    # For each s, number of pairs (a < b) with a+b=s is r_strict(s) = min(s-1, 2M+1-s) // 2?
    # Compute directly in O(M) exact integer arithmetic (zero rounding error!).
    t3_full = 0
    q4_full = 0
    for s in range(2, 2 * M + 1):
        lo = max(1, s - M)
        hi = min(M, s - 1)
        # Number of strict pairs a < b with a + b = s:
        # a ranges from lo to (s - 1) // 2
        a_max = (s - 1) // 2
        n_strict = max(0, a_max - lo + 1)
        has_diag = 1 if (s % 2 == 0 and 1 <= s // 2 <= M) else 0
        # 3-APs with sum s: choose 1 strict pair and the diagonal pair (s/2, s/2)
        t3_full += n_strict * has_diag
        # 4-distinct quadruples with sum s: choose 2 strict pairs
        q4_full += n_strict * (n_strict - 1) // 2

    # Inclusion probabilities for a uniform J-subset without replacement:
    p3 = (J * (J - 1) * (J - 2)) / (M * (M - 1) * (M - 2)) if J >= 3 else 0.0
    p4 = (
        (J * (J - 1) * (J - 2) * (J - 3)) / (M * (M - 1) * (M - 2) * (M - 3))
        if J >= 4
        else 0.0
    )

    exp_t3 = t3_full * p3
    exp_q4 = q4_full * p4
    exp_sum = exp_q4 + exp_t3
    exp_diff = 2.0 * exp_q4 + exp_t3
    exp_tot = 3.0 * exp_q4 + 2.0 * exp_t3
    exp_e_add = 2.0 * J * J - J + 4.0 * exp_diff

    return {
        "T3_ambient": int(t3_full),
        "Q4_ambient": int(q4_full),
        "E_T3": exp_t3,
        "E_Q4_unordered": exp_q4,
        "E_sum_4cyc": exp_sum,
        "E_diff_4cyc": exp_diff,
        "E_total_4cyc": exp_tot,
        "E_additive_energy": exp_e_add,
    }
