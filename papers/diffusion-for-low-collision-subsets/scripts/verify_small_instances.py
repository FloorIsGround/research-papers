"""Exhaustive small-instance verification of collision identities, Sidon vs tight regimes,
cyclic-vs-aperiodic gap, and FFT channel equivalence.

Saves results to `data/small_instance_verification.json`.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from low_collision_subsets.diffusion_model import (  # noqa: E402
    compute_fft_collision_pressures,
    direct_triple_correlation_pressure,
)
from low_collision_subsets.objectives import (  # noqa: E402
    brute_force_collision_counts,
    cyclic_collision_counts,
    exact_random_uniform_expectations,
    pigeonhole_lower_bounds,
    subset_energy,
)


def main() -> None:
    print("=== Small-Instance Exact Combinatorial & FFT Verification ===", flush=True)
    instances = [(6, 3), (8, 4), (10, 4), (10, 5), (12, 4), (12, 5)]
    instance_reports = []

    for M, J in instances:
        bounds = pigeonhole_lower_bounds(M, J)
        exp = exact_random_uniform_expectations(M, J)

        n_total = 0
        n_sidon = 0
        n_cyclic_strictly_larger = 0
        max_cyclic_energy_gap = 0
        min_tot_4cyc = 10**9
        min_tot_witness: list[int] = []
        min_energy = float("inf")
        min_energy_witness: list[int] = []
        max_tot_4cyc = -1
        sum_tot = 0
        sum_diff = 0
        sum_sum = 0

        for comb in combinations(range(1, M + 1), J):
            arr = np.array(comb, dtype=np.int64)
            sc = subset_energy(arr, M, validate=False)
            bf = brute_force_collision_counts(arr, M)
            cyc = cyclic_collision_counts(arr, M)

            # Assert all exact identities
            assert sc["sum_4cyc"] == bf["sum_4cyc"] == bf["q4_unordered"] + bf["t3_ap"]
            assert sc["diff_4cyc"] == bf["diff_4cyc"] == 2 * bf["q4_unordered"] + bf["t3_ap"]
            assert sc["total_4cyc"] == bf["total_4cyc"] == 3 * bf["q4_unordered"] + 2 * bf["t3_ap"]
            assert sc["additive_energy"] == bf["additive_energy"] == 2 * J * J - J + 4 * sc["diff_4cyc"]
            assert cyc["cyclic_additive_energy"] >= sc["additive_energy"]
            assert cyc["cyclic_sum_4cyc"] >= sc["sum_4cyc"]

            n_total += 1
            if bf["is_exact_sidon"]:
                n_sidon += 1
            gap = cyc["cyclic_additive_energy"] - sc["additive_energy"]
            if gap > 0:
                n_cyclic_strictly_larger += 1
                if gap > max_cyclic_energy_gap:
                    max_cyclic_energy_gap = gap

            if sc["total_4cyc"] < min_tot_4cyc:
                min_tot_4cyc = sc["total_4cyc"]
                min_tot_witness = list(comb)
            if sc["total_4cyc"] > max_tot_4cyc:
                max_tot_4cyc = sc["total_4cyc"]
            if sc["energy"] < min_energy:
                min_energy = sc["energy"]
                min_energy_witness = list(comb)

            sum_tot += sc["total_4cyc"]
            sum_diff += sc["diff_4cyc"]
            sum_sum += sc["sum_4cyc"]

        assert abs(sum_tot / n_total - exp["E_total_4cyc"]) < 1e-9
        rep = {
            "M": M,
            "J": J,
            "num_subsets_checked": n_total,
            "exact_identities_passed": True,
            "exact_sidon_count": n_sidon,
            "exact_sidon_exists": n_sidon > 0,
            "pigeonhole_bounds": bounds,
            "global_min_total_4cyc": min_tot_4cyc,
            "global_min_total_4cyc_witness": min_tot_witness,
            "global_min_energy": round(min_energy, 4),
            "global_min_energy_witness": min_energy_witness,
            "global_max_total_4cyc": max_tot_4cyc,
            "exact_uniform_mean_total_4cyc": round(sum_tot / n_total, 6),
            "exact_uniform_mean_sum_4cyc": round(sum_sum / n_total, 6),
            "exact_uniform_mean_diff_4cyc": round(sum_diff / n_total, 6),
            "cyclic_strictly_larger_energy_count": n_cyclic_strictly_larger,
            "cyclic_strictly_larger_energy_frac": round(n_cyclic_strictly_larger / n_total, 4),
            "max_cyclic_additive_energy_gap": max_cyclic_energy_gap,
        }
        instance_reports.append(rep)
        print(
            f"  (M={M:2d}, J={J}): checked {n_total:3d} subsets | Sidon={n_sidon:2d} | "
            f"min_4cyc={min_tot_4cyc} (LB={bounds['total_4cyc_lower_bound']}) | "
            f"mean_4cyc={sum_tot/n_total:.3f} | cyc>aper={n_cyclic_strictly_larger}/{n_total}",
            flush=True,
        )

    # Explicit witnesses (including {1,2,3}, {1,2,4}, {1,2,5,6})
    witnesses = {}
    for name, arr_list, M_w in [
        ("ap3_1_2_3", [1, 2, 3], 6),
        ("sidon_1_2_4", [1, 2, 4], 6),
        ("quad_no_ap3_1_2_5_6", [1, 2, 5, 6], 8),
        ("cyclic_wrap_example_1_2_5_6_mod8", [1, 2, 5, 6], 8),
    ]:
        arr = np.array(arr_list, dtype=np.int64)
        witnesses[name] = {
            "subset": arr_list,
            "M": M_w,
            "aperiodic": subset_energy(arr, M_w),
            "brute_force": brute_force_collision_counts(arr, M_w),
            "cyclic": cyclic_collision_counts(arr, M_w),
        }

    # FFT channel equivalence & exactness vs O(M^3) direct sum
    rng = np.random.default_rng(2026)
    fft_checks = []
    for M_f in (16, 32, 64, 128):
        max_ch_diff = 0.0
        max_exact_err = 0.0
        n_trials = 10
        for trial in range(n_trials):
            if trial % 2 == 0:
                x = np.zeros(M_f, dtype=np.float32)
                k = max(3, M_f // 6)
                idx = rng.choice(M_f, size=k, replace=False)
                if trial == 0:
                    idx[0] = 0
                    idx[-1] = M_f - 1
                x[idx] = 1.0
            else:
                x = rng.uniform(0.0, 1.0, size=M_f).astype(np.float32)
            sp, dp = compute_fft_collision_pressures(torch.from_numpy(x).unsqueeze(0))
            sp_np = sp[0].numpy()
            dp_np = dp[0].numpy()
            p_ex = direct_triple_correlation_pressure(x)
            max_ch_diff = max(max_ch_diff, float(np.max(np.abs(sp_np - dp_np))))
            max_exact_err = max(max_exact_err, float(np.max(np.abs(sp_np * 20.0 - p_ex))))
        fft_checks.append(
            {
                "M": M_f,
                "n_trials": n_trials,
                "max_abs_sum_p_minus_diff_p": max_ch_diff,
                "max_abs_20sum_p_minus_exact_triple_sum": max_exact_err,
            }
        )
        print(
            f"  FFT check M={M_f:3d}: max|sum_p - diff_p| = {max_ch_diff:.2e}, "
            f"max|20*sum_p - P_exact| = {max_exact_err:.2e}",
            flush=True,
        )

    # M=512, J=48 exact theoretical bounds & uniform expectations
    target_bounds = pigeonhole_lower_bounds(512, 48)
    target_exp = exact_random_uniform_expectations(512, 48)
    print(
        f"  Target (M=512, J=48): Lindstrom Sidon max J={target_bounds['lindstrom_sidon_upper_bound_J']} | "
        f"diff_LB={target_bounds['diff_4cyc_lower_bound']} | total_LB={target_bounds['total_4cyc_lower_bound']} | "
        f"E_unif[total_4cyc]={target_exp['E_total_4cyc']:.2f}",
        flush=True,
    )

    out = {
        "small_instances": instance_reports,
        "explicit_witnesses": witnesses,
        "fft_pressure_equivalence_checks": fft_checks,
        "target_512_48_bounds": target_bounds,
        "target_512_48_uniform_expectations": target_exp,
    }
    out_path = ROOT / "data" / "small_instance_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
