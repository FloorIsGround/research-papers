#!/usr/bin/env python3
"""Tier-1 statistical reanalysis strictly from saved Stage 3 aggregate JSONs.

Uses Python 3 standard library only (zero external packages).
Inputs:
  - data/PROVENANCE.json
  - data/stage3_results.json
  - data/stage3_audit.json

Outputs:
  - results/audit_summary.json
  - paper/generated_metrics.tex
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"


# ===========================================================================
# Pure-stdlib exact statistical primitives
# ===========================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_sf_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via bisection on norm_cdf (1e-12 accuracy)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    lo, hi = -12.0, 12.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson (1927) binomial score confidence interval."""
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _binom_pmf(i: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if i == 0 else 0.0
    if p >= 1.0:
        return 1.0 if i == n else 0.0
    log_p = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
    log_p += i * math.log(p) + (n - i) * math.log(1.0 - p)
    return math.exp(log_p)


def binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(_binom_pmf(i, n, p) for i in range(0, k + 1)))


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(_binom_pmf(i, n, p) for i in range(k, n + 1)))


def exact_binom_two_sided_p(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial p-value (sum of probabilities <= P(X=k))."""
    pk = _binom_pmf(k, n, p0)
    tol = 1e-12 * pk
    total = 0.0
    for i in range(n + 1):
        pi = _binom_pmf(i, n, p0)
        if pi <= pk + tol:
            total += pi
    return min(1.0, total)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson (1934) two-sided confidence interval via bisection."""
    half_alpha = alpha / 2.0
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, k / n
        for _ in range(70):
            mid = 0.5 * (a + b)
            if binom_sf(k, n, mid) < half_alpha:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)
    if k == n:
        hi = 1.0
    else:
        a, b = k / n, 1.0
        for _ in range(70):
            mid = 0.5 * (a + b)
            if binom_cdf(k, n, mid) < half_alpha:
                b = mid
            else:
                a = mid
        hi = 0.5 * (a + b)
    return lo, hi


def cohens_h(p1: float, p0: float = 0.5) -> float:
    """Cohen's h effect size for proportions (Cohen, 1988)."""
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p0))


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm (1979) sequentially rejective step-down adjusted p-values."""
    m = len(p_values)
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def sidak_adjust(p: float, m: int) -> float:
    """Sidak (1967) familywise adjustment 1 - (1 - p)^m (underflow-safe for tiny p)."""
    if p >= 1.0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p < 1e-12:
        return min(1.0, m * p)
    return 1.0 - math.exp(m * math.log1p(-p))


def idealized_binomial_mde(n: int, alpha: float = 0.05, power: float = 0.80, p0: float = 0.5) -> float:
    """Idealized i.i.d. two-sided normal-approximation MDE |p - p0| at given alpha and power."""
    z_a = norm_ppf(1.0 - alpha / 2.0)
    z_b = norm_ppf(power)
    # Solve (p - p0) / sqrt(p(1-p)/n) + ... using exact normal power equation:
    # z_a * sqrt(p0(1-p0)/n) + z_b * sqrt(p(1-p)/n) = p - p0
    lo, hi = p0, 0.999999
    s0 = math.sqrt(p0 * (1.0 - p0) / n)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s1 = math.sqrt(mid * (1.0 - mid) / n)
        if mid - p0 < z_a * s0 + z_b * s1:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) - p0


def ols_slope_intercept(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    return slope, intercept


# ===========================================================================
# Main audit pipeline
# ===========================================================================

def verify_provenance() -> dict:
    prov = json.loads((DATA_DIR / "PROVENANCE.json").read_text())
    checks = []
    for entry in prov["copied_minimal_aggregate_inputs"]:
        p = ROOT / entry["local_path"]
        actual_sha = sha256_file(p)
        actual_bytes = p.stat().st_size
        ok = (actual_sha == entry["sha256"]) and (actual_bytes == entry["bytes"])
        if not ok:
            raise RuntimeError(f"Provenance mismatch for {entry['local_path']}")
        checks.append({
            "local_path": entry["local_path"],
            "sha256": actual_sha,
            "bytes": actual_bytes,
            "verified": True,
        })
    return {
        "source_git_head": prov["source_snapshot"]["git_head_commit"],
        "files_verified": checks,
    }


def analyze_probe1(res: dict, audit: dict) -> dict:
    p1 = res["probe1_bits_of_k"]
    out: dict = {"conditions": {}, "multiplicity": {}, "w10_per_bit_audit": {}}

    for cond_name in ["hard_prime_unseen", "positive_control_smooth", "null_untrained", "null_shuffled"]:
        cond_out = {}
        lsb_pvals = []
        widths_order = sorted(p1[cond_name].keys(), key=int)
        for w_str in widths_order:
            row = p1[cond_name][w_str]
            n = int(row["n_instances"])
            w = int(row["width"])
            acc = float(row["lsb_acc"])
            k = int(round(acc * n))
            recomp_z = (acc - 0.5) / math.sqrt(0.25 / n)
            z_diff = abs(recomp_z - float(row["lsb_z"]))
            w_lo, w_hi = wilson_ci(k, n)
            cp_lo, cp_hi = clopper_pearson_ci(k, n)
            p_exact = exact_binom_two_sided_p(k, n, 0.5)
            p_norm = norm_sf_two_sided(recomp_z)
            h_eff = cohens_h(acc, 0.5)
            max_z = float(row["max_abs_z_interior"])
            p_max_z_raw = norm_sf_two_sided(max_z)
            m_bits = w - 1
            lsb_pvals.append(p_exact)
            cond_out[w_str] = {
                "n_instances": n,
                "width": w,
                "lsb_k_reconstructed": k,
                "lsb_acc": acc,
                "lsb_bpb": float(row["lsb_bpb"]),
                "lsb_z_reported": float(row["lsb_z"]),
                "lsb_z_recomputed": round(recomp_z, 4),
                "lsb_z_abs_discrepancy": round(z_diff, 4),
                "lsb_wilson_95ci": [round(w_lo, 4), round(w_hi, 4)],
                "lsb_clopper_pearson_95ci": [round(cp_lo, 4), round(cp_hi, 4)],
                "lsb_exact_binom_p_vs_0_5": p_exact,
                "lsb_norm_p_vs_0_5": p_norm,
                "lsb_cohens_h_vs_0_5": round(h_eff, 4),
                "interior_acc": float(row["interior_acc"]),
                "interior_bpb": float(row["interior_bpb"]),
                "max_abs_z_interior": max_z,
                "n_interior_bits_tested": m_bits,
                "max_z_raw_norm_p_vs_0_5": p_max_z_raw,
                "max_z_bonferroni_within_width_p": min(1.0, m_bits * p_max_z_raw),
                "max_z_sidak_within_width_p": sidak_adjust(p_max_z_raw, m_bits),
            }
        holm_lsb = holm_bonferroni(lsb_pvals)
        for w_str, p_adj in zip(widths_order, holm_lsb):
            cond_out[w_str]["lsb_holm_p_across_widths"] = p_adj
        out["conditions"][cond_name] = cond_out

    # Multiplicity summary across the 48 interior bit-width tests (9+11+13+15=48)
    m_hard_interior = sum(int(w) - 1 for w in p1["hard_prime_unseen"].keys())
    m_all_three_models = 3 * m_hard_interior
    out["multiplicity"] = {
        "hard_prime_lsb_tests": len(p1["hard_prime_unseen"]),
        "hard_prime_interior_bit_tests": m_hard_interior,
        "three_model_interior_bit_tests": m_all_three_models,
        "w16_hard_max_z_bonferroni_48": min(1.0, m_hard_interior * norm_sf_two_sided(p1["hard_prime_unseen"]["16"]["max_abs_z_interior"])),
        "w16_hard_max_z_sidak_48": sidak_adjust(norm_sf_two_sided(p1["hard_prime_unseen"]["16"]["max_abs_z_interior"]), m_hard_interior),
        "w10_hard_max_z_note": "max|z|=4.49 at w=10 is bit 8 (w-2), where empirical majority baseline is 0.624 (true_p1=0.376), exceeding model acc 0.571 by 5.3 pp.",
    }

    # Memorization alarm (12-bit single curve p=3853, n=3739)
    mem = p1["memorization_alarm_12b"]
    mem_out = {"prime_p": mem["prime_p"], "order_n": mem["order_n"]}
    for split_key in ["seen_train_orbits", "unseen_disjoint_orbits"]:
        r = mem[split_key]
        n = int(r["n_instances"])
        acc = float(r["lsb_acc"])
        k = int(round(acc * n))
        w_lo, w_hi = wilson_ci(k, n)
        mem_out[split_key] = {
            "n_instances": n,
            "lsb_acc": acc,
            "lsb_wilson_95ci": [round(w_lo, 4), round(w_hi, 4)],
            "lsb_bpb": float(r["lsb_bpb"]),
            "lsb_z_reported": float(r["lsb_z"]),
            "lsb_z_recomputed": round((acc - 0.5) / math.sqrt(0.25 / n), 3),
            "interior_acc": float(r["interior_acc"]),
            "interior_bpb": float(r["interior_bpb"]),
            "max_abs_z_interior": float(r["max_abs_z_interior"]),
        }
    out["memorization_alarm_12b"] = mem_out

    # Audit of w=10 per-bit breakdown in stage3_audit.json
    n10 = 1000
    w10_rows = []
    pvals_vs_half = []
    for row in audit["w10_bit_audit"]:
        bit = int(row["bit"])
        acc = float(row["acc"])
        p1_true = float(row["true_p1"])
        maj = float(row["trivial_majority_baseline"])
        k_acc = int(round(acc * n10))
        z_half = (acc - 0.5) / math.sqrt(0.25 / n10)
        z_maj_desc = (acc - maj) / math.sqrt(maj * (1.0 - maj) / n10)
        w_lo, w_hi = wilson_ci(k_acc, n10)
        p_half = exact_binom_two_sided_p(k_acc, n10, 0.5)
        pvals_vs_half.append(p_half)
        w10_rows.append({
            "bit": bit,
            "acc": acc,
            "acc_wilson_95ci": [round(w_lo, 4), round(w_hi, 4)],
            "true_p1": p1_true,
            "trivial_majority_baseline": maj,
            "acc_minus_majority_pp": round((acc - maj) * 100.0, 2),
            "marginal_binary_entropy_bits": round(binary_entropy(p1_true), 5),
            "z_vs_50pct_reported": float(row["z_vs_50pct"]),
            "z_vs_50pct_recomputed": round(z_half, 3),
            "z_vs_majority_reported_descriptive_only": float(row["z_vs_trivial_range_bias"]),
            "z_vs_majority_recomputed_descriptive_only": round(z_maj_desc, 3),
            "exact_binom_p_vs_0_5": p_half,
        })
    holm_w10 = holm_bonferroni(pvals_vs_half)
    for row, p_adj in zip(w10_rows, holm_w10):
        row["holm_p_vs_0_5_across_10_bits"] = p_adj
    mean_interior_acc_w10 = sum(r["acc"] for r in w10_rows[:9]) / 9.0
    mean_interior_maj_w10 = sum(r["trivial_majority_baseline"] for r in w10_rows[:9]) / 9.0
    mean_interior_entropy_w10 = sum(r["marginal_binary_entropy_bits"] for r in w10_rows[:9]) / 9.0
    out["w10_per_bit_audit"] = {
        "rows": w10_rows,
        "recomputed_interior_acc_bits_0_8": round(mean_interior_acc_w10, 5),
        "reported_stage3_interior_acc_w10": float(p1["hard_prime_unseen"]["10"]["interior_acc"]),
        "interior_acc_matches_stage3_results": abs(mean_interior_acc_w10 - float(p1["hard_prime_unseen"]["10"]["interior_acc"])) < 1e-4,
        "mean_interior_majority_baseline_bits_0_8": round(mean_interior_maj_w10, 5),
        "mean_interior_marginal_entropy_bits_0_8": round(mean_interior_entropy_w10, 5),
        "statistical_caution": "z_vs_trivial_range_bias is descriptive arithmetic, not a valid paired hypothesis test, because both model and empirical majority accuracies are evaluated on the same labels with post-hoc majority class selection.",
    }
    return out


def analyze_probe2(res: dict) -> dict:
    p2 = res["probe2_middle_ladder"]
    out = {}
    unk_pvals = []
    kno_pvals = []
    widths = sorted(p2.keys(), key=int)
    for w_str in widths:
        out[w_str] = {}
        for mode in ["unknown_k_dlp_probe", "known_k_lsb_control"]:
            r = p2[w_str][mode]
            n = int(r["n"])
            acc = float(r["halving_duel_acc"])
            k = int(round(acc * n))
            z_rec = (acc - 0.5) / math.sqrt(0.25 / n)
            w_lo, w_hi = wilson_ci(k, n)
            cp_lo, cp_hi = clopper_pearson_ci(k, n)
            p_ex = exact_binom_two_sided_p(k, n, 0.5)
            h_eff = cohens_h(acc, 0.5)
            if mode == "unknown_k_dlp_probe":
                unk_pvals.append(p_ex)
            else:
                kno_pvals.append(p_ex)
            out[w_str][mode] = {
                "n": n,
                "k_wins_reconstructed": k,
                "halving_duel_acc": acc,
                "halving_duel_z_reported": float(r["halving_duel_z"]),
                "halving_duel_z_recomputed": round(z_rec, 3),
                "wilson_95ci": [round(w_lo, 4), round(w_hi, 4)],
                "clopper_pearson_95ci": [round(cp_lo, 4), round(cp_hi, 4)],
                "exact_binom_p_vs_0_5": p_ex,
                "cohens_h_vs_0_5": round(h_eff, 4),
                "mx_bit_acc": float(r["mx_bit_acc"]),
            }
        diff_pp = (out[w_str]["unknown_k_dlp_probe"]["halving_duel_acc"] - out[w_str]["known_k_lsb_control"]["halving_duel_acc"]) * 100.0
        out[w_str]["unknown_minus_known_pp_descriptive"] = round(diff_pp, 2)
    holm_unk = holm_bonferroni(unk_pvals)
    holm_kno = holm_bonferroni(kno_pvals)
    for w_str, pu, pk in zip(widths, holm_unk, holm_kno):
        out[w_str]["unknown_k_dlp_probe"]["holm_p_across_3_widths"] = pu
        out[w_str]["known_k_lsb_control"]["holm_p_across_3_widths"] = pk
    return out


def analyze_probe3(res: dict, audit: dict) -> dict:
    p3 = res["probe3_hidden_doubling_linearity"]
    p3a = audit["probe3_same_pG_audit"]
    out = {"per_width": {}}
    raw_excess = []
    delta_excess = []
    for w_str in sorted(p3.keys(), key=int):
        r = p3[w_str]
        a = p3a[w_str]
        raw_ex_recomp = float(a["raw_r2_true_doubling"]) - float(a["raw_r2_same_pG_random_point"])
        del_ex_recomp = float(a["delta_r2_true_doubling"]) - float(a["delta_r2_same_pG_random"])
        raw_excess.append(raw_ex_recomp)
        delta_excess.append(del_ex_recomp)
        out["per_width"][w_str] = {
            "original_unseen_doubling_r2": float(r["unseen_doubling_r2"]),
            "original_cross_curve_shuffled_r2": float(r["shuffled_control_r2"]),
            "original_r2_delta": float(r["r2_delta_over_shuffled"]),
            "original_unseen_cos": float(r["unseen_doubling_cos"]),
            "original_shuffled_cos": float(r["shuffled_control_cos"]),
            "original_top8_svd_max_corr_k_norm": float(r["top8_svd_max_corr_k_norm"]),
            "original_top8_svd_max_corr_lsb": float(r["top8_svd_max_corr_lsb"]),
            "audit_raw_r2_true_doubling": float(a["raw_r2_true_doubling"]),
            "audit_raw_r2_same_pG_random": float(a["raw_r2_same_pG_random_point"]),
            "audit_raw_excess_r2": round(raw_ex_recomp, 5),
            "audit_delta_r2_true_doubling": float(a["delta_r2_true_doubling"]),
            "audit_delta_r2_same_pG_random": float(a["delta_r2_same_pG_random"]),
            "audit_delta_excess_r2": round(del_ex_recomp, 5),
            "audit_delta_minus_theoretical_quarter": round(float(a["delta_r2_true_doubling"]) - 0.25, 5),
        }
    out["mean_audit_raw_excess_r2"] = round(sum(raw_excess) / len(raw_excess), 5)
    out["mean_audit_delta_excess_r2"] = round(sum(delta_excess) / len(delta_excess), 5)
    out["methodological_findings"] = [
        "Original stage3_results.json shuffled control permuted target rows across different (p, G) curves rather than within the same (p, G).",
        "stage3_audit_patch.py changed n_train (1500 -> 1200) and ridge lambda (10.0 -> 50.0), making it a new control experiment rather than an algebraic decomposition of original R^2.",
        "Extraction calls op_id=1 on (p, G, P) whereas training op_id=1 used (p, G, G), making Probe 3 an off-distribution representation probe.",
        "SVD projection X_te @ Vt[:8].T projects inputs onto right (output-space) singular vectors of M rather than left (input-space) singular vectors U.",
    ]
    return out


def analyze_probe4(res: dict) -> dict:
    p4 = res["probe4_walk_scaling"]
    widths = [10, 12, 14, 16]
    xs = [float(w) for w in widths]
    c_means = [float(p4["classical_rho_scaling"]["mean_work_by_w"][str(w)]) for w in widths]
    n_means = [float(p4["neural_guided_rho_scaling"]["mean_work_by_w"][str(w)]) for w in widths]
    c_alpha, c_int = ols_slope_intercept(xs, [math.log2(m) for m in c_means])
    n_alpha, n_int = ols_slope_intercept(xs, [math.log2(m) for m in n_means])

    # Right-censoring sensitivity at w=16: 47 solved, 1 unsolved at max_steps=8000
    w16_mean_47 = n_means[-1]
    w16_lower_bound_48 = (47.0 * w16_mean_47 + 8000.0) / 48.0
    n_means_cens_lb = n_means[:-1] + [w16_lower_bound_48]
    n_alpha_cens_lb, _ = ols_slope_intercept(xs, [math.log2(m) for m in n_means_cens_lb])

    per_w = {}
    for w in widths:
        pw = p4["per_width"][str(w)]
        nom_bday = math.sqrt(math.pi * (1 << (w - 1)) / 2.0)
        ratio = float(pw["neural_mean_steps"]) / float(pw["classical_mean_steps"])
        per_w[str(w)] = {
            "classical_solved": int(pw["classical_solved"]),
            "neural_solved": int(pw["neural_solved"]),
            "classical_mean_steps": float(pw["classical_mean_steps"]),
            "neural_mean_steps": float(pw["neural_mean_steps"]),
            "neural_to_classical_step_ratio": round(ratio, 2),
            "reported_theoretical_floyd_sqrt_pi_n_2": float(pw["theoretical_floyd_sqrt_pi_n_2"]),
            "recomputed_sqrt_pi_2wm1_over_2": round(nom_bday, 2),
            "classical_chi2_15df_descriptive": float(pw["classical_chi2_15df"]),
            "neural_chi2_15df_descriptive": float(pw["neural_chi2_15df"]),
        }

    return {
        "classical_alpha_reported": float(p4["classical_rho_scaling"]["alpha"]),
        "classical_alpha_recomputed_from_means": round(c_alpha, 4),
        "classical_intercept_recomputed": round(c_int, 4),
        "classical_ci95_reported": [p4["classical_rho_scaling"]["ci95_low"], p4["classical_rho_scaling"]["ci95_high"]],
        "neural_alpha_reported": float(p4["neural_guided_rho_scaling"]["alpha"]),
        "neural_alpha_recomputed_from_means": round(n_alpha, 4),
        "neural_intercept_recomputed": round(n_int, 4),
        "neural_ci95_reported": [p4["neural_guided_rho_scaling"]["ci95_low"], p4["neural_guided_rho_scaling"]["ci95_high"]],
        "w16_right_censoring_lower_bound_mean_steps": round(w16_lower_bound_48, 2),
        "w16_right_censoring_lower_bound_alpha": round(n_alpha_cens_lb, 4),
        "per_width": per_w,
        "methodological_findings": [
            "Probe 4 never invokes model inference or diffusion; neural_part uses a static 4-row weight slice w_adapt[:4,:] @ w_cond summed position-invariantly over bits (a pure function of popcount(p), popcount(x), popcount(y) plus fixed endpoint terms).",
            "Each counted loop iteration performs 3 elliptic-curve additions (1 tortoise + 2 hare); theoretical_floyd_sqrt_pi_n_2 evaluates sqrt(pi * 2^(w-1) / 2) at the lower width endpoint rather than realized curve orders or Floyd meeting-time constants.",
            "chi2_15df values are descriptive discrepancy totals on dependent within-walk, success-conditioned counts, not calibrated multinomial chi-square tests.",
            "At w=16, 1/48 neural trial failed to collide within max_steps=8000 and was dropped rather than treated as right-censored.",
        ],
    }


def analyze_probe5(res: dict) -> dict:
    p5 = res["probe5_prior_search_scaling"]
    widths = [10, 12, 14]
    xs = [float(w) for w in widths]
    out = {}
    for regime in ["hard_prime_unseen", "positive_control_smooth"]:
        r = p5[regime]
        model_means = [float(r["mean_work_by_w"][str(w)]) for w in widths]
        rand_means = [float(r["per_width"][str(w)]["expected_random_rank"]) for w in widths]
        m_alpha, m_int = ols_slope_intercept(xs, [math.log2(v) for v in model_means])
        r_alpha, r_int = ols_slope_intercept(xs, [math.log2(v) for v in rand_means])
        per_w = {}
        for w in widths:
            pw = r["per_width"][str(w)]
            mr = float(pw["mean_rank"])
            er = float(pw["expected_random_rank"])
            per_w[str(w)] = {
                "mean_rank": mr,
                "expected_random_rank": er,
                "ratio_model_to_random": round(mr / er, 4),
                "relative_reduction_pct": round((1.0 - mr / er) * 100.0, 2),
                "mean_normalized_rank_reported": float(pw["mean_normalized_rank"]),
                "implied_mean_order_2x_exp_rand": round(2.0 * er, 2),
                "n": int(pw["n"]),
            }
        out[regime] = {
            "model_alpha_reported": float(r["alpha"]),
            "model_alpha_recomputed_from_means": round(m_alpha, 4),
            "model_intercept_recomputed": round(m_int, 4),
            "model_ci95_reported": [r["ci95_low"], r["ci95_high"]],
            "exact_random_baseline_alpha_from_saved_means": round(r_alpha, 4),
            "exact_random_baseline_intercept": round(r_int, 4),
            "excess_alpha_model_minus_random": round(m_alpha - r_alpha, 4),
            "per_width": per_w,
        }
    return out


def compute_power_table() -> dict:
    return {
        "caveat": "Idealized i.i.d. Bernoulli single-bit normal-approximation MDEs against p0=0.50; ignores curve-level clustering, unknown baseline variance, and model-selection dependence.",
        "n1000_single_test_alpha005_power80_pp": round(idealized_binomial_mde(1000, 0.05, 0.80) * 100.0, 2),
        "n1000_single_test_alpha005_power90_pp": round(idealized_binomial_mde(1000, 0.05, 0.90) * 100.0, 2),
        "n1000_bonf4_alpha005_power80_pp": round(idealized_binomial_mde(1000, 0.05 / 4.0, 0.80) * 100.0, 2),
        "n1000_bonf48_alpha005_power80_pp": round(idealized_binomial_mde(1000, 0.05 / 48.0, 0.80) * 100.0, 2),
        "n512_single_test_alpha005_power80_pp": round(idealized_binomial_mde(512, 0.05, 0.80) * 100.0, 2),
        "n512_bonf3_alpha005_power80_pp": round(idealized_binomial_mde(512, 0.05 / 3.0, 0.80) * 100.0, 2),
    }


def write_latex_macros(summary: dict) -> None:
    p1h = summary["probe1"]["conditions"]["hard_prime_unseen"]
    p1s = summary["probe1"]["conditions"]["positive_control_smooth"]
    p1n = summary["probe1"]["conditions"]["null_shuffled"]
    p2 = summary["probe2"]
    p4 = summary["probe4"]
    p5 = summary["probe5"]
    pw = summary["power_mde"]

    lines = [
        "% Auto-generated by scripts/audit_stage3_aggregates.py -- do not hand-edit.",
        f"\\newcommand{{\\MdeNThousandSingle}}{{{pw['n1000_single_test_alpha005_power80_pp']:.2f}}}",
        f"\\newcommand{{\\MdeNThousandBonfFour}}{{{pw['n1000_bonf4_alpha005_power80_pp']:.2f}}}",
        f"\\newcommand{{\\MdeNThousandBonfFortyEight}}{{{pw['n1000_bonf48_alpha005_power80_pp']:.2f}}}",
        f"\\newcommand{{\\MdeNFiveTwelveSingle}}{{{pw['n512_single_test_alpha005_power80_pp']:.2f}}}",
        f"\\newcommand{{\\HardLsbWTenAcc}}{{{p1h['10']['lsb_acc']*100:.1f}}}",
        f"\\newcommand{{\\HardLsbWTwelveAcc}}{{{p1h['12']['lsb_acc']*100:.1f}}}",
        f"\\newcommand{{\\HardLsbWFourteenAcc}}{{{p1h['14']['lsb_acc']*100:.1f}}}",
        f"\\newcommand{{\\HardLsbWSixteenAcc}}{{{p1h['16']['lsb_acc']*100:.1f}}}",
        f"\\newcommand{{\\SmoothLsbWTenAcc}}{{{p1s['10']['lsb_acc']*100:.1f}}}",
        f"\\newcommand{{\\SmoothLsbWTwelveAcc}}{{{p1s['12']['lsb_acc']*100:.1f}}}",
        f"\\newcommand{{\\SmoothLsbWFourteenAcc}}{{{p1s['14']['lsb_acc']*100:.1f}}}",
        f"\\newcommand{{\\ShufMaxZWTen}}{{{p1n['10']['max_abs_z_interior']:.3f}}}",
        f"\\newcommand{{\\ShufMaxZWTwelve}}{{{p1n['12']['max_abs_z_interior']:.3f}}}",
        f"\\newcommand{{\\ShufMaxZWFourteen}}{{{p1n['14']['max_abs_z_interior']:.3f}}}",
        f"\\newcommand{{\\ShufMaxZWSixteen}}{{{p1n['16']['max_abs_z_interior']:.3f}}}",
        f"\\newcommand{{\\ProbeFourClassicalAlpha}}{{{p4['classical_alpha_reported']:.4f}}}",
        f"\\newcommand{{\\ProbeFourNeuralAlpha}}{{{p4['neural_alpha_reported']:.4f}}}",
        f"\\newcommand{{\\ProbeFourNeuralCensLbAlpha}}{{{p4['w16_right_censoring_lower_bound_alpha']:.4f}}}",
        f"\\newcommand{{\\ProbeFiveHardModelAlpha}}{{{p5['hard_prime_unseen']['model_alpha_reported']:.4f}}}",
        f"\\newcommand{{\\ProbeFiveHardRandAlpha}}{{{p5['hard_prime_unseen']['exact_random_baseline_alpha_from_saved_means']:.4f}}}",
        f"\\newcommand{{\\ProbeFiveSmoothModelAlpha}}{{{p5['positive_control_smooth']['model_alpha_reported']:.4f}}}",
        f"\\newcommand{{\\ProbeFiveSmoothRandAlpha}}{{{p5['positive_control_smooth']['exact_random_baseline_alpha_from_saved_means']:.4f}}}",
        f"\\newcommand{{\\ProbeTwoKnownWTen}}{{{p2['10']['known_k_lsb_control']['halving_duel_acc']*100:.2f}}}",
        f"\\newcommand{{\\ProbeTwoKnownWTwelve}}{{{p2['12']['known_k_lsb_control']['halving_duel_acc']*100:.2f}}}",
        f"\\newcommand{{\\ProbeTwoKnownWFourteen}}{{{p2['14']['known_k_lsb_control']['halving_duel_acc']*100:.2f}}}",
    ]
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "generated_metrics.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    prov_check = verify_provenance()
    res = json.loads((DATA_DIR / "stage3_results.json").read_text())
    audit = json.loads((DATA_DIR / "stage3_audit.json").read_text())

    summary = {
        "provenance": prov_check,
        "train_info": res["train_info"],
        "probe1": analyze_probe1(res, audit),
        "probe2": analyze_probe2(res),
        "probe3": analyze_probe3(res, audit),
        "probe4": analyze_probe4(res),
        "probe5": analyze_probe5(res),
        "power_mde": compute_power_table(),
        "unreproducible_from_saved_aggregates": [
            "Per-curve clustered standard errors and between-curve generalization intervals (missing curve IDs per instance)",
            "Paired McNemar or paired cross-entropy tests between models or against per-curve majority baselines (missing per-instance predictions)",
            "Per-bit accuracies and empirical marginals for widths 12, 14, 16 and for null_shuffled, null_untrained, positive_control_smooth, memorization_alarm_12b",
            "Probe 2 exact tie rates and MSB-excluded interior M_x bit accuracies (missing per-instance duel scores and per-bit M_x accuracy)",
            "Probe 3 uncertainty intervals on raw and anchor-differenced excess R^2 (missing per-point residuals)",
            "Probe 4 bootstrap CIs, exact right-censoring survival curves, and 16-bucket visitation histograms (missing per-trial step counts and bucket counts)",
            "Probe 5 bootstrap CIs, tie rates, and paired Wilcoxon/sign tests vs exact-curve random ranks (missing per-trial ranks and subgroup orders d_i)",
            "Independent re-evaluation of Null_ShuffledK, untrained_model, pos_model, and mem_model weights (only joint_ladder.pt was saved)",
        ],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "audit_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    write_latex_macros(summary)
    print(f"Verified provenance and wrote {out_path} and paper/generated_metrics.tex")


if __name__ == "__main__":
    main()
