#!/usr/bin/env python3
"""Deterministic, pure-stdlib statistical audit of bounded-interval benchmark records.

Reads only `data/synthetic_interval_benchmarks.json` and emits:
  - outputs/summary_metrics.json
  - outputs/metrics_macros.tex
  - outputs/per_width_table.tex
  - outputs/pooled_inference_table.tex
  - outputs/audit_diagnostics_table.tex
  - outputs/plot_data_trials.dat
  - outputs/plot_data_means.dat
  - outputs/plot_data_boot.dat

No external Python dependencies are required (Python >= 3.10 standard library only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import statistics
from typing import Dict, List, Sequence, Tuple

WIDTHS = ["52b", "56b", "60b", "64b"]
MODES = ["gpr_uniform_negation", "parity_locked_hollow_shell"]
DEFAULT_SEED = 20261203
DEFAULT_BOOT_REPS = 100_000
DEFAULT_PERM_REPS = 100_000


# ===========================================================================
# Pure-stdlib special functions (normal CDF/quantile, Student-t, chi-square, Fisher)
# ===========================================================================

def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the standard normal quantile (accurate < 1.2e-9)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta function I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    x = df / (df + t_stat * t_stat)
    return betainc_reg(0.5 * df, 0.5, x)


def student_t_ppf(p: float, df: float) -> float:
    """Two-sided quantile helper via bisection on exact Student-t CDF."""
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    target_two_sided = 2.0 * (1.0 - p)
    lo, hi = 0.0, 1.0
    while student_t_two_sided_p(hi, df) > target_two_sided:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > target_two_sided:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chi2_sf_df3(x: float) -> float:
    """Exact survival function P(Chi^2_3 >= x) = erfc(sqrt(x/2)) + sqrt(2x/pi) exp(-x/2)."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0)) + math.sqrt(2.0 * x / math.pi) * math.exp(-0.5 * x)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test for 2x2 table [[a, b], [c, d]]."""
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2

    def hyper_prob(k: int) -> float:
        return math.comb(row1, k) * math.comb(row2, col1 - k) / math.comb(total, col1)

    p_obs = hyper_prob(a)
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    return sum(p for k in range(lo, hi + 1) if (p := hyper_prob(k)) <= p_obs + 1e-15)


# ===========================================================================
# Basic statistics helpers
# ===========================================================================

def percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation empirical quantile (Hyndman & Fan Type 7)."""
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def sample_skewness(vals: Sequence[float]) -> float:
    """Adjusted Fisher-Pearson standardized moment coefficient G_1."""
    n = len(vals)
    if n < 3:
        return float("nan")
    m = statistics.mean(vals)
    s = statistics.stdev(vals)
    if s == 0.0:
        return 0.0
    m3 = sum(((x - m) / s) ** 3 for x in vals)
    return (n / ((n - 1) * (n - 2))) * m3


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sx, sy = statistics.stdev(xs), statistics.stdev(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)
    return cov / (sx * sy)


def _average_ranks(vals: Sequence[float]) -> List[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    return pearson_r(_average_ranks(xs), _average_ranks(ys))


def mann_whitney_prob_superiority(g_vals: Sequence[float], p_vals: Sequence[float]) -> float:
    """P(PLHS < GPR) + 0.5 P(PLHS == GPR) = U / (n_G * n_P)."""
    wins = 0.0
    for p in p_vals:
        for g in g_vals:
            if p < g:
                wins += 1.0
            elif p == g:
                wins += 0.5
    return wins / (len(g_vals) * len(p_vals))


def welch_satterthwaite_df(vars_and_ns: Sequence[Tuple[float, int]], weights: Sequence[float]) -> float:
    """Satterthwaite effective degrees of freedom for linear combination sum a_k^2 s_k^2 / n_k."""
    num = sum((a * a) * (v / n) for (v, n), a in zip(vars_and_ns, weights)) ** 2
    den = sum(((a * a) * (v / n)) ** 2 / (n - 1) for (v, n), a in zip(vars_and_ns, weights))
    return num / den


def stratified_bca_ci(
    obs_stat: float,
    boot_vals: Sequence[float],
    jack_vals: Sequence[float],
    alpha: float = 0.05,
) -> Tuple[float, float, float, float]:
    """Stratified BCa interval from bootstrap draws and leave-one-out jackknife values."""
    b = len(boot_vals)
    prop_less = sum(1 for v in boot_vals if v < obs_stat) / b
    # Guard extremes
    prop_less = min(max(prop_less, 1.0 / (2.0 * b)), 1.0 - 1.0 / (2.0 * b))
    z0 = norm_ppf(prop_less)
    j_mean = statistics.mean(jack_vals)
    diffs = [j_mean - jv for jv in jack_vals]
    num = sum(d ** 3 for d in diffs)
    den = 6.0 * (sum(d ** 2 for d in diffs) ** 1.5)
    acc = num / den if den > 0.0 else 0.0

    def adj_q(z_alpha: float) -> float:
        denom = 1.0 - acc * (z0 + z_alpha)
        if denom == 0.0:
            return 0.5
        return norm_cdf(z0 + (z0 + z_alpha) / denom)

    q_lo = min(max(adj_q(norm_ppf(alpha / 2.0)), 0.0), 1.0)
    q_hi = min(max(adj_q(norm_ppf(1.0 - alpha / 2.0)), 0.0), 1.0)
    s_boot = sorted(boot_vals)
    return percentile_linear(s_boot, q_lo), percentile_linear(s_boot, q_hi), z0, acc


# ===========================================================================
# Main analysis pipeline
# ===========================================================================

def run_analysis(data_path: pathlib.Path, out_dir: pathlib.Path, seed: int, boot_reps: int, perm_reps: int) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_bytes = data_path.read_bytes()
    data_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes.decode("utf-8"))
    sib = doc["synthetic_interval_benchmarks"]

    per_width: Dict[str, Dict] = {}
    all_g: List[float] = []
    all_p: List[float] = []
    all_g_rep: List[float] = []
    all_p_rep: List[float] = []
    all_dp_ratios: List[float] = []
    max_round_diff = 0.0
    max_gpu_rate_diff = 0.0
    max_e2e_rate_diff = 0.0
    total_exact_true = 0
    total_runs = 0
    rounding_notes: List[Dict] = []

    for w in WIDTHS:
        b = int(w[:-1])
        sqrt_w = 2 ** (b // 2)
        w_entry: Dict = {"W_bits": b, "sqrt_W": sqrt_w, "modes": {}}
        for m in MODES:
            blk = sib[w][m]
            trials = blk["trials"]
            n = len(trials)
            assert n == blk["n_keys"], f"n_keys mismatch for {w} {m}"
            c_exact = [t["total_ops"] / sqrt_w for t in trials]
            c_rep = [t["c_ops_over_sqrtW"] for t in trials]
            dp_bits = blk["dp_bits"]
            dp_scale = 2 ** dp_bits
            dp_ratios = [t["total_ops"] / (t["dps_processed"] * dp_scale) for t in trials]
            all_dp_ratios.extend(dp_ratios)

            for t, ce, cr in zip(trials, c_exact, c_rep):
                max_round_diff = max(max_round_diff, abs(ce - cr))
                gpu_calc = t["total_ops"] / (t["gpu_kernel_s"] * 1e9)
                e2e_calc = t["total_ops"] / (t["solve_wall_s"] * 1e9)
                max_gpu_rate_diff = max(max_gpu_rate_diff, abs(t["effective_gpu_Gadd_s"] - gpu_calc))
                max_e2e_rate_diff = max(max_e2e_rate_diff, abs(t["end_to_end_Gadd_s"] - e2e_calc))
                total_runs += 1
                if t["exact_recovered"] is True:
                    total_exact_true += 1

            mean_ex = statistics.mean(c_exact)
            med_ex = statistics.median(c_exact)
            med_rep = statistics.median(c_rep)
            sd_ex = statistics.stdev(c_exact)
            se_ex = sd_ex / math.sqrt(n)
            s_ex = sorted(c_exact)
            q25 = percentile_linear(s_ex, 0.25)
            q75 = percentile_linear(s_ex, 0.75)
            tw_cnt = sum(1 for t in trials if t["solve_type"] == "TW")
            ww_cnt = sum(1 for t in trials if t["solve_type"] == "WW-opp")
            assert ww_cnt == blk["ww_opp_solves"]

            # Check recorded block summary rounding discrepancy
            if round(med_ex, 4) != blk["median_c"]:
                rounding_notes.append({
                    "width": w,
                    "mode": m,
                    "metric": "median_c",
                    "recorded_block": blk["median_c"],
                    "recomputed_exact": med_ex,
                    "recomputed_exact_4dp": round(med_ex, 4),
                    "recomputed_from_4dp_trials_round_half_even": round(med_rep, 4),
                })

            kernel_shares = [t["gpu_kernel_s"] / t["solve_wall_s"] for t in trials]
            w_entry["modes"][m] = {
                "n": n,
                "dp_bits": dp_bits,
                "dp_lag_sqrtW": blk["dp_lag_sqrtW"],
                "recorded_mean_c": blk["mean_c"],
                "recorded_median_c": blk["median_c"],
                "mean_exact": mean_ex,
                "mean_rep": statistics.mean(c_rep),
                "sd_exact": sd_ex,
                "var_exact": sd_ex * sd_ex,
                "se_exact": se_ex,
                "cv": sd_ex / mean_ex,
                "skewness": sample_skewness(c_exact),
                "median_exact": med_ex,
                "q25": q25,
                "q75": q75,
                "iqr": q75 - q25,
                "min_exact": min(c_exact),
                "max_exact": max(c_exact),
                "tw_solves": tw_cnt,
                "ww_opp_solves": ww_cnt,
                "mean_init_s": statistics.mean(t["init_s"] for t in trials),
                "mean_gpu_kernel_s": statistics.mean(t["gpu_kernel_s"] for t in trials),
                "mean_solve_wall_s": statistics.mean(t["solve_wall_s"] for t in trials),
                "mean_kernel_wall_share": statistics.mean(kernel_shares),
                "dp_ratio_min": min(dp_ratios),
                "dp_ratio_max": max(dp_ratios),
                "c_exact": c_exact,
                "c_rep": c_rep,
                "solve_types": [t["solve_type"] for t in trials],
            }

        g_vals = w_entry["modes"][MODES[0]]["c_exact"]
        p_vals = w_entry["modes"][MODES[1]]["c_exact"]
        n = len(g_vals)
        mg, mp = statistics.mean(g_vals), statistics.mean(p_vals)
        vg, vp = statistics.variance(g_vals), statistics.variance(p_vals)
        diff = mg - mp
        se_unpaired = math.sqrt(vg / n + vp / n)
        df_welch = welch_satterthwaite_df([(vg, n), (vp, n)], [1.0, 1.0])
        t_welch = diff / se_unpaired
        p_welch = student_t_two_sided_p(t_welch, df_welch)
        t_crit = student_t_ppf(0.975, df_welch)
        ci_welch = [diff - t_crit * se_unpaired, diff + t_crit * se_unpaired]

        # Index-aligned diagnostic (explicitly unverified)
        idx_diffs = [g - p for g, p in zip(g_vals, p_vals)]
        se_idx_paired = statistics.stdev(idx_diffs) / math.sqrt(n)
        t_idx_paired = statistics.mean(idx_diffs) / se_idx_paired
        p_idx_paired = student_t_two_sided_p(t_idx_paired, n - 1)
        r_idx = pearson_r(g_vals, p_vals)
        rho_idx = spearman_rho(g_vals, p_vals)

        # Log-scale contrast (geometric mean ratio)
        lg = [math.log(x) for x in g_vals]
        lp = [math.log(x) for x in p_vals]
        log_diff = statistics.mean(lp) - statistics.mean(lg)
        gm_ratio = math.exp(log_diff)

        w_entry["contrast"] = {
            "diff_gpr_minus_plhs": diff,
            "ratio_plhs_over_gpr": mp / mg,
            "pct_reduction": 100.0 * (1.0 - mp / mg),
            "se_unpaired": se_unpaired,
            "var_unpaired": se_unpaired ** 2,
            "welch_df": df_welch,
            "welch_t": t_welch,
            "welch_p_two_sided": p_welch,
            "welch_ci95": ci_welch,
            "gm_ratio_plhs_over_gpr": gm_ratio,
            "prob_plhs_lt_gpr": mann_whitney_prob_superiority(g_vals, p_vals),
            "unverified_index_pearson_r": r_idx,
            "unverified_index_spearman_rho": rho_idx,
            "unverified_index_paired_se": se_idx_paired,
            "unverified_index_paired_t": t_idx_paired,
            "unverified_index_paired_p": p_idx_paired,
        }
        per_width[w] = w_entry
        all_g.extend(g_vals)
        all_p.extend(p_vals)
        all_g_rep.extend(w_entry["modes"][MODES[0]]["c_rep"])
        all_p_rep.extend(w_entry["modes"][MODES[1]]["c_rep"])

    n_total = len(all_g)
    assert n_total == 34

    # Fixed weight vectors
    w_pool = [per_width[w]["modes"][MODES[0]]["n"] / n_total for w in WIDTHS]
    w_eq = [0.25 for _ in WIDTHS]

    def fixed_weight_summary(weights: Sequence[float]) -> Dict:
        mg = sum(a * per_width[w]["modes"][MODES[0]]["mean_exact"] for a, w in zip(weights, WIDTHS))
        mp = sum(a * per_width[w]["modes"][MODES[1]]["mean_exact"] for a, w in zip(weights, WIDTHS))
        diff = mg - mp
        var_g = sum(
            (a * a) * per_width[w]["modes"][MODES[0]]["var_exact"] / per_width[w]["modes"][MODES[0]]["n"]
            for a, w in zip(weights, WIDTHS)
        )
        var_p = sum(
            (a * a) * per_width[w]["modes"][MODES[1]]["var_exact"] / per_width[w]["modes"][MODES[1]]["n"]
            for a, w in zip(weights, WIDTHS)
        )
        se_g = math.sqrt(var_g)
        se_p = math.sqrt(var_p)
        se_diff = math.sqrt(var_g + var_p)
        vars_ns = []
        ws_rep = []
        for a, w in zip(weights, WIDTHS):
            vars_ns.append((per_width[w]["modes"][MODES[0]]["var_exact"], per_width[w]["modes"][MODES[0]]["n"]))
            ws_rep.append(a)
            vars_ns.append((per_width[w]["modes"][MODES[1]]["var_exact"], per_width[w]["modes"][MODES[1]]["n"]))
            ws_rep.append(a)
        df_sw = welch_satterthwaite_df(vars_ns, ws_rep)
        t_sw = diff / se_diff
        p_sw = student_t_two_sided_p(t_sw, df_sw)
        t_crit = student_t_ppf(0.975, df_sw)
        z_stat = diff / se_diff
        p_z = 2.0 * (1.0 - norm_cdf(abs(z_stat)))

        # Unverified index-paired stratified variance
        var_pair = sum(
            (a * a) * (per_width[w]["contrast"]["unverified_index_paired_se"] ** 2)
            for a, w in zip(weights, WIDTHS)
        )
        se_pair = math.sqrt(var_pair)
        pair_vars_ns = [
            (per_width[w]["contrast"]["unverified_index_paired_se"] ** 2 * per_width[w]["modes"][MODES[0]]["n"],
             per_width[w]["modes"][MODES[0]]["n"])
            for w in WIDTHS
        ]
        df_pair_sw = welch_satterthwaite_df(pair_vars_ns, weights)
        t_pair_sw = diff / se_pair
        p_pair_sw = student_t_two_sided_p(t_pair_sw, df_pair_sw)
        t_pair_crit = student_t_ppf(0.975, df_pair_sw)

        # Log-scale geometric mean ratio
        log_diff = sum(
            a * (
                statistics.mean(math.log(x) for x in per_width[w]["modes"][MODES[1]]["c_exact"])
                - statistics.mean(math.log(x) for x in per_width[w]["modes"][MODES[0]]["c_exact"])
            )
            for a, w in zip(weights, WIDTHS)
        )
        var_log = sum(
            (a * a) * (
                statistics.variance(math.log(x) for x in per_width[w]["modes"][MODES[1]]["c_exact"]) / per_width[w]["modes"][MODES[1]]["n"]
                + statistics.variance(math.log(x) for x in per_width[w]["modes"][MODES[0]]["c_exact"]) / per_width[w]["modes"][MODES[0]]["n"]
            )
            for a, w in zip(weights, WIDTHS)
        )
        se_log = math.sqrt(var_log)
        gm_ratio = math.exp(log_diff)
        gm_ci95 = [math.exp(log_diff - 1.959963984540054 * se_log), math.exp(log_diff + 1.959963984540054 * se_log)]

        prob_sup = sum(a * per_width[w]["contrast"]["prob_plhs_lt_gpr"] for a, w in zip(weights, WIDTHS))

        return {
            "weights": list(weights),
            "gpr_mean": mg,
            "plhs_mean": mp,
            "diff_gpr_minus_plhs": diff,
            "ratio_plhs_over_gpr": mp / mg,
            "pct_reduction": 100.0 * (1.0 - mp / mg),
            "se_gpr_stratified": se_g,
            "se_plhs_stratified": se_p,
            "se_diff_stratified_unpaired": se_diff,
            "stratified_welch_df": df_sw,
            "stratified_welch_t": t_sw,
            "stratified_welch_p_two_sided": p_sw,
            "stratified_welch_ci95": [diff - t_crit * se_diff, diff + t_crit * se_diff],
            "stratified_normal_z": z_stat,
            "stratified_normal_p_two_sided": p_z,
            "stratified_normal_ci95": [diff - 1.959963984540054 * se_diff, diff + 1.959963984540054 * se_diff],
            "unverified_index_paired_se_stratified": se_pair,
            "unverified_index_paired_df": df_pair_sw,
            "unverified_index_paired_t": t_pair_sw,
            "unverified_index_paired_p": p_pair_sw,
            "unverified_index_paired_ci95": [diff - t_pair_crit * se_pair, diff + t_pair_crit * se_pair],
            "gm_ratio_plhs_over_gpr": gm_ratio,
            "gm_ratio_wald_ci95": gm_ci95,
            "stratified_prob_plhs_lt_gpr": prob_sup,
        }

    pooled_fw = fixed_weight_summary(w_pool)
    equal_fw = fixed_weight_summary(w_eq)

    # Unstratified pooled Welch t-test & unstratified index-paired t-test (distinct constructions!)
    mg_all, mp_all = statistics.mean(all_g), statistics.mean(all_p)
    vg_all, vp_all = statistics.variance(all_g), statistics.variance(all_p)
    se_unstrat_welch = math.sqrt(vg_all / n_total + vp_all / n_total)
    df_unstrat_welch = welch_satterthwaite_df([(vg_all, n_total), (vp_all, n_total)], [1.0, 1.0])
    t_unstrat_welch = (mg_all - mp_all) / se_unstrat_welch
    p_unstrat_welch = student_t_two_sided_p(t_unstrat_welch, df_unstrat_welch)
    tc_unstrat = student_t_ppf(0.975, df_unstrat_welch)

    idx_diffs_all = [g - p for g, p in zip(all_g, all_p)]
    se_unstrat_pair = statistics.stdev(idx_diffs_all) / math.sqrt(n_total)
    t_unstrat_pair = statistics.mean(idx_diffs_all) / se_unstrat_pair
    p_unstrat_pair = student_t_two_sided_p(t_unstrat_pair, n_total - 1)
    tc_pair = student_t_ppf(0.975, n_total - 1)

    unstratified_summary = {
        "gpr_mean_exact": mg_all,
        "gpr_mean_rep": statistics.mean(all_g_rep),
        "gpr_sd": math.sqrt(vg_all),
        "gpr_se": math.sqrt(vg_all / n_total),
        "gpr_cv": math.sqrt(vg_all) / mg_all,
        "gpr_skewness": sample_skewness(all_g),
        "gpr_median": statistics.median(all_g),
        "plhs_mean_exact": mp_all,
        "plhs_mean_rep": statistics.mean(all_p_rep),
        "plhs_sd": math.sqrt(vp_all),
        "plhs_se": math.sqrt(vp_all / n_total),
        "plhs_cv": math.sqrt(vp_all) / mp_all,
        "plhs_skewness": sample_skewness(all_p),
        "plhs_median": statistics.median(all_p),
        "unstratified_welch_se": se_unstrat_welch,
        "unstratified_welch_df": df_unstrat_welch,
        "unstratified_welch_t": t_unstrat_welch,
        "unstratified_welch_p_two_sided": p_unstrat_welch,
        "unstratified_welch_ci95": [
            (mg_all - mp_all) - tc_unstrat * se_unstrat_welch,
            (mg_all - mp_all) + tc_unstrat * se_unstrat_welch,
        ],
        "unverified_pooled_index_pearson_r": pearson_r(all_g, all_p),
        "unverified_pooled_index_spearman_rho": spearman_rho(all_g, all_p),
        "unverified_unstratified_paired_se": se_unstrat_pair,
        "unverified_unstratified_paired_df": n_total - 1,
        "unverified_unstratified_paired_t": t_unstrat_pair,
        "unverified_unstratified_paired_p": p_unstrat_pair,
        "unverified_unstratified_paired_ci95": [
            (mg_all - mp_all) - tc_pair * se_unstrat_pair,
            (mg_all - mp_all) + tc_pair * se_unstrat_pair,
        ],
    }

    # Common-effect inverse-variance weighting of width-specific differences (contrast-level meta-analysis)
    iv_w_raw = [1.0 / per_width[w]["contrast"]["var_unpaired"] for w in WIDTHS]
    iv_w_sum = sum(iv_w_raw)
    iv_w_norm = [x / iv_w_sum for x in iv_w_raw]
    diffs_w = [per_width[w]["contrast"]["diff_gpr_minus_plhs"] for w in WIDTHS]
    delta_iv = sum(wi * di for wi, di in zip(iv_w_norm, diffs_w))
    se_iv = 1.0 / math.sqrt(iv_w_sum)
    z_iv = delta_iv / se_iv
    p_iv = 2.0 * (1.0 - norm_cdf(abs(z_iv)))
    cochran_q = sum(wi * ((di - delta_iv) ** 2) for wi, di in zip(iv_w_raw, diffs_w))
    p_q = chi2_sf_df3(cochran_q)
    i_squared = max(0.0, (cochran_q - 3.0) / cochran_q) if cochran_q > 0.0 else 0.0

    # Also compute within-arm heterogeneity Q across the 4 widths
    def arm_heterogeneity(mode_name: str) -> Dict:
        means = [per_width[w]["modes"][mode_name]["mean_exact"] for w in WIDTHS]
        inv_vs = [per_width[w]["modes"][mode_name]["n"] / per_width[w]["modes"][mode_name]["var_exact"] for w in WIDTHS]
        mu_fe = sum(iv * m for iv, m in zip(inv_vs, means)) / sum(inv_vs)
        q_arm = sum(iv * ((m - mu_fe) ** 2) for iv, m in zip(inv_vs, means))
        return {
            "iv_mean": mu_fe,
            "iv_se": 1.0 / math.sqrt(sum(inv_vs)),
            "cochran_Q": q_arm,
            "df": 3,
            "p_value": chi2_sf_df3(q_arm),
            "I2_pct": 100.0 * max(0.0, (q_arm - 3.0) / q_arm) if q_arm > 0.0 else 0.0,
        }

    meta_analysis = {
        "contrast_iv_weights": iv_w_norm,
        "delta_iv": delta_iv,
        "se_iv": se_iv,
        "z_iv": z_iv,
        "p_iv_two_sided": p_iv,
        "ci95_iv": [delta_iv - 1.959963984540054 * se_iv, delta_iv + 1.959963984540054 * se_iv],
        "cochran_Q_diff": cochran_q,
        "df": 3,
        "p_Q_diff": p_q,
        "I2_diff_pct": 100.0 * i_squared,
        "gpr_within_arm_heterogeneity": arm_heterogeneity(MODES[0]),
        "plhs_within_arm_heterogeneity": arm_heterogeneity(MODES[1]),
    }

    # Width-stratified bootstrap (B = boot_reps, deterministic seed)
    rng = random.Random(seed)
    boot_g_pool: List[float] = []
    boot_p_pool: List[float] = []
    boot_diff_pool_indep: List[float] = []
    boot_ratio_pool_indep: List[float] = []
    boot_diff_pool_pair: List[float] = []
    boot_ratio_pool_pair: List[float] = []
    boot_g_eq: List[float] = []
    boot_p_eq: List[float] = []
    boot_diff_eq_indep: List[float] = []
    boot_gm_ratio_pool: List[float] = []

    width_g = [per_width[w]["modes"][MODES[0]]["c_exact"] for w in WIDTHS]
    width_p = [per_width[w]["modes"][MODES[1]]["c_exact"] for w in WIDTHS]
    width_lg = [[math.log(x) for x in arr] for arr in width_g]
    width_lp = [[math.log(x) for x in arr] for arr in width_p]
    width_ns = [len(arr) for arr in width_g]

    for _ in range(boot_reps):
        sg_pool = 0.0
        sp_pool = 0.0
        sg_eq = 0.0
        sp_eq = 0.0
        sg_pair = 0.0
        sp_pair = 0.0
        slg_pool = 0.0
        slp_pool = 0.0
        for g_arr, p_arr, lg_arr, lp_arr, n in zip(width_g, width_p, width_lg, width_lp, width_ns):
            # Independent-arms resampling within stratum
            ig = [rng.randrange(n) for _ in range(n)]
            ip = [rng.randrange(n) for _ in range(n)]
            mg_w = sum(g_arr[i] for i in ig) / n
            mp_w = sum(p_arr[i] for i in ip) / n
            sg_pool += mg_w * n
            sp_pool += mp_w * n
            sg_eq += mg_w
            sp_eq += mp_w
            slg_pool += sum(lg_arr[i] for i in ig)
            slp_pool += sum(lp_arr[i] for i in ip)
            # Unverified index-paired resampling within stratum
            ipair = [rng.randrange(n) for _ in range(n)]
            sg_pair += sum(g_arr[i] for i in ipair)
            sp_pair += sum(p_arr[i] for i in ipair)
        mg_p = sg_pool / n_total
        mp_p = sp_pool / n_total
        boot_g_pool.append(mg_p)
        boot_p_pool.append(mp_p)
        boot_diff_pool_indep.append(mg_p - mp_p)
        boot_ratio_pool_indep.append(mp_p / mg_p)
        boot_g_eq.append(sg_eq / 4.0)
        boot_p_eq.append(sp_eq / 4.0)
        boot_diff_eq_indep.append((sg_eq - sp_eq) / 4.0)
        boot_gm_ratio_pool.append(math.exp((slp_pool - slg_pool) / n_total))

        mg_pr = sg_pair / n_total
        mp_pr = sp_pair / n_total
        boot_diff_pool_pair.append(mg_pr - mp_pr)
        boot_ratio_pool_pair.append(mp_pr / mg_pr)

    # Leave-one-out jackknife values for stratified BCa sensitivity
    jack_p_pool: List[float] = []
    jack_g_pool: List[float] = []
    jack_diff_pool_indep: List[float] = []
    for wi, w in enumerate(WIDTHS):
        g_arr = width_g[wi]
        p_arr = width_p[wi]
        n = len(g_arr)
        for i in range(n):
            # Leave out observation i from PLHS stratum wi
            mp_loo = sum(
                (
                    (sum(p_arr) - p_arr[i]) / (n - 1) * n if wj == wi else sum(width_p[wj])
                )
                for wj in range(len(WIDTHS))
            ) / n_total
            jack_p_pool.append(mp_loo)
            jack_diff_pool_indep.append(pooled_fw["gpr_mean"] - mp_loo)
            # Leave out observation i from GPR stratum wi
            mg_loo = sum(
                (
                    (sum(g_arr) - g_arr[i]) / (n - 1) * n if wj == wi else sum(width_g[wj])
                )
                for wj in range(len(WIDTHS))
            ) / n_total
            jack_g_pool.append(mg_loo)
            jack_diff_pool_indep.append(mg_loo - pooled_fw["plhs_mean"])

    def boot_ci(arr: List[float]) -> List[float]:
        s = sorted(arr)
        return [percentile_linear(s, 0.025), percentile_linear(s, 0.975)]

    bca_plhs = stratified_bca_ci(pooled_fw["plhs_mean"], boot_p_pool, jack_p_pool)
    bca_gpr = stratified_bca_ci(pooled_fw["gpr_mean"], boot_g_pool, jack_g_pool)
    bca_diff = stratified_bca_ci(pooled_fw["diff_gpr_minus_plhs"], boot_diff_pool_indep, jack_diff_pool_indep)

    # Within-width stratified permutation test (sharp exchangeability null)
    rng_perm = random.Random(seed + 1)
    obs_diff_pool = pooled_fw["diff_gpr_minus_plhs"]
    obs_diff_eq = equal_fw["diff_gpr_minus_plhs"]
    ge_pool_two = 0
    ge_pool_one = 0
    ge_eq_two = 0
    combined_by_w = [g + p for g, p in zip(width_g, width_p)]
    for _ in range(perm_reps):
        d_pool = 0.0
        d_eq = 0.0
        for comb, n in zip(combined_by_w, width_ns):
            sample_g_idx = rng_perm.sample(range(2 * n), n)
            sum_g = sum(comb[i] for i in sample_g_idx)
            sum_p = sum(comb) - sum_g
            dw = (sum_g - sum_p) / n
            d_pool += dw * n
            d_eq += dw
        d_pool /= n_total
        d_eq /= 4.0
        if abs(d_pool) >= abs(obs_diff_pool) - 1e-15:
            ge_pool_two += 1
        if d_pool >= obs_diff_pool - 1e-15:
            ge_pool_one += 1
        if abs(d_eq) >= abs(obs_diff_eq) - 1e-15:
            ge_eq_two += 1

    bootstrap_and_perm = {
        "seed": seed,
        "boot_reps": boot_reps,
        "quantile_convention": "linear_interpolation_type7",
        "plhs_pooled_pct_ci95": boot_ci(boot_p_pool),
        "plhs_pooled_bca_ci95": [bca_plhs[0], bca_plhs[1]],
        "plhs_pooled_bca_z0_acc": [bca_plhs[2], bca_plhs[3]],
        "gpr_pooled_pct_ci95": boot_ci(boot_g_pool),
        "gpr_pooled_bca_ci95": [bca_gpr[0], bca_gpr[1]],
        "diff_pooled_indep_pct_ci95": boot_ci(boot_diff_pool_indep),
        "diff_pooled_indep_bca_ci95": [bca_diff[0], bca_diff[1]],
        "diff_pooled_indep_prob_gt0": sum(1 for d in boot_diff_pool_indep if d > 0.0) / boot_reps,
        "ratio_pooled_indep_pct_ci95": boot_ci(boot_ratio_pool_indep),
        "gm_ratio_pooled_indep_pct_ci95": boot_ci(boot_gm_ratio_pool),
        "plhs_equal_width_pct_ci95": boot_ci(boot_p_eq),
        "gpr_equal_width_pct_ci95": boot_ci(boot_g_eq),
        "diff_equal_width_indep_pct_ci95": boot_ci(boot_diff_eq_indep),
        "diff_equal_width_indep_prob_gt0": sum(1 for d in boot_diff_eq_indep if d > 0.0) / boot_reps,
        "unverified_diff_pooled_paired_pct_ci95": boot_ci(boot_diff_pool_pair),
        "unverified_diff_pooled_paired_prob_gt0": sum(1 for d in boot_diff_pool_pair if d > 0.0) / boot_reps,
        "unverified_ratio_pooled_paired_pct_ci95": boot_ci(boot_ratio_pool_pair),
        "perm_reps": perm_reps,
        "perm_pooled_two_sided_p": (ge_pool_two + 1) / (perm_reps + 1),
        "perm_pooled_one_sided_p": (ge_pool_one + 1) / (perm_reps + 1),
        "perm_equal_width_two_sided_p": (ge_eq_two + 1) / (perm_reps + 1),
    }

    # Solve-type Fisher exact test and exact Clopper-Pearson upper failure bounds
    ww_gpr = sum(per_width[w]["modes"][MODES[0]]["ww_opp_solves"] for w in WIDTHS)
    ww_plhs = sum(per_width[w]["modes"][MODES[1]]["ww_opp_solves"] for w in WIDTHS)
    fisher_p_ww = fisher_exact_two_sided(ww_gpr, n_total - ww_gpr, ww_plhs, n_total - ww_plhs)
    cp_upper_34 = 1.0 - (0.05 ** (1.0 / n_total))
    cp_upper_68 = 1.0 - (0.05 ** (1.0 / (2 * n_total)))

    # Illustrative Rayleigh model (Proposition 3) power & sample-size table
    cv_rayleigh = math.sqrt((4.0 - math.pi) / math.pi)
    z_alpha2 = norm_ppf(0.975)
    rayleigh_power = {}
    for rel_red in [0.10, 0.15, 0.20, 0.2257, 0.25]:
        # mu_P = (1 - rel_red) * mu_G, Var_G = (cv * mu_G)^2, Var_P = (cv * mu_P)^2
        r = 1.0 - rel_red
        se_unit = cv_rayleigh * math.sqrt(1.0 + r * r)
        # Asymptotic two-sided normal power at n=34 per arm
        ncp_34 = rel_red / (se_unit / math.sqrt(34.0))
        pwr_34 = (1.0 - norm_cdf(z_alpha2 - ncp_34)) + norm_cdf(-z_alpha2 - ncp_34)
        n_80 = math.ceil(((z_alpha2 + norm_ppf(0.80)) * se_unit / rel_red) ** 2)
        n_90 = math.ceil(((z_alpha2 + norm_ppf(0.90)) * se_unit / rel_red) ** 2)
        rayleigh_power[f"{rel_red:.4f}"] = {
            "relative_reduction_pct": 100.0 * rel_red,
            "power_at_n34": pwr_34,
            "n_per_arm_for_80pct": n_80,
            "n_per_arm_for_90pct": n_90,
        }

    # Reference published constants (for numerical comparison only)
    published_refs = [
        {"label": "Pollard / van Oorschot--Wiener (2-kangaroo)", "c": 2.000},
        {"label": "Galbraith--Pollard--Ruprai (4-kangaroo)", "c": 1.715},
        {"label": "Galbraith--Pollard--Ruprai (4-set Gaudry--Schost)", "c": 1.661},
        {"label": "Galbraith--Ruprai (equivalence classes)", "c": 1.361},
        {"label": "Zhang--Hu--Xu (interval adjustment)", "c": 1.338},
        {"label": "Zhu et al. (1D asymptotic heuristic)", "c": 1.253},
    ]

    summary = {
        "data_file": "data/synthetic_interval_benchmarks.json",
        "data_sha256": data_sha256,
        "provenance": doc["provenance"],
        "accounting_audit": {
            "total_recorded_runs": total_runs,
            "total_exact_recovered_true": total_exact_true,
            "clopper_pearson_95_upper_failure_per_arm": cp_upper_34,
            "clopper_pearson_95_upper_failure_pooled68": cp_upper_68,
            "max_c_rounding_abs_diff": max_round_diff,
            "dp_ratio_min_all68": min(all_dp_ratios),
            "dp_ratio_max_all68": max(all_dp_ratios),
            "dp_ratio_mean_all68": statistics.mean(all_dp_ratios),
            "max_gpu_Gadd_s_abs_diff": max_gpu_rate_diff,
            "max_e2e_Gadd_s_abs_diff": max_e2e_rate_diff,
            "rounding_discrepancies": rounding_notes,
            "ww_opp_gpr": ww_gpr,
            "ww_opp_plhs": ww_plhs,
            "ww_opp_fisher_two_sided_p": fisher_p_ww,
        },
        "per_width": per_width,
        "pooled_fixed_weight": pooled_fw,
        "equal_width_fixed_weight": equal_fw,
        "unstratified_summary": unstratified_summary,
        "meta_analysis_contrast_iv": meta_analysis,
        "bootstrap_and_permutation": bootstrap_and_perm,
        "rayleigh_illustrative_model": {
            "cv": cv_rayleigh,
            "skewness": 2.0 * math.sqrt(math.pi) * (math.pi - 3.0) / ((4.0 - math.pi) ** 1.5),
            "power_table": rayleigh_power,
        },
        "published_reference_constants": published_refs,
    }

    # 1. Write JSON
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 2. Write LaTeX macros
    write_macros(out_dir / "metrics_macros.tex", summary)

    # 3. Write LaTeX tables
    write_per_width_table(out_dir / "per_width_table.tex", summary)
    write_pooled_inference_table(out_dir / "pooled_inference_table.tex", summary)
    write_audit_diagnostics_table(out_dir / "audit_diagnostics_table.tex", summary)

    # 4. Write pgfplots data files
    write_plot_data(out_dir, summary, boot_g_pool, boot_p_pool, boot_diff_pool_indep, boot_diff_pool_pair)

    return summary


def write_macros(path: pathlib.Path, s: Dict) -> None:
    pf = s["pooled_fixed_weight"]
    ef = s["equal_width_fixed_weight"]
    us = s["unstratified_summary"]
    bp = s["bootstrap_and_permutation"]
    ma = s["meta_analysis_contrast_iv"]
    aa = s["accounting_audit"]
    rm = s["rayleigh_illustrative_model"]

    lines = [
        "% Auto-generated by scripts/analyze_benchmarks.py -- do not edit manually",
        f"\\newcommand{{\\DataSHAPrefix}}{{{s['data_sha256'][:8]}}}",
        f"\\newcommand{{\\NPerArm}}{{34}}",
        f"\\newcommand{{\\NTotalRuns}}{{{aa['total_recorded_runs']}}}",
        f"\\newcommand{{\\BootReps}}{{100{{,}}000}}",
        f"\\newcommand{{\\PermReps}}{{100{{,}}000}}",
        f"\\newcommand{{\\BootSeed}}{{{bp['seed']}}}",
        f"\\newcommand{{\\GPRMeanPool}}{{{pf['gpr_mean']:.5f}}}",
        f"\\newcommand{{\\GPRMeanPoolFour}}{{{pf['gpr_mean']:.4f}}}",
        f"\\newcommand{{\\GPRMeanPoolThree}}{{{pf['gpr_mean']:.3f}}}",
        f"\\newcommand{{\\PLHSMeanPool}}{{{pf['plhs_mean']:.5f}}}",
        f"\\newcommand{{\\PLHSMeanPoolFour}}{{{pf['plhs_mean']:.4f}}}",
        f"\\newcommand{{\\PLHSMeanPoolThree}}{{{pf['plhs_mean']:.3f}}}",
        f"\\newcommand{{\\DiffPoolFour}}{{{pf['diff_gpr_minus_plhs']:.4f}}}",
        f"\\newcommand{{\\DiffPoolThree}}{{{pf['diff_gpr_minus_plhs']:.3f}}}",
        f"\\newcommand{{\\RatioPoolFour}}{{{pf['ratio_plhs_over_gpr']:.4f}}}",
        f"\\newcommand{{\\PctRedPool}}{{{pf['pct_reduction']:.2f}}}",
        f"\\newcommand{{\\PctRedPoolOne}}{{{pf['pct_reduction']:.1f}}}",
        f"\\newcommand{{\\GPRSDPool}}{{{us['gpr_sd']:.4f}}}",
        f"\\newcommand{{\\PLHSSDPool}}{{{us['plhs_sd']:.4f}}}",
        f"\\newcommand{{\\GPRCVPool}}{{{us['gpr_cv']:.3f}}}",
        f"\\newcommand{{\\PLHSCVPool}}{{{us['plhs_cv']:.3f}}}",
        f"\\newcommand{{\\GPRMedPool}}{{{us['gpr_median']:.4f}}}",
        f"\\newcommand{{\\PLHSMedPool}}{{{us['plhs_median']:.4f}}}",
        f"\\newcommand{{\\StratSEPoolG}}{{{pf['se_gpr_stratified']:.4f}}}",
        f"\\newcommand{{\\StratSEPoolP}}{{{pf['se_plhs_stratified']:.4f}}}",
        f"\\newcommand{{\\StratSEPoolDiff}}{{{pf['se_diff_stratified_unpaired']:.4f}}}",
        f"\\newcommand{{\\StratWelchT}}{{{pf['stratified_welch_t']:.3f}}}",
        f"\\newcommand{{\\StratWelchDF}}{{{pf['stratified_welch_df']:.1f}}}",
        f"\\newcommand{{\\StratWelchP}}{{{pf['stratified_welch_p_two_sided']:.4f}}}",
        f"\\newcommand{{\\StratWelchCILo}}{{{pf['stratified_welch_ci95'][0]:.4f}}}",
        f"\\newcommand{{\\StratWelchCIHi}}{{{pf['stratified_welch_ci95'][1]:.4f}}}",
        f"\\newcommand{{\\StratNormZ}}{{{pf['stratified_normal_z']:.3f}}}",
        f"\\newcommand{{\\StratNormP}}{{{pf['stratified_normal_p_two_sided']:.4f}}}",
        f"\\newcommand{{\\UnstratWelchT}}{{{us['unstratified_welch_t']:.3f}}}",
        f"\\newcommand{{\\UnstratWelchDF}}{{{us['unstratified_welch_df']:.1f}}}",
        f"\\newcommand{{\\UnstratWelchP}}{{{us['unstratified_welch_p_two_sided']:.4f}}}",
        f"\\newcommand{{\\BootPLHSLo}}{{{bp['plhs_pooled_pct_ci95'][0]:.3f}}}",
        f"\\newcommand{{\\BootPLHSHi}}{{{bp['plhs_pooled_pct_ci95'][1]:.3f}}}",
        f"\\newcommand{{\\BootPLHSLoFour}}{{{bp['plhs_pooled_pct_ci95'][0]:.4f}}}",
        f"\\newcommand{{\\BootPLHSHiFour}}{{{bp['plhs_pooled_pct_ci95'][1]:.4f}}}",
        f"\\newcommand{{\\BCaPLHSLo}}{{{bp['plhs_pooled_bca_ci95'][0]:.3f}}}",
        f"\\newcommand{{\\BCaPLHSHi}}{{{bp['plhs_pooled_bca_ci95'][1]:.3f}}}",
        f"\\newcommand{{\\BootGPRLo}}{{{bp['gpr_pooled_pct_ci95'][0]:.3f}}}",
        f"\\newcommand{{\\BootGPRHi}}{{{bp['gpr_pooled_pct_ci95'][1]:.3f}}}",
        f"\\newcommand{{\\BootDiffIndepLo}}{{{bp['diff_pooled_indep_pct_ci95'][0]:.4f}}}",
        f"\\newcommand{{\\BootDiffIndepHi}}{{{bp['diff_pooled_indep_pct_ci95'][1]:.4f}}}",
        f"\\newcommand{{\\BootDiffIndepBCaLo}}{{{bp['diff_pooled_indep_bca_ci95'][0]:.4f}}}",
        f"\\newcommand{{\\BootDiffIndepBCaHi}}{{{bp['diff_pooled_indep_bca_ci95'][1]:.4f}}}",
        f"\\newcommand{{\\BootDiffIndepPPos}}{{{bp['diff_pooled_indep_prob_gt0']:.4f}}}",
        f"\\newcommand{{\\BootRatioIndepLo}}{{{bp['ratio_pooled_indep_pct_ci95'][0]:.3f}}}",
        f"\\newcommand{{\\BootRatioIndepHi}}{{{bp['ratio_pooled_indep_pct_ci95'][1]:.3f}}}",
        f"\\newcommand{{\\BootDiffPairLo}}{{{bp['unverified_diff_pooled_paired_pct_ci95'][0]:.4f}}}",
        f"\\newcommand{{\\BootDiffPairHi}}{{{bp['unverified_diff_pooled_paired_pct_ci95'][1]:.4f}}}",
        f"\\newcommand{{\\UnstratPairT}}{{{us['unverified_unstratified_paired_t']:.3f}}}",
        f"\\newcommand{{\\UnstratPairP}}{{{us['unverified_unstratified_paired_p']:.4f}}}",
        f"\\newcommand{{\\PooledIdxR}}{{{us['unverified_pooled_index_pearson_r']:.4f}}}",
        f"\\newcommand{{\\PermPoolTwoP}}{{{bp['perm_pooled_two_sided_p']:.4f}}}",
        f"\\newcommand{{\\PermEqTwoP}}{{{bp['perm_equal_width_two_sided_p']:.4f}}}",
        f"\\newcommand{{\\EqGPRMean}}{{{ef['gpr_mean']:.4f}}}",
        f"\\newcommand{{\\EqPLHSMean}}{{{ef['plhs_mean']:.4f}}}",
        f"\\newcommand{{\\EqDiff}}{{{ef['diff_gpr_minus_plhs']:.4f}}}",
        f"\\newcommand{{\\EqBootDiffLo}}{{{bp['diff_equal_width_indep_pct_ci95'][0]:.4f}}}",
        f"\\newcommand{{\\EqBootDiffHi}}{{{bp['diff_equal_width_indep_pct_ci95'][1]:.4f}}}",
        f"\\newcommand{{\\IVDiff}}{{{ma['delta_iv']:.4f}}}",
        f"\\newcommand{{\\IVSE}}{{{ma['se_iv']:.4f}}}",
        f"\\newcommand{{\\IVP}}{{{ma['p_iv_two_sided']:.4f}}}",
        f"\\newcommand{{\\IVCILo}}{{{ma['ci95_iv'][0]:.4f}}}",
        f"\\newcommand{{\\IVCIHi}}{{{ma['ci95_iv'][1]:.4f}}}",
        f"\\newcommand{{\\CochranQ}}{{{ma['cochran_Q_diff']:.3f}}}",
        f"\\newcommand{{\\CochranQP}}{{{ma['p_Q_diff']:.3f}}}",
        f"\\newcommand{{\\ISquaredPct}}{{{ma['I2_diff_pct']:.1f}}}",
        f"\\newcommand{{\\GMRatioPool}}{{{pf['gm_ratio_plhs_over_gpr']:.4f}}}",
        f"\\newcommand{{\\GMRatioBootLo}}{{{bp['gm_ratio_pooled_indep_pct_ci95'][0]:.3f}}}",
        f"\\newcommand{{\\GMRatioBootHi}}{{{bp['gm_ratio_pooled_indep_pct_ci95'][1]:.3f}}}",
        f"\\newcommand{{\\ProbSupPool}}{{{pf['stratified_prob_plhs_lt_gpr']:.3f}}}",
        f"\\newcommand{{\\WWGPR}}{{{aa['ww_opp_gpr']}}}",
        f"\\newcommand{{\\WWPLHS}}{{{aa['ww_opp_plhs']}}}",
        f"\\newcommand{{\\WWFisherP}}{{{aa['ww_opp_fisher_two_sided_p']:.4f}}}",
        f"\\newcommand{{\\CPUpperArmPct}}{{{100.0 * aa['clopper_pearson_95_upper_failure_per_arm']:.2f}}}",
        f"\\newcommand{{\\CPUpperAllPct}}{{{100.0 * aa['clopper_pearson_95_upper_failure_pooled68']:.2f}}}",
        f"\\newcommand{{\\DPRatioMin}}{{{aa['dp_ratio_min_all68']:.5f}}}",
        f"\\newcommand{{\\DPRatioMax}}{{{aa['dp_ratio_max_all68']:.5f}}}",
        f"\\newcommand{{\\RayleighCV}}{{{rm['cv']:.4f}}}",
        f"\\newcommand{{\\RayleighSkew}}{{{rm['skewness']:.4f}}}",
        f"\\newcommand{{\\RayleighPwrObs}}{{{100.0 * rm['power_table']['0.2257']['power_at_n34']:.1f}}}",
        f"\\newcommand{{\\RayleighNEightyObs}}{{{rm['power_table']['0.2257']['n_per_arm_for_80pct']}}}",
        f"\\newcommand{{\\RayleighNNinetyObs}}{{{rm['power_table']['0.2257']['n_per_arm_for_90pct']}}}",
        f"\\newcommand{{\\RayleighNEightyTwenty}}{{{rm['power_table']['0.2000']['n_per_arm_for_80pct']}}}",
        f"\\newcommand{{\\RayleighNEightyFifteen}}{{{rm['power_table']['0.1500']['n_per_arm_for_80pct']}}}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_per_width_table(path: pathlib.Path, s: Dict) -> None:
    rows = []
    for w in WIDTHS:
        ew = s["per_width"][w]
        g = ew["modes"][MODES[0]]
        p = ew["modes"][MODES[1]]
        c = ew["contrast"]
        rows.append(
            f"$b={ew['W_bits']}$ ($2^{{{ew['W_bits']//2}}}$) & {g['n']} & {g['dp_bits']} & "
            f"{g['mean_exact']:.4f} $\\pm$ {g['se_exact']:.4f} & {g['median_exact']:.4f} & "
            f"{p['mean_exact']:.4f} $\\pm$ {p['se_exact']:.4f} & {p['median_exact']:.4f} & "
            f"$+${c['diff_gpr_minus_plhs']:.4f} ({c['se_unpaired']:.4f}) & "
            f"{c['ratio_plhs_over_gpr']:.3f} & {c['unverified_index_pearson_r']:+.3f} \\\\"
        )
    pf = s["pooled_fixed_weight"]
    ef = s["equal_width_fixed_weight"]
    us = s["unstratified_summary"]
    rows.append("\\midrule")
    rows.append(
        f"Pooled ($n_w/34$) & 34 & -- & "
        f"{pf['gpr_mean']:.4f} $\\pm$ {pf['se_gpr_stratified']:.4f} & {us['gpr_median']:.4f} & "
        f"{pf['plhs_mean']:.4f} $\\pm$ {pf['se_plhs_stratified']:.4f} & {us['plhs_median']:.4f} & "
        f"$+${pf['diff_gpr_minus_plhs']:.4f} ({pf['se_diff_stratified_unpaired']:.4f}) & "
        f"{pf['ratio_plhs_over_gpr']:.3f} & {us['unverified_pooled_index_pearson_r']:+.3f} \\\\"
    )
    rows.append(
        f"Equal-width ($1/4$) & 34 & -- & "
        f"{ef['gpr_mean']:.4f} $\\pm$ {ef['se_gpr_stratified']:.4f} & -- & "
        f"{ef['plhs_mean']:.4f} $\\pm$ {ef['se_plhs_stratified']:.4f} & -- & "
        f"$+${ef['diff_gpr_minus_plhs']:.4f} ({ef['se_diff_stratified_unpaired']:.4f}) & "
        f"{ef['ratio_plhs_over_gpr']:.3f} & -- \\\\"
    )

    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Per-width and fixed-weight summary of exact normalized work $c = \\texttt{total\\_ops}/2^{b/2}$ across the 34 recorded synthetic instances per arm ($68$ total runs). Standard errors for pooled and equal-width rows are width-stratified independent-arm SEs; the final column reports the index-aligned Pearson correlation $r_{\\mathrm{idx}}$ strictly as an unverified alignment diagnostic.}",
        "\\label{tab:per_width}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lccccccccc@{}}",
        "\\toprule",
        "Width ($\\sqrt{W}$) & $n_w$ & $d_w$ & GPR Mean $\\pm$ SE & Med. & PLHS Mean $\\pm$ SE & Med. & $\\hat{\\Delta}_w$ (SE) & Ratio & $r_{\\mathrm{idx}}$ \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]) + "\n"
    path.write_text(tex, encoding="utf-8")


def write_pooled_inference_table(path: pathlib.Path, s: Dict) -> None:
    pf = s["pooled_fixed_weight"]
    ef = s["equal_width_fixed_weight"]
    us = s["unstratified_summary"]
    bp = s["bootstrap_and_permutation"]
    ma = s["meta_analysis_contrast_iv"]

    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Conditional inference and sensitivity suite for the baseline-minus-candidate contrast $\\Delta = \\mu_{\\mathrm{GPR}} - \\mu_{\\mathrm{PLHS}}$ (or stated secondary estimand). All intervals are 95\\% two-sided and depend on unverified sampling assumptions (Section~\\ref{sec:limits}). Bootstrap ($B = 100{,}000$, seed \\texttt{20261203}) and permutation ($P = 100{,}000$) resample within width strata.}",
        "\\label{tab:inference}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}llccc@{}}",
        "\\toprule",
        "Analysis / Estimand & Working assumption & Point est. & 95\\% Interval & Two-sided $p$ / Note \\\\",
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textit{Primary descriptive estimand: sample-size weighted ($12{:}10{:}8{:}4$) mean difference $\\Delta_{\\mathrm{pool}}$}} \\\\",
        f"Width-stratified percentile bootstrap & Indep. arms within width & $+{pf['diff_gpr_minus_plhs']:.4f}$ & $[{bp['diff_pooled_indep_pct_ci95'][0]:+.4f},\\,{bp['diff_pooled_indep_pct_ci95'][1]:+.4f}]$ & $P(\\Delta^*>0)={bp['diff_pooled_indep_prob_gt0']:.4f}$ \\\\",
        f"Width-stratified BCa bootstrap & Indep. arms (small-$n$ caveat) & $+{pf['diff_gpr_minus_plhs']:.4f}$ & $[{bp['diff_pooled_indep_bca_ci95'][0]:+.4f},\\,{bp['diff_pooled_indep_bca_ci95'][1]:+.4f}]$ & jackknife at $n_4=4$ \\\\",
        f"Stratified Welch--Satterthwaite $t$ & Indep. arms, $\\nu={pf['stratified_welch_df']:.1f}$ & $+{pf['diff_gpr_minus_plhs']:.4f}$ & $[{pf['stratified_welch_ci95'][0]:+.4f},\\,{pf['stratified_welch_ci95'][1]:+.4f}]$ & $t={pf['stratified_welch_t']:.3f},\\,p={pf['stratified_welch_p_two_sided']:.4f}$ \\\\",
        f"Stratified normal approximation $z$ & Indep. arms, large-$n$ & $+{pf['diff_gpr_minus_plhs']:.4f}$ & $[{pf['stratified_normal_ci95'][0]:+.4f},\\,{pf['stratified_normal_ci95'][1]:+.4f}]$ & $z={pf['stratified_normal_z']:.3f},\\,p={pf['stratified_normal_p_two_sided']:.4f}$ \\\\",
        f"Unstratified pooled Welch $t$ & Pooled indep., $\\nu={us['unstratified_welch_df']:.1f}$ & $+{pf['diff_gpr_minus_plhs']:.4f}$ & $[{us['unstratified_welch_ci95'][0]:+.4f},\\,{us['unstratified_welch_ci95'][1]:+.4f}]$ & $t={us['unstratified_welch_t']:.3f},\\,p={us['unstratified_welch_p_two_sided']:.4f}$ \\\\",
        f"Within-width permutation test & Sharp exchangeability null & $+{pf['diff_gpr_minus_plhs']:.4f}$ & -- & $p={bp['perm_pooled_two_sided_p']:.4f}$ \\\\",
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textit{Alternative weighting schemes for mean difference}} \\\\",
        f"Equal-width ($1/4$ each), strat. boot. & Indep. arms within width & $+{ef['diff_gpr_minus_plhs']:.4f}$ & $[{bp['diff_equal_width_indep_pct_ci95'][0]:+.4f},\\,{bp['diff_equal_width_indep_pct_ci95'][1]:+.4f}]$ & $P(\\Delta^*>0)={bp['diff_equal_width_indep_prob_gt0']:.4f}$ \\\\",
        f"Equal-width, strat. Welch $t$ & Indep. arms, $\\nu={ef['stratified_welch_df']:.1f}$ & $+{ef['diff_gpr_minus_plhs']:.4f}$ & $[{ef['stratified_welch_ci95'][0]:+.4f},\\,{ef['stratified_welch_ci95'][1]:+.4f}]$ & $t={ef['stratified_welch_t']:.3f},\\,p={ef['stratified_welch_p_two_sided']:.4f}$ \\\\",
        f"Contrast-level inverse-variance FE & Common-effect across widths & $+{ma['delta_iv']:.4f}$ & $[{ma['ci95_iv'][0]:+.4f},\\,{ma['ci95_iv'][1]:+.4f}]$ & $z={ma['z_iv']:.3f},\\,p={ma['p_iv_two_sided']:.4f}$ \\\\",
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textit{Unverified index-alignment sensitivity (pairing NOT established by metadata)}} \\\\",
        f"Index-paired strat. percentile boot. & Arbitrary array index match & $+{pf['diff_gpr_minus_plhs']:.4f}$ & $[{bp['unverified_diff_pooled_paired_pct_ci95'][0]:+.4f},\\,{bp['unverified_diff_pooled_paired_pct_ci95'][1]:+.4f}]$ & $r_{{\\mathrm{{idx}}}}={us['unverified_pooled_index_pearson_r']:+.3f}$ \\\\",
        f"Index-paired unstratified $t_{{{us['unverified_unstratified_paired_df']}}}$ & Arbitrary array index match & $+{pf['diff_gpr_minus_plhs']:.4f}$ & $[{us['unverified_unstratified_paired_ci95'][0]:+.4f},\\,{us['unverified_unstratified_paired_ci95'][1]:+.4f}]$ & $t={us['unverified_unstratified_paired_t']:.3f},\\,p={us['unverified_unstratified_paired_p']:.4f}$ \\\\",
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textit{Secondary non-mean estimands (distinct targets from arithmetic mean difference)}} \\\\",
        f"Mean ratio $\\mu_{{\\mathrm{{PLHS}}}}/\\mu_{{\\mathrm{{GPR}}}}$, strat. boot. & Indep. arms, $n_w/34$ & ${pf['ratio_plhs_over_gpr']:.4f}$ & $[{bp['ratio_pooled_indep_pct_ci95'][0]:.4f},\\,{bp['ratio_pooled_indep_pct_ci95'][1]:.4f}]$ & $-{pf['pct_reduction']:.1f}\\%$ point est. \\\\",
        f"Geometric-mean ratio (log scale) & Indep. arms, $n_w/34$ & ${pf['gm_ratio_plhs_over_gpr']:.4f}$ & $[{bp['gm_ratio_pooled_indep_pct_ci95'][0]:.4f},\\,{bp['gm_ratio_pooled_indep_pct_ci95'][1]:.4f}]$ & strat. boot. CI \\\\",
        f"Stratified $P(c_{{\\mathrm{{PLHS}}}} < c_{{\\mathrm{{GPR}}}})$ & Rank dominance, $n_w/34$ & ${pf['stratified_prob_plhs_lt_gpr']:.4f}$ & -- & descriptive only \\\\",
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]) + "\n"
    path.write_text(tex, encoding="utf-8")


def write_audit_diagnostics_table(path: pathlib.Path, s: Dict) -> None:
    rows = []
    for w in WIDTHS:
        ew = s["per_width"][w]
        g = ew["modes"][MODES[0]]
        p = ew["modes"][MODES[1]]
        rows.append(
            f"$b={ew['W_bits']}$ & {g['dp_bits']} & {g['dp_lag_sqrtW']:.4f} & "
            f"[{min(g['dp_ratio_min'], p['dp_ratio_min']):.5f},\\,{max(g['dp_ratio_max'], p['dp_ratio_max']):.5f}] & "
            f"{g['mean_gpu_kernel_s']:.3f} / {g['mean_solve_wall_s']:.3f} ({100*g['mean_kernel_wall_share']:.1f}\\%) & "
            f"{p['mean_gpu_kernel_s']:.3f} / {p['mean_solve_wall_s']:.3f} ({100*p['mean_kernel_wall_share']:.1f}\\%) & "
            f"{g['ww_opp_solves']}/{g['n']} vs {p['ww_opp_solves']}/{p['n']} \\\\"
        )
    aa = s["accounting_audit"]
    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Work-unit, DP-frequency consistency, raw timing separation, and collision-class diagnostics from \\texttt{synthetic\\_interval\\_benchmarks.json}. Kernel/wall share denotes mean $\\texttt{gpu\\_kernel\\_s}/\\texttt{solve\\_wall\\_s}$; the record does not establish whether \\texttt{init\\_s} is included in \\texttt{solve\\_wall\\_s}.}",
        "\\label{tab:audit}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        "Width & $d_w$ & Lag field & $\\texttt{total\\_ops}/(\\texttt{dps}\\cdot 2^{d_w})$ & GPR kern./wall (s) & PLHS kern./wall (s) & \\texttt{WW-opp} \\\\",
        "\\midrule",
        *rows,
        "\\midrule",
        f"All 68 & 4--8 & 0.0156 & [{aa['dp_ratio_min_all68']:.5f},\\,{aa['dp_ratio_max_all68']:.5f}] & \\multicolumn{{2}}{{c}}{{max derived-rate diff: $\\le {max(aa['max_gpu_Gadd_s_abs_diff'], aa['max_e2e_Gadd_s_abs_diff']):.4f}$}} & {aa['ww_opp_gpr']}/34 vs {aa['ww_opp_plhs']}/34 \\\\",
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]) + "\n"
    path.write_text(tex, encoding="utf-8")


def write_plot_data(
    out_dir: pathlib.Path,
    s: Dict,
    boot_g: Sequence[float],
    boot_p: Sequence[float],
    boot_diff_indep: Sequence[float],
    boot_diff_pair: Sequence[float],
) -> None:
    # 1. Individual trials (jittered x around 1, 2, 3, 4 for 52b, 56b, 60b, 64b)
    trial_lines = ["x_gpr c_gpr x_plhs c_plhs width_idx"]
    for wi, w in enumerate(WIDTHS, start=1):
        g_vals = s["per_width"][w]["modes"][MODES[0]]["c_exact"]
        p_vals = s["per_width"][w]["modes"][MODES[1]]["c_exact"]
        n = len(g_vals)
        for i, (gv, pv) in enumerate(zip(g_vals, p_vals)):
            # Deterministic symmetric jitter within [-0.07, +0.07]
            jit = 0.0 if n == 1 else -0.065 + 0.13 * (i / (n - 1))
            trial_lines.append(f"{wi - 0.17 + jit:.4f} {gv:.6f} {wi + 0.17 + jit:.4f} {pv:.6f} {wi}")
    (out_dir / "plot_data_trials.dat").write_text("\n".join(trial_lines) + "\n", encoding="utf-8")

    # 2. Per-width means and +/- 1.96*SE (or t-based 95% CI) for visual reference
    mean_lines = ["x_gpr gpr_mean gpr_err x_plhs plhs_mean plhs_err"]
    for wi, w in enumerate(WIDTHS, start=1):
        g = s["per_width"][w]["modes"][MODES[0]]
        p = s["per_width"][w]["modes"][MODES[1]]
        t_c = student_t_ppf(0.975, g["n"] - 1)
        mean_lines.append(
            f"{wi - 0.17:.4f} {g['mean_exact']:.6f} {t_c * g['se_exact']:.6f} "
            f"{wi + 0.17:.4f} {p['mean_exact']:.6f} {t_c * p['se_exact']:.6f}"
        )
    (out_dir / "plot_data_means.dat").write_text("\n".join(mean_lines) + "\n", encoding="utf-8")

    # 3. Bootstrap density histogram for pooled arm means and difference (indep vs paired)
    def hist_density(vals: Sequence[float], lo: float, hi: float, bins: int) -> List[Tuple[float, float]]:
        step = (hi - lo) / bins
        counts = [0] * bins
        for v in vals:
            idx = int((v - lo) / step)
            if 0 <= idx < bins:
                counts[idx] += 1
        total = len(vals)
        return [(lo + (i + 0.5) * step, counts[i] / (total * step)) for i in range(bins)]

    h_g = hist_density(boot_g, 0.70, 2.00, 65)
    h_p = hist_density(boot_p, 0.70, 2.00, 65)
    arm_lines = ["x dens_gpr dens_plhs"]
    for (x, dg), (_, dp) in zip(h_g, h_p):
        arm_lines.append(f"{x:.4f} {dg:.5f} {dp:.5f}")
    (out_dir / "plot_data_boot_arms.dat").write_text("\n".join(arm_lines) + "\n", encoding="utf-8")

    h_di = hist_density(boot_diff_indep, -0.35, 1.05, 70)
    h_dp = hist_density(boot_diff_pair, -0.35, 1.05, 70)
    diff_lines = ["x dens_indep dens_pair"]
    for (x, d1), (_, d2) in zip(h_di, h_dp):
        diff_lines.append(f"{x:.4f} {d1:.5f} {d2:.5f}")
    (out_dir / "plot_data_boot_diff.dat").write_text("\n".join(diff_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce bounded-interval benchmark statistical audit.")
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "data" / "synthetic_interval_benchmarks.json",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "outputs",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--boot-reps", type=int, default=DEFAULT_BOOT_REPS)
    parser.add_argument("--perm-reps", type=int, default=DEFAULT_PERM_REPS)
    args = parser.parse_args()

    summary = run_analysis(args.data, args.out_dir, args.seed, args.boot_reps, args.perm_reps)
    pf = summary["pooled_fixed_weight"]
    bp = summary["bootstrap_and_permutation"]
    ma = summary["meta_analysis_contrast_iv"]
    print(f"Data SHA-256: {summary['data_sha256']}")
    print(f"Pooled GPR mean:  {pf['gpr_mean']:.6f} (stratified SE {pf['se_gpr_stratified']:.6f})")
    print(f"Pooled PLHS mean: {pf['plhs_mean']:.6f} (stratified SE {pf['se_plhs_stratified']:.6f})")
    print(f"PLHS stratified bootstrap 95% CI: [{bp['plhs_pooled_pct_ci95'][0]:.4f}, {bp['plhs_pooled_pct_ci95'][1]:.4f}]")
    print(f"Diff (GPR-PLHS) pooled: +{pf['diff_gpr_minus_plhs']:.6f} ({pf['pct_reduction']:.2f}% reduction)")
    print(f"  Stratified bootstrap indep 95% CI: [{bp['diff_pooled_indep_pct_ci95'][0]:+.4f}, {bp['diff_pooled_indep_pct_ci95'][1]:+.4f}]")
    print(f"  Stratified Welch t={pf['stratified_welch_t']:.3f} (df={pf['stratified_welch_df']:.1f}, p={pf['stratified_welch_p_two_sided']:.4f})")
    print(f"  Within-width permutation two-sided p={bp['perm_pooled_two_sided_p']:.4f}")
    print(f"  Unverified index-paired bootstrap 95% CI: [{bp['unverified_diff_pooled_paired_pct_ci95'][0]:+.4f}, {bp['unverified_diff_pooled_paired_pct_ci95'][1]:+.4f}]")
    print(f"  Contrast IV fixed-effect diff: +{ma['delta_iv']:.4f} (SE {ma['se_iv']:.4f}, Q={ma['cochran_Q_diff']:.3f}, p_Q={ma['p_Q_diff']:.3f}, I2={ma['I2_diff_pct']:.1f}%)")
    print(f"Rounding discrepancies found: {summary['accounting_audit']['rounding_discrepancies']}")


if __name__ == "__main__":
    main()
