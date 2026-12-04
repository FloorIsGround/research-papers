#!/usr/bin/env python3
"""Generate LaTeX tables, macros, and PGFPlots .dat files directly from verified results JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "data" / "results"
OUT_DIR = ROOT / "paper" / "generated"


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}\\%"


def pct_num(x: float) -> float:
    return round(100.0 * x, 2)


def fmt_ci(ci: list[float]) -> str:
    return f"[{100.0 * ci[0]:.1f}\\%, {100.0 * ci[1]:.1f}\\%]"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "$< 10^{-4}$"
    if p < 0.001:
        return f"${p:.4f}$"
    return f"${p:.3f}$"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = json.loads((RESULTS_DIR / "summary_stats.json").read_text(encoding="utf-8"))
    hist: dict[str, Any] = json.loads((RESULTS_DIR / "historical_audit.json").read_text(encoding="utf-8"))
    primary_recs: dict[str, list[dict[str, Any]]] = json.loads(
        (RESULTS_DIR / "primary_seeds.json").read_text(encoding="utf-8")
    )

    prim = stats["primary_summary"]
    abls = stats["ablation_summary"]
    paired = stats["paired_mcnemar_tests_vs_K3_baseline"]
    fisher = stats["fisher_exact_tests_across_K"]
    k2_ceil = stats["k2_theoretical_ceiling"]
    restarts = stats["certificate_guided_restart_analysis"]

    # 1. PGFPlots data: primary K in {2,3,4,5}
    primary_dat = ["K idx rate lo_err hi_err cp_lo_err cp_hi_err w256_rate"]
    for idx, K in enumerate((2, 3, 4, 5), start=1):
        s = prim[f"K={K}"]
        r = pct_num(s["certified_rate"])
        w_lo, w_hi = pct_num(s["wilson_95_ci"][0]), pct_num(s["wilson_95_ci"][1])
        cp_lo, cp_hi = pct_num(s["clopper_pearson_95_ci"][0]), pct_num(s["clopper_pearson_95_ci"][1])
        w256 = pct_num(s["w256_all_exact_count"] / s["n_seeds"])
        primary_dat.append(
            f"{K} {idx} {r:.2f} {max(0.0, r - w_lo):.2f} {max(0.0, w_hi - r):.2f} "
            f"{max(0.0, r - cp_lo):.2f} {max(0.0, cp_hi - r):.2f} {w256:.2f}"
        )
    (OUT_DIR / "rates_primary.dat").write_text("\n".join(primary_dat) + "\n", encoding="utf-8")

    # 2. PGFPlots data: K=3 ablations
    abl_order = [
        ("Baseline (Curr+30\\%)", prim["K=3"]),
        ("Curr + 0\\% Stress", abls["K3_curr_on_stress0"]),
        ("No Curr + 30\\% Stress", abls["K3_curr_off_stress30"]),
        ("No Curr + 0\\% Stress", abls["K3_curr_off_stress0"]),
        ("Hard STE", abls["K3_hard_ste"]),
        ("MLP-Only Compose", abls["K3_compose_mlp_only"]),
        ("Bilinear-Only Compose", abls["K3_compose_bilinear_only"]),
    ]
    abl_dat = ["idx rate lo_err hi_err cp_lo_err cp_hi_err"]
    for idx, (_label, s) in enumerate(abl_order, start=1):
        r = pct_num(s["certified_rate"])
        w_lo, w_hi = pct_num(s["wilson_95_ci"][0]), pct_num(s["wilson_95_ci"][1])
        cp_lo, cp_hi = pct_num(s["clopper_pearson_95_ci"][0]), pct_num(s["clopper_pearson_95_ci"][1])
        abl_dat.append(
            f"{idx} {r:.2f} {max(0.0, r - w_lo):.2f} {max(0.0, w_hi - r):.2f} "
            f"{max(0.0, r - cp_lo):.2f} {max(0.0, cp_hi - r):.2f}"
        )
    (OUT_DIR / "rates_ablations.dat").write_text("\n".join(abl_dat) + "\n", encoding="utf-8")

    # 3. Generate LaTeX macros and tables
    lines: list[str] = ["% Auto-generated from data/results/summary_stats.json (do not hand-edit)."]

    env = stats["environment"]
    lines.append(f"\\newcommand{{\\NumSeeds}}{{{stats['protocol']['n_seeds_per_arm']}}}")
    lines.append(f"\\newcommand{{\\TrainSteps}}{{{stats['protocol']['steps']}}}")
    lines.append(f"\\newcommand{{\\TorchVer}}{{{env['torch_version']}}}")
    lines.append(f"\\newcommand{{\\GpuName}}{{{env['cuda_device_name'] or 'CPU'}}}")
    lines.append(f"\\newcommand{{\\KTwoCeilWTwelve}}{{{k2_ceil['W12']['exact_percent']:.2f}\\%}}")
    lines.append(f"\\newcommand{{\\KTwoCeilWThirtyTwo}}{{{k2_ceil['W32']['exact_percent']:.2f}\\%}}")

    # Summary macros for prose
    for K, word in ((2, "Two"), (3, "Three"), (4, "Four"), (5, "Five")):
        s = prim[f"K={K}"]
        lines.append(f"\\newcommand{{\\CertCountK{word}}}{{{s['certified_count']}/{s['n_seeds']}}}")
        lines.append(f"\\newcommand{{\\CertRateK{word}}}{{{pct(s['certified_rate'])}}}")
        lines.append(f"\\newcommand{{\\WilsonK{word}}}{{{fmt_ci(s['wilson_95_ci'])}}}")
        lines.append(f"\\newcommand{{\\CPK{word}}}{{{fmt_ci(s['clopper_pearson_95_ci'])}}}")
        lines.append(f"\\newcommand{{\\ParamsK{word}}}{{{s['param_count']:,}}}")

    total_cert = sum(s["certified_count"] for s in prim.values()) + sum(s["certified_count"] for s in abls.values())
    total_cert_errs = sum(s["certified_with_any_eval_error"] for s in prim.values()) + sum(
        s["certified_with_any_eval_error"] for s in abls.values()
    )
    total_w256_nocert = sum(s["w256_exact_without_certificate"] for s in prim.values()) + sum(
        s["w256_exact_without_certificate"] for s in abls.values()
    )
    total_red_reach = sum(s["certified_with_redundant_reachable_states"] for s in prim.values())
    total_raw_nonassoc = sum(s["certified_with_raw_nonassociative_table"] for s in prim.values())

    lines.append(f"\\newcommand{{\\TotalRunsAll}}{{300}}")
    lines.append(f"\\newcommand{{\\TotalCertifiedAll}}{{{total_cert}}}")
    lines.append(f"\\newcommand{{\\TotalCertifiedEvalErrors}}{{{total_cert_errs}}}")
    lines.append(f"\\newcommand{{\\TotalWTwoFiftySixNoCert}}{{{total_w256_nocert}}}")
    lines.append(f"\\newcommand{{\\TotalRedundantReachCertified}}{{{total_red_reach}}}")
    lines.append(f"\\newcommand{{\\TotalRawNonAssocCertified}}{{{total_raw_nonassoc}}}")

    # Primary table
    prim_rows: list[str] = []
    for K in (2, 3, 4, 5):
        s = prim[f"K={K}"]
        min_m = "n/a" if s["min_certified_margin"] is None else f"{s['min_certified_margin']:.3f}"
        med_m = "n/a" if s["median_certified_margin"] is None else f"{s['median_certified_margin']:.3f}"
        prim_rows.append(
            f"$K={K}$ & {s['param_count']:,} & {s['certified_count']}/{s['n_seeds']} ({pct(s['certified_rate'])}) & "
            f"{fmt_ci(s['wilson_95_ci'])} & {fmt_ci(s['clopper_pearson_95_ci'])} & "
            f"{s['w256_all_exact_count']}/{s['n_seeds']} & "
            f"{s['certified_with_redundant_reachable_states']} & {min_m} / {med_m} & {s['mean_train_s']:.2f}s \\\\"
        )
    lines.append("\\newcommand{\\PrimaryResultsRows}{%\n" + "\n".join(prim_rows) + "\n}")

    # Ablation table
    abl_table_specs = [
        ("Baseline (Curr + 30\\% stress, annealed, bil.+MLP)", prim["K=3"], None),
        ("Curriculum ON, 0\\% stress (uniform)", abls["K3_curr_on_stress0"], paired["K=3_baseline_vs_K3_curr_on_stress0"]),
        ("Curriculum OFF (fixed $W=12$), 30\\% stress", abls["K3_curr_off_stress30"], paired["K=3_baseline_vs_K3_curr_off_stress30"]),
        ("Curriculum OFF (fixed $W=12$), 0\\% stress", abls["K3_curr_off_stress0"], paired["K=3_baseline_vs_K3_curr_off_stress0"]),
        ("Hard STE bottleneck (annealed backward)", abls["K3_hard_ste"], paired["K=3_baseline_vs_K3_hard_ste"]),
        ("MLP-only compose cell (no bilinear)", abls["K3_compose_mlp_only"], paired["K=3_baseline_vs_K3_compose_mlp_only"]),
        ("Bilinear-only compose cell (no MLP)", abls["K3_compose_bilinear_only"], paired["K=3_baseline_vs_K3_compose_bilinear_only"]),
    ]
    abl_rows: list[str] = []
    for label, s, pt in abl_table_specs:
        if pt is None:
            disc = "n/a"
            pval = "n/a"
        else:
            disc = f"{pt['baseline_only']}:{pt['ablation_only']}"
            pval = fmt_p(pt["mcnemar_exact_two_sided_p"])
        abl_rows.append(
            f"{label} & {s['param_count']:,} & {s['certified_count']}/{s['n_seeds']} ({pct(s['certified_rate'])}) & "
            f"{fmt_ci(s['clopper_pearson_95_ci'])} & {s['w256_all_exact_count']}/{s['n_seeds']} & {disc} & {pval} \\\\"
        )
    lines.append("\\newcommand{\\AblationResultsRows}{%\n" + "\n".join(abl_rows) + "\n}")

    # Failure taxonomy table across primary K
    all_statuses = [
        ("certified_pass", "Certified pass"),
        ("encoder_collision", "Encoder collision"),
        ("homomorphism_failure", "Homomorphism failure"),
        ("decoder_contract_failure", "Decoder contract failure"),
        ("boundary_contract_failure", "Boundary contract failure"),
        ("margin_or_tie_failure", "Margin / tie failure"),
    ]
    tax_rows: list[str] = []
    for key, label in all_statuses:
        counts = [str(prim[f"K={K}"]["failure_taxonomy"].get(key, 0)) for K in (2, 3, 4, 5)]
        tax_rows.append(f"{label} & " + " & ".join(counts) + " \\\\")
    lines.append("\\newcommand{\\TaxonomyRows}{%\n" + "\n".join(tax_rows) + "\n}")

    # Fisher exact p-values across K
    lines.append(f"\\newcommand{{\\FisherThreeFour}}{{{fmt_p(fisher['K=3_vs_K=4']['fisher_exact_two_sided_p'])}}}")
    lines.append(f"\\newcommand{{\\FisherThreeFive}}{{{fmt_p(fisher['K=3_vs_K=5']['fisher_exact_two_sided_p'])}}}")
    lines.append(f"\\newcommand{{\\FisherFourFive}}{{{fmt_p(fisher['K=4_vs_K=5']['fisher_exact_two_sided_p'])}}}")

    # Certificate-guided restart analysis rows
    rest_rows: list[str] = []
    for K in (3, 4, 5):
        r = restarts[f"K={K}"]
        exp_r = "n/a" if r["expected_restarts_until_first_certified"] is None else f"{r['expected_restarts_until_first_certified']:.2f}"
        rest_rows.append(
            f"$K={K}$ & {pct(r['single_seed_rate'])} & {pct(r['prob_at_least_one_certified_in_3_restarts'])} & "
            f"{pct(r['prob_at_least_one_certified_in_5_restarts'])} & {exp_r} \\\\"
        )
    lines.append("\\newcommand{\\RestartBudgetRows}{%\n" + "\n".join(rest_rows) + "\n}")

    # Cross-runtime verification rows
    cr_rows: list[str] = []
    for ckpt_label, backends in stats["cross_runtime_verification"].items():
        pretty = ckpt_label.replace("_", " ")
        cells = []
        for bk in ("cpu_fp32", "cpu_bf16", "cuda_fp32", "cuda_bf16"):
            if bk in backends:
                b = backends[bk]
                status = "Pass" if b["certificate_passed"] else "Fail"
                cells.append(f"{status} ($m={b['global_relevant_min_margin']:.2f}$, {b['W256_stress_exact']})")
            else:
                cells.append("n/a")
        cr_rows.append(f"{pretty} & " + " & ".join(cells) + " \\\\")
    lines.append("\\newcommand{\\CrossRuntimeRows}{%\n" + "\n".join(cr_rows) + "\n}")

    # Historical audit rows
    hist_rows: list[str] = []
    for K in (2, 3, 4, 5):
        h = hist["part_3b_historical_audit"][f"K={K}"]
        id_str = "Yes" if h["raw_has_two_sided_identity"] else "No"
        homo_str = "Yes" if h["homomorphism_on_R_verified"] else "No"
        hist_rows.append(
            f"$K={K}$ & {h['restart_used']} & {h['W256_exact_reported']} & {h['W256_ripple_kill_reported']} & "
            f"{len(h['reachable_states'])} & {id_str} & {homo_str} & No (omitted) \\\\"
        )
    lines.append("\\newcommand{\\HistoricalAuditRows}{%\n" + "\n".join(hist_rows) + "\n}")

    # K=2 empirical vs theoretical ceiling macros
    k2_w12_emp = prim["K=2"]["mean_W12_acc"]
    k2_w256_emp = prim["K=2"]["mean_W256_acc"]
    lines.append(f"\\newcommand{{\\KTwoEmpWTwelve}}{{{pct(k2_w12_emp)}}}")
    lines.append(f"\\newcommand{{\\KTwoEmpWTwoFiftySix}}{{{pct(k2_w256_emp)}}}")

    (OUT_DIR / "tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated LaTeX macros/tables and PGFPlots data in {OUT_DIR}")


if __name__ == "__main__":
    main()
