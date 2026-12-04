"""Generate PGFPlots `.dat` data files and auto-formatted LaTeX summary tables directly
from verified JSON outputs in `data/results/` and `data/original_stage12/`.

Zero matplotlib dependency: all figures compile natively as vector graphics via
LaTeX + pgfplots using identical body typography.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "paper" / "figures"
TAB_DIR = REPO_ROOT / "paper" / "tables"


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100.0:.{digits}f}"


def ci_str(ci: list[float], digits: int = 1) -> str:
    return f"[{ci[0]*100:.{digits}f}, {ci[1]*100:.{digits}f}]"


def write_dat(path: Path, header: list[str], rows: list[list[str | int | float]]) -> None:
    lines = [" ".join(header)]
    for row in rows:
        lines.append(" ".join(str(v) for v in row))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    frozen = json.loads((REPO_ROOT / "data" / "results" / "frozen_repro_and_diagnostics.json").read_text())
    matched = json.loads((REPO_ROOT / "data" / "results" / "matched_control_results.json").read_text())
    orig_extreme = json.loads((REPO_ROOT / "data" / "original_stage12" / "stage2_extreme_stress.json").read_text())
    orig_logscale = json.loads((REPO_ROOT / "data" / "original_stage12" / "stage2_logscale_results.json").read_text())

    # ==================================================================
    # Figure 1 Data: Fresh-seed width extrapolation (fixed K=6/4 rule vs bit acc)
    # ==================================================================
    widths_plot = [
        (16, "16"),
        (32, "32"),
        (48, "48"),
        (64, "64"),
        (128, "128"),
        (256, "256_secp256k1"),
        (257, "256_rand8"),  # plotted side-by-side or separately
    ]
    rows_f1 = []
    for x_idx, (w_num, wkey) in enumerate(widths_plot):
        row = [x_idx, w_num, wkey]
        for arm in ("Full_LoopedCarry", "Ablation_ClampedStepEmb", "Ablation_NoShortConv", "Ablation_NonLooped"):
            k_rule = "K=6" if arm != "Ablation_NonLooped" else "K=4"
            cell = frozen["repro_fresh_random"][arm][wkey][k_rule]
            row.extend([
                round(cell["exact_acc"] * 100.0, 2),
                round(cell["bit_acc"] * 100.0, 2),
                round((cell["exact_acc"] - cell["exact_wilson_95"][0]) * 100.0, 2),
                round((cell["exact_wilson_95"][1] - cell["exact_acc"]) * 100.0, 2),
            ])
        rows_f1.append(row)
    write_dat(
        FIG_DIR / "width_extrap_fixed_rule.dat",
        [
            "idx", "width", "label",
            "full_ex", "full_bit", "full_lo", "full_hi",
            "clamp_ex", "clamp_bit", "clamp_lo", "clamp_hi",
            "nosc_ex", "nosc_bit", "nosc_lo", "nosc_hi",
            "nonloop_ex", "nonloop_bit", "nonloop_lo", "nonloop_hi",
        ],
        rows_f1,
    )

    # ==================================================================
    # Figure 2 Data: Adversarial carry scaling across K (w64_L48 + w128_L96)
    # ==================================================================
    k_vals = [2, 4, 8, 12, 16, 24]
    rows_f2 = []
    nosc_ref = orig_logscale["unscaled_reference"]["adversarial_carries"]
    for k in k_vals:
        kk = f"K={k}"
        full_64 = orig_extreme["adversarial_carries"]["Full_LoopedCarry"]["w64_L48"][kk]["exact_acc"] * 100
        clamp_64 = orig_extreme["adversarial_carries"]["Ablation_ClampedStepEmb"]["w64_L48"][kk]["exact_acc"] * 100
        nosc_64 = orig_extreme["adversarial_carries"]["Ablation_NoShortConv"]["w64_L48"][kk]["exact_acc"] * 100
        nosc_36 = orig_extreme["adversarial_carries"]["Ablation_NoShortConv"]["w48_L36"][kk]["exact_acc"] * 100
        nosc_96 = nosc_ref["w128_L96"][kk]["exact_acc"] * 100
        nonloop_64 = orig_extreme["adversarial_carries"]["Ablation_NonLooped"]["w64_L48"]["K=4"]["exact_acc"] * 100
        rows_f2.append([
            k,
            round(full_64, 2),
            round(clamp_64, 2),
            round(nosc_36, 2),
            round(nosc_64, 2),
            round(nosc_96, 2),
            round(nonloop_64, 2),
        ])
    write_dat(
        FIG_DIR / "adversarial_k_scaling.dat",
        ["K", "full_w64", "clamp_w64", "nosc_w48", "nosc_w64", "nosc_w128", "nonloop_w64"],
        rows_f2,
    )

    # ==================================================================
    # Figure 3 Data: (K, S, R) latency vs exact-word accuracy
    # ==================================================================
    ksr_order = [
        ("K4_S1_R0", "K4,S1,R0"),
        ("K8_S1_R0", "K8,S1,R0"),
        ("K16_S1_R0", "K16,S1,R0"),
        ("K8_S2_R0_forced", "K8,S2,R0"),
        ("K4_S4_R0_forced", "K4,S4,R0"),
        ("K4_S1_R3", "K4,S1,R3"),
        ("K16_S1_R1", "K16,S1,R1"),
    ]
    rows_f3 = []
    for idx, (cfg_k, short_lbl) in enumerate(ksr_order):
        nosc_adv = frozen["ksr_separation"]["Ablation_NoShortConv"]["adv_w64_L48"][cfg_k]
        full_128 = frozen["ksr_separation"]["Full_LoopedCarry"]["rand_w128"][cfg_k]
        clamp_256 = frozen["ksr_separation"]["Ablation_ClampedStepEmb"]["rand_w256_secp256k1"][cfg_k]
        rows_f3.append([
            idx,
            short_lbl,
            round(nosc_adv["wall_ms_per_256"], 2),
            round(nosc_adv["exact_acc"] * 100.0, 2),
            round(full_128["wall_ms_per_256"], 2),
            round(full_128["exact_acc"] * 100.0, 2),
            round(clamp_256["wall_ms_per_256"], 2),
            round(clamp_256["exact_acc"] * 100.0, 2),
        ])
    write_dat(
        FIG_DIR / "ksr_budget_tradeoff.dat",
        ["idx", "cfg", "nosc_adv_ms", "nosc_adv_acc", "full_128_ms", "full_128_acc", "clamp_256_ms", "clamp_256_acc"],
        rows_f3,
    )

    # ==================================================================
    # Figure 4 Data: Matched 3-seed control (Diffusion+T2T vs Direct Sum-Bit CE)
    # ==================================================================
    seeds = matched["protocol"]["seeds"]
    rows_f4 = []
    for idx, wkey in enumerate(["32", "48", "64", "128", "256_secp256k1", "256_rand8"]):
        row = [idx, wkey]
        for arch in ("Full_LoopedCarry", "Ablation_NoShortConv"):
            for obj in ("diffusion_t2t", "direct_sum"):
                s = matched["seed_summaries"][f"{arch}__{obj}"]["random_K6"][wkey]["exact"]
                row.extend([round(s["mean"] * 100.0, 2), round(s["std"] * 100.0, 2)])
        rows_f4.append(row)
    write_dat(
        FIG_DIR / "matched_control_random.dat",
        [
            "idx", "wkey",
            "full_diff_m", "full_diff_sd", "full_dir_m", "full_dir_sd",
            "nosc_diff_m", "nosc_diff_sd", "nosc_dir_m", "nosc_dir_sd",
        ],
        rows_f4,
    )

    # ==================================================================
    # LaTeX Table: Matched 3-Seed Control Per-Seed & Mean±Std Summary
    # ==================================================================
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Strictly matched causal control: joint masked diffusion + T2T (\texttt{diffusion\_t2t}) vs.\ direct all-mask sum-bit cross-entropy (\texttt{direct\_sum}) across three independent seeds ($2026, 2027, 2028$), plus single-seed \texttt{mask\_only} ($\text{self\_correct\_prob}=0$). Every matched pair shares bit-identical initial weights (\texttt{initial\_param\_sha256}) and identical training batches (\texttt{batch\_stream\_sha256}). Random widths use the prespecified fixed policy $K{=}6, S{=}1, R{=}0$ on fresh locked operand seeds ($n{=}512$); adversarial \texttt{w64\_L48} uses $K{=}24$ ($n{=}256$); EC32 reports affine-equivalent Jacobian doubling ($n{=}32$, $K{=}6$, $R{=}0$).}",
        r"\label{tab:matched_control}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Arch & Objective & Seed & Sup.\% & $w{=}64$ & $w{=}128$ & \texttt{secp256k1} & \texttt{rand256} (8p) & Adv \texttt{w64\_L48} & EC32 $[2]P$ \\",
        r"\midrule",
    ]
    for arch_idx, arch in enumerate(["Full_LoopedCarry", "Ablation_NoShortConv"]):
        short_arch = r"\texttt{Full}" if arch == "Full_LoopedCarry" else r"\texttt{NoShortConv}"
        for obj in ("diffusion_t2t", "direct_sum", "mask_only"):
            obj_lbl = {
                "diffusion_t2t": r"\texttt{diff+T2T}",
                "direct_sum": r"\texttt{direct\_sum}",
                "mask_only": r"\texttt{mask\_only}",
            }[obj]
            run_seeds = [matched["protocol"]["seeds"][0]] if obj == "mask_only" else seeds
            for s in run_seeds:
                rk = f"{arch}__{obj}__seed{s}"
                if rk not in matched["runs"]:
                    continue
                r = matched["runs"][rk]
                ti = r["train_info"]
                ev = r["eval"]
                w64 = ev["random_widths"]["64"]["K=6"]["exact_acc"] * 100
                w128 = ev["random_widths"]["128"]["K=6"]["exact_acc"] * 100
                w256s = ev["random_widths"]["256_secp256k1"]["K=6"]["exact_acc"] * 100
                w256r = ev["random_widths"]["256_rand8"]["K=6"]["exact_acc"] * 100
                adv64 = ev["adversarial_carries"]["w64_L48"]["K=24"]["exact_acc"] * 100
                ec32 = ev["composed_ec"]["R=0"]["32"]["jac_dbl"]["hits"]
                tex_lines.append(
                    f"{short_arch} & {obj_lbl} & {s} & {ti['mean_supervised_bit_frac']*100:.1f} & "
                    f"{w64:.1f} & {w128:.1f} & {w256s:.1f} & {w256r:.1f} & {adv64:.1f} & {ec32}/32 \\\\"
                )
            if obj in ("diffusion_t2t", "direct_sum"):
                ss = matched["seed_summaries"][f"{arch}__{obj}"]
                tex_lines.append(
                    f"\\rowcolor{{black!4}} {short_arch} & {obj_lbl} & \\textbf{{Mean$\\pm$SD}} & "
                    f"{ss['mean_supervised_bit_frac']['mean']*100:.1f} & "
                    f"{ss['random_K6']['64']['exact']['mean']*100:.1f}$\\pm${ss['random_K6']['64']['exact']['std']*100:.1f} & "
                    f"{ss['random_K6']['128']['exact']['mean']*100:.1f}$\\pm${ss['random_K6']['128']['exact']['std']*100:.1f} & "
                    f"{ss['random_K6']['256_secp256k1']['exact']['mean']*100:.1f}$\\pm${ss['random_K6']['256_secp256k1']['exact']['std']*100:.1f} & "
                    f"{ss['random_K6']['256_rand8']['exact']['mean']*100:.1f}$\\pm${ss['random_K6']['256_rand8']['exact']['std']*100:.1f} & "
                    f"{ss['adversarial_K24']['w64_L48']['exact']['mean']*100:.1f}$\\pm${ss['adversarial_K24']['w64_L48']['exact']['std']*100:.1f} & "
                    f"{ss['ec32_R0_jac_dbl']['mean']*100:.1f}$\\pm${ss['ec32_R0_jac_dbl']['std']*100:.1f}\\% \\\\"
                )
        if arch_idx == 0:
            tex_lines.append(r"\midrule")

    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    (TAB_DIR / "matched_control_table.tex").write_text("\n".join(tex_lines) + "\n")
    print("Generated PGFPlots .dat files in paper/figures/ and table in paper/tables/.")


if __name__ == "__main__":
    main()
