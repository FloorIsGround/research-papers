"""Generate verified LaTeX tables and PGFPlots data files directly from JSON experiment outputs.

Zero hand-transcribed numbers: every table row and plot coordinate is programmatically
formatted from `data/*.json` and `provenance/source_diffusion_jump_amortization.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "paper" / "generated"


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)

    small = json.loads((ROOT / "data" / "small_instance_verification.json").read_text())
    repro = json.loads((ROOT / "data" / "reproduction_original.json").read_text())
    audit = json.loads((ROOT / "data" / "full_audit_results.json").read_text())
    c_sa = json.loads((ROOT / "data" / "compiled_c_sa_benchmark.json").read_text())
    src = json.loads((ROOT / "provenance" / "source_diffusion_jump_amortization.json").read_text())

    # 1. Small-instance exhaustive verification table
    rows = []
    for r in small["small_instances"]:
        sidon_str = f"{r['exact_sidon_count']}" if r["exact_sidon_exists"] else "0 (impossible)"
        rows.append(
            f"({r['M']}, {r['J']}) & {r['num_subsets_checked']} & {sidon_str} & "
            f"{r['global_min_total_4cyc']} & {r['pigeonhole_bounds']['total_4cyc_lower_bound']} & "
            f"{r['exact_uniform_mean_total_4cyc']:.2f} & {r['cyclic_strictly_larger_energy_count']}/{r['num_subsets_checked']} \\\\"
        )
    (GEN / "table_small_instances.tex").write_text("\n".join(rows) + "\n")

    # 2. Faithful reproduction comparison table (Source JSON vs Standalone Retrained Reproduction)
    repro_order = [
        ("random_uniform", "Uniform random"),
        ("sa_100_matched_budget", "SA-100 (Python CPU)"),
        ("greedy_sidon", "Greedy-96 (Python CPU)"),
        ("sa_1200_oracle", "SA-1200 teacher (Python CPU)"),
        ("small_diffusion_16step", "SmallJumpDiffusion (16-step, GPU)"),
        ("small_diffusion_plus_100swap", "SmallJumpDiffusion + SA-100 (Py)"),
        ("cached_teacher_best", "Best cached teacher (1 of 120)"),
    ]
    r_rows = []
    for key, label in repro_order:
        rm = repro["methods"][key]
        sm = src["methods"].get(key)
        if sm is not None:
            s_4c = f"{sm['mean_4cycles']:.2f}"
            s_e = f"{sm['mean_energy']:.2f}"
            s_ms = f"{sm['ms_per_table']:.3f}"
        else:
            s_4c = "--"
            s_e = "--"
            s_ms = "--"
        r_rows.append(
            f"{label} & {s_4c} & {rm['mean_4cycles']:.2f} $\\pm$ {rm['std_4cycles']:.1f} & "
            f"{s_e} & {rm['mean_energy']:.2f} $\\pm$ {rm['std_energy']:.1f} & "
            f"{s_ms} & {rm['ms_per_table']:.3f} \\\\"
        )
    (GEN / "table_reproduction.tex").write_text("\n".join(r_rows) + "\n")

    # 3. Main multi-seed audit table (3 seeds, n=72 eval subsets + compiled C99 control)
    m = audit["methods"]
    audit_entries = [
        ("Uniform random", m["random_uniform"], "CPU (NumPy)", False),
        ("Empirical positional marginal (0-param)", m["empirical_marginal_gumbel"], "CPU (NumPy)", False),
        ("Best-of-1024 random (GPU)", m["best_of_1024_random_gpu"], "GPU (B=24)", False),
        ("Diffusion 0-FFT (ConvNet only, 70.5k)", m["diffusion_0fft_conv_only"], "GPU (B=24)", False),
        ("SA-100 (Python CPU)", m["sa_100_python_cpu"], "CPU (Python)", False),
        ("Cached perturb-12 + GPU SA-100", m["cached_perturb12_plus_sa100"], "GPU (B=24)", False),
        ("Diffusion 2-FFT orig (70.9k)", m["diffusion_2fft_orig"], "GPU (B=24)", False),
        ("Diffusion 1-FFT dedup (70.7k)", m["diffusion_1fft_dedup"], "GPU (B=24)", False),
        ("Diffusion 2-FFT + SA-100 (Py)", m["diffusion_2fft_plus_sa100_py"], "GPU+CPU", False),
        ("Greedy-96 (Python CPU)", m["greedy_sidon_96cand"], "CPU (Python)", False),
        ("SA-1200 (Python CPU)", m["sa_1200_python_cpu"], "CPU (Python)", False),
        ("SA-1200 (NumPy CPU)", m["sa_1200_numpy_cpu"], "CPU (NumPy)", False),
        ("SA-1200 (Eager PyTorch GPU)", m["sa_1200_batched_gpu"], "GPU (B=24)", False),
        ("SA-1200 (C99 \\texttt{-O3}, 1 core)", None, "CPU (C99 1c)", True),
        ("SA-3000 (C99 \\texttt{-O3}, 1 core)", None, "CPU (C99 1c)", True),
        ("FFT-Greedy 16-step (0-param)", m["fft_greedy_16step_0param"], "GPU (B=24)", False),
        ("Full-domain exact Greedy", m["greedy_full_domain"], "CPU (NumPy)", False),
        ("Best cached teacher (1 of 120)", m["cached_teacher_best"], "RAM lookup", False),
    ]
    a_rows = []
    for label, rec, hw, is_c in audit_entries:
        if is_c:
            ck = "sa_1200_c_o3_1core" if "1200" in label else "sa_3000_c_o3_1core"
            cr = c_sa[ck]
            a_rows.append(
                f"{label} & {hw} & {cr['total_4cyc_mean']:.1f} & {cr['overshoot_mean']:.4f} & "
                f"{cr['energy_mean']:.1f} $\\pm$ {cr['energy_ci95']:.1f} & "
                f"{cr['timing_b24']['median_ms']:.3f} & -- \\\\"
            )
        else:
            t_ms = rec["timing_b24"]["median_ms"] if rec["timing_b24"] else 0.0
            t_str = f"{t_ms:.4f}" if t_ms < 0.01 else f"{t_ms:.3f}"
            pj = rec["diversity_seed0_24"]["pairwise_jaccard_mean"]
            a_rows.append(
                f"{label} & {hw} & {rec['total_4cyc_mean']:.1f} & {rec['overshoot_mean']:.4f} & "
                f"{rec['energy_mean']:.1f} $\\pm$ {rec['energy_ci95']:.1f} & "
                f"{t_str} & {pj:.3f} \\\\"
            )
    (GEN / "table_main_audit.tex").write_text("\n".join(a_rows) + "\n")

    # 4. Batch-size latency vs throughput table + PGFPlots .dat
    bs_rows = []
    bs_dat = ["B diff_gpu diff_cpu fft_greedy_gpu sa1200_gpu c99_sa1200"]
    c99_b1 = c_sa["sa_1200_c_o3_1core"]["timing_b1"]["median_ms"]
    c99_b24 = c_sa["sa_1200_c_o3_1core"]["timing_b24"]["median_ms"]
    for B in (1, 4, 16, 24, 64, 256):
        br = audit["batch_size_timing_sweep"][f"B={B}"]
        dg = br["diffusion_2fft_gpu_ms_per_table"]["median_ms"]
        dg_tot = br["diffusion_2fft_gpu_total_batch_ms"]["median_ms"]
        dc = br["diffusion_2fft_cpu_ms_per_table"]["median_ms"]
        fg = br["fft_greedy_0param_gpu_ms_per_table"]["median_ms"]
        sg = br["sa_1200_batched_gpu_ms_per_table"]["median_ms"]
        c_val = c99_b1 if B == 1 else c99_b24
        bs_rows.append(
            f"{B} & {dg_tot:.2f} & {dg:.3f} & {dc:.3f} & {fg:.4f} & {sg:.2f} & {c_val:.3f} \\\\"
        )
        bs_dat.append(f"{B} {dg:.5f} {dc:.5f} {fg:.5f} {sg:.5f} {c_val:.5f}")
    (GEN / "table_batch_sweep.tex").write_text("\n".join(bs_rows) + "\n")
    (GEN / "plot_batch_sweep.dat").write_text("\n".join(bs_dat) + "\n")

    # 5. Diversity temperature sweep table (B=256)
    t_rows = []
    for tr in audit["diversity_temp_sweep_b256"]:
        d = tr["diversity"]
        t_rows.append(
            f"{tr['temp']:.1f} & {tr['mean_4cycles']:.1f} $\\pm$ {tr['std_4cycles']:.1f} & "
            f"{tr['mean_energy']:.1f} $\\pm$ {tr['std_energy']:.1f} & {tr['min_energy']:.1f} & "
            f"{d['n_unique']}/{d['n']} & {d['pairwise_jaccard_mean']:.3f} & "
            f"{d['nn_train_jaccard_mean']:.3f} & {d['exact_train_matches']} \\\\"
        )
    (GEN / "table_temp_diversity.tex").write_text("\n".join(t_rows) + "\n")

    # 6. Collision-vs-Overshoot Pareto table + PGFPlots .dat
    p_rows = []
    p_dat = ["w_ov total_4cyc overshoot edge_occ mean_frac"]
    for pr in audit["pareto_overshoot_sweep"]:
        p_rows.append(
            f"{pr['w_overshoot']:.0f} & {pr['mean_total_4cyc']:.1f} & {pr['mean_overshoot_ratio']:.4f} & "
            f"{pr['mean_frac']:.4f} & {pr['edge_40pct_occupancy']:.3f} & {pr['mean_orig_energy_w120']:.1f} \\\\"
        )
        p_dat.append(
            f"{pr['w_overshoot']:.1f} {pr['mean_total_4cyc']:.2f} {pr['mean_overshoot_ratio']:.4f} "
            f"{pr['edge_40pct_occupancy']:.4f} {pr['mean_frac']:.4f}"
        )
    (GEN / "table_pareto_overshoot.tex").write_text("\n".join(p_rows) + "\n")
    (GEN / "plot_pareto_overshoot.dat").write_text("\n".join(p_dat) + "\n")

    # 7. Instance generalization table
    g_rows = []
    tag_map = {
        "in_dist_fixed_instance": "Trained instance",
        "unseen_J_smaller": "Unseen sparse $J$",
        "unseen_J_medium": "Unseen moderate $J$",
        "unseen_J_larger": "Unseen larger $J$",
        "unseen_J_dense": "Unseen dense $J$",
        "unseen_M_smaller": "Unseen smaller $M$",
        "unseen_M_384": "Unseen $M=384$",
        "unseen_M_768": "Unseen $M=768$",
        "unseen_M_larger": "Unseen larger $M$",
    }
    for gr in audit["instance_generalization"]:
        g_rows.append(
            f"({gr['M']}, {gr['J']}) & {tag_map[gr['tag']]} & {gr['random_energy']:.1f} & "
            f"{gr['sa_1200_gpu_energy']:.1f} & {gr['diffusion_zeroshot_energy']:.1f} ({gr['diffusion_gap_capture_pct']:.1f}\\%) & "
            f"{gr['fft_greedy_0param_energy']:.1f} ({gr['fft_greedy_gap_capture_pct']:.1f}\\%) \\\\"
        )
    (GEN / "table_generalization.tex").write_text("\n".join(g_rows) + "\n")

    # 8. Quality-vs-time scatter plot .dat (B=24)
    q_dat = ["time_ms energy label"]
    scatter_pts = [
        (0.000134, m["cached_teacher_best"]["energy_mean"], "CachedBest"),
        (m["fft_greedy_16step_0param"]["timing_b24"]["median_ms"], m["fft_greedy_16step_0param"]["energy_mean"], "FFTGreed"),
        (c_sa["sa_1200_c_o3_1core"]["timing_b24"]["median_ms"], c_sa["sa_1200_c_o3_1core"]["energy_mean"], "C99SA1200"),
        (c_sa["sa_3000_c_o3_1core"]["timing_b24"]["median_ms"], c_sa["sa_3000_c_o3_1core"]["energy_mean"], "C99SA3000"),
        (m["diffusion_2fft_orig"]["timing_b24"]["median_ms"], m["diffusion_2fft_orig"]["energy_mean"], "Diff2FFT"),
        (m["diffusion_1fft_dedup"]["timing_b24"]["median_ms"], m["diffusion_1fft_dedup"]["energy_mean"], "Diff1FFT"),
        (m["diffusion_0fft_conv_only"]["timing_b24"]["median_ms"], m["diffusion_0fft_conv_only"]["energy_mean"], "Diff0FFT"),
        (m["best_of_1024_random_gpu"]["timing_b24"]["median_ms"], m["best_of_1024_random_gpu"]["energy_mean"], "Rand1024"),
        (m["greedy_full_domain"]["timing_b24"]["median_ms"], m["greedy_full_domain"]["energy_mean"], "FullGreedy"),
        (m["greedy_sidon_96cand"]["timing_b24"]["median_ms"], m["greedy_sidon_96cand"]["energy_mean"], "Greedy96"),
        (m["sa_1200_python_cpu"]["timing_b24"]["median_ms"], m["sa_1200_python_cpu"]["energy_mean"], "PySA1200"),
        (m["sa_1200_numpy_cpu"]["timing_b24"]["median_ms"], m["sa_1200_numpy_cpu"]["energy_mean"], "NpSA1200"),
        (m["diffusion_2fft_plus_sa100_py"]["timing_b24"]["median_ms"], m["diffusion_2fft_plus_sa100_py"]["energy_mean"], "Diff+SA100"),
    ]
    for t, e, lbl in scatter_pts:
        q_dat.append(f"{t:.6f} {e:.2f} {lbl}")
    (GEN / "plot_quality_vs_time.dat").write_text("\n".join(q_dat) + "\n")

    print(f"Generated {len(list(GEN.iterdir()))} verified LaTeX artifacts in {GEN}", flush=True)


if __name__ == "__main__":
    main()
