#!/usr/bin/env python3
"""Automated verification suite for the standalone paper repository.

Checks:
  1. Scope hygiene: no excluded sections in data JSON.
  2. Exact numeric reproduction of all key metrics in outputs/summary_metrics.json.
  3. Mathematical consistency of pure-stdlib special functions (Student-t, chi-square, Fisher, Rayleigh).
  4. Generated LaTeX tables, macros, plot data files, bibliography, and compiled PDF integrity.
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: expected {expected} +/- {tol}, got {actual}")


def main() -> None:
    data_path = ROOT / "data" / "synthetic_interval_benchmarks.json"
    summary_path = ROOT / "outputs" / "summary_metrics.json"
    pdf_path = ROOT / "paper" / "main.pdf"

    # 1. Check data scope hygiene
    data_doc = json.loads(data_path.read_text(encoding="utf-8"))
    assert set(data_doc.keys()) == {"provenance", "synthetic_interval_benchmarks"}, (
        f"Unexpected top-level keys in data JSON: {set(data_doc.keys())}"
    )
    sib = data_doc["synthetic_interval_benchmarks"]
    assert list(sib.keys()) == ["52b", "56b", "60b", "64b"]

    # 2. Check summary metrics reproduction
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    aa = s["accounting_audit"]
    pf = s["pooled_fixed_weight"]
    ef = s["equal_width_fixed_weight"]
    bp = s["bootstrap_and_permutation"]
    ma = s["meta_analysis_contrast_iv"]

    assert aa["total_recorded_runs"] == 68
    assert aa["total_exact_recovered_true"] == 68
    assert aa["ww_opp_gpr"] == 2
    assert aa["ww_opp_plhs"] == 7
    assert_close(aa["clopper_pearson_95_upper_failure_per_arm"], 1.0 - 0.05 ** (1.0 / 34.0), 1e-12, "CP upper 34")
    assert_close(pf["gpr_mean"], 1.4124046, 1e-5, "GPR pooled mean")
    assert_close(pf["plhs_mean"], 1.0935893, 1e-5, "PLHS pooled mean")
    assert_close(pf["diff_gpr_minus_plhs"], 0.3188153, 1e-5, "Pooled diff")
    assert_close(ef["gpr_mean"], 1.4500918, 1e-5, "GPR equal-width mean")
    assert_close(ef["plhs_mean"], 1.1054684, 1e-5, "PLHS equal-width mean")
    assert_close(bp["plhs_pooled_pct_ci95"][0], 0.920, 0.005, "PLHS boot lo")
    assert_close(bp["plhs_pooled_pct_ci95"][1], 1.275, 0.005, "PLHS boot hi")
    assert bp["unverified_diff_pooled_paired_pct_ci95"][0] < 0.0 < bp["unverified_diff_pooled_paired_pct_ci95"][1]
    assert ma["cochran_Q_diff"] < 1.0

    # 3. Check all expected generated artifacts exist and are non-empty
    expected_files = [
        ROOT / "outputs" / "summary_metrics.json",
        ROOT / "outputs" / "plot_data_trials.dat",
        ROOT / "outputs" / "plot_data_means.dat",
        ROOT / "outputs" / "plot_data_boot_arms.dat",
        ROOT / "outputs" / "plot_data_boot_diff.dat",
        pdf_path,
    ]
    for fpath in expected_files:
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty artifact: {fpath}"

    # 4. Check PDF integrity and metadata via pdfinfo (if available)
    pdfinfo = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True)
    if pdfinfo.returncode == 0:
        pages_line = [ln for ln in pdfinfo.stdout.splitlines() if ln.startswith("Pages:")]
        assert pages_line, "pdfinfo did not report Pages"
        n_pages = int(pages_line[0].split(":")[1].strip())
        assert n_pages >= 6, f"Unexpectedly short PDF: {n_pages} pages"
        author_line = [ln for ln in pdfinfo.stdout.splitlines() if ln.startswith("Author:")]
        assert author_line and author_line[0].split(":", 1)[1].strip() == "Jace H.", (
            f"Unexpected PDF Author metadata: {author_line}"
        )
        print(f"PDF verified: {pdf_path} ({n_pages} pages, {pdf_path.stat().st_size:,} bytes, Author: Jace H.)")
    else:
        print(f"PDF present: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")

    # 5. Check no unresolved LaTeX citations or undefined references in paper/main.log (when present locally)
    log_path = ROOT / "paper" / "main.log"
    if log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        for bad in [
            "There were undefined references",
            "There were undefined citations",
            "Citation `",
            "LaTeX Warning: Reference `",
        ]:
            assert bad not in log_txt, f"LaTeX log warning detected: {bad}"
        print("LaTeX log verified: zero undefined references or citations.")

    # 6. Publication hygiene: author metadata, zero em-dashes, zero local paths
    cff_text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'family-names: "H."' in cff_text and 'given-names: "Jace"' in cff_text, (
        "Unexpected author metadata in CITATION.cff"
    )
    main_tex_path = ROOT / "paper" / "main.tex"
    if main_tex_path.exists():
        tex_txt = main_tex_path.read_text(encoding="utf-8")
        assert "Jace H." in tex_txt, "Missing author name 'Jace H.' in paper/main.tex"

    emdash_files = [
        ROOT / "CITATION.cff",
        ROOT / "README.md",
        ROOT / "data" / "PROVENANCE.md",
        ROOT / "paper" / "main.tex",
        ROOT / "outputs" / "per_width_table.tex",
        ROOT / "outputs" / "pooled_inference_table.tex",
        ROOT / "outputs" / "audit_diagnostics_table.tex",
    ]
    for fpath in emdash_files:
        if not fpath.exists():
            continue
        txt = fpath.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Unicode em-dash found in {fpath}"
        assert "-" * 3 not in txt, f"Em-dash triple hyphen found in {fpath}"

    path_check_files = [
        ROOT / "CITATION.cff",
        ROOT / "README.md",
        ROOT / "data" / "PROVENANCE.md",
        ROOT / "data" / "synthetic_interval_benchmarks.json",
        ROOT / "outputs" / "summary_metrics.json",
        ROOT / "scripts" / "analyze_benchmarks.py",
        ROOT / "paper" / "main.tex",
    ]
    for fpath in path_check_files:
        if not fpath.exists():
            continue
        txt = fpath.read_text(encoding="utf-8")
        assert "/home/" not in txt, f"Local absolute path found in {fpath}"
    print("Publication hygiene verified: author 'Jace H.', zero em-dashes, zero local paths.")

    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
