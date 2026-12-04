#!/usr/bin/env python3
"""Unit tests verifying provenance integrity, aggregate reanalysis, and mathematical propositions.

Runs with Python 3 standard library unittest only:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


class TestStage3AuditReproducibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "audit_stage3_aggregates.py")],
            check=True,
            cwd=str(ROOT),
        )
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_propositions_and_inputs.py")],
            check=True,
            cwd=str(ROOT),
        )
        cls.summary = json.loads((ROOT / "results" / "audit_summary.json").read_text())
        cls.inp = json.loads((ROOT / "results" / "input_and_propositions_audit.json").read_text())

    def test_provenance_hashes_verified(self) -> None:
        files = self.summary["provenance"]["files_verified"]
        self.assertEqual(len(files), 2)
        for entry in files:
            self.assertTrue(entry["verified"])

    def test_probe1_reproduction_and_multiplicity(self) -> None:
        hard = self.summary["probe1"]["conditions"]["hard_prime_unseen"]
        for w in ["10", "12", "14", "16"]:
            self.assertLessEqual(hard[w]["lsb_z_abs_discrepancy"], 0.001)
            self.assertGreater(hard[w]["lsb_holm_p_across_widths"], 0.40)
        mult = self.summary["probe1"]["multiplicity"]
        self.assertEqual(mult["hard_prime_interior_bit_tests"], 48)
        self.assertEqual(mult["three_model_interior_bit_tests"], 144)
        self.assertTrue(self.summary["probe1"]["w10_per_bit_audit"]["interior_acc_matches_stage3_results"])
        # Smooth control Sidak p-values should stay strictly positive (no float64 underflow to 0.0)
        sm = self.summary["probe1"]["conditions"]["positive_control_smooth"]
        for w in ["10", "12", "14"]:
            self.assertGreater(sm[w]["max_z_sidak_within_width_p"], 0.0)

    def test_probe2_known_lsb_control_at_chance(self) -> None:
        p2 = self.summary["probe2"]
        for w in ["10", "12", "14"]:
            self.assertGreater(p2[w]["unknown_k_dlp_probe"]["holm_p_across_3_widths"], 0.25)
            self.assertGreater(p2[w]["known_k_lsb_control"]["holm_p_across_3_widths"], 0.10)

    def test_probe4_and_probe5_slopes(self) -> None:
        p4 = self.summary["probe4"]
        self.assertAlmostEqual(p4["classical_alpha_reported"], p4["classical_alpha_recomputed_from_means"], places=3)
        self.assertAlmostEqual(p4["neural_alpha_reported"], p4["neural_alpha_recomputed_from_means"], places=3)
        self.assertGreater(p4["w16_right_censoring_lower_bound_alpha"], p4["neural_alpha_reported"])

        p5 = self.summary["probe5"]
        self.assertAlmostEqual(p5["hard_prime_unseen"]["exact_random_baseline_alpha_from_saved_means"], 0.9276, places=4)
        self.assertAlmostEqual(p5["positive_control_smooth"]["exact_random_baseline_alpha_from_saved_means"], -0.1249, places=4)

    def test_propositions_and_16_fingerprints(self) -> None:
        p1 = self.inp["proposition1_finite_range_marginals"]
        self.assertEqual(p1["exact_finite_formula_max_err_n_5_to_300"], 0.0)
        self.assertAlmostEqual(p1["continuous_limit_bit_wm1_closed_form"], 1.0 - math.log(2.0), places=6)
        self.assertAlmostEqual(
            p1["continuous_limit_bit_wm2_closed_form"],
            0.5 + 0.5 * math.log(1.5) - math.log(4.0 / 3.0),
            places=6,
        )
        self.assertEqual(p1["continuous_limit_bit_wm2_closed_form"], p1["continuous_limit_bit_wm2_quadrature"])

        p2 = self.inp["proposition2_smooth_rejection_parity"]
        self.assertAlmostEqual(p2["2"]["odd_prob_exact"], 1.0, places=6)
        self.assertAlmostEqual(p2["4"]["odd_prob_exact"], 0.6, places=6)
        self.assertAlmostEqual(p2["6"]["odd_prob_exact"], 5.0 / 9.0, places=6)

        det = self.inp["deterministic_input_audit"]
        self.assertTrue(det["all_16_fingerprints_matched"])
        # Verify null_shuffled max|z| matches bit w-2 trivial majority z-score on w=12 and w=14 to 3 decimals
        self.assertAlmostEqual(det["hard_prime_pools"]["12"]["trivial_majority_z_vs_0_5_bit_wm2"], 5.439, places=3)
        self.assertAlmostEqual(det["hard_prime_pools"]["14"]["trivial_majority_z_vs_0_5_bit_wm2"], 4.364, places=3)
        # Verify zero-arithmetic shortcut beats pos_model at all 3 smooth widths
        for w in ["10", "12", "14"]:
            sm = det["smooth_control_pools"][w]
            self.assertGreater(sm["zero_arith_rule_Qx_eq_Gx_or_Qy_eq_0_acc"], sm["saved_pos_model_lsb_acc"])
            # Jensen's inequality: E[d/(2(d-1))] > E[d]/(2(E[d]-1))
            self.assertGreater(
                sm["probe5_first100_exact_random_mean_norm_rank"],
                sm["probe5_first100_jensen_plugin_norm_rank"],
            )


if __name__ == "__main__":
    unittest.main()
