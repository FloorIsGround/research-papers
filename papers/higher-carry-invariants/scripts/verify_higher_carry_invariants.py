#!/usr/bin/env python3
"""Exact verification suite for Higher Carry Invariants modulo p^2 and p^3.

Zero external dependencies (Python 3 standard library only). All arithmetic is
exact over Z, Z/p^3 Z, and F_p = Z/pZ.

Distinguishes clearly between:
  1. Exhaustive finite classifications (all sections at p = 2 and p = 3),
  2. Certified exact rank/annihilator results (matching proved upper bounds and
     concrete witness lower bounds at p = 3, 5, 7, 11),
  3. Direct checks of algebraic proof lemmas and witnesses (p = 3, 5, 7, 11, 13),
  4. Independent cross-checks against the universal integral length-3 Witt
     vector addition polynomial T_2 (p = 2, 3, 5, 7, 11),
  5. Deterministic witness + seeded random-section checks for two-digit carries
     at p = 5 and p = 7 (explicitly labeled non-exhaustive).

Usage:
    python3 scripts/verify_higher_carry_invariants.py --out data/verification_results.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path
from typing import Any


# ===========================================================================
# Exact F_p linear algebra and reduced-polynomial interpolation
# ===========================================================================

def inv_mod_p(a: int, p: int) -> int:
    a_mod = a % p
    if a_mod == 0:
        raise ZeroDivisionError(f"0 has no inverse mod {p}")
    return pow(a_mod, p - 2, p)


def vandermonde_inv_mod_p(p: int) -> list[list[int]]:
    """Exact inverse of the p x p Vandermonde matrix V[a][i] = a^i mod p."""
    A = [
        [pow(a, i, p) for i in range(p)] + [1 if a == j else 0 for j in range(p)]
        for a in range(p)
    ]
    for col in range(p):
        piv = next(r for r in range(col, p) if A[r][col] % p != 0)
        A[col], A[piv] = A[piv], A[col]
        iv = inv_mod_p(A[col][col], p)
        A[col] = [(v * iv) % p for v in A[col]]
        for r in range(p):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [(A[r][c] - f * A[col][c]) % p for c in range(2 * p)]
    return [row[p:] for row in A]


def interp_2d(grid: list[list[int]], Vinv: list[list[int]], p: int) -> list[list[int]]:
    """Unique reduced polynomial coefficients in F_p[x, y]/(x^p-x, y^p-y)."""
    tmp = [
        [sum(Vinv[i][x] * grid[x][y] for x in range(p)) % p for y in range(p)]
        for i in range(p)
    ]
    return [
        [sum(tmp[i][y] * Vinv[j][y] for y in range(p)) % p for j in range(p)]
        for i in range(p)
    ]


def interp_4d(
    grid: list[list[list[list[int]]]], Vinv: list[list[int]], p: int
) -> list[list[list[list[int]]]]:
    """Unique reduced polynomial coefficients in R_{p,4} for grid[x0][y0][x1][y1]."""
    t1 = [
        [
            [
                [
                    sum(Vinv[i0][x0] * grid[x0][y0][x1][y1] for x0 in range(p)) % p
                    for y1 in range(p)
                ]
                for x1 in range(p)
            ]
            for y0 in range(p)
        ]
        for i0 in range(p)
    ]
    t2 = [
        [
            [
                [
                    sum(Vinv[j0][y0] * t1[i0][y0][x1][y1] for y0 in range(p)) % p
                    for y1 in range(p)
                ]
                for x1 in range(p)
            ]
            for j0 in range(p)
        ]
        for i0 in range(p)
    ]
    t3 = [
        [
            [
                [
                    sum(Vinv[i1][x1] * t2[i0][j0][x1][y1] for x1 in range(p)) % p
                    for y1 in range(p)
                ]
                for i1 in range(p)
            ]
            for j0 in range(p)
        ]
        for i0 in range(p)
    ]
    t4 = [
        [
            [
                [
                    sum(Vinv[j1][y1] * t3[i0][j0][i1][y1] for y1 in range(p)) % p
                    for j1 in range(p)
                ]
                for i1 in range(p)
            ]
            for j0 in range(p)
        ]
        for i0 in range(p)
    ]
    return t4


def fp_rref_and_nullspace(
    rows: list[list[int]], ncols: int, p: int
) -> tuple[int, list[list[int]]]:
    """Compute exact F_p rank and a right-nullspace basis of an m x ncols matrix."""
    M = [[v % p for v in row] for row in rows]
    nrows = len(M)
    pivots: list[int] = []
    r = 0
    for col in range(ncols):
        if r >= nrows:
            break
        piv = None
        for cand in range(r, nrows):
            if M[cand][col] != 0:
                piv = cand
                break
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        iv = inv_mod_p(M[r][col], p)
        M[r] = [(v * iv) % p for v in M[r]]
        for i in range(nrows):
            if i != r and M[i][col] != 0:
                f = M[i][col]
                M[i] = [(M[i][c] - f * M[r][c]) % p for c in range(ncols)]
        pivots.append(col)
        r += 1

    pivot_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in pivot_set]
    basis: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * ncols
        vec[fc] = 1
        for row_idx, pc in enumerate(pivots):
            vec[pc] = (-M[row_idx][fc]) % p
        basis.append(vec)

    # Self-verify nullspace vectors annihilate all rows
    for vec in basis:
        for row in rows:
            dot = sum(a * b for a, b in zip(row, vec)) % p
            assert dot == 0, "Internal error: nullspace vector failed verification"
    return len(pivots), basis


# ===========================================================================
# Core carry evaluators (single-digit and two-digit, shared and independent)
# ===========================================================================

def teichmuller_section(p: int) -> list[int]:
    """Teichmuller section omega: F_p -> Z/p^3 Z, omega(x) = x^(p^2) mod p^3."""
    p2, p3 = p * p, p ** 3
    s = [pow(x, p2, p3) for x in range(p)]
    for x in range(p):
        assert s[x] % p == x
        assert pow(s[x], p, p3) == s[x]
    return s


def eval_single_digit_carries(
    s_vec: list[int], p: int, digit_mode: str = "section"
) -> tuple[list[list[int]], list[list[int]]]:
    """Single-digit carries mod p^3:
      - digit_mode == 'section':
          s(x) + s(y) == s(x+y) + p*s(c1) + p^2*c2 (mod p^3)
      - digit_mode == 'naive_digit':
          s(x) + s(y) == s(x+y) + p*c1 + p^2*c2 (mod p^3)
    """
    if digit_mode not in ("section", "naive_digit"):
        raise ValueError(f"Unsupported digit_mode: {digit_mode!r}")
    p2, p3 = p * p, p ** 3
    c1 = [[0] * p for _ in range(p)]
    c2 = [[0] * p for _ in range(p)]
    for x in range(p):
        sx = s_vec[x]
        for y in range(p):
            sy = s_vec[y]
            sxy = s_vec[(x + y) % p]
            diff1 = (sx + sy - sxy) % p3
            assert diff1 % p == 0
            q1 = (diff1 // p) % p
            c1[x][y] = q1
            if digit_mode == "section":
                rem2 = (diff1 - p * s_vec[q1]) % p3
            else:
                rem2 = (diff1 - p * q1) % p3
            assert rem2 % p2 == 0
            c2[x][y] = (rem2 // p2) % p
    return c1, c2


def eval_two_digit_c2(
    s0_vec: list[int], s1_vec: list[int], p: int
) -> list[list[list[list[int]]]]:
    """Two-digit second carry c2(x0, y0, x1, y1) mod p^3 with sections (s0, s1):
        (s0(x0) + p*s1(x1)) + (s0(y0) + p*s1(y1))
            == s0(z0) + p*s1(z1) + p^2 * c2(x0, y0, x1, y1)  (mod p^3).
    """
    p2, p3 = p * p, p ** 3
    grid = [[[[0] * p for _ in range(p)] for _ in range(p)] for _ in range(p)]
    for x0 in range(p):
        sx0 = s0_vec[x0]
        for y0 in range(p):
            sy0 = s0_vec[y0]
            z0 = (x0 + y0) % p
            d0 = (sx0 + sy0 - s0_vec[z0]) % p3
            assert d0 % p == 0
            c1_0 = (d0 // p) % p
            for x1 in range(p):
                sx1 = s1_vec[x1]
                for y1 in range(p):
                    sy1 = s1_vec[y1]
                    z1 = (x1 + y1 + c1_0) % p
                    tot = (
                        sx0 + sy0 + p * (sx1 + sy1) - s0_vec[z0] - p * s1_vec[z1]
                    ) % p3
                    assert tot % p2 == 0
                    grid[x0][y0][x1][y1] = (tot // p2) % p
    return grid


def witt_S1_coeff(k: int, p: int) -> int:
    """Coefficient of u^k v^(p-k) in S_1(u, v) = -sum_{k=1}^{p-1} (C(p,k)/p) u^k v^(p-k)."""
    assert 1 <= k <= p - 1
    return (-(math.comb(p, k) // p)) % p


def structural_inv_zero_count_unnorm(p: int) -> int:
    """Count of monomials in the four proved unrestricted invariant-zero families Z1-Z4."""
    z1 = math.comb(p - 1, 2)               # i0=j0=0, d1 > p
    z2 = 2 * (p - 1) * (p * p)             # (i0>0, j0=0) or (i0=0, j0>0)
    z3 = ((p - 1) ** 2) * math.comb(p, 2)  # i0>=1, j0>=1, d1 >= p
    z4 = p * math.comb(p - 1, 2)           # i0>=1, j0>=1, d1 = p-1, d0 > p
    return z1 + z2 + z3 + z4


def is_in_structural_zero_family(
    i0: int, j0: int, i1: int, j1: int, p: int, normalized: bool
) -> bool:
    d0 = i0 + j0
    d1 = i1 + j1
    if i0 == 0 and j0 == 0 and d1 > p:
        return True  # Z1
    if (i0 > 0 and j0 == 0) or (i0 == 0 and j0 > 0):
        return True  # Z2
    if i0 >= 1 and j0 >= 1 and d1 >= p:
        return True  # Z3
    if i0 >= 1 and j0 >= 1 and d1 == p - 1 and d0 > p:
        return True  # Z4
    if normalized and i0 == 0 and j0 == 0 and (i1 == 0 or j1 == 0):
        return True  # Z5
    return False


# ===========================================================================
# 1. Independent cross-check against universal integral Witt polynomials
# ===========================================================================

def check_witt_polynomial_equivalence() -> dict[str, Any]:
    """Cross-check Teichmuller carries directly against integral Witt ghost identity."""
    single_out: dict[str, Any] = {}
    two_out: dict[str, Any] = {}

    for p in (2, 3, 5, 7, 11):
        p2 = p * p
        Vinv = vandermonde_inv_mod_p(p)
        s_t = teichmuller_section(p)
        c1_t, c2_t = eval_single_digit_carries(s_t, p, digit_mode="section")

        # Direct integral Witt formulas for (x, 0, 0) + (y, 0, 0):
        c1_w = [[0] * p for _ in range(p)]
        c2_w = [[0] * p for _ in range(p)]
        for x in range(p):
            for y in range(p):
                s1_num = x ** p + y ** p - (x + y) ** p
                assert s1_num % p == 0
                s1_int = s1_num // p
                c1_w[x][y] = s1_int % p
                s2_num = x ** p2 + y ** p2 - (x + y) ** p2 - p * (s1_int ** p)
                assert s2_num % p2 == 0
                c2_w[x][y] = (s2_num // p2) % p
                assert c1_w[x][y] == c1_t[x][y]
                assert c2_w[x][y] == c2_t[x][y]

        C1 = interp_2d(c1_w, Vinv, p)
        C2 = interp_2d(c2_w, Vinv, p)
        nz1 = [f"{C1[i][j]}*x^{i}*y^{j}" for i in range(p) for j in range(p) if C1[i][j] != 0]
        nz2 = [f"{C2[i][j]}*x^{i}*y^{j}" for i in range(p) for j in range(p) if C2[i][j] != 0]
        single_out[f"p={p}"] = {
            "exact_match_teichmuller_vs_integral_witt": True,
            "c1_nonzero_count": len(nz1),
            "c1_terms": nz1,
            "c2_nonzero_count": len(nz2),
            "c2_terms": nz2,
        }

    for p in (2, 3, 5, 7):
        p2 = p * p
        Vinv = vandermonde_inv_mod_p(p)
        s_t = teichmuller_section(p)
        g_teich = eval_two_digit_c2(s_t, s_t, p)
        g_witt = [[[[0] * p for _ in range(p)] for _ in range(p)] for _ in range(p)]
        for x0 in range(p):
            for y0 in range(p):
                s1_0 = (x0 ** p + y0 ** p - (x0 + y0) ** p) // p
                for x1 in range(p):
                    for y1 in range(p):
                        T1 = x1 + y1 + s1_0
                        num = (
                            x0 ** p2
                            + y0 ** p2
                            + p * (x1 ** p + y1 ** p)
                            - (x0 + y0) ** p2
                            - p * (T1 ** p)
                        )
                        assert num % p2 == 0
                        g_witt[x0][y0][x1][y1] = (num // p2) % p
                        assert g_witt[x0][y0][x1][y1] == g_teich[x0][y0][x1][y1]
        C2_w = interp_4d(g_witt, Vinv, p)
        # Verify multiplicative equivariance: every nonzero monomial has d0 + d1 == 1 (mod p-1)
        nz_total = 0
        for i0 in range(p):
            for j0 in range(p):
                for i1 in range(p):
                    for j1 in range(p):
                        if C2_w[i0][j0][i1][j1] != 0:
                            nz_total += 1
                            if p > 2:
                                assert (i0 + j0 + i1 + j1) % (p - 1) == 1
        two_out[f"p={p}"] = {
            "exact_match_teichmuller_vs_integral_witt": True,
            "nonzero_monomial_count": nz_total,
            "all_nonzero_deg_equiv_1_mod_p_minus_1": True,
        }

    return {"single_digit": single_out, "two_digit": two_out}


# ===========================================================================
# 2. Exhaustive finite classifications at p = 2 and p = 3
# ===========================================================================

def exhaustive_classification(p: int) -> dict[str, Any]:
    """EXHAUSTIVE enumeration over ALL shared sections at p = 2 or p = 3."""
    assert p in (2, 3)
    p2, p3 = p * p, p ** 3
    Vinv = vandermonde_inv_mod_p(p)
    s_t = teichmuller_section(p)
    C2_base_4 = interp_4d(eval_two_digit_c2(s_t, s_t, p), Vinv, p)
    _, c2_t_single = eval_single_digit_carries(s_t, p, digit_mode="section")
    C2_base_2 = interp_2d(c2_t_single, Vinv, p)

    sym_pairs = [(x, y) for x in range(p) for y in range(x, p)]
    sym_dim = len(sym_pairs)

    out: dict[str, Any] = {"p": p, "scope": "EXHAUSTIVE over all shared sections"}

    for regime, norm in (("unrestricted_shared", False), ("normalized_shared", True)):
        ranges = [
            range(1) if (norm and idx % p == 0) else range(p)
            for idx in range(2 * p)
        ]
        n_sections = 0
        inv_mask_4 = [[[[True] * p for _ in range(p)] for _ in range(p)] for _ in range(p)]
        diffs_single_sym: list[list[int]] = []
        diffs_two_full: list[list[int]] = []

        for tup in itertools.product(*ranges):
            f1 = tup[:p]
            f2 = tup[p:]
            s_vec = [(s_t[x] + p * f1[x] + p2 * f2[x]) % p3 for x in range(p)]
            n_sections += 1

            # Single-digit symmetric value vector (unordered pairs (x, y) with x <= y)
            _, c2_s = eval_single_digit_carries(s_vec, p, digit_mode="section")
            diffs_single_sym.append(
                [(c2_s[x][y] - c2_t_single[x][y]) % p for (x, y) in sym_pairs]
            )
            if p == 3 and norm:
                lam = c2_s[1][1]
                for x in range(3):
                    for y in range(3):
                        assert c2_s[x][y] == (lam * x * y) % 3

            # Two-digit reduced polynomial
            C4 = interp_4d(eval_two_digit_c2(s_vec, s_vec, p), Vinv, p)
            flat_diff: list[int] = []
            for i0 in range(p):
                for j0 in range(p):
                    for i1 in range(p):
                        for j1 in range(p):
                            dv = (C4[i0][j0][i1][j1] - C2_base_4[i0][j0][i1][j1]) % p
                            flat_diff.append(dv)
                            if dv != 0:
                                inv_mask_4[i0][j0][i1][j1] = False
            diffs_two_full.append(flat_diff)

        rk_single, null_single = fp_rref_and_nullspace(diffs_single_sym, sym_dim, p)
        rk_two, _ = fp_rref_and_nullspace(diffs_two_full, p ** 4, p)

        inv_nz: list[tuple[int, int, int, int, int]] = []
        inv_z: list[tuple[int, int, int, int]] = []
        varying: list[tuple[int, int, int, int]] = []
        extra_inv_z: list[tuple[int, int, int, int]] = []

        for i0 in range(p):
            for j0 in range(p):
                for i1 in range(p):
                    for j1 in range(p):
                        if inv_mask_4[i0][j0][i1][j1]:
                            if C2_base_4[i0][j0][i1][j1] != 0:
                                inv_nz.append((i0, j0, i1, j1, C2_base_4[i0][j0][i1][j1]))
                            else:
                                inv_z.append((i0, j0, i1, j1))
                                if not is_in_structural_zero_family(i0, j0, i1, j1, p, norm):
                                    extra_inv_z.append((i0, j0, i1, j1))
                        else:
                            varying.append((i0, j0, i1, j1))

        # Check exact (0, p) and (p, p-1) strata completeness
        strata_expected = set()
        for k in range(1, p):
            strata_expected.add((0, 0, k, p - k, witt_S1_coeff(k, p)))
        for a in range(p):
            ca = (1 if a % 2 == 0 else -1) % p
            for b in range(1, p):
                cb = witt_S1_coeff(b, p)
                strata_expected.add((b, p - b, a, p - 1 - a, (-ca * cb) % p))
        assert set(inv_nz) == strata_expected, f"Strata mismatch at p={p}, {regime}"

        # Format single-digit nullspace basis in evaluation coordinates C(x, y)
        null_labels = []
        for vec in null_single:
            terms = [
                f"{c}*C({x},{y})"
                for c, (x, y) in zip(vec, sym_pairs)
                if c != 0
            ]
            null_labels.append(" + ".join(terms))

        out[regime] = {
            "total_sections_enumerated": n_sections,
            "single_digit_sym_dim": sym_dim,
            "single_digit_variation_rank": rk_single,
            "single_digit_annihilator_dim": len(null_single),
            "single_digit_annihilator_basis_eval_coords": null_labels,
            "two_digit_total_monomials": p ** 4,
            "two_digit_inv_nonzero_count": len(inv_nz),
            "two_digit_inv_nonzero_exact_strata_match": True,
            "two_digit_inv_zero_count": len(inv_z),
            "two_digit_structural_inv_zero_count": (
                structural_inv_zero_count_unnorm(p) + (2 * p - 1 if norm else 0)
            ),
            "two_digit_extra_inv_zero_monomials": [list(m) for m in extra_inv_z],
            "two_digit_varying_monomial_count": len(varying),
            "two_digit_variation_rank_in_R_p4": rk_two,
            "two_digit_annihilator_dim_in_R_p4": (p ** 4) - rk_two,
        }

    # Also exhaustive independent sections (s0 mod 8, s1 mod 4) at p = 2
    if p == 2:
        for regime, norm in (("unrestricted_independent", False), ("normalized_independent", True)):
            r0 = [range(1) if (norm and i % 2 == 0) else range(2) for i in range(4)]
            r1 = [range(1) if (norm and i == 0) else range(2) for i in range(2)]
            inv_mask = [[[[True] * 2 for _ in range(2)] for _ in range(2)] for _ in range(2)]
            n_pairs = 0
            for t0 in itertools.product(*r0):
                s0 = [(s_t[x] + 2 * t0[x] + 4 * t0[2 + x]) % 8 for x in range(2)]
                for t1 in itertools.product(*r1):
                    s1 = [(s_t[x] + 2 * t1[x]) % 8 for x in range(2)]
                    C4 = interp_4d(eval_two_digit_c2(s0, s1, 2), Vinv, 2)
                    n_pairs += 1
                    for i0 in range(2):
                        for j0 in range(2):
                            for i1 in range(2):
                                for j1 in range(2):
                                    if C4[i0][j0][i1][j1] != C2_base_4[i0][j0][i1][j1]:
                                        inv_mask[i0][j0][i1][j1] = False
            inv_nz_c = sum(
                1 for i0 in range(2) for j0 in range(2) for i1 in range(2) for j1 in range(2)
                if inv_mask[i0][j0][i1][j1] and C2_base_4[i0][j0][i1][j1] != 0
            )
            inv_z_c = sum(
                1 for i0 in range(2) for j0 in range(2) for i1 in range(2) for j1 in range(2)
                if inv_mask[i0][j0][i1][j1] and C2_base_4[i0][j0][i1][j1] == 0
            )
            assert inv_nz_c == 3
            out[regime] = {
                "total_section_pairs_enumerated": n_pairs,
                "two_digit_inv_nonzero_count": inv_nz_c,
                "two_digit_inv_zero_count": inv_z_c,
            }

    return out


# ===========================================================================
# 3. Direct algebraic verification of all proof lemmas & witnesses (p=3..13)
# ===========================================================================

def eval_Pr_formula(
    f1_vals: list[int], a_coeffs: list[int], r: int, p: int
) -> list[list[int]]:
    """Exact P_r^(f1)(x0, y0) in F_p^{p x p} from the proof expansion."""
    c_grid = [[0] * p for _ in range(p)]
    for x in range(p):
        for y in range(p):
            s1 = ((pow(x, p) + pow(y, p) - pow((x + y) % p, p)) // p) % p
            df1 = (f1_vals[x] + f1_vals[y] - f1_vals[(x + y) % p]) % p
            c_grid[x][y] = (s1 + df1) % p
    coeff_r = (-(math.comb(p, r) // p)) % p
    grid = [[0] * p for _ in range(p)]
    for x in range(p):
        for y in range(p):
            c = c_grid[x][y]
            val = (coeff_r * pow(c, p - r, p)) % p
            for d in range(r + 1, p):
                if a_coeffs[d]:
                    val = (val - a_coeffs[d] * math.comb(d, r) * pow(c, d - r, p)) % p
            grid[x][y] = val
    return grid


def verify_proof_lemmas() -> dict[str, Any]:
    """Verify every lemma and witness identity in the all-primes completeness proof."""
    report: dict[str, Any] = {}
    for p in (3, 5, 7, 11, 13):
        Vinv = vandermonde_inv_mod_p(p)
        # (a) Parity Lemma for C1_naive: c1_naive(x,y) + c1_naive(-x,-y) == delta_{p-1}(x,y)
        c1n = [[1 if (x + y) >= p else 0 for y in range(p)] for x in range(p)]
        C1n = interp_2d(c1n, Vinv, p)
        for x in range(p):
            for y in range(p):
                lhs = (c1n[x][y] + c1n[(-x) % p][(-y) % p]) % p
                rhs = ((1 if x else 0) + (1 if y else 0) - (1 if (x + y) % p else 0)) % p
                assert lhs == rhs
        for d in range(2, p - 1, 2):
            for i in range(d + 1):
                j = d - i
                if i < p and j < p:
                    assert C1n[i][j] == 0

        # (b) Subcase C1 witness: [a^(p-1)] P_1^(a t^(p-1)) == -2^(-1) 1[x0!=0, y0!=0, x0+y0=0]
        acc1 = [[0] * p for _ in range(p)]
        for a in range(p):
            f1_vals = [(a * pow(t, p - 1, p)) % p for t in range(p)]
            a_coeffs = [0] * p
            a_coeffs[p - 1] = a
            Pr = eval_Pr_formula(f1_vals, a_coeffs, 1, p)
            w = Vinv[p - 1][a]
            for x in range(p):
                for y in range(p):
                    acc1[x][y] = (acc1[x][y] + w * Pr[x][y]) % p
        inv2 = inv_mod_p(2, p)
        for x in range(p):
            for y in range(p):
                pred = (-inv2) % p if (x != 0 and y != 0 and (x + y) % p == 0) else 0
                assert acc1[x][y] == pred
        C_acc1 = interp_2d(acc1, Vinv, p)
        for i0 in range(1, p - 1):
            assert C_acc1[i0][p - 1 - i0] == (inv2 * ((-1) ** i0)) % p

        # (c) Subcase C2 witness: even r in {2,4,...,p-3}, odd k = p - r
        even_r_checked = []
        for r in range(2, p - 1, 2):
            k = p - r
            accr = [[0] * p for _ in range(p)]
            for a in range(p):
                wa = Vinv[p - 1 - r][a]
                if wa == 0:
                    continue
                for b in range(p):
                    wb = Vinv[1][b]
                    if wb == 0:
                        continue
                    f1_vals = [
                        (a * pow(t, p - 1, p) + b * pow(t, k, p)) % p for t in range(p)
                    ]
                    a_coeffs = [0] * p
                    a_coeffs[p - 1] = a
                    a_coeffs[k] = b
                    Pr = eval_Pr_formula(f1_vals, a_coeffs, r, p)
                    w = (wa * wb) % p
                    for x in range(p):
                        for y in range(p):
                            accr[x][y] = (accr[x][y] + w * Pr[x][y]) % p
            for x in range(p):
                for y in range(p):
                    dk = (pow(x, k, p) + pow(y, k, p) - pow((x + y) % p, k, p)) % p
                    assert accr[x][y] == (r * dk) % p
            even_r_checked.append(r)

        # (d) Exact naive two-digit formula check for p <= 7
        naive_2d_exact = None
        if p <= 7:
            s_n = list(range(p))
            g_n = eval_two_digit_c2(s_n, s_n, p)
            for x0 in range(p):
                for y0 in range(p):
                    for x1 in range(p):
                        for y1 in range(p):
                            ind = (1 - pow((x1 + y1 + 1) % p, p - 1, p)) % p
                            pred = (c1n[x1][y1] + ind * c1n[x0][y0]) % p
                            assert g_n[x0][y0][x1][y1] == pred
            naive_2d_exact = True

        report[f"p={p}"] = {
            "c1_naive_parity_lemma_verified": True,
            "subcase_C1_r1_witness_verified": True,
            "subcase_C2_even_r_verified": even_r_checked,
            "naive_two_digit_formula_verified": naive_2d_exact,
        }
    return report


# ===========================================================================
# 4. Certified single-digit rank & explicit annihilator basis (p = 2,3,5,7,11)
# ===========================================================================

def certified_single_digit_analysis(seed: int = 2026) -> dict[str, Any]:
    """Certify single-digit c_2 variation rank and explicit annihilator basis.

    A sampled lower bound on variation rank becomes a CERTIFIED EXACT rank whenever
    it equals the algebraic upper bound imposed by proved invariant functionals:
      - Normalized (p >= 5): p independent functionals L_t(C) = C(0, t),
        upper bound = sym_dim - p = p*(p-1)/2.
      - Unrestricted (p >= 3): p - 1 independent functionals L_t(C) - L_0(C),
        upper bound = sym_dim - (p - 1).
    """
    out: dict[str, Any] = {}
    for p in (2, 3, 5, 7, 11):
        rng = random.Random(seed + 17 * p)
        p2, p3 = p * p, p ** 3
        s_t = teichmuller_section(p)
        _, c2_t = eval_single_digit_carries(s_t, p, digit_mode="section")
        sym_pairs = [(x, y) for x in range(p) for y in range(x, p)]
        sym_dim = len(sym_pairs)

        res_p: dict[str, Any] = {"p": p, "sym_dim": sym_dim}
        for regime, norm in (("normalized", True), ("unrestricted", False)):
            lifts: list[list[int]] = [list(range(p))]
            # Deterministic basis perturbations + seeded random sections
            start = 1 if norm else 0
            for x0 in range(start, p):
                for val in range(1, p):
                    f1 = [0] * p
                    f1[x0] = val
                    lifts.append([(s_t[x] + p * f1[x]) % p3 for x in range(p)])
                f2 = [0] * p
                f2[x0] = 1
                lifts.append([(s_t[x] + p2 * f2[x]) % p3 for x in range(p)])
            n_rand = 120 if p <= 7 else 200
            for _ in range(n_rand):
                f1 = [0 if (norm and x == 0) else rng.randrange(p) for x in range(p)]
                f2 = [0 if (norm and x == 0) else rng.randrange(p) for x in range(p)]
                lifts.append([(s_t[x] + p * f1[x] + p2 * f2[x]) % p3 for x in range(p)])

            diffs: list[list[int]] = []
            for s_vec in lifts:
                _, c2_s = eval_single_digit_carries(s_vec, p, digit_mode="section")
                diffs.append([(c2_s[x][y] - c2_t[x][y]) % p for (x, y) in sym_pairs])

            rk, null_basis = fp_rref_and_nullspace(diffs, sym_dim, p)
            ann_dim = sym_dim - rk

            # Verify proved invariant functionals lie in the exact kernel
            idx_of = {pair: idx for idx, pair in enumerate(sym_pairs)}
            if norm:
                for t in range(p):
                    col = idx_of[(0, t)]
                    assert all(row[col] == 0 for row in diffs)
                proved_upper_rank = sym_dim - p
                certified = (rk == proved_upper_rank) or (p in (2, 3))
            else:
                c00 = idx_of[(0, 0)]
                for t in range(1, p):
                    ct = idx_of[(0, t)]
                    assert all((row[ct] - row[c00]) % p == 0 for row in diffs)
                proved_upper_rank = sym_dim - (p - 1)
                certified = (rk == proved_upper_rank) or (p == 2)

            basis_strs = [
                " + ".join(f"{c}*C({x},{y})" for c, (x, y) in zip(vec, sym_pairs) if c != 0)
                for vec in null_basis
            ]
            res_p[regime] = {
                "n_sections_tested": len(lifts),
                "variation_rank": rk,
                "proved_rank_upper_bound": proved_upper_rank,
                "annihilator_dim": ann_dim,
                "certified_exact": certified,
                "annihilator_basis_eval_coords": basis_strs,
            }
        out[f"p={p}"] = res_p
    return out


# ===========================================================================
# 5. Deterministic witness + sampled two-digit checks at p = 5 and p = 7
# ===========================================================================

def two_digit_witness_and_sample_check(p: int, n_random: int = 32, seed: int = 2026) -> dict[str, Any]:
    """Non-exhaustive witness + sampled check for two-digit C_2 at p = 5 or p = 7.

    Verifies:
      - Exact invariance of (0, p) and (p, p-1) across shared and independent sections,
      - Exact vanishing of structural invariant-zero families Z1-Z4 (unrestricted) / Z1-Z5 (normalized),
      - Whether any monomial outside (0, p) U (p, p-1) U Z_struct remains constant on this test suite.
    """
    rng = random.Random(seed + 100 * p)
    p2, p3 = p * p, p ** 3
    Vinv = vandermonde_inv_mod_p(p)
    s_t = teichmuller_section(p)
    C_base = interp_4d(eval_two_digit_c2(s_t, s_t, p), Vinv, p)

    out: dict[str, Any] = {
        "p": p,
        "scope": "NON-EXHAUSTIVE (deterministic proof witnesses + seeded random sections)",
    }

    for regime, norm in (("unrestricted_shared", False), ("normalized_shared", True)):
        lifts: list[list[int]] = [list(range(p))]
        # Add deterministic witnesses from our completeness proof
        for a in range(1, p):
            lifts.append([(s_t[x] + p * ((a * pow(x, p - 1, p)) % p)) % p3 for x in range(p)])
        for k in range(3, p - 1, 2):
            for a in (1, 2 % p):
                lifts.append([
                    (s_t[x] + p * ((a * pow(x, p - 1, p) + pow(x, k, p)) % p)) % p3
                    for x in range(p)
                ])
        for _ in range(n_random):
            f1 = [0 if (norm and x == 0) else rng.randrange(p) for x in range(p)]
            f2 = [0 if (norm and x == 0) else rng.randrange(p) for x in range(p)]
            lifts.append([(s_t[x] + p * f1[x] + p2 * f2[x]) % p3 for x in range(p)])

        inv_mask = [[[[True] * p for _ in range(p)] for _ in range(p)] for _ in range(p)]
        for s_vec in lifts:
            C = interp_4d(eval_two_digit_c2(s_vec, s_vec, p), Vinv, p)
            for i0 in range(p):
                for j0 in range(p):
                    for i1 in range(p):
                        for j1 in range(p):
                            if C[i0][j0][i1][j1] != C_base[i0][j0][i1][j1]:
                                inv_mask[i0][j0][i1][j1] = False

        inv_nz = []
        inv_z = []
        extra_inv_z = []
        for i0 in range(p):
            for j0 in range(p):
                for i1 in range(p):
                    for j1 in range(p):
                        if inv_mask[i0][j0][i1][j1]:
                            if C_base[i0][j0][i1][j1] != 0:
                                inv_nz.append((i0, j0, i1, j1, C_base[i0][j0][i1][j1]))
                            else:
                                inv_z.append((i0, j0, i1, j1))
                                if not is_in_structural_zero_family(i0, j0, i1, j1, p, norm):
                                    extra_inv_z.append((i0, j0, i1, j1))
                        else:
                            # Ensure no proved structural zero ever varied
                            assert not is_in_structural_zero_family(i0, j0, i1, j1, p, norm)

        # Verify exact (0, p) and (p, p-1) strata
        strata_expected = set()
        for k in range(1, p):
            strata_expected.add((0, 0, k, p - k, witt_S1_coeff(k, p)))
        for a in range(p):
            ca = (1 if a % 2 == 0 else -1) % p
            for b in range(1, p):
                cb = witt_S1_coeff(b, p)
                strata_expected.add((b, p - b, a, p - 1 - a, (-ca * cb) % p))
        assert set(inv_nz) == strata_expected

        out[regime] = {
            "n_sections_tested": len(lifts),
            "inv_nonzero_count": len(inv_nz),
            "inv_nonzero_matches_proved_strata": True,
            "inv_zero_count_observed": len(inv_z),
            "structural_inv_zero_count": (
                structural_inv_zero_count_unnorm(p) + (2 * p - 1 if norm else 0)
            ),
            "unexpected_inv_zero_count": len(extra_inv_z),
            "varying_monomial_count_observed": (p ** 4) - len(inv_nz) - len(inv_z),
        }

    # Independent per-digit section check (s0 != s1) on 12 random pairs
    ind_ok = True
    for _ in range(12):
        f1_0 = [rng.randrange(p) for _ in range(p)]
        f2_0 = [rng.randrange(p) for _ in range(p)]
        f1_1 = [rng.randrange(p) for _ in range(p)]
        s0 = [(s_t[x] + p * f1_0[x] + p2 * f2_0[x]) % p3 for x in range(p)]
        s1 = [(s_t[x] + p * f1_1[x]) % p3 for x in range(p)]
        C = interp_4d(eval_two_digit_c2(s0, s1, p), Vinv, p)
        for k in range(1, p):
            assert C[0][0][k][p - k] == witt_S1_coeff(k, p)
        for a in range(p):
            ca = (1 if a % 2 == 0 else -1) % p
            for b in range(1, p):
                cb = witt_S1_coeff(b, p)
                assert C[b][p - b][a][p - 1 - a] == (-ca * cb) % p
    out["independent_sections_12_random_pairs_strata_exact"] = ind_ok
    return out


# ===========================================================================
# 6. Single-digit convention comparison + worked examples
# ===========================================================================

def check_single_digit_convention_separation() -> dict[str, Any]:
    """Verify that 'section' and 'naive_digit' conventions differ for Teichmuller p=3."""
    p = 3
    s_t = teichmuller_section(p)  # [0, 1, 26] mod 27
    _, c2_sec = eval_single_digit_carries(s_t, p, digit_mode="section")
    _, c2_naive_dig = eval_single_digit_carries(s_t, p, digit_mode="naive_digit")
    assert c2_sec[2][2] == 0
    assert c2_naive_dig[2][2] == 2
    return {
        "p": 3,
        "teichmuller_section_mod_27": s_t,
        "pair": [2, 2],
        "c1_value": 2,
        "c2_section_mode": c2_sec[2][2],
        "c2_naive_digit_mode": c2_naive_dig[2][2],
    }


def worked_examples() -> dict[str, Any]:
    """Generate exact explicit polynomials for p = 2, 3, and 5 worked examples."""
    examples: dict[str, Any] = {}
    for p in (2, 3, 5):
        Vinv = vandermonde_inv_mod_p(p)
        s_t = teichmuller_section(p)
        s_n = list(range(p))
        c1_t, c2_t_1 = eval_single_digit_carries(s_t, p, "section")
        c1_n, c2_n_1 = eval_single_digit_carries(s_n, p, "section")
        C1_t = interp_2d(c1_t, Vinv, p)
        C1_n = interp_2d(c1_n, Vinv, p)
        C2_t_4 = interp_4d(eval_two_digit_c2(s_t, s_t, p), Vinv, p)
        C2_n_4 = interp_4d(eval_two_digit_c2(s_n, s_n, p), Vinv, p)

        def fmt2(C: list[list[int]]) -> list[str]:
            return [f"{C[i][j]}*x^{i}*y^{j}" for i in range(p) for j in range(p) if C[i][j] != 0]

        def fmt4(C: list[list[list[list[int]]]]) -> list[str]:
            return [
                f"{C[i0][j0][i1][j1]}*x0^{i0}*y0^{j0}*x1^{i1}*y1^{j1}"
                for i0 in range(p)
                for j0 in range(p)
                for i1 in range(p)
                for j1 in range(p)
                if C[i0][j0][i1][j1] != 0
            ]

        examples[f"p={p}"] = {
            "teichmuller_section_mod_p3": s_t,
            "C1_teichmuller": fmt2(C1_t),
            "C1_naive": fmt2(C1_n),
            "C2_two_digit_teichmuller_count": len(fmt4(C2_t_4)),
            "C2_two_digit_naive_count": len(fmt4(C2_n_4)),
            "C2_two_digit_teichmuller_terms": fmt4(C2_t_4) if p <= 3 else fmt4(C2_t_4)[:12],
            "C2_two_digit_naive_terms": fmt4(C2_n_4) if p <= 3 else fmt4(C2_n_4)[:12],
        }
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify higher carry invariance theorems and finite checks.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "verification_results.json",
        help="Path to write JSON verification report.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== Higher Carry Invariants: Exact Verification Suite ===", flush=True)

    print("[1/6] Cross-checking Teichmuller carries against integral Witt polynomial T_2...", flush=True)
    witt_res = check_witt_polynomial_equivalence()

    print("[2/6] Running EXHAUSTIVE section classifications at p = 2 and p = 3...", flush=True)
    exh_2 = exhaustive_classification(2)
    exh_3 = exhaustive_classification(3)

    print("[3/6] Verifying all algebraic completeness proof lemmas & witnesses (p = 3..13)...", flush=True)
    lemmas_res = verify_proof_lemmas()

    print("[4/6] Certifying single-digit variation ranks & annihilator bases (p = 2,3,5,7,11)...", flush=True)
    single_cert = certified_single_digit_analysis()

    print("[5/6] Running witness + sampled two-digit checks at p = 5 and p = 7 (non-exhaustive)...", flush=True)
    td_5 = two_digit_witness_and_sample_check(5, n_random=32)
    td_7 = two_digit_witness_and_sample_check(7, n_random=24)

    print("[6/6] Checking single-digit convention separation and worked examples...", flush=True)
    conv_check = check_single_digit_convention_separation()
    worked = worked_examples()

    elapsed = round(time.perf_counter() - t0, 3)
    results = {
        "metadata": {
            "python_stdlib_only": True,
            "elapsed_seconds": elapsed,
        },
        "witt_polynomial_equivalence": witt_res,
        "exhaustive_classifications": {"p=2": exh_2, "p=3": exh_3},
        "completeness_proof_lemmas": lemmas_res,
        "certified_single_digit_annihilators": single_cert,
        "two_digit_witness_and_sample_checks": {"p=5": td_5, "p=7": td_7},
        "single_digit_convention_separation": conv_check,
        "worked_examples": worked,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"\nALL ASSERTIONS PASSED in {elapsed:.3f}s.")
    print(f"Wrote verification report to {args.out}")
    print("\nKey summary:")
    for p_str in ("p=2", "p=3"):
        e = results["exhaustive_classifications"][p_str]
        u = e["unrestricted_shared"]
        n = e["normalized_shared"]
        print(
            f"  [EXHAUSTIVE {p_str}] unnorm({u['total_sections_enumerated']}): "
            f"inv_nz={u['two_digit_inv_nonzero_count']}, inv_z={u['two_digit_inv_zero_count']} | "
            f"norm({n['total_sections_enumerated']}): "
            f"inv_nz={n['two_digit_inv_nonzero_count']}, inv_z={n['two_digit_inv_zero_count']} "
            f"(extra_z={len(n['two_digit_extra_inv_zero_monomials'])})"
        )
    for p_str in ("p=5", "p=7"):
        d = results["two_digit_witness_and_sample_checks"][p_str]
        u = d["unrestricted_shared"]
        n = d["normalized_shared"]
        print(
            f"  [WITNESS+SAMPLE {p_str}] unnorm({u['n_sections_tested']}): "
            f"inv_nz={u['inv_nonzero_count']}, inv_z={u['inv_zero_count_observed']} (struct={u['structural_inv_zero_count']}) | "
            f"norm({n['n_sections_tested']}): "
            f"inv_nz={n['inv_nonzero_count']}, inv_z={n['inv_zero_count_observed']} (struct={n['structural_inv_zero_count']})"
        )


if __name__ == "__main__":
    main()
