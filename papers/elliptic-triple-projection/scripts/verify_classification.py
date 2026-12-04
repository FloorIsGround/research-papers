"""Independent dual-engine verification for zero-sum triple projections on j=0 elliptic curves
and finite Z[omega]-modules.

Zero external dependencies (Python 3 standard library only).
All checks use explicit RuntimeError guards (never Python `assert`, which `-O` can strip).

Engines:
  1. CoordinateEngine: Direct Weierstrass curve arithmetic over F_p and F_{p^2}, computing
     unordered distinct zero-sum triples T_O(E) and exact fiber histograms under pi_x and pi_{x^3}
     using a strictly tagged infinity sentinel (0, None) outside the finite field.
  2. GroupOrbitEngine: Pure abstract group-theoretic enumeration over finite Z[omega]-modules
     AND an independent implementation of the universal orbit-sum formula
     h(A, B, C) = D(A, B, C) / prod_J (r_J!) via inclusion-exclusion.

Usage:
  python3 scripts/verify_classification.py
  python3 scripts/verify_classification.py --output data/verification_results.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Callable


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"Verification failure: {msg}")


# =============================================================================
# Number-theoretic utilities (stdlib only)
# =============================================================================

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def factorint(n: int) -> dict[int, int]:
    res: dict[int, int] = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            res[d] = res.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        res[n] = res.get(n, 0) + 1
    return res


def primitive_root(p: int) -> int:
    facs = list(factorint(p - 1).keys())
    for g in range(2, p):
        if all(pow(g, (p - 1) // q, p) != 1 for q in facs):
            return g
    raise ValueError(f"No primitive root found for p={p}")


# =============================================================================
# Part 0: Exact Eisenstein norm audit for all 36 pairs (u, v) in mu_6^2
# =============================================================================

def e_add(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    return (x[0] + y[0], x[1] + y[1])


def e_mul(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    # Representation a + b*w with w^2 + w + 1 = 0
    a, b = x
    c, d = y
    return (a * c - b * d, a * d + b * c - b * d)


def e_sub(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    return (x[0] - y[0], x[1] - y[1])


def e_neg(x: tuple[int, int]) -> tuple[int, int]:
    return (-x[0], -x[1])


def e_conj(x: tuple[int, int]) -> tuple[int, int]:
    # conj(a + b*w) = a + b*(-1 - w) = (a - b) - b*w
    return (x[0] - x[1], -x[1])


def e_norm(x: tuple[int, int]) -> int:
    a, b = x
    return a * a - a * b + b * b


MU6 = [
    ("1", (1, 0)),
    ("-1", (-1, 0)),
    ("w", (0, 1)),
    ("-w", (0, -1)),
    ("w^2", (-1, -1)),
    ("-w^2", (1, 1)),
]


def audit_eisenstein_36_norms() -> dict[str, Any]:
    """Verify all 36 Eisenstein norms N(1 + 2u + v(1 - w)) for (u, v) in mu_6^2."""
    by_norm: dict[int, list[dict[str, Any]]] = defaultdict(list)
    one_minus_w = (1, -1)
    for u_name, u in MU6:
        for v_name, v in MU6:
            z = e_add((1, 0), e_add(e_mul((2, 0), u), e_mul(v, one_minus_w)))
            n = e_norm(z)
            by_norm[n].append({"u": u_name, "v": v_name, "z_a_plus_bw": [z[0], z[1]]})

    expected_counts = {0: 2, 1: 4, 3: 6, 4: 4, 7: 4, 9: 4, 12: 4, 13: 2, 16: 2, 19: 2, 21: 2}
    actual_counts = {k: len(v) for k, v in sorted(by_norm.items())}
    require(actual_counts == expected_counts, f"36-norm table mismatch: {actual_counts} vs {expected_counts}")

    prime_support = set()
    for n in by_norm:
        if n > 1:
            prime_support.update(factorint(n).keys())
    require(prime_support == {2, 3, 7, 13, 19}, f"Unexpected prime support: {prime_support}")

    # Exact coefficient-pair regression checks for Lemma 4.1, Table 1, and Theorem 4.2
    one = (1, 0)
    w = (0, 1)
    w2 = (-1, -1)
    pi7 = (2, -1)
    bpi7 = e_conj(pi7)       # 3 + w
    pi13 = (3, -1)
    bpi13 = e_conj(pi13)     # 4 + w
    pi19 = (3, -2)
    bpi19 = e_conj(pi19)     # 5 + 2w

    def z_uv(u: tuple[int, int], v: tuple[int, int]) -> tuple[int, int]:
        return e_add(one, e_add(e_mul((2, 0), u), e_mul(v, one_minus_w)))

    identity_specs = [
        # Lemma 4.1(a)
        ("lemma4.1a_pair1", z_uv(w, e_neg(w)), (0, 0)),
        ("lemma4.1a_pair2", z_uv(w2, w), (0, 0)),
        # Lemma 4.1(c) & Table 1 norm 19
        ("lemma4.1c_norm19_1", z_uv(e_neg(w), one), e_mul(e_neg(w), bpi19)),
        ("lemma4.1c_norm19_1_coeff", z_uv(e_neg(w), one), (2, -3)),
        ("lemma4.1c_norm19_2", z_uv(e_neg(w2), e_neg(w2)), e_mul(e_neg(w2), pi19)),
        ("lemma4.1c_norm19_2_coeff", z_uv(e_neg(w2), e_neg(w2)), (5, 3)),
        # Lemma 4.1(d) & Table 1 norm 13, 7, 21
        ("lemma4.1d_norm13_1", z_uv(e_neg(w), e_neg(w2)), pi13),
        ("lemma4.1d_norm13_2", z_uv(e_neg(w2), one), bpi13),
        ("lemma4.1d_norm7_1", z_uv((-1, 0), (-1, 0)), e_neg(pi7)),
        ("lemma4.1d_norm7_2", z_uv((-1, 0), w2), e_neg(bpi7)),
        ("lemma4.1d_norm7_3_minus1_minus3w", z_uv(e_neg(w), w2), e_mul(e_neg(w), pi7)),
        ("lemma4.1d_norm7_3_coeff", z_uv(e_neg(w), w2), (-1, -3)),
        ("lemma4.1d_norm7_4_2_plus3w", z_uv(e_neg(w2), (-1, 0)), e_mul(e_neg(w2), bpi7)),
        ("lemma4.1d_norm7_4_coeff", z_uv(e_neg(w2), (-1, 0)), (2, 3)),
        ("lemma4.1d_norm21_1", z_uv(one, one), e_mul(one_minus_w, bpi7)),
        ("lemma4.1d_norm21_2", z_uv(one, e_neg(w2)), e_mul(e_sub(one, w2), pi7)),
        # Theorem 4.2 Type III: 1 - w - eps
        ("thm4.2_type3_pi7", e_sub(one_minus_w, (-1, 0)), pi7),
        ("thm4.2_type3_1_minus2w", e_sub(one_minus_w, w), e_mul(e_neg(w), bpi7)),
        ("thm4.2_type3_1_minus2w_coeff", e_sub(one_minus_w, w), (1, -2)),
        # Theorem 4.2 Type IV Step 1 norm-{1,4} case
        ("thm4.2_type4_step1_1_plus2w", e_add(one, e_mul((2, 0), w)), e_mul(w, one_minus_w)),
        ("thm4.2_type4_step1_1_plus2w2", e_add(one, e_mul((2, 0), w2)), e_mul(e_neg(w), one_minus_w)),
        # Theorem 4.2 Type IV Step 1 norm-{3,4} case
        ("thm4.2_type4_step1_34a", e_add((2, 0), e_sub(w, one)), e_neg(w2)),
        ("thm4.2_type4_step1_34b", e_add((2, 0), e_sub(w2, one)), e_neg(w)),
        # Theorem 4.2 Type IV Step 2 & Step 4
        ("thm4.2_type4_step2_bpi7", e_sub((2, 0), e_mul(w, one_minus_w)), e_mul(e_neg(w), bpi7)),
        ("thm4.2_type4_step2_pi7", e_sub((2, 0), e_mul(e_neg(w), one_minus_w)), e_mul(e_neg(w2), pi7)),
        ("thm4.2_type4_step4_pi19", e_sub((2, -2), (-1, 0)), pi19),
        ("thm4.2_type4_step4_bpi19", e_sub((2, -2), w), e_mul(e_neg(w), bpi19)),
    ]
    verified_identities = []
    for label, lhs, rhs in identity_specs:
        require(lhs == rhs, f"Proof identity mismatch [{label}]: {lhs} != {rhs}")
        verified_identities.append({"id": label, "value_a_plus_bw": [lhs[0], lhs[1]], "norm": e_norm(lhs)})

    return {
        "total_pairs": 36,
        "norm_counts": {str(k): v for k, v in actual_counts.items()},
        "prime_support": sorted(prime_support),
        "norm_0_pairs": by_norm[0],
        "norm_7_pairs": by_norm[7],
        "norm_13_pairs": by_norm[13],
        "norm_19_pairs": by_norm[19],
        "norm_21_pairs": by_norm[21],
        "proof_identity_checks_passed": len(verified_identities),
        "proof_identity_checks": verified_identities,
    }


# =============================================================================
# Engine 1: Direct Coordinate Engine over F_p and F_{p^2}
# =============================================================================

def check_nonsingular_fp(a: int, b: int, p: int) -> None:
    require(is_prime(p) and p >= 5, f"Prime field requires prime p >= 5, got {p}")
    disc = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
    require(disc != 0, f"Singular curve y^2 = x^3 + {a}x + {b} over F_{p}")


def enumerate_ec_fp(a: int, b: int, p: int) -> list[tuple[int, int] | None]:
    check_nonsingular_fp(a, b, p)
    sqrts: dict[int, int] = {}
    for y in range(p):
        sqrts[(y * y) % p] = y
    pts: list[tuple[int, int] | None] = [None]
    for x in range(p):
        rhs = (x * x * x + a * x + b) % p
        if rhs in sqrts:
            y = sqrts[rhs]
            pts.append((x, y))
            if y != 0:
                pts.append((x, p - y))
    return pts


def ec_add_fp(P: tuple[int, int] | None, Q: tuple[int, int] | None, a: int, p: int) -> tuple[int, int] | None:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = ((3 * x1 * x1 + a) * pow(2 * y1, p - 2, p)) % p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % p, p - 2, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def ec_neg_fp(P: tuple[int, int] | None, p: int) -> tuple[int, int] | None:
    return None if P is None else (P[0], (-P[1]) % p)


def ec_mul_fp(k: int, P: tuple[int, int] | None, a: int, p: int) -> tuple[int, int] | None:
    res = None
    cur = P
    while k > 0:
        if k & 1:
            res = ec_add_fp(res, cur, a, p)
        cur = ec_add_fp(cur, cur, a, p)
        k >>= 1
    return res


def tag_coord(val: Any) -> tuple[int, Any]:
    """Strictly tagged coordinate in P^1(F_q): (0, 0) for infinity, (1, val) for finite values."""
    return (0, 0) if val is None else (1, val)


def analyze_curve_fp(a: int, b: int, p: int) -> dict[str, Any]:
    pts = enumerate_ec_fp(a, b, p)
    N = len(pts)
    pt_to_idx = {pt: i for i, pt in enumerate(pts)}
    neg_idx = [pt_to_idx[ec_neg_fp(pt, p)] for pt in pts]
    add_tab = [[0] * N for _ in range(N)]
    for i in range(N):
        for j in range(i, N):
            s = pt_to_idx[ec_add_fp(pts[i], pts[j], a, p)]
            add_tab[i][j] = s
            add_tab[j][i] = s

    e2 = sum(1 for i in range(N) if add_tab[i][i] == 0)
    t0 = sum(1 for i in range(N) if add_tab[add_tab[i][i]][i] == 0)

    def torsion_rank(ell: int) -> int:
        cnt = sum(1 for pt in pts if ec_mul_fp(ell, pt, a, p) is None)
        if cnt == 1:
            return 0
        if cnt == ell:
            return 1
        if cnt == ell * ell:
            return 2
        raise RuntimeError(f"Unexpected {ell}-torsion order {cnt} on E({a},{b})/{p}")

    x_tagged = [tag_coord(None if pt is None else pt[0]) for pt in pts]
    x3_tagged = [tag_coord(None if pt is None else pow(pt[0], 3, p)) for pt in pts]

    fibers_x: dict[tuple[Any, Any, Any], int] = defaultdict(int)
    fibers_x3: dict[tuple[Any, Any, Any], int] = defaultdict(int)
    total_triples = 0
    for i in range(N):
        for j in range(i + 1, N):
            k = neg_idx[add_tab[i][j]]
            if k > j:
                total_triples += 1
                kx = tuple(sorted((x_tagged[i], x_tagged[j], x_tagged[k])))
                kx3 = tuple(sorted((x3_tagged[i], x3_tagged[j], x3_tagged[k])))
                fibers_x[kx] += 1
                fibers_x3[kx3] += 1

    expected_total = (N * N - 3 * N + 2 * t0) // 6
    require(total_triples == expected_total, f"|T_O| mismatch: {total_triples} vs {expected_total}")

    hist_x = dict(sorted(Counter(fibers_x.values()).items()))
    hist_x3 = dict(sorted(Counter(fibers_x3.values()).items()))

    # Conservation laws
    require(sum(k * v for k, v in hist_x.items()) == total_triples, "pi_x triple conservation failed")
    require(sum(hist_x.values()) == len(fibers_x), "pi_x image conservation failed")
    require(sum(k * v for k, v in hist_x3.items()) == total_triples, "pi_x3 triple conservation failed")
    require(sum(hist_x3.values()) == len(fibers_x3), "pi_x3 image conservation failed")

    # Verify Theorem 2 (universal pi_x for R=O)
    pred_h1 = (N - 1) // 2 if e2 == 1 else (N - 2) // 2
    pred_h2 = (total_triples - pred_h1) // 2
    pred_hist_x = {k: v for k, v in ((1, pred_h1), (2, pred_h2)) if v > 0}
    require(hist_x == pred_hist_x, f"Theorem 2 (pi_x) failed on E({a},{b})/{p}: {hist_x} vs {pred_hist_x}")

    return {
        "field": f"F_{p}",
        "p": p,
        "a": a,
        "b": b,
        "N": N,
        "e2": e2,
        "t0": t0,
        "s7": torsion_rank(7),
        "s13": torsion_rank(13),
        "s19": torsion_rank(19),
        "total_triples": total_triples,
        "im_pi_x": len(fibers_x),
        "im_pi_x3": len(fibers_x3),
        "hist_x": hist_x,
        "hist_x3": hist_x3,
        "add_tab": add_tab,
        "neg_idx": neg_idx,
        "pts": pts,
    }


def verify_f25_extension() -> list[dict[str, Any]]:
    """Verify Corollary 3 on supersingular j=0 curves over the non-prime field F_25 = F_5[u]/(u^2 - 2)."""
    def f_add(x, y):
        return ((x[0] + y[0]) % 5, (x[1] + y[1]) % 5)

    def f_sub(x, y):
        return ((x[0] - y[0]) % 5, (x[1] - y[1]) % 5)

    def f_mul(x, y):
        return ((x[0] * y[0] + 2 * x[1] * y[1]) % 5, (x[0] * y[1] + x[1] * y[0]) % 5)

    def f_pow(x, e):
        r = (1, 0)
        cur = x
        while e > 0:
            if e & 1:
                r = f_mul(r, cur)
            cur = f_mul(cur, cur)
            e >>= 1
        return r

    def f_inv(x):
        require(x != (0, 0), "Division by zero in F_25")
        return f_pow(x, 23)

    F25 = [(i, j) for i in range(5) for j in range(5)]
    sqrts = {f_mul(y, y): y for y in F25}

    def ec_add(P, Q):
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2:
            if f_add(y1, y2) == (0, 0):
                return None
            lam = f_mul(f_mul((3, 0), f_mul(x1, x1)), f_inv(f_mul((2, 0), y1)))
        else:
            lam = f_mul(f_sub(y2, y1), f_inv(f_sub(x2, x1)))
        x3 = f_sub(f_sub(f_mul(lam, lam), x1), x2)
        y3 = f_sub(f_mul(lam, f_sub(x1, x3)), y1)
        return (x3, y3)

    results = []
    # Test representative twists b in F_25^* hitting gcd(N, 6) = 1 (N = 31) and torsion cases (N = 16, 21)
    for b in ((2, 1), (1, 2), (0, 1), (1, 1)):
        pts = [None]
        for x in F25:
            rhs = f_add(f_pow(x, 3), b)
            if rhs in sqrts:
                y = sqrts[rhs]
                pts.append((x, y))
                if y != (0, 0):
                    pts.append((x, f_sub((0, 0), y)))
        N = len(pts)
        idx = {pt: i for i, pt in enumerate(pts)}
        neg = [idx[None if pt is None else (pt[0], f_sub((0, 0), pt[1]))] for pt in pts]
        add_tab = [[idx[ec_add(pts[i], pts[j])] for j in range(N)] for i in range(N)]
        x_t = [tag_coord(None if pt is None else pt[0]) for pt in pts]
        x3_t = [tag_coord(None if pt is None else f_pow(pt[0], 3)) for pt in pts]

        fx: dict[tuple[Any, Any, Any], int] = defaultdict(int)
        fx3: dict[tuple[Any, Any, Any], int] = defaultdict(int)
        total = 0
        for i in range(N):
            for j in range(i + 1, N):
                k = neg[add_tab[i][j]]
                if k > j:
                    total += 1
                    fx[tuple(sorted((x_t[i], x_t[j], x_t[k])))] += 1
                    fx3[tuple(sorted((x3_t[i], x3_t[j], x3_t[k])))] += 1

        hx = dict(sorted(Counter(fx.values()).items()))
        hx3 = dict(sorted(Counter(fx3.values()).items()))
        require(sum(k * v for k, v in hx3.items()) == total, "F_25 conservation failed")

        if N % 6 == 1:
            m = (N - 1) // 6
            pred = {2: m, 3: m, 6: m * (m - 3), 12: m}
            require(hx3 == pred, f"F_25 Corollary 3 mismatch for b={b}, N={N}: {hx3} vs {pred}")

        results.append({
            "field": "F_25 = F_5[u]/(u^2 - 2)",
            "b": f"{b[0]} + {b[1]}u",
            "N": N,
            "total_triples": total,
            "hist_x": {str(k): v for k, v in hx.items()},
            "hist_x3": {str(k): v for k, v in hx3.items()},
        })
    return results


# =============================================================================
# Engine 2: Pure Group-Theoretic & Universal Orbit-Sum Formula Verifier
# =============================================================================

def universal_orbit_sum_histogram(
    N: int,
    add_tab: list[list[int]],
    orbits: list[list[int]],
) -> tuple[dict[int, int], int, int]:
    """Independent implementation of Theorem 1:
        h(A, B, C) = D(A, B, C) / prod_J (r_J!),
    evaluated via the inclusion-exclusion identity over unordered orbit multisets {A, B, C}.
    """
    num_orbits = len(orbits)
    orbit_sets = [set(orb) for orb in orbits]

    # Precompute 2*a and 3*a for inclusion-exclusion terms
    dbl = [add_tab[i][i] for i in range(N)]
    trp = [add_tab[dbl[i]][i] for i in range(N)]

    hist: Counter[int] = Counter()
    total_triples_check = 0
    nonempty_fibers = 0

    for i in range(num_orbits):
        A = orbits[i]
        setA = orbit_sets[i]
        for j in range(i, num_orbits):
            B = orbits[j]
            setB = orbit_sets[j]
            for k in range(j, num_orbits):
                C = orbits[k]
                setC = orbit_sets[k]

                # Inclusion-exclusion for D(A, B, C)
                s_all = 0
                for a in A:
                    row_a = add_tab[a]
                    for b in B:
                        ab = row_a[b]
                        for c in C:
                            if add_tab[ab][c] == 0:
                                s_all += 1

                s_ab = 0
                if i == j:
                    for a in A:
                        da = dbl[a]
                        for c in C:
                            if add_tab[da][c] == 0:
                                s_ab += 1

                s_ac = 0
                if i == k:
                    for a in A:
                        da = dbl[a]
                        for b in B:
                            if add_tab[da][b] == 0:
                                s_ac += 1

                s_bc = 0
                if j == k:
                    for b in B:
                        db = dbl[b]
                        for a in A:
                            if add_tab[a][db] == 0:
                                s_bc += 1

                s_abc = 0
                if i == j == k:
                    for a in A:
                        if trp[a] == 0:
                            s_abc += 1

                D = s_all - s_ab - s_ac - s_bc + 2 * s_abc

                # Symmetry denominator prod_J (r_J!)
                if i == j == k:
                    denom = 6
                elif i == j or j == k:
                    denom = 2
                else:
                    denom = 1

                require(D % denom == 0, f"Non-integer fiber size D={D}, denom={denom}")
                h = D // denom
                if h > 0:
                    hist[h] += 1
                    nonempty_fibers += 1
                    total_triples_check += h

    return dict(sorted(hist.items())), total_triples_check, nonempty_fibers


def build_negation_orbits_from_curve(res: dict[str, Any]) -> list[list[int]]:
    """Construct the exact {+1, -1} negation orbits on E(F_p)."""
    N = res["N"]
    visited = [False] * N
    orbits: list[list[int]] = []
    for i in range(N):
        if visited[i]:
            continue
        j = res["neg_idx"][i]
        orb = sorted({i, j})
        for idx in orb:
            visited[idx] = True
        orbits.append(orb)
    return orbits


def build_mu6_orbits_from_curve(res: dict[str, Any]) -> list[list[int]]:
    """Construct the exact Aut_{F_p}(E, O) orbits on a j=0 curve E(F_p) directly from the group automorphism."""
    p = res["p"]
    pts = res["pts"]
    N = res["N"]
    pt_to_idx = {pt: i for i, pt in enumerate(pts)}

    if p % 3 == 1:
        beta = next(g for g in range(2, p) if g != 1 and (g * g + g + 1) % p == 0)
        b_pows = (1, beta, (beta * beta) % p)
        visited = [False] * N
        orbits: list[list[int]] = []
        for i in range(N):
            if visited[i]:
                continue
            pt = pts[i]
            if pt is None:
                orb = [0]
            else:
                members = set()
                for bp in b_pows:
                    for sgn in (1, -1):
                        q = ((pt[0] * bp) % p, (sgn * pt[1]) % p)
                        members.add(pt_to_idx[q])
                orb = sorted(members)
            for idx in orb:
                visited[idx] = True
            orbits.append(orb)
        return orbits
    else:
        # p == 2 mod 3: Aut_{F_p}(E, O) = {+1, -1}
        return build_negation_orbits_from_curve(res)


def verify_abstract_module(
    name: str,
    elems: list[Any],
    add_fn: Callable[[Any, Any], Any],
    neg_fn: Callable[[Any], Any],
    w_fn: Callable[[Any], Any],
) -> dict[str, Any]:
    """Independently enumerate an abstract finite Z[omega]-module of order coprime to 6
    and check BOTH direct group enumeration AND Theorem 1 orbit-sum formula against Theorem 3."""
    N = len(elems)
    require(N % 6 == 1, f"Expected N == 1 mod 6, got {N}")
    idx = {e: i for i, e in enumerate(elems)}
    zero = elems[0]
    require(add_fn(zero, zero) == zero, "First element must be identity 0")

    neg = [idx[neg_fn(e)] for e in elems]
    w_map = [idx[w_fn(e)] for e in elems]
    w2_map = [w_map[w_map[i]] for i in range(N)]
    add_tab = [[idx[add_fn(elems[i], elems[j])] for j in range(N)] for i in range(N)]

    # Verify Eisenstein relation w^2 + w + 1 = 0 on EVERY element
    for i in range(N):
        s = add_tab[add_tab[w2_map[i]][w_map[i]]][i]
        require(s == 0, f"Module {name} fails w^2 + w + 1 = 0 at index {i}")

    # Build mu_6 orbits
    visited = [False] * N
    orbits: list[list[int]] = []
    orb_id = [-1] * N
    for i in range(N):
        if visited[i]:
            continue
        members = sorted({i, neg[i], w_map[i], neg[w_map[i]], w2_map[i], neg[w2_map[i]]})
        oid = len(orbits)
        for m_idx in members:
            visited[m_idx] = True
            orb_id[m_idx] = oid
        orbits.append(members)

    # Compute exact kernel orbit counts k_7, k_13, k_19 directly from endomorphisms
    def ker_size(c0: int, c1: int) -> int:
        # Compute (c0 + c1 * w)(P) using repeated addition in the group
        cnt = 0
        for i in range(N):
            # c0 * i + c1 * w(i)
            def smul(c: int, pt_i: int) -> int:
                if c < 0:
                    pt_i = neg[pt_i]
                    c = -c
                acc = 0
                cur = pt_i
                while c > 0:
                    if c & 1:
                        acc = add_tab[acc][cur]
                    cur = add_tab[cur][cur]
                    c >>= 1
                return acc

            val = add_tab[smul(c0, i)][smul(c1, w_map[i])]
            if val == 0:
                cnt += 1
        return cnt

    # pi_7 = 2 - w, bar_pi_7 = 2 - w^2 = 3 + w
    k7 = (ker_size(2, -1) - 1) // 6 + (ker_size(3, 1) - 1) // 6
    # pi_13 = 3 - w, bar_pi_13 = 3 - w^2 = 4 + w
    k13 = (ker_size(3, -1) - 1) // 6 + (ker_size(4, 1) - 1) // 6
    # pi_19 = 3 - 2w, bar_pi_19 = 3 - 2w^2 = 5 + 2w
    k19 = (ker_size(3, -2) - 1) // 6 + (ker_size(5, 2) - 1) // 6

    # Direct triple enumeration
    fibers: dict[tuple[int, int, int], int] = defaultdict(int)
    total = 0
    for i in range(N):
        for j in range(i + 1, N):
            k = neg[add_tab[i][j]]
            if k > j:
                total += 1
                fibers[tuple(sorted((orb_id[i], orb_id[j], orb_id[k])))] += 1
    hist_direct = dict(sorted(Counter(fibers.values()).items()))

    # Theorem 3 closed-form prediction
    m = (N - 1) // 6
    pred = {
        2: m,
        3: m,
        6: m * (m - 3) + 2 * k7 + 2 * k13 + k19,
        12: m - k7 - k13 - k19,
        18: k19 // 3,
    }
    pred = {k: v for k, v in pred.items() if v != 0}
    require(hist_direct == pred, f"Theorem 3 mismatch on {name}: {hist_direct} vs {pred}")

    # For N <= 100, ALSO run the O(m^3) universal orbit-sum formula as a third independent check!
    orbit_sum_checked = False
    if N <= 100:
        hist_os, total_os, im_os = universal_orbit_sum_histogram(N, add_tab, orbits)
        require(hist_os == hist_direct, f"Orbit-sum formula mismatch on {name}: {hist_os} vs {hist_direct}")
        require(total_os == total and im_os == len(fibers), f"Conservation mismatch on {name}")
        orbit_sum_checked = True

    return {
        "module": name,
        "N": N,
        "m": m,
        "k7": k7,
        "k13": k13,
        "k19": k19,
        "total_triples": total,
        "im_pi_mu6": len(fibers),
        "hist_mu6": {str(k): v for k, v in hist_direct.items()},
        "orbit_sum_crosschecked": orbit_sum_checked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify elliptic triple projection classifications.")
    parser.add_argument(
        "--output",
        "--out",
        dest="output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "verification_results.json",
        help="Path to write JSON verification summary.",
    )
    args = parser.parse_args()

    print("=== 1. Eisenstein 36-norm & proof-identity audit ===", flush=True)
    norm_audit = audit_eisenstein_36_norms()
    print(
        f"  Verified all 36 norms (prime support = {norm_audit['prime_support']}) "
        f"and {norm_audit['proof_identity_checks_passed']} exact Z[omega] proof identities.",
        flush=True,
    )

    print("\n=== 2. Coordinate Engine: ALL j=0 curves over F_p (7 <= p <= 380, p == 1 mod 3, gcd(N, 6) == 1) ===", flush=True)
    mod1_coprime6_records = []
    s_combos: Counter[tuple[int, int, int]] = Counter()
    naive_matches = 0
    naive_exceptions = 0
    for p in range(7, 381):
        if not is_prime(p) or p % 3 != 1:
            continue
        g = primitive_root(p)
        for e in range(6):
            b = pow(g, e, p)
            pts = enumerate_ec_fp(0, b, p)
            if len(pts) % 6 != 1:
                continue
            res = analyze_curve_fp(0, b, p)
            N = res["N"]
            m = (N - 1) // 6
            s7, s13, s19 = res["s7"], res["s13"], res["s19"]
            s_combos[(s7, s13, s19)] += 1

            pred_x3 = {
                2: m,
                3: m,
                6: m * (m - 3) + 2 * s7 + 4 * s13 + 3 * s19,
                12: m - s7 - 2 * s13 - 3 * s19,
                18: s19,
            }
            pred_x3 = {k: v for k, v in pred_x3.items() if v != 0}
            require(
                res["hist_x3"] == pred_x3,
                f"Corollary 3 mismatch at p={p}, b={b}, N={N}: {res['hist_x3']} vs {pred_x3}",
            )

            naive_pred = {k: v for k, v in ((2, m), (3, m), (6, m * (m - 3)), (12, m)) if v > 0}
            matches_naive = (res["hist_x3"] == naive_pred) and (m >= 3)
            # Check exact iff characterization: naive law holds iff gcd(N, 1729) == 1
            coprime_1729 = (N % 7 != 0 and N % 13 != 0 and N % 19 != 0)
            require(
                matches_naive == coprime_1729,
                f"gcd(N, 1729)=1 characterization failed at p={p}, b={b}, N={N}",
            )
            if matches_naive:
                naive_matches += 1
            else:
                naive_exceptions += 1

            mod1_coprime6_records.append({
                "p": p,
                "b": b,
                "N": N,
                "m": m,
                "s7": s7,
                "s13": s13,
                "s19": s19,
                "total_triples": res["total_triples"],
                "im_pi_x3": res["im_pi_x3"],
                "hist_x": {str(k): v for k, v in res["hist_x"].items()},
                "hist_x3": {str(k): v for k, v in res["hist_x3"].items()},
                "matches_five_example_law": matches_naive,
            })

    print(
        f"  Verified {len(mod1_coprime6_records)} curves: 100% match Corollary 3 "
        f"({naive_matches} match naive law, {naive_exceptions} exceptions, all iff gcd(N, 1729)=1).",
        flush=True,
    )

    print("\n=== 3. Coordinate Engine: ALL j=0 curves over F_p (5 <= p <= 179, p == 2 mod 3) ===", flush=True)
    mod2_count = 0
    mod2_samples = []
    for p in range(5, 180):
        if not is_prime(p) or p % 3 != 2:
            continue
        g = primitive_root(p)
        for b in (1, g):
            res = analyze_curve_fp(0, b, p)
            require(res["N"] == p + 1 and res["e2"] == 2 and res["t0"] == 3, f"Unexpected p==2 mod 3 invariants at p={p}")
            require(res["hist_x3"] == res["hist_x"], f"pi_x3 != pi_x at p={p}, b={b}")
            pred = {k: v for k, v in ((1, (p - 1) // 2), (2, (p * p - 4 * p + 7) // 12)) if v > 0}
            require(res["hist_x3"] == pred, f"Corollary 2 mismatch at p={p}, b={b}: {res['hist_x3']} vs {pred}")
            mod2_count += 1
            if p in (5, 11, 59, 71):
                mod2_samples.append({
                    "p": p,
                    "b": b,
                    "N": res["N"],
                    "total_triples": res["total_triples"],
                    "hist_x3": {str(k): v for k, v in res["hist_x3"].items()},
                })
    print(f"  Verified {mod2_count} curves (100% exact match for Corollary 2).", flush=True)

    print("\n=== 4. Coordinate Engine + Universal Orbit-Sum Cross-Check on regression & torsion curves ===", flush=True)
    regression_specs = [
        # Small-order and exceptional regression cases
        (0, 7, 13, "Small-order exception N=7 (m=1, s7=1)"),
        (0, 3, 7, "Small-order exception N=13 (m=2, s13=1, k13=2)"),
        (0, 2, 13, "Prime-order size-18 fiber N=19 (m=3, s19=1)"),
        (0, 11, 31, "Composite inert N=25 (m=4, matches naive)"),
        (0, 7, 43, "Prime-order curve N=31 (m=5, matches naive)"),
        (0, 2, 37, "Cyclic N=49 (m=8, s7=1)"),
        (0, 3, 43, "Non-cyclic N=49 (m=8, s7=2)"),
        (0, 5, 73, "Composite N=91=7*13 (m=15, s7=1, s13=1)"),
        # Torsion / gcd(N, 6) > 1 regression cases
        (0, 1, 7, "Torsion N=12 (e2=4, t0=3)"),
        (0, 2, 7, "Torsion N=9 (e2=1, t0=9)"),
        (0, 4, 13, "Torsion N=21 (e2=1, t0=3, size-18 fiber)"),
        (0, 8, 13, "Torsion N=16 (e2=4, t0=1)"),
        (0, 16, 19, "Torsion N=27 (e2=1, t0=9)"),
        (0, 8, 19, "Torsion N=28 (e2=4, t0=1)"),
        (0, 1, 31, "Torsion N=36 (e2=4, t0=9)"),
        (0, 1, 37, "Torsion N=48 (e2=4, t0=3)"),
        # p == 2 mod 3 regression cases
        (0, 7, 59, "p==2 mod 3 N=60 (e2=2, t0=3)"),
        # General j != 0 regression curve with full 2-torsion (e2=4)
        (1, 2, 43, "General j!=0 curve y^2 = x^3 + x + 2 over F_43 (e2=4)"),
    ]
    regression_records = []
    for a, b, p, note in regression_specs:
        res = analyze_curve_fp(a, b, p)
        if a == 0:
            orbits = build_mu6_orbits_from_curve(res)
            target_hist = res["hist_x3"]
            target_im = res["im_pi_x3"]
            orbit_proj = "pi_x3"
        else:
            # General j != 0 curve: Aut = {+1, -1}, cross-check negation orbits against pi_x
            orbits = build_negation_orbits_from_curve(res)
            target_hist = res["hist_x"]
            target_im = res["im_pi_x"]
            orbit_proj = "pi_x"

        hist_os, total_os, im_os = universal_orbit_sum_histogram(res["N"], res["add_tab"], orbits)
        require(
            hist_os == target_hist,
            f"Orbit-sum ({orbit_proj}) cross-check failed on {note}: {hist_os} vs {target_hist}",
        )
        require(
            total_os == res["total_triples"] and im_os == target_im,
            f"Orbit-sum ({orbit_proj}) conservation failed on {note}",
        )

        # Also verify 3 | N <=> b is square mod p for j=0, p == 1 mod 3
        if a == 0 and p % 3 == 1:
            is_sq = pow(b, (p - 1) // 2, p) == 1
            require((res["N"] % 3 == 0) == is_sq, f"3|N <=> b square failed at p={p}, b={b}")

        regression_records.append({
            "note": note,
            "a": a,
            "b": b,
            "p": p,
            "N": res["N"],
            "e2": res["e2"],
            "t0": res["t0"],
            "s7": res["s7"],
            "s13": res["s13"],
            "s19": res["s19"],
            "total_triples": res["total_triples"],
            "im_pi_x": res["im_pi_x"],
            "im_pi_x3": res["im_pi_x3"],
            "hist_x": {str(k): v for k, v in res["hist_x"].items()},
            "hist_x3": {str(k): v for k, v in res["hist_x3"].items()},
            "orbit_sum_projection": orbit_proj,
            "orbit_sum_verified": True,
        })
    dual_verified_total = sum(1 for r in regression_records if r["orbit_sum_verified"])
    dual_verified_x3 = sum(1 for r in regression_records if r["orbit_sum_verified"] and r["orbit_sum_projection"] == "pi_x3")
    dual_verified_x = sum(1 for r in regression_records if r["orbit_sum_verified"] and r["orbit_sum_projection"] == "pi_x")
    print(
        f"  Verified {dual_verified_total}/{len(regression_records)} regression/torsion curves via dual engines "
        f"({dual_verified_x3} j=0 under pi_x3, {dual_verified_x} j!=0 under pi_x).",
        flush=True,
    )

    print("\n=== 5. Non-prime extension field F_25 (supersingular j=0 curves) ===", flush=True)
    f25_records = verify_f25_extension()
    print(f"  Verified {len(f25_records)} curves over F_25 (including supersingular N=31).", flush=True)

    print("\n=== 6. Pure Group-Theoretic Engine: Abstract finite Z[omega]-modules ===", flush=True)
    module_records = []
    # Cyclic modules
    for N, lam in (
        (7, 2), (13, 3), (19, 7), (31, 5), (37, 10), (43, 6), (49, 18),
        (61, 13), (67, 29), (73, 8), (79, 23), (91, 9), (133, 11), (169, 22), (247, 68),
    ):
        module_records.append(verify_abstract_module(
            f"Z/{N}Z (lam={lam})",
            list(range(N)),
            lambda a, b, N=N: (a + b) % N,
            lambda a, N=N: (-a) % N,
            lambda a, lam=lam, N=N: (lam * a) % N,
        ))
    # Inert prime modules Z[w]/(q)
    for q in (5, 11):
        elems = [(a, b) for a in range(q) for b in range(q)]
        module_records.append(verify_abstract_module(
            f"Z[w]/({q})",
            elems,
            lambda x, y, q=q: ((x[0] + y[0]) % q, (x[1] + y[1]) % q),
            lambda x, q=q: ((-x[0]) % q, (-x[1]) % q),
            lambda x, q=q: ((-x[1]) % q, (x[0] - x[1]) % q),
        ))
    # Split non-cyclic elliptic-rank modules (Z/ell)^2
    for ell, l1, l2 in ((7, 2, 4), (13, 3, 9), (19, 7, 11)):
        elems = [(a, b) for a in range(ell) for b in range(ell)]
        module_records.append(verify_abstract_module(
            f"(Z/{ell}Z)^2 [split]",
            elems,
            lambda x, y, ell=ell: ((x[0] + y[0]) % ell, (x[1] + y[1]) % ell),
            lambda x, ell=ell: ((-x[0]) % ell, (-x[1]) % ell),
            lambda x, l1=l1, l2=l2, ell=ell: ((l1 * x[0]) % ell, (l2 * x[1]) % ell),
        ))
    # Non-elliptic rank-2 same-eigenspace modules (Z[w]/pi_ell)^2
    for ell, l1 in ((7, 2), (13, 3), (19, 7)):
        elems = [(a, b) for a in range(ell) for b in range(ell)]
        module_records.append(verify_abstract_module(
            f"(Z[w]/pi_{ell})^2 [rank-2 same]",
            elems,
            lambda x, y, ell=ell: ((x[0] + y[0]) % ell, (x[1] + y[1]) % ell),
            lambda x, ell=ell: ((-x[0]) % ell, (-x[1]) % ell),
            lambda x, l1=l1, ell=ell: ((l1 * x[0]) % ell, (l1 * x[1]) % ell),
        ))
    print(f"  Verified {len(module_records)} abstract Z[omega]-modules (100% match Theorem 3).", flush=True)

    # Also verify all 40 gcd(N, 6) > 1 curves for p == 1 mod 3, 7 <= p <= 79
    div6_checked = 0
    for p in range(7, 80):
        if not is_prime(p) or p % 3 != 1:
            continue
        g = primitive_root(p)
        for e in range(6):
            b = pow(g, e, p)
            pts = enumerate_ec_fp(0, b, p)
            if len(pts) % 6 == 1:
                continue
            res = analyze_curve_fp(0, b, p)
            is_sq = pow(b, (p - 1) // 2, p) == 1
            require((res["N"] % 3 == 0) == is_sq, f"3|N <=> b square failed at p={p}, b={b}")
            div6_checked += 1
    print(f"\n=== 7. Checked {div6_checked} additional torsion curves (7 <= p <= 79, gcd(N,6)>1) for Theorem 2 & (3|N <=> b square). ===", flush=True)

    summary = {
        "eisenstein_36_norm_audit": norm_audit,
        "summary_counts": {
            "j0_p1mod3_coprime6_curves_verified": len(mod1_coprime6_records),
            "j0_p1mod3_coprime6_naive_matches": naive_matches,
            "j0_p1mod3_coprime6_naive_exceptions": naive_exceptions,
            "observed_s7_s13_s19_combinations": {str(k): v for k, v in sorted(s_combos.items())},
            "j0_p2mod3_curves_verified": mod2_count,
            "j0_p1mod3_div6_curves_verified": div6_checked,
            "regression_and_torsion_curves_dual_verified": dual_verified_total,
            "regression_and_torsion_curves_total": len(regression_records),
            "regression_orbit_sum_pi_x3_verified": dual_verified_x3,
            "regression_orbit_sum_pi_x_verified": dual_verified_x,
            "proof_identities_verified": norm_audit["proof_identity_checks_passed"],
            "f25_extension_curves_verified": len(f25_records),
            "abstract_Z_omega_modules_verified": len(module_records),
        },
        "j0_p1mod3_coprime6_curves": mod1_coprime6_records,
        "j0_p2mod3_samples": mod2_samples,
        "regression_and_torsion_curves": regression_records,
        "f25_extension_curves": f25_records,
        "abstract_Z_omega_modules": module_records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL VERIFICATION CHECKS PASSED. Wrote {args.output}")


if __name__ == "__main__":
    main()
