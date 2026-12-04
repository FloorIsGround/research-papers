"""Exact j=0 elliptic-curve (y^2 = x^3 + 7 mod p) arithmetic, Cornacchia CM order
counting, and deterministic prime-disjoint splits.

Provenance: Adapted read-only from the baseline Stage 1-2 source
(`src/ec_looped_diffusion/curves.py`, commit `54ae69f6597e47c746beab677618de7b84293531`,
SHA-256: 771ceaf85053aa3e0becc7ca4cbfa5e4fb96fe85b82b6527aa6c4179643d0352), restricted
to the forward arithmetic and prime-split primitives used in Stages 1-2.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Optional

import sympy

Point = Optional[tuple[int, int]]  # None represents point at infinity O
JacPoint = tuple[int, int, int]    # (X, Y, Z) with x = X/Z^2, y = Y/Z^3; Z=0 is O

SECP256K1_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F


def is_on_curve(pt: Point, p: int, b_coeff: int = 7) -> bool:
    if pt is None:
        return True
    x, y = pt
    return (y * y - (x * x * x + b_coeff)) % p == 0


def ec_add(p1: Point, p2: Point, p: int) -> Point:
    """Exact affine point addition on y^2 = x^3 + 7 mod p."""
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def ec_dbl(pt: Point, p: int) -> Point:
    if pt is None:
        return None
    x1, y1 = pt
    if y1 % p == 0:
        return None
    lam = (3 * x1 * x1 * pow(2 * y1, -1, p)) % p
    x3 = (lam * lam - 2 * x1) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def ec_neg(pt: Point, p: int) -> Point:
    if pt is None:
        return None
    return (pt[0], (-pt[1]) % p)


def ec_mul(k: int, pt: Point, p: int) -> Point:
    """Exact double-and-add scalar multiplication [k]P on y^2 = x^3 + 7 mod p."""
    if k < 0:
        pt = ec_neg(pt, p)
        k = -k
    res: Point = None
    addend = pt
    while k > 0:
        if k & 1:
            res = ec_add(res, addend, p)
        addend = ec_dbl(addend, p)
        k >>= 1
    return res


def aff_to_jac(pt: Point, p: int, z: int = 1) -> JacPoint:
    if pt is None:
        return (1, 1, 0)
    z = z % p
    if z == 0:
        z = 1
    z2 = (z * z) % p
    z3 = (z2 * z) % p
    return ((pt[0] * z2) % p, (pt[1] * z3) % p, z)


def jac_to_aff(jpt: JacPoint, p: int) -> Point:
    X, Y, Z = jpt
    if Z % p == 0:
        return None
    inv_z = pow(Z, -1, p)
    inv_z2 = (inv_z * inv_z) % p
    inv_z3 = (inv_z2 * inv_z) % p
    return ((X * inv_z2) % p, (Y * inv_z3) % p)


def jac_dbl(jpt: JacPoint, p: int) -> JacPoint:
    """Inversion-free Jacobian doubling dbl-2009-l for a = 0 (y^2 = x^3 + 7 mod p)."""
    X1, Y1, Z1 = jpt
    if Z1 % p == 0 or Y1 % p == 0:
        return (1, 1, 0)
    A = (X1 * X1) % p
    B = (Y1 * Y1) % p
    C = (B * B) % p
    D = (2 * (((X1 + B) * (X1 + B) - A - C) % p)) % p
    E = (3 * A) % p
    F = (E * E) % p
    X3 = (F - 2 * D) % p
    Y3 = (E * (D - X3) - 8 * C) % p
    Z3 = (2 * Y1 * Z1) % p
    return (X3, Y3, Z3)


def jac_add(p1: JacPoint, p2: JacPoint, p: int) -> JacPoint:
    """Inversion-free Jacobian addition (add-2007-bl) for a = 0."""
    X1, Y1, Z1 = p1
    X2, Y2, Z2 = p2
    if Z1 % p == 0:
        return p2
    if Z2 % p == 0:
        return p1
    Z1Z1 = (Z1 * Z1) % p
    Z2Z2 = (Z2 * Z2) % p
    U1 = (X1 * Z2Z2) % p
    U2 = (X2 * Z1Z1) % p
    S1 = (Y1 * Z2 * Z2Z2) % p
    S2 = (Y2 * Z1 * Z1Z1) % p
    if U1 == U2:
        if S1 == S2:
            return jac_dbl(p1, p)
        return (1, 1, 0)
    H = (U2 - U1) % p
    I = (4 * H * H) % p
    J = (H * I) % p
    r = (2 * (S2 - S1)) % p
    V = (U1 * I) % p
    X3 = (r * r - J - 2 * V) % p
    Y3 = (r * (V - X3) - 2 * S1 * J) % p
    Z3 = (((Z1 + Z2) * (Z1 + Z2) - Z1Z1 - Z2Z2) * H) % p
    return (X3, Y3, Z3)


def _cornacchia_4p_L2_27M2(p: int) -> tuple[int, int]:
    """Solve 4p = L^2 + 27 M^2 for prime p == 1 (mod 3) in O(log p) steps."""
    r = sympy.sqrt_mod(-3, p)
    assert r is not None
    if r % 2 == 0:
        r = p - r
    a, b = 2 * p, r
    limit = math.isqrt(4 * p)
    while b > limit:
        a, b = b, a % b
    rem = 4 * p - b * b
    assert rem % 3 == 0
    v = math.isqrt(rem // 3)
    assert b * b + 3 * v * v == 4 * p
    u = b
    if v % 3 == 0:
        return abs(u), abs(v // 3)
    for sgn in (1, -1):
        u2 = abs(u + 3 * sgn * v) // 2
        v2 = abs(u - sgn * v) // 2
        if v2 % 3 == 0 and u2 * u2 + 3 * v2 * v2 == 4 * p:
            return u2, v2 // 3
    raise RuntimeError(f"Cornacchia reduction failed for p={p}")


def random_curve_point(p: int, rng: random.Random, b_coeff: int = 7) -> tuple[int, int]:
    """Sample a uniformly random non-infinity affine point on y^2 = x^3 + b mod p."""
    for _ in range(10000):
        x = rng.randrange(0, p)
        rhs = (pow(x, 3, p) + b_coeff) % p
        if rhs == 0:
            return (x, 0)
        if pow(rhs, (p - 1) // 2, p) == 1:
            y = sympy.sqrt_mod(rhs, p)
            assert y is not None
            if rng.getrandbits(1):
                y = (p - y) % p
            return (x, int(y))
    raise RuntimeError(f"Failed to sample point on p={p}")


def _direct_point_count(p: int, b_coeff: int = 7) -> int:
    cnt = 1
    exp = (p - 1) // 2
    for x in range(p):
        rhs = (x * x * x + b_coeff) % p
        if rhs == 0:
            cnt += 1
        elif pow(rhs, exp, p) == 1:
            cnt += 2
    return cnt


def curve_order_j0(p: int, b_coeff: int = 7) -> int:
    """Exact group order #E(F_p) for y^2 = x^3 + b mod p."""
    if p % 3 == 2:
        return p + 1
    if p < 2000:
        return _direct_point_count(p, b_coeff)
    L, M = _cornacchia_4p_L2_27M2(p)
    traces = {
        L, -L,
        (L + 9 * M) // 2, -(L + 9 * M) // 2,
        (L - 9 * M) // 2, -(L - 9 * M) // 2,
    }
    candidates = [p + 1 - t for t in traces if p + 1 - t > 0]
    rng = random.Random(p ^ 0x5EED1234)
    pts = [random_curve_point(p, rng, b_coeff) for _ in range(6)]
    survivors = [n for n in candidates if all(ec_mul(n, pt, p) is None for pt in pts)]
    if len(survivors) == 1:
        return survivors[0]
    for _ in range(30):
        pt = random_curve_point(p, rng, b_coeff)
        survivors = [n for n in survivors if ec_mul(n, pt, p) is None]
        if len(survivors) == 1:
            return survivors[0]
    d = 2
    while pow(d, (p - 1) // 2, p) == 1:
        d += 1
    b_twist = (b_coeff * pow(d, 3, p)) % p
    twist_pts = [random_curve_point(p, rng, b_twist) for _ in range(20)]
    survivors = [
        n for n in survivors
        if all(ec_mul(2 * (p + 1) - n, pt, p) is None for pt in twist_pts)
    ]
    if len(survivors) == 1:
        return survivors[0]
    raise RuntimeError(f"Ambiguous CM order for p={p}: {survivors}")


@dataclass(frozen=True)
class CurveSpec:
    p: int
    n: int
    bit_width: int
    is_prime_order: bool
    beta: int
    lam: int
    two_torsion_x: Optional[int] = None


def cube_root_unity_mod(m: int) -> int:
    if (m - 1) % 3 != 0:
        return 1
    for g in range(2, min(m, 500)):
        b = pow(g, (m - 1) // 3, m)
        if b != 1 and pow(b, 3, m) == 1:
            return b
    return 1


def split_bucket(p: int) -> str:
    """Deterministic BLAKE2b hash-based prime split: 70% train / 15% val / 15% test."""
    h = int(hashlib.blake2b(str(p).encode(), digest_size=8).hexdigest(), 16) % 100
    if h < 70:
        return "train"
    if h < 85:
        return "val"
    return "test"


def generate_prime_order_curves(
    bit_width: int,
    count: int,
    *,
    split: Optional[str] = None,
    seed: int = 2026,
) -> list[CurveSpec]:
    """Generate distinct prime-order j=0 curves y^2 = x^3 + 7 mod p with p in [2^(b-1), 2^b)."""
    lo = 1 << (bit_width - 1)
    hi = (1 << bit_width) - 1
    curves: list[CurveSpec] = []
    seen: set[int] = set()

    if bit_width <= 18:
        primes = [int(p) for p in sympy.primerange(lo, hi + 1) if p % 3 == 1]
        rng = random.Random(seed ^ (bit_width * 9973))
        rng.shuffle(primes)
        iterator = iter(primes)
    else:
        rng = random.Random(seed ^ (bit_width * 9973))

        def _rand_primes():
            for _ in range(max(50000, count * 4000)):
                cand = rng.randrange(lo | 1, hi + 1, 2)
                if cand % 3 != 1:
                    continue
                if sympy.isprime(cand):
                    yield cand

        iterator = _rand_primes()

    for p in iterator:
        if p in seen:
            continue
        seen.add(p)
        if split is not None and split_bucket(p) != split:
            continue
        n = curve_order_j0(p)
        if not sympy.isprime(n) or n == p:
            continue
        beta = cube_root_unity_mod(p)
        lam = 1
        if (n - 1) % 3 == 0:
            g = random_curve_point(p, random.Random(p ^ 17))
            bg = ((beta * g[0]) % p, g[1])
            c1 = cube_root_unity_mod(n)
            c2 = (c1 * c1) % n
            if ec_mul(c1, g, p) == bg:
                lam = c1
            elif ec_mul(c2, g, p) == bg:
                lam = c2
        curves.append(
            CurveSpec(
                p=p,
                n=n,
                bit_width=bit_width,
                is_prime_order=True,
                beta=beta,
                lam=lam,
                two_torsion_x=None,
            )
        )
        if len(curves) >= count:
            break
    return curves
