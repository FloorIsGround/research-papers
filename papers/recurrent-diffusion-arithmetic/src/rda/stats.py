"""Exact finite-sample statistical utilities (Clopper-Pearson, Wilson, McNemar, seed aggregation).

Uses mpmath (bundled with sympy) for exact incomplete-Beta CDF inversion without requiring scipy.
"""

from __future__ import annotations

import math
from typing import Iterable

import mpmath as mp


def _regularized_beta(x: float, a: float, b: float) -> float:
    return float(mp.betainc(a, b, 0, x, regularized=True))


def _beta_ppf(q: float, a: float, b: float, tol: float = 1e-12) -> float:
    """Monotone bisection inverse of the regularized incomplete Beta CDF I_x(a, b) = q."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _regularized_beta(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return 0.5 * (lo + hi)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError(f"k={k} out of range [0, {n}]")
    lo = 0.0 if k == 0 else _beta_ppf(alpha / 2.0, k, n - k + 1)
    hi = 1.0 if k == n else _beta_ppf(1.0 - alpha / 2.0, k + 1, n - k)
    return (lo, hi)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson score binomial confidence interval (default 95%)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError(f"k={k} out of range [0, {n}]")
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial test p-value on discordant pairs (n10, n01)."""
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    # Sum_{i=0..k} C(m, i) * 2^{-m}, doubled and capped at 1.0
    total = sum(math.comb(m, i) for i in range(k + 1))
    p = 2.0 * total * (0.5 ** m)
    return min(1.0, float(p))


def summarize_seeds(values: Iterable[float]) -> dict[str, float]:
    """Summarize scalar metrics across independent seeds."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        raise ValueError("Empty sequence")
    mean = sum(xs) / n
    if n == 1:
        std = 0.0
    else:
        var = sum((x - mean) ** 2 for x in xs) / (n - 1)
        std = math.sqrt(var)
    return {
        "n_seeds": n,
        "mean": mean,
        "std": std,
        "min": min(xs),
        "max": max(xs),
    }


def proportion_report(k: int, n: int) -> dict[str, float | int]:
    """Return exact count, rate, Wilson 95% CI, and Clopper-Pearson 95% CI."""
    w_lo, w_hi = wilson_ci(k, n)
    cp_lo, cp_hi = clopper_pearson_ci(k, n)
    return {
        "hits": int(k),
        "n": int(n),
        "rate": k / n if n > 0 else 0.0,
        "wilson_95": [round(w_lo, 6), round(w_hi, 6)],
        "cp_95": [round(cp_lo, 6), round(cp_hi, 6)],
    }
