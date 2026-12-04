"""Unit tests for Kogge-Stone interval invariance, bit conversions, and K=2 ceiling."""

from __future__ import annotations

import itertools
import random

import torch

from carry_monoid.evaluate import exact_k2_theoretical_ceiling
from carry_monoid.model import KStatePrefixScanAdder, bits_to_ints, ints_to_bits
from carry_monoid.verifier import symbolic_kogge_stone_add


def test_kogge_stone_disjoint_adjacent_interval_invariant() -> None:
    """Verify symbolically that the inclusive Kogge-Stone doubling schedule combines
    strictly adjacent, disjoint intervals in MSB-on-left order for every L in [2, 65].
    """
    for L in range(2, 66):
        # Each position i starts with interval [i, i]
        intervals = [(i, i) for i in range(L)]
        offset = 1
        while offset < L:
            nxt = list(intervals[:offset])
            for i in range(offset, L):
                hi_lo, hi_hi = intervals[i]
                lo_lo, lo_hi = intervals[i - offset]
                # Disjoint and strictly adjacent: lo covers [lo_lo, lo_hi], hi covers [lo_hi + 1, hi_hi]
                assert hi_lo == lo_hi + 1, f"Overlap or gap at L={L}, offset={offset}, i={i}"
                nxt.append((lo_lo, hi_hi))
            intervals = nxt
            offset *= 2
        for i in range(L):
            assert intervals[i] == (0, i), f"Incomplete prefix at L={L}, i={i}: {intervals[i]}"


def test_ints_bits_roundtrip_small_and_large_widths() -> None:
    device = torch.device("cpu")
    rng = random.Random(1234)
    for W in (1, 2, 12, 62, 63, 256, 1024):
        vals = [0, 1, (1 << W) - 1] + [rng.randrange(0, 1 << W) for _ in range(5)]
        bits = ints_to_bits(vals, W + 1, device)
        back = bits_to_ints(bits.long())
        assert back == vals


def test_exact_k2_dp_ceiling_matches_exhaustive_enumeration() -> None:
    """Verify the DP combinatorial count for left-zero K=2 1-step lookahead against exhaustive W=2,3,4."""
    left_zero_k2 = {
        "K": 2,
        "encoder_table": [1, 1, 1, 0],  # 1=no-gen, 0=gen
        "init_state": 1,
        "compose_table": [[0, 0], [1, 1]],
        "decoder_table": [[1, 0, 0, 1], [0, 1, 1, 0]],
    }
    dp = exact_k2_theoretical_ceiling(widths=(2, 3, 4))
    for W in (2, 3, 4):
        tot = 0
        exact = 0
        for a, b in itertools.product(range(1 << W), repeat=2):
            tot += 1
            if symbolic_kogge_stone_add(left_zero_k2, a, b, W) == a + b:
                exact += 1
        assert abs(dp[f"W{W}"]["exact_fraction"] - (exact / tot)) < 1e-12


def test_model_forward_shapes_all_modes() -> None:
    device = torch.device("cpu")
    for mode in ("bilinear_mlp", "mlp_only", "bilinear_only"):
        m = KStatePrefixScanAdder(K=3, d_model=32, compose_mode=mode).to(device)
        a = ints_to_bits([0, 1, 3], 4, device)
        b = ints_to_bits([0, 2, 5], 4, device)
        m.train()
        logits, ent = m(a, b, tau=0.5, hard_ste=False)
        assert logits.shape == (3, 4)
        assert torch.isfinite(logits).all()
        assert torch.isfinite(ent)
        m.eval()
        logits_ev, _ = m(a, b)
        assert logits_ev.shape == (3, 4)
