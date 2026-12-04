"""Unit tests for the standalone `rda` package:
- Exact j=0 curve math & prime-disjoint splits
- Zero target leakage audit
- Bit-identical initial parameter digest across diffusion vs. direct sum-bit controls
- Exact statistical intervals (Clopper-Pearson, Wilson, McNemar)
- Exact composed EC ALU operation counts
- Inference NFE/core-eval accounting across (K, S, R)
"""

from __future__ import annotations

import random

import sympy
import torch

from rda.curves import (
    aff_to_jac,
    ec_add,
    ec_dbl,
    ec_mul,
    generate_prime_order_curves,
    is_on_curve,
    jac_add,
    jac_dbl,
    jac_to_aff,
    random_curve_point,
    split_bucket,
)
from rda.model import (
    LoopedCarryConfig,
    LoopedCarryDiffusion,
    audit_zero_leakage,
    parameter_digest,
)
from rda.stats import clopper_pearson_ci, exact_mcnemar_p, wilson_ci
from rda.tasks import (
    NeuralModALU,
    generate_adversarial_carry_dataset,
    training_width_curve_splits,
)


def test_curve_math_and_prime_splits():
    tr, va, te = training_width_curve_splits(seed=2026)
    for w in (8, 10, 12, 14, 16):
        s_tr = {c.p for c in tr[w]}
        s_va = {c.p for c in va[w]}
        s_te = {c.p for c in te[w]}
        assert s_tr and s_va and s_te
        assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)
        assert all(split_bucket(p) == "train" for p in s_tr)
        assert all(split_bucket(p) == "val" for p in s_va)
        assert all(split_bucket(p) == "test" for p in s_te)

    curves = generate_prime_order_curves(12, 4, seed=42)
    rng = random.Random(123)
    for c in curves:
        assert sympy.isprime(c.p) and sympy.isprime(c.n)
        g = random_curve_point(c.p, rng)
        q = random_curve_point(c.p, rng)
        assert is_on_curve(g, c.p) and is_on_curve(q, c.p)
        assert ec_mul(c.n, g, c.p) is None
        jg = aff_to_jac(g, c.p, z=rng.randrange(1, c.p))
        jq = aff_to_jac(q, c.p, z=rng.randrange(1, c.p))
        assert jac_to_aff(jac_dbl(jg, c.p), c.p) == ec_dbl(g, c.p)
        assert jac_to_aff(jac_add(jg, jq, c.p), c.p) == ec_add(g, q, c.p)


def test_zero_leakage_init_parity_and_nfe_accounting():
    cfg = LoopedCarryConfig(
        cond_dim=5, num_ops=3, target_vocab=2, d_model=48, n_heads=6, d_ff=96,
        prelude_layers=1, core_layers=2, coda_layers=1, default_loops=3,
    )
    torch.manual_seed(99)
    m1 = LoopedCarryDiffusion(cfg)
    torch.manual_seed(99)
    m2 = LoopedCarryDiffusion(cfg)
    assert parameter_digest(m1) == parameter_digest(m2)
    assert audit_zero_leakage(m1, torch.device("cpu")) == 0.0

    cond = torch.randn(2, 16, 5)
    ops = torch.tensor([0, 1])
    tgt = torch.randint(0, 2, (2, 16))
    l_diff = m1.compute_diffusion_loss(cond, ops, tgt, num_loops=3)
    l_dir = m2.compute_direct_sum_loss(cond, ops, tgt, num_loops=3)
    assert torch.isfinite(l_diff) and torch.isfinite(l_dir)

    m1.eval()
    _, _, s1 = m1.denoise_predict_with_stats(cond, ops, num_loops=6, iterative_steps=1, refine_steps=0)
    assert s1["total_nfes"] == 1 and s1["total_core_evals"] == 6
    _, _, s4 = m1.denoise_predict_with_stats(cond, ops, num_loops=4, iterative_steps=4, refine_steps=0, conf_threshold=1.01)
    assert s4["unmask_nfes"] == 4 and s4["total_core_evals"] == 16


def test_statistical_intervals_and_mcnemar():
    # Exact 0/32 and 32/32 Clopper-Pearson bounds: 1 - 0.025^(1/32) ≈ 0.108875
    lo0, hi0 = clopper_pearson_ci(0, 32)
    lo1, hi1 = clopper_pearson_ci(32, 32)
    assert lo0 == 0.0 and abs(hi0 - (1.0 - 0.025 ** (1.0 / 32.0))) < 1e-6
    assert hi1 == 1.0 and abs(lo1 - (0.025 ** (1.0 / 32.0))) < 1e-6

    wlo, whi = wilson_ci(16, 32)
    assert 0.3 < wlo < 0.5 < whi < 0.7
    assert exact_mcnemar_p(0, 0) == 1.0
    assert abs(exact_mcnemar_p(10, 0) - 2.0 * (0.5 ** 10)) < 1e-12


def test_adversarial_carry_wrap_metadata_and_ec_op_counts():
    primes = [11818222758064413811]
    p_arr, a_arr, b_arr, r_arr, wraps = generate_adversarial_carry_dataset(
        primes, bit_width=64, carry_len=48, num_samples=64, seed=20260
    )
    assert len(wraps) == 64
    for i in range(64):
        assert (a_arr[i] + b_arr[i]) % p_arr[i] == r_arr[i]
        assert wraps[i] == ((a_arr[i] + b_arr[i]) >= p_arr[i])
        # Lower 48 bits of a are all 1s, bit 0 of b is 1, bits 1..47 of b are 0
        assert (a_arr[i] & ((1 << 48) - 1)) == ((1 << 48) - 1)
        assert (b_arr[i] & ((1 << 48) - 1)) == 1

    # Verify exact ALU op count formulas in NeuralModALU: dbl = 7W+13, add = 16W+13
    cfg = LoopedCarryConfig(
        cond_dim=5, num_ops=3, target_vocab=2, d_model=24, n_heads=6, d_ff=48,
        prelude_layers=1, core_layers=2, coda_layers=1, default_loops=2,
    )
    m = LoopedCarryDiffusion(cfg).eval()
    W = 12
    alu = NeuralModALU(m, width=W, num_loops=2, device=torch.device("cpu"), refine_steps=0)
    alu.jac_dbl_batch([3739], [10], [20], [1])
    assert alu.total_ops == 7 * W + 13
    alu2 = NeuralModALU(m, width=W, num_loops=2, device=torch.device("cpu"), refine_steps=0)
    alu2.jac_add_batch([3739], [10], [20], [1], [30], [40], [1])
    assert alu2.total_ops == 16 * W + 13
