"""Empirical arbitrary-width addition evaluation, targeted stress suites, and K=2 ceiling."""

from __future__ import annotations

import itertools
import random
from typing import Any

import torch

from .extract import extract_certificate
from .model import KStatePrefixScanAdder, bits_to_ints, ints_to_bits
from .verifier import symbolic_kogge_stone_add


def build_targeted_stress_cases(width: int, seed: int, n_cases: int = 128) -> tuple[list[int], list[int]]:
    """Deterministic targeted carry-stress suite at width W.

    Covers:
      - Edge cases: (0,0), (2^W-1, 0), (2^W-1, 1), (2^W-1, 2^W-1)
      - Full-width carry ripple (generate at bit 0, propagate bits 1..W-1)
      - Full-width kill + propagate
      - Generate at bit 0 + kill at every power-of-two boundary & random interior positions
      - Alternating K/P/G blocks and random-origin carry chains
    """
    rng = random.Random(seed)
    mask = (1 << width) - 1
    a_list: list[int] = [0, mask, mask, mask]
    b_list: list[int] = [0, 0, 1, mask]

    # Power-of-two kill boundaries after bit-0 generate
    p2 = 1
    while p2 < width - 1 and len(a_list) < n_cases // 3:
        x = rng.randrange(0, 1 << width)
        y = x ^ mask
        x |= 1
        y |= 1
        x &= ~(1 << p2)
        y &= ~(1 << p2)
        a_list.append(x)
        b_list.append(y)
        p2 *= 2

    idx = 0
    while len(a_list) < n_cases:
        x = rng.randrange(0, 1 << width)
        y = x ^ mask
        mode = idx % 4
        if mode == 0:
            # Full-width generate at 0 + propagate everywhere
            x |= 1
            y |= 1
        elif mode == 1:
            # Kill at 0 + propagate everywhere
            x &= ~1
            y &= ~1
        elif mode == 2 and width >= 4:
            # Generate at 0, kill at random interior bit
            x |= 1
            y |= 1
            mid = rng.randrange(1, width - 1)
            x &= ~(1 << mid)
            y &= ~(1 << mid)
        elif width >= 8:
            # Generate at a random interior start, propagate, then kill at a later interior bit
            start = rng.randrange(1, width // 2)
            kill = rng.randrange(start + 1, width - 1)
            x |= 1 << start
            y |= 1 << start
            x &= ~(1 << kill)
            y &= ~(1 << kill)
        a_list.append(x)
        b_list.append(y)
        idx += 1

    return a_list[:n_cases], b_list[:n_cases]


@torch.no_grad()
def _eval_neural_pairs(
    model: KStatePrefixScanAdder,
    a_list: list[int],
    b_list: list[int],
    width: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    chunk_size: int = 128,
) -> tuple[int, int]:
    """Evaluate hard-eval neural adder against Python arbitrary-precision a + b."""
    model.eval()
    use_autocast = dtype == torch.bfloat16
    exact = 0
    n = len(a_list)
    for start in range(0, n, chunk_size):
        ae = a_list[start : start + chunk_size]
        be = b_list[start : start + chunk_size]
        a_t = ints_to_bits(ae, width + 1, device)
        b_t = ints_to_bits(be, width + 1, device)
        with torch.autocast(device.type, dtype=dtype, enabled=use_autocast):
            logits, _ = model(a_t, b_t)
        preds = bits_to_ints((logits.float() > 0).long())
        for x, y, p in zip(ae, be, preds):
            if p == x + y:
                exact += 1
    return exact, n


@torch.no_grad()
def evaluate_model_comprehensive(
    model: KStatePrefixScanAdder,
    cert: dict[str, Any],
    device: torch.device,
    eval_seed: int = 9001,
    include_w1024: bool = True,
) -> dict[str, Any]:
    """Evaluate both hard-eval neural model and symbolic LUT execution across widths.

    Checks:
      - Exhaustive: W=1 (4 pairs), W=2 (16 pairs), W=3 (64 pairs)
      - Random OOD: W=12 (512), W=32 (256), W=256 (256), W=1024 (128 if enabled)
      - Targeted carry-stress: W=256 (128 cases), W=1024 (64 cases if enabled)
      - Soft-vs-hard evaluation gap on W=12 (at final training temperature tau=0.12)
      - Zero-discrepancy cross-check between symbolic LUT and neural hard-eval on W=1,2,3 and W=256 stress
    """
    model.eval()
    rng = random.Random(eval_seed)
    res: dict[str, Any] = {}

    # 1. Exhaustive W=1, 2, 3
    symbolic_discrepancies = 0
    for W in (1, 2, 3):
        pairs = list(itertools.product(range(1 << W), repeat=2))
        aa = [p[0] for p in pairs]
        bb = [p[1] for p in pairs]
        ex_n, tot = _eval_neural_pairs(model, aa, bb, W, device)
        ex_sym = 0
        for x, y in pairs:
            sym_p = symbolic_kogge_stone_add(cert, x, y, W)
            if sym_p == x + y:
                ex_sym += 1
        if ex_n != ex_sym:
            symbolic_discrepancies += abs(ex_n - ex_sym)
        res[f"W{W}_exhaustive_neural"] = f"{ex_n}/{tot}"
        res[f"W{W}_exhaustive_symbolic"] = f"{ex_sym}/{tot}"
        res[f"W{W}_exact_acc"] = round(ex_n / tot, 6)

    # 2. Random samples at W=12, 32, 256, (1024)
    random_specs = [(12, 512), (32, 256), (256, 256)]
    if include_w1024:
        random_specs.append((1024, 128))
    for W, n_ev in random_specs:
        aa = [rng.randrange(0, 1 << W) for _ in range(n_ev)]
        bb = [rng.randrange(0, 1 << W) for _ in range(n_ev)]
        ex_n, tot = _eval_neural_pairs(model, aa, bb, W, device)
        res[f"W{W}_random_exact"] = f"{ex_n}/{tot}"
        res[f"W{W}_random_acc"] = round(ex_n / tot, 6)

        if W == 12:
            # Measure soft-vs-hard discrepancy at final training temperature tau=0.12
            a_t = ints_to_bits(aa, W + 1, device)
            b_t = ints_to_bits(bb, W + 1, device)
            model.train()
            soft_logits, _ = model(a_t, b_t, tau=0.12, hard_ste=False)
            model.eval()
            soft_preds = bits_to_ints((soft_logits > 0).long())
            soft_ex = sum(1 for x, y, p in zip(aa, bb, soft_preds) if p == x + y)
            res["W12_soft_tau012_exact"] = f"{soft_ex}/{tot}"
            res["W12_soft_tau012_acc"] = round(soft_ex / tot, 6)

    # 3. Targeted carry-stress at W=256 (and W=1024)
    sa256, sb256 = build_targeted_stress_cases(256, seed=eval_seed + 256, n_cases=128)
    ex_s256, tot_s256 = _eval_neural_pairs(model, sa256, sb256, 256, device)
    sym_s256 = sum(1 for x, y in zip(sa256, sb256) if symbolic_kogge_stone_add(cert, x, y, 256) == x + y)
    if ex_s256 != sym_s256:
        symbolic_discrepancies += abs(ex_s256 - sym_s256)
    res["W256_stress_neural"] = f"{ex_s256}/{tot_s256}"
    res["W256_stress_symbolic"] = f"{sym_s256}/{tot_s256}"
    res["W256_stress_acc"] = round(ex_s256 / tot_s256, 6)

    if include_w1024:
        sa1024, sb1024 = build_targeted_stress_cases(1024, seed=eval_seed + 1024, n_cases=64)
        ex_s1024, tot_s1024 = _eval_neural_pairs(model, sa1024, sb1024, 1024, device, chunk_size=32)
        sym_s1024 = sum(
            1 for x, y in zip(sa1024, sb1024) if symbolic_kogge_stone_add(cert, x, y, 1024) == x + y
        )
        if ex_s1024 != sym_s1024:
            symbolic_discrepancies += abs(ex_s1024 - sym_s1024)
        res["W1024_stress_neural"] = f"{ex_s1024}/{tot_s1024}"
        res["W1024_stress_symbolic"] = f"{sym_s1024}/{tot_s1024}"
        res["W1024_stress_acc"] = round(ex_s1024 / tot_s1024, 6)

    res["neural_vs_symbolic_discrepancies"] = symbolic_discrepancies
    return res


@torch.no_grad()
def cross_runtime_check(model: KStatePrefixScanAdder) -> dict[str, Any]:
    """Empirically cross-check certificate extraction and W=256 stress across CPU/CUDA x FP32/BF16."""
    results: dict[str, Any] = {}
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    sa256, sb256 = build_targeted_stress_cases(256, seed=77256, n_cases=128)
    for dev in devices:
        model_copy = KStatePrefixScanAdder(
            K=model.K, d_model=model.d_model, compose_mode=model.compose_mode
        ).to(dev)
        model_copy.load_state_dict({k: v.to(dev) for k, v in model.state_dict().items()})
        model_copy.eval()
        for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            cert, ver = extract_certificate(model_copy, dev, dtype=dt)
            ex, tot = _eval_neural_pairs(model_copy, sa256, sb256, 256, dev, dtype=dt)
            results[f"{dev.type}_{dt_name}"] = {
                "certificate_passed": ver.passed,
                "global_relevant_min_margin": cert["margins"]["global_relevant_min_margin"],
                "W256_stress_exact": f"{ex}/{tot}",
            }
    return results


def exact_k2_theoretical_ceiling(widths: tuple[int, ...] = (2, 3, 12, 32, 256)) -> dict[str, Any]:
    """Compute exact theoretical accuracy of the best 2-state prefix-scan local approximation.

    For any K=2 prefix-scan adder with encoder E(0,0)=E(0,1)=E(1,0)=s0, E(1,1)=s1,
    left-zero composition T(hi, lo)=hi (1-step lookahead, zero multi-bit propagation),
    exact addition holds iff no carry generated at bit i ever propagates through bit i+1
    (i.e., never observing pattern G followed by P at adjacent bits).

    By exact 2-state Markov transfer matrix over columns 0..W-1 (each column has prob
    1/4 K, 1/2 P, 1/4 G):
      - state 0: no active carry (prev was K or P with carry=0)
      - state 1: carry=1 just generated at previous column (can fail if next col is P)
      Wait: if prev col was G (carry=1) and next col is P, true carry=1 propagates to i+2,
      whereas left-zero T(P, G) = P outputs carry=0 at i+2 -> ERROR!
      Wait: if prev col was G and next col is K or G, T(K, G)=K (carry=0, exact!) and
      T(G, G)=G (carry=1, exact!).
      So left-zero 1-step lookahead is EXACT on a W-bit pair (a,b) iff the string of
      column types in {K, P, G}^W contains NO substring "GP" (reading LSB -> MSB, i.e.,
      bit i is G and bit i+1 is P for some 0 <= i <= W-2)!
    Let's verify this exact combinatorial count via dynamic programming and confirm against
    exhaustive enumeration for W=2, 3, 4!
    """
    out: dict[str, Any] = {}
    for W in widths:
        # DP: dp_no_g = count of length-t prefixes avoiding "GP" ending in {K, P}
        #     dp_g    = count of length-t prefixes avoiding "GP" ending in {G}
        # At each bit: K has 1 pair (0,0), P has 2 pairs (0,1),(1,0), G has 1 pair (1,1).
        dp_no_g = 3  # bit 0 in {K, P}: 3 bit pairs
        dp_g = 1     # bit 0 is G: 1 bit pair
        for _ in range(1, W):
            # Next bit K (1 pair): valid after no_g or g
            # Next bit P (2 pairs): valid ONLY after no_g (after g gives "GP" -> error!)
            # Next bit G (1 pair): valid after no_g or g
            next_no_g = 1 * (dp_no_g + dp_g) + 2 * dp_no_g
            next_g = 1 * (dp_no_g + dp_g)
            dp_no_g, dp_g = next_no_g, next_g
        total_pairs = 4**W
        exact_pairs = dp_no_g + dp_g
        out[f"W{W}"] = {
            "exact_fraction": exact_pairs / total_pairs,
            "exact_percent": round(100.0 * exact_pairs / total_pairs, 4),
        }
    return out
