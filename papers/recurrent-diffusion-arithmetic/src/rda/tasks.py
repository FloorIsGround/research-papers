"""Stage 1–2 modular ALU tasks, adversarial carry generators, NeuralModALU,
and composed Jacobian elliptic-curve verification.

Provenance: Adapted read-only from
`stage1_2_arith.py` (SHA-256: eb7494ac46b16a8a6096b22bc1e9be757b7e9bc3a9f370d3a021413759e8da2b)
and `stage2_extreme_stress.py` (SHA-256: 7484d5e183ec59bfb11e9e63f149b14ccaddde105f06f5cb3d0fff95f2b13f6f).
Preserves identical RNG seeding and prime-split definitions so evaluations match
frozen Stage 1–2 benchmarks, while adding per-row exactness vectors, wrap/no-wrap
stratification, and inference NFE/core-evaluation accounting.
"""

from __future__ import annotations

import math
import random
import time
from typing import Callable

import numpy as np
import sympy
import torch

from rda.curves import (
    SECP256K1_P,
    CurveSpec,
    aff_to_jac,
    ec_add,
    ec_dbl,
    ec_mul,
    generate_prime_order_curves,
    jac_to_aff,
    random_curve_point,
    split_bucket,
)
from rda.model import LoopedCarryConfig, LoopedCarryDiffusion, audit_zero_leakage, parameter_digest
from rda.stats import proportion_report


def ints_to_bits_np(arr: np.ndarray, width: int) -> np.ndarray:
    """Convert 1D int/object array of length B into [B, width] float32 LSB-first bits."""
    B = len(arr)
    out = np.empty((B, width), dtype=np.float32)
    if arr.dtype == object:
        for i in range(width):
            out[:, i] = [(int(v) >> i) & 1 for v in arr]
    else:
        for i in range(width):
            out[:, i] = ((arr >> i) & 1).astype(np.float32)
    return out


def training_width_curve_splits(
    seed: int = 2026,
) -> tuple[dict[int, list[CurveSpec]], dict[int, list[CurveSpec]], dict[int, list[CurveSpec]]]:
    """Generate strictly prime-disjoint Stage 1 train/val/test pools for w in {8,10,12,14,16}."""
    train_curves: dict[int, list[CurveSpec]] = {}
    val_curves: dict[int, list[CurveSpec]] = {}
    test_curves: dict[int, list[CurveSpec]] = {}

    for w in (8, 10, 12, 14, 16):
        tr = generate_prime_order_curves(w, 120, split="train", seed=seed)
        va = generate_prime_order_curves(w, 30, split="val", seed=seed)
        te = generate_prime_order_curves(w, 30, split="test", seed=seed)
        if len(tr) < 4:
            lo, hi = 1 << (w - 1), (1 << w) - 1
            extra_tr = [int(p) for p in sympy.primerange(lo, hi + 1) if p % 3 == 1 and split_bucket(int(p)) == "train"]
            extra_va = [int(p) for p in sympy.primerange(lo, hi + 1) if p % 3 == 1 and split_bucket(int(p)) == "val"]
            extra_te = [int(p) for p in sympy.primerange(lo, hi + 1) if p % 3 == 1 and split_bucket(int(p)) == "test"]
            tr = [CurveSpec(p, p, w, False, 1, 1) for p in extra_tr]
            va = [CurveSpec(p, p, w, False, 1, 1) for p in extra_va]
            te = [CurveSpec(p, p, w, False, 1, 1) for p in extra_te]
        train_curves[w] = tr
        val_curves[w] = va
        test_curves[w] = te
        assert {c.p for c in tr}.isdisjoint({c.p for c in va})
        assert {c.p for c in tr}.isdisjoint({c.p for c in te})
        assert {c.p for c in va}.isdisjoint({c.p for c in te})
    return train_curves, val_curves, test_curves


def stage2_extrapolation_primes(seed: int = 2026) -> tuple[dict[int, list[int]], dict[int, list[CurveSpec]]]:
    """Exact Stage 2 unseen test prime pools for w in {18,20,24,32,48,64,128,256}."""
    ec_curves = {
        18: generate_prime_order_curves(18, 25, split="test", seed=seed),
        20: generate_prime_order_curves(20, 25, split="test", seed=seed),
        24: generate_prime_order_curves(24, 25, split="test", seed=seed),
        32: generate_prime_order_curves(32, 16, split="test", seed=seed),
        48: generate_prime_order_curves(48, 8, split="test", seed=seed),
    }
    rng = random.Random(256256)
    primes = {w: [c.p for c in cs] for w, cs in ec_curves.items()}
    primes[64] = [int(sympy.nextprime((1 << 63) + rng.randrange(1 << 62))) for _ in range(12)]
    primes[128] = [int(sympy.nextprime((1 << 127) + rng.randrange(1 << 126))) for _ in range(8)]
    primes[256] = [SECP256K1_P]
    return primes, ec_curves


def sample_mod_alu_batch(
    primes: list[int],
    bit_width: int,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
    *,
    op_filter: int | None = None,
    force_b_zero: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int, int, int, int]]]:
    """Sample exact modular ALU batch: op 0=(a+b)%p, op 1=(a-b)%p, op 2=(2a+b)%p."""
    p_list = np.empty(batch_size, dtype=object)
    a_list = np.empty(batch_size, dtype=object)
    b_list = np.empty(batch_size, dtype=object)
    r_list = np.empty(batch_size, dtype=object)
    ops = np.empty(batch_size, dtype=np.int64)
    meta: list[tuple[int, int, int, int, int]] = []

    for idx in range(batch_size):
        p = primes[rng.randrange(len(primes))]
        op = op_filter if op_filter is not None else rng.randrange(3)
        a = rng.randrange(0, p)
        b = 0 if force_b_zero else rng.randrange(0, p)
        if op == 0:
            r = (a + b) % p
        elif op == 1:
            r = (a - b) % p
        else:
            r = (2 * a + b) % p
        p_list[idx] = p
        a_list[idx] = a
        b_list[idx] = b
        r_list[idx] = r
        ops[idx] = op
        meta.append((op, p, a, b, r))

    W = bit_width
    p_bits = ints_to_bits_np(p_list, W)
    a_bits = ints_to_bits_np(a_list, W)
    b_bits = ints_to_bits_np(b_list, W)
    is_lsb = np.zeros((batch_size, W), dtype=np.float32)
    is_msb = np.zeros((batch_size, W), dtype=np.float32)
    is_lsb[:, 0] = 1.0
    is_msb[:, W - 1] = 1.0

    cond = np.stack([p_bits, a_bits, b_bits, is_lsb, is_msb], axis=-1)
    tgt = ints_to_bits_np(r_list, W).astype(np.int64)
    return (
        torch.from_numpy(cond).to(device, non_blocking=True),
        torch.from_numpy(ops).to(device, non_blocking=True),
        torch.from_numpy(tgt).to(device, non_blocking=True),
        meta,
    )


def build_mod_alu_tensors(
    ops_list: list[int],
    p_list: list[int],
    a_list: list[int],
    b_list: list[int],
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(ops_list)
    p_arr = np.array(p_list, dtype=object)
    a_arr = np.array(a_list, dtype=object)
    b_arr = np.array(b_list, dtype=object)
    p_bits = ints_to_bits_np(p_arr, width)
    a_bits = ints_to_bits_np(a_arr, width)
    b_bits = ints_to_bits_np(b_arr, width)
    is_lsb = np.zeros((B, width), dtype=np.float32)
    is_msb = np.zeros((B, width), dtype=np.float32)
    is_lsb[:, 0] = 1.0
    is_msb[:, width - 1] = 1.0
    cond = np.stack([p_bits, a_bits, b_bits, is_lsb, is_msb], axis=-1)
    return (
        torch.from_numpy(cond).to(device),
        torch.tensor(ops_list, dtype=torch.long, device=device),
    )


@torch.no_grad()
def evaluate_mod_alu(
    model: LoopedCarryDiffusion,
    primes: list[int],
    bit_width: int,
    num_samples: int,
    num_loops: int,
    device: torch.device,
    *,
    seed: int = 12345,
    iterative_steps: int = 1,
    refine_steps: int = 0,
    conf_threshold: float = 0.95,
    batch_size: int = 256,
    op_filter: int | None = None,
    force_b_zero: bool = False,
    return_row_hits: bool = False,
) -> dict:
    model.eval()
    rng = random.Random(seed ^ (bit_width * 31337))
    total = 0
    exact_hits = 0
    bit_hits = 0
    bit_total = 0
    per_op_hits = {0: 0, 1: 0, 2: 0}
    per_op_tot = {0: 0, 1: 0, 2: 0}
    total_nfes_weighted = 0
    total_core_weighted = 0
    row_hits_list: list[int] = []

    remaining = num_samples
    while remaining > 0:
        bs = min(batch_size, remaining)
        cond, ops, tgt, _ = sample_mod_alu_batch(
            primes, bit_width, bs, rng, device, op_filter=op_filter, force_b_zero=force_b_zero
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            preds, _, stats = model.denoise_predict_with_stats(
                cond,
                ops,
                num_loops=num_loops,
                iterative_steps=iterative_steps,
                refine_steps=refine_steps,
                conf_threshold=conf_threshold,
            )
        eq = preds.eq(tgt)
        row_exact = eq.all(dim=-1)
        exact_hits += int(row_exact.sum().item())
        bit_hits += int(eq.sum().item())
        bit_total += eq.numel()
        total += bs
        total_nfes_weighted += stats["total_nfes"] * bs
        total_core_weighted += stats["total_core_evals"] * bs
        if return_row_hits:
            row_hits_list.extend(int(v) for v in row_exact.cpu().tolist())
        for op_id in (0, 1, 2):
            m = ops.eq(op_id)
            if m.any():
                per_op_hits[op_id] += int(row_exact[m].sum().item())
                per_op_tot[op_id] += int(m.sum().item())
        remaining -= bs

    rep = proportion_report(exact_hits, total)
    out = {
        "exact_acc": exact_hits / max(total, 1),
        "exact_hits": exact_hits,
        "exact_wilson_95": rep["wilson_95"],
        "exact_cp_95": rep["cp_95"],
        "bit_acc": bit_hits / max(bit_total, 1),
        "bit_hits": bit_hits,
        "bit_total": bit_total,
        "add_mod_exact": per_op_hits[0] / max(per_op_tot[0], 1) if per_op_tot[0] else None,
        "sub_mod_exact": per_op_hits[1] / max(per_op_tot[1], 1) if per_op_tot[1] else None,
        "dbl_add_mod_exact": per_op_hits[2] / max(per_op_tot[2], 1) if per_op_tot[2] else None,
        "per_op_counts": {str(k): [per_op_hits[k], per_op_tot[k]] for k in (0, 1, 2)},
        "n": total,
        "mean_nfes": total_nfes_weighted / max(total, 1),
        "mean_core_evals": total_core_weighted / max(total, 1),
    }
    if return_row_hits:
        out["row_hits"] = row_hits_list
    return out


def generate_adversarial_carry_dataset(
    primes: list[int],
    bit_width: int,
    carry_len: int,
    *,
    num_samples: int = 256,
    seed: int = 20260,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[bool]]:
    """Exact Stage 2 adversarial carry-ripple generator plus wrap indicator (a + b >= p)."""
    rng = random.Random(seed ^ (bit_width * 97 + carry_len * 13))
    p_arr = np.empty(num_samples, dtype=object)
    a_arr = np.empty(num_samples, dtype=object)
    b_arr = np.empty(num_samples, dtype=object)
    r_arr = np.empty(num_samples, dtype=object)
    wraps: list[bool] = []

    mask_L = (1 << carry_len) - 1
    for idx in range(num_samples):
        p = primes[rng.randrange(len(primes))]
        hi_bits = rng.randrange(0, max(1, (p >> carry_len)))
        a = (hi_bits << carry_len) | mask_L
        if a >= p:
            a = ((p >> carry_len) - 1) << carry_len | mask_L
            if a < 0:
                a = p - 1
        hi_b = rng.randrange(0, max(1, (p >> carry_len)))
        b = (hi_b << carry_len) | 1
        if b >= p:
            b = 1
        r = (a + b) % p
        p_arr[idx] = p
        a_arr[idx] = a
        b_arr[idx] = b
        r_arr[idx] = r
        wraps.append((a + b) >= p)
    return p_arr, a_arr, b_arr, r_arr, wraps


@torch.no_grad()
def evaluate_adversarial_carry_chains(
    model: LoopedCarryDiffusion,
    primes: list[int],
    bit_width: int,
    carry_len: int,
    num_loops: int,
    device: torch.device,
    *,
    num_samples: int = 256,
    seed: int = 20260,
    iterative_steps: int = 1,
    refine_steps: int = 0,
    conf_threshold: float = 0.95,
    return_row_hits: bool = False,
) -> dict:
    """Evaluate adversarial carry-ripple chains with exact wrap vs. no-wrap breakdown."""
    model.eval()
    p_arr, a_arr, b_arr, r_arr, wraps = generate_adversarial_carry_dataset(
        primes, bit_width, carry_len, num_samples=num_samples, seed=seed
    )
    W = bit_width
    is_lsb = np.zeros((num_samples, W), dtype=np.float32)
    is_msb = np.zeros((num_samples, W), dtype=np.float32)
    is_lsb[:, 0] = 1.0
    is_msb[:, W - 1] = 1.0
    cond = np.stack([
        ints_to_bits_np(p_arr, W),
        ints_to_bits_np(a_arr, W),
        ints_to_bits_np(b_arr, W),
        is_lsb,
        is_msb,
    ], axis=-1)
    tgt = ints_to_bits_np(r_arr, W).astype(np.int64)
    cond_t = torch.from_numpy(cond).to(device)
    ops_t = torch.zeros(num_samples, dtype=torch.long, device=device)
    tgt_t = torch.from_numpy(tgt).to(device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        preds, _, stats = model.denoise_predict_with_stats(
            cond_t,
            ops_t,
            num_loops=num_loops,
            iterative_steps=iterative_steps,
            refine_steps=refine_steps,
            conf_threshold=conf_threshold,
        )
    eq = preds.eq(tgt_t)
    row_exact = eq.all(dim=-1)
    wrap_t = torch.tensor(wraps, dtype=torch.bool, device=device)
    nowrap_t = ~wrap_t

    n_wrap = int(wrap_t.sum().item())
    n_nowrap = int(nowrap_t.sum().item())
    hits_all = int(row_exact.sum().item())
    hits_wrap = int(row_exact[wrap_t].sum().item()) if n_wrap else 0
    hits_nowrap = int(row_exact[nowrap_t].sum().item()) if n_nowrap else 0

    # Also check how many bit errors occur inside the carry window [0..carry_len] vs upper bits
    carry_window_bit_acc = float(eq[:, :carry_len].float().mean().item())
    upper_bit_acc = float(eq[:, carry_len:].float().mean().item()) if carry_len < W else 1.0

    rep = proportion_report(hits_all, num_samples)
    out = {
        "exact_acc": hits_all / num_samples,
        "exact_hits": hits_all,
        "n": num_samples,
        "exact_wilson_95": rep["wilson_95"],
        "exact_cp_95": rep["cp_95"],
        "bit_acc": float(eq.float().mean().item()),
        "carry_window_bit_acc": carry_window_bit_acc,
        "upper_bit_acc": upper_bit_acc,
        "wrap_n": n_wrap,
        "wrap_hits": hits_wrap,
        "wrap_exact_acc": hits_wrap / max(n_wrap, 1),
        "wrap_bit_acc": float(eq[wrap_t].float().mean().item()) if n_wrap else 0.0,
        "nowrap_n": n_nowrap,
        "nowrap_hits": hits_nowrap,
        "nowrap_exact_acc": hits_nowrap / max(n_nowrap, 1),
        "nowrap_bit_acc": float(eq[nowrap_t].float().mean().item()) if n_nowrap else 0.0,
        "total_nfes": stats["total_nfes"],
        "total_core_evals": stats["total_core_evals"],
    }
    if return_row_hits:
        out["row_hits"] = [int(v) for v in row_exact.cpu().tolist()]
    return out


class NeuralModALU:
    """Wraps a trained LoopedCarryDiffusion model to execute batched add/sub/dbl_add/mul mod p."""

    def __init__(
        self,
        model: LoopedCarryDiffusion,
        width: int,
        num_loops: int,
        device: torch.device,
        *,
        iterative_steps: int = 1,
        refine_steps: int = 1,
    ):
        self.model = model
        self.width = width
        self.num_loops = num_loops
        self.device = device
        self.iterative_steps = iterative_steps
        self.refine_steps = refine_steps
        self.model.eval()
        self.total_ops = 0
        self.total_nfes = 0
        self.total_core_evals = 0
        self.op_counts = {0: 0, 1: 0, 2: 0}

    @torch.no_grad()
    def _batch_op(self, op_id: int, p_list: list[int], a_list: list[int], b_list: list[int]) -> list[int]:
        bs = len(p_list)
        self.total_ops += bs
        self.op_counts[op_id] += bs
        cond, ops = build_mod_alu_tensors([op_id] * bs, p_list, a_list, b_list, self.width, self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            preds, _, stats = self.model.denoise_predict_with_stats(
                cond,
                ops,
                num_loops=self.num_loops,
                iterative_steps=self.iterative_steps,
                refine_steps=self.refine_steps,
            )
        self.total_nfes += stats["total_nfes"] * bs
        self.total_core_evals += stats["total_core_evals"] * bs
        bits_np = preds.cpu().numpy()
        out = []
        for row in bits_np:
            val = 0
            for i in range(self.width):
                if row[i]:
                    val |= 1 << i
            out.append(val)
        return out

    def add_mod(self, p_list: list[int], a_list: list[int], b_list: list[int]) -> list[int]:
        return self._batch_op(0, p_list, a_list, b_list)

    def sub_mod(self, p_list: list[int], a_list: list[int], b_list: list[int]) -> list[int]:
        return self._batch_op(1, p_list, a_list, b_list)

    def dbl_add_mod(self, p_list: list[int], a_list: list[int], b_list: list[int]) -> list[int]:
        return self._batch_op(2, p_list, a_list, b_list)

    def mul_mod(self, p_list: list[int], x_list: list[int], y_list: list[int]) -> list[int]:
        """Exact shift-and-add modular multiplication using W calls to dbl_add_mod."""
        B = len(p_list)
        acc = [0] * B
        for bit_idx in range(self.width - 1, -1, -1):
            addend = [x_list[i] if ((y_list[i] >> bit_idx) & 1) else 0 for i in range(B)]
            acc = self.dbl_add_mod(p_list, acc, addend)
        return acc

    def jac_dbl_batch(
        self, p_list: list[int], X1: list[int], Y1: list[int], Z1: list[int]
    ) -> tuple[list[int], list[int], list[int]]:
        """Inversion-free Jacobian doubling dbl-2009-l (7 mul_mod + 13 add/sub/dbl_add = 7W + 13 ALU calls)."""
        A = self.mul_mod(p_list, X1, X1)
        B = self.mul_mod(p_list, Y1, Y1)
        C = self.mul_mod(p_list, B, B)
        XB = self.add_mod(p_list, X1, B)
        XB2 = self.mul_mod(p_list, XB, XB)
        AC = self.add_mod(p_list, A, C)
        D_half = self.sub_mod(p_list, XB2, AC)
        D = self.add_mod(p_list, D_half, D_half)
        E = self.dbl_add_mod(p_list, A, A)
        F = self.mul_mod(p_list, E, E)
        D2 = self.add_mod(p_list, D, D)
        X3 = self.sub_mod(p_list, F, D2)
        D_X3 = self.sub_mod(p_list, D, X3)
        EDX = self.mul_mod(p_list, E, D_X3)
        C2 = self.add_mod(p_list, C, C)
        C4 = self.add_mod(p_list, C2, C2)
        C8 = self.add_mod(p_list, C4, C4)
        Y3 = self.sub_mod(p_list, EDX, C8)
        YZ = self.mul_mod(p_list, Y1, Z1)
        Z3 = self.add_mod(p_list, YZ, YZ)
        return X3, Y3, Z3

    def jac_add_batch(
        self,
        p_list: list[int],
        X1: list[int], Y1: list[int], Z1: list[int],
        X2: list[int], Y2: list[int], Z2: list[int],
    ) -> tuple[list[int], list[int], list[int]]:
        """Inversion-free Jacobian addition add-2007-bl (16 mul_mod + 13 add/sub = 16W + 13 ALU calls)."""
        Z1Z1 = self.mul_mod(p_list, Z1, Z1)
        Z2Z2 = self.mul_mod(p_list, Z2, Z2)
        U1 = self.mul_mod(p_list, X1, Z2Z2)
        U2 = self.mul_mod(p_list, X2, Z1Z1)
        Z2Z2Z2 = self.mul_mod(p_list, Z2, Z2Z2)
        Z1Z1Z1 = self.mul_mod(p_list, Z1, Z1Z1)
        S1 = self.mul_mod(p_list, Y1, Z2Z2Z2)
        S2 = self.mul_mod(p_list, Y2, Z1Z1Z1)
        H = self.sub_mod(p_list, U2, U1)
        H2 = self.add_mod(p_list, H, H)
        I = self.mul_mod(p_list, H2, H2)
        J = self.mul_mod(p_list, H, I)
        S_diff = self.sub_mod(p_list, S2, S1)
        r = self.add_mod(p_list, S_diff, S_diff)
        V = self.mul_mod(p_list, U1, I)
        r2 = self.mul_mod(p_list, r, r)
        V2 = self.add_mod(p_list, V, V)
        X3 = self.sub_mod(p_list, self.sub_mod(p_list, r2, J), V2)
        V_X3 = self.sub_mod(p_list, V, X3)
        S1J = self.mul_mod(p_list, S1, J)
        S1J2 = self.add_mod(p_list, S1J, S1J)
        Y3 = self.sub_mod(p_list, self.mul_mod(p_list, r, V_X3), S1J2)
        Zsum = self.add_mod(p_list, Z1, Z2)
        Zsum2 = self.mul_mod(p_list, Zsum, Zsum)
        Z3_pre = self.sub_mod(p_list, self.sub_mod(p_list, Zsum2, Z1Z1), Z2Z2)
        Z3 = self.mul_mod(p_list, Z3_pre, H)
        return X3, Y3, Z3


def verify_composed_neural_ec(
    model: LoopedCarryDiffusion,
    test_curves_by_w: dict[int, list[CurveSpec]],
    width_loop_map: dict[int, int],
    device: torch.device,
    *,
    num_trials: int = 32,
    iterative_steps: int = 1,
    refine_steps: int = 1,
    seed: int = 9090,
) -> dict:
    """Verify bit-exact Jacobian [2]P, P+Q, and 4-bit [k]G computed 100% by NeuralModALU."""
    results = {}
    rng = random.Random(seed)
    for w, k_loops in width_loop_map.items():
        curves = test_curves_by_w[w]
        alu = NeuralModALU(
            model,
            width=w,
            num_loops=k_loops,
            device=device,
            iterative_steps=iterative_steps,
            refine_steps=refine_steps,
        )

        p_list, X1, Y1, Z1, X2, Y2, Z2 = [], [], [], [], [], [], []
        true_dbl_aff, true_add_aff = [], []
        for _ in range(num_trials):
            c = curves[rng.randrange(len(curves))]
            pt1 = random_curve_point(c.p, rng)
            pt2 = random_curve_point(c.p, rng)
            while pt2[0] == pt1[0]:
                pt2 = random_curve_point(c.p, rng)
            j1 = aff_to_jac(pt1, c.p, z=rng.randrange(1, c.p))
            j2 = aff_to_jac(pt2, c.p, z=rng.randrange(1, c.p))
            p_list.append(c.p)
            X1.append(j1[0]); Y1.append(j1[1]); Z1.append(j1[2])
            X2.append(j2[0]); Y2.append(j2[1]); Z2.append(j2[2])
            true_dbl_aff.append(ec_dbl(pt1, c.p))
            true_add_aff.append(ec_add(pt1, pt2, c.p))

        dX, dY, dZ = alu.jac_dbl_batch(p_list, X1, Y1, Z1)
        dbl_exact = sum(
            jac_to_aff((dX[i] % p_list[i], dY[i] % p_list[i], dZ[i] % p_list[i]), p_list[i]) == true_dbl_aff[i]
            and dX[i] < p_list[i] and dY[i] < p_list[i] and dZ[i] < p_list[i]
            for i in range(num_trials)
        )

        aX, aY, aZ = alu.jac_add_batch(p_list, X1, Y1, Z1, X2, Y2, Z2)
        add_exact = sum(
            jac_to_aff((aX[i] % p_list[i], aY[i] % p_list[i], aZ[i] % p_list[i]), p_list[i]) == true_add_aff[i]
            and aX[i] < p_list[i] and aY[i] < p_list[i] and aZ[i] < p_list[i]
            for i in range(num_trials)
        )

        # Preserve exact Stage 1–2 RNG consumption order
        _ = [rng.randrange(5, 16) for _ in range(num_trials)]
        scalars = [8 + rng.randrange(0, 8) for _ in range(num_trials)]
        g_pts = [random_curve_point(p_list[i], rng) for i in range(num_trials)]
        gX = [g[0] for g in g_pts]
        gY = [g[1] for g in g_pts]
        gZ = [1] * num_trials
        accX, accY, accZ = list(gX), list(gY), list(gZ)
        for bit_idx in (2, 1, 0):
            accX, accY, accZ = alu.jac_dbl_batch(p_list, accX, accY, accZ)
            addX, addY, addZ = alu.jac_add_batch(p_list, accX, accY, accZ, gX, gY, gZ)
            for i in range(num_trials):
                if (scalars[i] >> bit_idx) & 1:
                    accX[i], accY[i], accZ[i] = addX[i], addY[i], addZ[i]
        mul_exact = sum(
            jac_to_aff((accX[i] % p_list[i], accY[i] % p_list[i], accZ[i] % p_list[i]), p_list[i])
            == ec_mul(scalars[i], g_pts[i], p_list[i])
            and accX[i] < p_list[i] and accY[i] < p_list[i] and accZ[i] < p_list[i]
            for i in range(num_trials)
        )

        results[str(w)] = {
            "bit_width": w,
            "num_loops": k_loops,
            "iterative_steps": iterative_steps,
            "refine_steps": refine_steps,
            "zero_shot_unseen_width": w > 16,
            "jac_dbl": proportion_report(dbl_exact, num_trials),
            "jac_add": proportion_report(add_exact, num_trials),
            "ec_scalar_mul": proportion_report(mul_exact, num_trials),
            "total_neural_alu_ops": alu.total_ops,
            "total_nfes": alu.total_nfes,
            "total_core_evals": alu.total_core_evals,
            "alu_ops_per_trial_formula": {
                "jac_dbl": 7 * w + 13,
                "jac_add": 16 * w + 13,
                "ec_scalar_mul_4bit_both_branches": 3 * (7 * w + 13 + 16 * w + 13),
                "total_per_trial": 4 * (7 * w + 13) + 4 * (16 * w + 13),
            },
        }
    return results


def train_mod_alu_arm(
    arm_name: str,
    cfg: LoopedCarryConfig,
    train_primes_by_w: dict[int, list[int]],
    val_primes_by_w: dict[int, list[int]],
    *,
    objective: str = "diffusion",
    steps: int = 5500,
    batch_size: int = 256,
    lr: float = 8e-4,
    seed: int = 2026,
    device: torch.device,
    batch_sampler: Callable[
        [list[int], int, int, random.Random, torch.device],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ] | None = None,
) -> tuple[LoopedCarryDiffusion, dict]:
    """Train one controlled arm with either 'diffusion' (masked+T2T) or 'direct' (all-MASK sum-bit CE).

    Guarantees identical initial parameter SHA-256 digest and identical (width, k_loops, cond, ops, tgt)
    batch stream for matched arms sharing `(cfg, seed, steps, batch_size)`.
    """
    if objective not in {"diffusion", "direct"}:
        raise ValueError(f"Unknown objective: {objective!r}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    model = LoopedCarryDiffusion(cfg).to(device)
    init_sha256 = parameter_digest(model)
    leak = audit_zero_leakage(model, device)
    assert leak == 0.0, f"Leakage audit failed: {leak}"

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = 250
    min_lr_ratio = 0.05

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    train_widths = sorted(train_primes_by_w.keys())
    width_weights = [1.0, 1.2, 1.5, 2.0, 2.5][: len(train_widths)]
    loop_choices = [2, 3, 4, 6] if cfg.use_loop_sharing else [cfg.default_loops]

    t0 = time.perf_counter()
    best_val_acc = -1.0
    best_state = None
    best_step = 0
    history = []
    grad_norms: list[float] = []
    batch_plan_sig: list[tuple[int, int]] = []

    for step in range(1, steps + 1):
        model.train()
        w = rng.choices(train_widths, weights=width_weights, k=1)[0]
        k_loops = rng.choice(loop_choices)
        if step <= 16:
            batch_plan_sig.append((w, k_loops))
        if batch_sampler is None:
            cond, ops, tgt, _ = sample_mod_alu_batch(train_primes_by_w[w], w, batch_size, rng, device)
        else:
            cond, ops, tgt = batch_sampler(train_primes_by_w[w], w, batch_size, rng, device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if objective == "diffusion":
                loss = model.compute_diffusion_loss(cond, ops, tgt, num_loops=k_loops)
            else:
                loss = model.compute_direct_sum_loss(cond, ops, tgt, num_loops=k_loops)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        grad_norms.append(grad_norm)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == steps:
            val_eval_k = 6 if cfg.use_loop_sharing else cfg.default_loops
            v16 = evaluate_mod_alu(
                model, val_primes_by_w[16], 16, num_samples=512, num_loops=val_eval_k,
                device=device, seed=777, refine_steps=0,
            )
            v12 = evaluate_mod_alu(
                model, val_primes_by_w[12], 12, num_samples=256, num_loops=val_eval_k,
                device=device, seed=778, refine_steps=0,
            )
            val_score = 0.7 * v16["exact_acc"] + 0.3 * v12["exact_acc"]
            elapsed = time.perf_counter() - t0
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "grad_norm": round(grad_norm, 3),
                "val12_exact": round(v12["exact_acc"], 4),
                "val16_exact": round(v16["exact_acc"], 4),
                "elapsed_s": round(elapsed, 1),
            }
            history.append(rec)
            print(
                f"[{arm_name} | {objective} | s={seed}] step={step:4d}/{steps} loss={rec['loss']:.4f} "
                f"val12={rec['val12_exact']*100:5.1f}% val16={rec['val16_exact']*100:5.1f}% ({elapsed:.1f}s)",
                flush=True,
            )
            if val_score >= best_val_acc:
                best_val_acc = val_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    total_s = time.perf_counter() - t0
    gn_sorted = sorted(grad_norms)
    return model, {
        "arm_name": arm_name,
        "objective": objective,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "params": model.num_parameters(),
        "initial_param_sha256": init_sha256,
        "batch_plan_head16": batch_plan_sig,
        "leakage_max_delta": leak,
        "best_step": best_step,
        "best_val_score": round(best_val_acc, 5),
        "train_seconds": round(total_s, 1),
        "grad_norm_summary": {
            "median": round(gn_sorted[len(gn_sorted) // 2], 4),
            "p95": round(gn_sorted[int(0.95 * (len(gn_sorted) - 1))], 4),
            "max": round(gn_sorted[-1], 4),
        },
        "history": history,
    }
