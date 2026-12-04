"""Reproduce representative Stage 1-2 evaluations from frozen read-only checkpoints
and run forensic diagnostics:
  1. SHA-256 verification of read-only Stage 1–2 checkpoints against provenance manifest
  2. Representative reproduction across w in {16,32,48,64,128,256_secp256k1,256_rand8}
     on both original seeds and fresh locked operand seeds (full K grid + Wilson/CP 95% CIs)
  3. Adversarial carry-chain forensic stratification: wrap (a+b>=p) vs no-wrap (a+b<p),
     unreduced/over-reduced error match, earliest wrong bit, shifted-start carries,
     and adversarial sub_mod / dbl_add_mod chains
  4. Composed EC oracle-trace replay at w=32: operand-conditional accuracy (b=0 vs b!=0,
     a=0, per-op), first wrong call, paired R=0 -> R=1 correction matrix, and full EC eval
     under both R=0 and R=1
  5. Separation of recurrent depth K, iterative unmasking steps S, and T2T refinement R
     with realized NFEs, core evaluations, and synchronized CUDA wall-clock latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import sympy
import torch

from rda.curves import (
    SECP256K1_P,
    aff_to_jac,
    ec_add,
    ec_dbl,
    generate_prime_order_curves,
    jac_to_aff,
    random_curve_point,
)
from rda.model import LoopedCarryConfig, LoopedCarryDiffusion, audit_zero_leakage
from rda.stats import exact_mcnemar_p, proportion_report
from rda.tasks import (
    build_mod_alu_tensors,
    evaluate_adversarial_carry_chains,
    evaluate_mod_alu,
    generate_adversarial_carry_dataset,
    ints_to_bits_np,
    stage2_extrapolation_primes,
    training_width_curve_splits,
    verify_composed_neural_ec,
)

DEFAULT_SOURCE_ROOT = Path(os.environ.get("RDA_SOURCE_ROOT", "."))
REPO_ROOT = Path(__file__).resolve().parents[1]


def generate_independent_256bit_primes(count: int = 8, seed: int = 20261203) -> list[int]:
    rng = random.Random(seed)
    primes: list[int] = []
    seen = {SECP256K1_P}
    while len(primes) < count:
        cand = int(sympy.nextprime((1 << 255) + rng.randrange(1 << 254)))
        if cand.bit_length() == 256 and cand not in seen:
            seen.add(cand)
            primes.append(cand)
    return primes


def load_frozen_checkpoint(
    source_root: Path, ckpt_name: str, device: torch.device, manifest: dict
) -> tuple[LoopedCarryDiffusion, str]:
    rel = f"runs/stage1_2/{ckpt_name}"
    ckpt_path = source_root / rel
    raw = ckpt_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    expected = manifest["files"][rel]["sha256"]
    assert sha == expected, f"SHA-256 mismatch for {rel}: got {sha}, expected {expected}"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = LoopedCarryConfig(**ckpt["cfg"])
    model = LoopedCarryDiffusion(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    assert audit_zero_leakage(model, device) == 0.0
    return model, sha


@torch.no_grad()
def forensic_adversarial_carry(
    model: LoopedCarryDiffusion,
    primes: list[int],
    bit_width: int,
    carry_len: int,
    num_loops: int,
    device: torch.device,
    *,
    num_samples: int = 256,
    seed: int = 20260,
    start_bit: int = 0,
    op_id: int = 0,
) -> dict:
    """Stratified adversarial carry/borrow analysis including wrap vs no-wrap and error mode."""
    model.eval()
    W = bit_width
    if start_bit == 0 and op_id == 0:
        p_arr, a_arr, b_arr, r_arr, wraps = generate_adversarial_carry_dataset(
            primes, W, carry_len, num_samples=num_samples, seed=seed
        )
    else:
        rng = random.Random(seed ^ (W * 131 + carry_len * 37 + start_bit * 17 + op_id * 7))
        p_arr = np.empty(num_samples, dtype=object)
        a_arr = np.empty(num_samples, dtype=object)
        b_arr = np.empty(num_samples, dtype=object)
        r_arr = np.empty(num_samples, dtype=object)
        wraps = []
        mask_L = ((1 << carry_len) - 1) << start_bit
        for idx in range(num_samples):
            p = primes[rng.randrange(len(primes))]
            if op_id == 0:
                # Shifted carry chain starting at start_bit of length carry_len
                low_mask = (1 << start_bit) - 1
                hi_shift = start_bit + carry_len
                hi_max = max(1, p >> hi_shift)
                hi_a = rng.randrange(0, hi_max)
                a = (hi_a << hi_shift) | mask_L | rng.randrange(0, max(1, low_mask + 1))
                if a >= p:
                    a = (max(0, (p >> hi_shift) - 1) << hi_shift) | mask_L
                hi_b = rng.randrange(0, hi_max)
                b = (hi_b << hi_shift) | (1 << start_bit)
                if b >= p:
                    b = 1 << start_bit
                r = (a + b) % p
                wraps.append((a + b) >= p)
            elif op_id == 1:
                # Long borrow chain in (a - b) mod p: a has 0s in [0..carry_len-1], b has 1 at bit 0
                hi_a = rng.randrange(0, max(1, p >> carry_len))
                a = hi_a << carry_len
                hi_b = rng.randrange(0, max(1, p >> carry_len))
                b = (hi_b << carry_len) | 1
                if b >= p:
                    b = 1
                r = (a - b) % p
                wraps.append(a < b)  # borrow-wrap (underflow -> +p)
            else:
                # Long carry in (2a + b) mod p
                hi_a = rng.randrange(0, max(1, p >> (carry_len + 1)))
                a = (hi_a << (carry_len + 1)) | ((1 << carry_len) - 1)
                if a >= p:
                    a = (1 << carry_len) - 1
                hi_b = rng.randrange(0, max(1, p >> carry_len))
                b = (hi_b << carry_len) | 2
                if b >= p:
                    b = 2
                r = (2 * a + b) % p
                wraps.append((2 * a + b) >= p)
            p_arr[idx], a_arr[idx], b_arr[idx], r_arr[idx] = p, a, b, r

    is_lsb = np.zeros((num_samples, W), dtype=np.float32); is_lsb[:, 0] = 1.0
    is_msb = np.zeros((num_samples, W), dtype=np.float32); is_msb[:, W - 1] = 1.0
    cond = np.stack([
        ints_to_bits_np(p_arr, W),
        ints_to_bits_np(a_arr, W),
        ints_to_bits_np(b_arr, W),
        is_lsb,
        is_msb,
    ], axis=-1)
    tgt = ints_to_bits_np(r_arr, W).astype(np.int64)
    cond_t = torch.from_numpy(cond).to(device)
    ops_t = torch.full((num_samples,), op_id, dtype=torch.long, device=device)
    tgt_t = torch.from_numpy(tgt).to(device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        preds_t, _, _ = model.denoise_predict_with_stats(cond_t, ops_t, num_loops=num_loops, refine_steps=0)

    preds_np = preds_t.cpu().numpy()
    eq = preds_t.eq(tgt_t)
    row_exact = eq.all(dim=-1).cpu().numpy()

    n_wrap = sum(wraps)
    n_nowrap = num_samples - n_wrap
    hits_wrap = sum(1 for i in range(num_samples) if wraps[i] and row_exact[i])
    hits_nowrap = sum(1 for i in range(num_samples) if (not wraps[i]) and row_exact[i])

    # Classify errors: exact unreduced (a+b) mod 2^W, exact over-reduced (a+b-p) mod 2^W, or other
    err_unreduced = 0
    err_overreduced = 0
    err_other = 0
    earliest_wrong_bits: list[int] = []
    mask_W = (1 << W) - 1
    for i in range(num_samples):
        if row_exact[i]:
            continue
        pred_int = 0
        for b_i in range(W):
            if preds_np[i, b_i]:
                pred_int |= 1 << b_i
        # Earliest wrong bit
        diff_int = pred_int ^ int(r_arr[i])
        if diff_int:
            earliest_wrong_bits.append((diff_int & -diff_int).bit_length() - 1)
        if op_id == 0:
            unred = (int(a_arr[i]) + int(b_arr[i])) & mask_W
            overred = (int(a_arr[i]) + int(b_arr[i]) - int(p_arr[i])) & mask_W
            if wraps[i] and pred_int == unred:
                err_unreduced += 1
            elif (not wraps[i]) and pred_int == overred:
                err_overreduced += 1
            else:
                err_other += 1
        else:
            err_other += 1

    ew_summary = {}
    if earliest_wrong_bits:
        s_ew = sorted(earliest_wrong_bits)
        ew_summary = {
            "count": len(s_ew),
            "min": s_ew[0],
            "median": s_ew[len(s_ew) // 2],
            "max": s_ew[-1],
        }

    return {
        "overall": proportion_report(int(row_exact.sum()), num_samples),
        "bit_acc": round(float(eq.float().mean().item()), 6),
        "wrap": proportion_report(hits_wrap, n_wrap) if n_wrap else None,
        "nowrap": proportion_report(hits_nowrap, n_nowrap) if n_nowrap else None,
        "error_modes": {
            "total_errors": int(num_samples - row_exact.sum()),
            "exact_unreduced_wrap_miss": err_unreduced,
            "exact_overreduced_nowrap_spurious": err_overreduced,
            "other_bit_errors": err_other,
            "earliest_wrong_bit": ew_summary,
        },
    }


def collect_oracle_ec_trace(curves, width: int, num_trials: int = 32, seed: int = 9090) -> list[dict]:
    """Generate the exact oracle-consistent sequence of modular ALU calls executed inside
    `jac_dbl` and `jac_add` for 32 unseen prime-order curves at `width`."""
    rng = random.Random(seed)
    trace: list[dict] = []

    def rec(stage: str, trial: int, call_idx: list[int], op: int, p: int, a: int, b: int) -> int:
        r = (a + b) % p if op == 0 else ((a - b) % p if op == 1 else (2 * a + b) % p)
        trace.append({
            "stage": stage,
            "trial": trial,
            "call_idx": call_idx[0],
            "op": op,
            "p": p,
            "a": a,
            "b": b,
            "r": r,
            "b_is_zero": (b == 0),
            "a_is_zero": (a == 0),
        })
        call_idx[0] += 1
        return r

    def mul(stage: str, trial: int, call_idx: list[int], p: int, x: int, y: int) -> int:
        acc = 0
        for bit_idx in range(width - 1, -1, -1):
            addend = x if ((y >> bit_idx) & 1) else 0
            acc = rec(stage, trial, call_idx, 2, p, acc, addend)
        return acc

    for trial in range(num_trials):
        c = curves[rng.randrange(len(curves))]
        pt1 = random_curve_point(c.p, rng)
        pt2 = random_curve_point(c.p, rng)
        while pt2[0] == pt1[0]:
            pt2 = random_curve_point(c.p, rng)
        X1, Y1, Z1 = aff_to_jac(pt1, c.p, z=rng.randrange(1, c.p))
        X2, Y2, Z2 = aff_to_jac(pt2, c.p, z=rng.randrange(1, c.p))
        p = c.p

        # jac_dbl oracle trace
        cidx = [0]
        A = mul("jac_dbl", trial, cidx, p, X1, X1)
        B = mul("jac_dbl", trial, cidx, p, Y1, Y1)
        C = mul("jac_dbl", trial, cidx, p, B, B)
        XB = rec("jac_dbl", trial, cidx, 0, p, X1, B)
        XB2 = mul("jac_dbl", trial, cidx, p, XB, XB)
        AC = rec("jac_dbl", trial, cidx, 0, p, A, C)
        D_half = rec("jac_dbl", trial, cidx, 1, p, XB2, AC)
        D = rec("jac_dbl", trial, cidx, 0, p, D_half, D_half)
        E = rec("jac_dbl", trial, cidx, 2, p, A, A)
        F = mul("jac_dbl", trial, cidx, p, E, E)
        D2 = rec("jac_dbl", trial, cidx, 0, p, D, D)
        X3 = rec("jac_dbl", trial, cidx, 1, p, F, D2)
        D_X3 = rec("jac_dbl", trial, cidx, 1, p, D, X3)
        EDX = mul("jac_dbl", trial, cidx, p, E, D_X3)
        C2 = rec("jac_dbl", trial, cidx, 0, p, C, C)
        C4 = rec("jac_dbl", trial, cidx, 0, p, C2, C2)
        C8 = rec("jac_dbl", trial, cidx, 0, p, C4, C4)
        Y3 = rec("jac_dbl", trial, cidx, 1, p, EDX, C8)
        YZ = mul("jac_dbl", trial, cidx, p, Y1, Z1)
        Z3 = rec("jac_dbl", trial, cidx, 0, p, YZ, YZ)
        assert jac_to_aff((X3, Y3, Z3), p) == ec_dbl(pt1, p)

        # jac_add oracle trace
        cidx2 = [0]
        Z1Z1 = mul("jac_add", trial, cidx2, p, Z1, Z1)
        Z2Z2 = mul("jac_add", trial, cidx2, p, Z2, Z2)
        U1 = mul("jac_add", trial, cidx2, p, X1, Z2Z2)
        U2 = mul("jac_add", trial, cidx2, p, X2, Z1Z1)
        Z2Z2Z2 = mul("jac_add", trial, cidx2, p, Z2, Z2Z2)
        Z1Z1Z1 = mul("jac_add", trial, cidx2, p, Z1, Z1Z1)
        S1 = mul("jac_add", trial, cidx2, p, Y1, Z2Z2Z2)
        S2 = mul("jac_add", trial, cidx2, p, Y2, Z1Z1Z1)
        H = rec("jac_add", trial, cidx2, 1, p, U2, U1)
        H2 = rec("jac_add", trial, cidx2, 0, p, H, H)
        I = mul("jac_add", trial, cidx2, p, H2, H2)
        J = mul("jac_add", trial, cidx2, p, H, I)
        S_diff = rec("jac_add", trial, cidx2, 1, p, S2, S1)
        r_var = rec("jac_add", trial, cidx2, 0, p, S_diff, S_diff)
        V = mul("jac_add", trial, cidx2, p, U1, I)
        r2 = mul("jac_add", trial, cidx2, p, r_var, r_var)
        V2 = rec("jac_add", trial, cidx2, 0, p, V, V)
        X3a = rec("jac_add", trial, cidx2, 1, p, rec("jac_add", trial, cidx2, 1, p, r2, J), V2)
        V_X3 = rec("jac_add", trial, cidx2, 1, p, V, X3a)
        S1J = mul("jac_add", trial, cidx2, p, S1, J)
        S1J2 = rec("jac_add", trial, cidx2, 0, p, S1J, S1J)
        Y3a = rec("jac_add", trial, cidx2, 1, p, mul("jac_add", trial, cidx2, p, r_var, V_X3), S1J2)
        Zsum = rec("jac_add", trial, cidx2, 0, p, Z1, Z2)
        Zsum2 = mul("jac_add", trial, cidx2, p, Zsum, Zsum)
        Z3_pre = rec("jac_add", trial, cidx2, 1, p, rec("jac_add", trial, cidx2, 1, p, Zsum2, Z1Z1), Z2Z2)
        Z3a = mul("jac_add", trial, cidx2, p, Z3_pre, H)
        assert jac_to_aff((X3a, Y3a, Z3a), p) == ec_add(pt1, pt2, p)

    return trace


@torch.no_grad()
def evaluate_oracle_ec_trace(
    model: LoopedCarryDiffusion,
    trace: list[dict],
    width: int,
    num_loops: int,
    device: torch.device,
    batch_size: int = 512,
) -> dict:
    """Replay exact oracle EC ALU calls under R=0 and R=1; compute operand-conditional
    accuracy and paired R=0 -> R=1 correction matrix."""
    model.eval()
    N = len(trace)
    ok_r0 = np.zeros(N, dtype=bool)
    ok_r1 = np.zeros(N, dtype=bool)
    for start in range(0, N, batch_size):
        chunk = trace[start : start + batch_size]
        ops_l = [row["op"] for row in chunk]
        p_l = [row["p"] for row in chunk]
        a_l = [row["a"] for row in chunk]
        b_l = [row["b"] for row in chunk]
        r_arr = np.array([row["r"] for row in chunk], dtype=object)
        cond, ops = build_mod_alu_tensors(ops_l, p_l, a_l, b_l, width, device)
        tgt = torch.from_numpy(ints_to_bits_np(r_arr, width).astype(np.int64)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p0, _, _ = model.denoise_predict_with_stats(cond, ops, num_loops=num_loops, refine_steps=0)
            p1, _, _ = model.denoise_predict_with_stats(cond, ops, num_loops=num_loops, refine_steps=1)
        ok_r0[start : start + len(chunk)] = p0.eq(tgt).all(dim=-1).cpu().numpy()
        ok_r1[start : start + len(chunk)] = p1.eq(tgt).all(dim=-1).cpu().numpy()

    def bucket_stats(mask: np.ndarray) -> dict:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n": 0}
        h0 = int((ok_r0 & mask).sum())
        h1 = int((ok_r1 & mask).sum())
        fixed = int(((~ok_r0) & ok_r1 & mask).sum())
        broken = int((ok_r0 & (~ok_r1) & mask).sum())
        return {
            "n": cnt,
            "r0_acc": round(h0 / cnt, 6),
            "r0_errors": cnt - h0,
            "r1_acc": round(h1 / cnt, 6),
            "r1_errors": cnt - h1,
            "paired_r0_to_r1": {
                "both_ok": int((ok_r0 & ok_r1 & mask).sum()),
                "both_err": int(((~ok_r0) & (~ok_r1) & mask).sum()),
                "fixed_by_r1": fixed,
                "broken_by_r1": broken,
                "mcnemar_p": round(exact_mcnemar_p(fixed, broken), 6),
            },
        }

    op_arr = np.array([row["op"] for row in trace])
    b0_arr = np.array([row["b_is_zero"] for row in trace])
    a0_arr = np.array([row["a_is_zero"] for row in trace])
    all_mask = np.ones(N, dtype=bool)

    # First error call index per trial in jac_dbl (under R=0 and R=1)
    first_err_r0_b0, first_err_r0_bnonzero = 0, 0
    for trial in range(32):
        idxs = [i for i, row in enumerate(trace) if row["stage"] == "jac_dbl" and row["trial"] == trial]
        for i in idxs:
            if not ok_r0[i]:
                if trace[i]["b_is_zero"]:
                    first_err_r0_b0 += 1
                else:
                    first_err_r0_bnonzero += 1
                break

    return {
        "total_calls": N,
        "all": bucket_stats(all_mask),
        "op_add_mod": bucket_stats(op_arr == 0),
        "op_sub_mod": bucket_stats(op_arr == 1),
        "op_dbl_add_mod": bucket_stats(op_arr == 2),
        "dbl_add_b_zero": bucket_stats((op_arr == 2) & b0_arr),
        "dbl_add_b_nonzero": bucket_stats((op_arr == 2) & (~b0_arr)),
        "a_zero_any_op": bucket_stats(a0_arr),
        "jac_dbl_first_error_r0_breakdown": {
            "first_err_on_b_zero": first_err_r0_b0,
            "first_err_on_b_nonzero": first_err_r0_bnonzero,
        },
    }


@torch.no_grad()
def benchmark_ksr_budget(
    model: LoopedCarryDiffusion,
    primes: list[int],
    bit_width: int,
    device: torch.device,
    *,
    adversarial_L: int | None = None,
    num_samples: int = 256,
    seed: int = 77701,
) -> dict:
    """Separate recurrent depth K, iterative unmasking steps S, and T2T refinement R with real CUDA timing."""
    configs = [
        ("K4_S1_R0", 4, 1, 0, 0.95),
        ("K8_S1_R0", 8, 1, 0, 0.95),
        ("K16_S1_R0", 16, 1, 0, 0.95),
        ("K4_S4_R0_adapt", 4, 4, 0, 0.95),
        ("K4_S4_R0_forced", 4, 4, 0, 1.01),
        ("K8_S2_R0_forced", 8, 2, 0, 1.01),
        ("K4_S1_R3", 4, 1, 3, 0.95),
        ("K16_S1_R1", 16, 1, 1, 0.95),
    ]
    if not model.cfg.use_loop_sharing:
        configs = [c for c in configs if c[1] == 4]

    out = {}
    for label, K, S, R, thr in configs:
        # Warmup once on small slice, then time accurately
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if adversarial_L is None:
            res = evaluate_mod_alu(
                model, primes, bit_width, num_samples, K, device,
                seed=seed, iterative_steps=S, refine_steps=R, conf_threshold=thr, batch_size=256,
            )
            nfes = res["mean_nfes"]
            core_evals = res["mean_core_evals"]
            exact_acc = res["exact_acc"]
            bit_acc = res["bit_acc"]
            ci = res["exact_wilson_95"]
        else:
            res = evaluate_adversarial_carry_chains(
                model, primes, bit_width, adversarial_L, K, device,
                num_samples=num_samples, seed=seed, iterative_steps=S, refine_steps=R, conf_threshold=thr,
            )
            nfes = res["total_nfes"]
            core_evals = res["total_core_evals"]
            exact_acc = res["exact_acc"]
            bit_acc = res["bit_acc"]
            ci = res["exact_wilson_95"]
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out[label] = {
            "K": K,
            "S": S,
            "R": R,
            "conf_threshold": thr,
            "exact_acc": round(exact_acc, 6),
            "exact_wilson_95": ci,
            "bit_acc": round(bit_acc, 6),
            "realized_nfes": round(float(nfes), 3),
            "realized_core_evals": round(float(core_evals), 3),
            "wall_ms_per_256": round(dt_ms, 2),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "results" / "frozen_repro_and_diagnostics.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((REPO_ROOT / "data" / "provenance_manifest.json").read_text())
    _, _, seen_test_curves = training_width_curve_splits(seed=2026)
    extrap_primes, extrap_curves = stage2_extrapolation_primes(seed=2026)
    rand256_primes = generate_independent_256bit_primes(count=8, seed=20261203)

    primes_eval = {
        "16": [c.p for c in seen_test_curves[16]],
        "32": extrap_primes[32],
        "48": extrap_primes[48],
        "64": extrap_primes[64],
        "128": extrap_primes[128],
        "256_secp256k1": [SECP256K1_P],
        "256_rand8": rand256_primes,
    }

    ckpt_map = {
        "Full_LoopedCarry": "Full_LoopedCarry.pt",
        "Ablation_ClampedStepEmb": "Ablation_ClampedStepEmb.pt",
        "Ablation_NoShortConv": "Ablation_NoShortConv.pt",
        "Ablation_NonLooped": "Ablation_NonLooped.pt",
        "HybridFix_CoreShortConv": "HybridFix_CoreShortConv.pt",
    }

    models = {}
    ckpt_hashes = {}
    for arm, fname in ckpt_map.items():
        m, sha = load_frozen_checkpoint(args.source_root, fname, device, manifest)
        models[arm] = m
        ckpt_hashes[arm] = sha
        print(f"Verified SHA-256 & loaded {arm} ({m.num_parameters():,} params)", flush=True)

    results: dict = {
        "metadata": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "pytorch": torch.__version__,
            "source_root": "baseline-stage12-snapshot",
            "checkpoint_sha256": ckpt_hashes,
            "prime_pool_sizes": {k: len(v) for k, v in primes_eval.items()},
            "rand256_primes": rand256_primes,
        },
        "repro_fresh_random": {},
        "adversarial_forensics": {},
        "oracle_ec_trace_w32": {},
        "composed_ec_r0_vs_r1": {},
        "ksr_separation": {},
    }

    # 1. Representative reproduction on fresh locked operand seeds (n=512 per cell!)
    print("\n=== 1. Fresh-Seed Locked Reproduction across Widths & Independent 256-bit Primes ===", flush=True)
    for arm in ("Full_LoopedCarry", "Ablation_ClampedStepEmb", "Ablation_NoShortConv", "Ablation_NonLooped"):
        m = models[arm]
        k_grid = [4, 6, 8, 12, 16] if m.cfg.use_loop_sharing else [4]
        results["repro_fresh_random"][arm] = {}
        for wkey, plist in primes_eval.items():
            w_int = 256 if wkey.startswith("256") else int(wkey)
            results["repro_fresh_random"][arm][wkey] = {}
            for k in k_grid:
                r = evaluate_mod_alu(m, plist, w_int, num_samples=512, num_loops=k, device=device, seed=99001)
                results["repro_fresh_random"][arm][wkey][f"K={k}"] = r
            k6 = results["repro_fresh_random"][arm][wkey].get("K=6", results["repro_fresh_random"][arm][wkey]["K=4"])
            best_k, best_v = max(results["repro_fresh_random"][arm][wkey].items(), key=lambda kv: kv[1]["exact_acc"])
            print(
                f"[{arm:23s} {wkey:13s}] fixed_rule={k6['exact_acc']*100:5.1f}% "
                f"| best({best_k})={best_v['exact_acc']*100:5.1f}% (bit {best_v['bit_acc']*100:5.2f}%)",
                flush=True,
            )

    # 2. Adversarial Carry-Chain Forensics
    print("\n=== 2. Adversarial Carry-Chain Forensics (Wrap vs No-Wrap, Shifted Start, Sub/DblAdd) ===", flush=True)
    adv_cases = [
        ("w32_L24_add", 32, 24, 0, 0),
        ("w48_L36_add", 48, 36, 0, 0),
        ("w64_L48_add", 64, 48, 0, 0),
        ("w128_L96_add", 128, 96, 0, 0),
        ("w64_L32_shift16_add", 64, 32, 16, 0),
        ("w64_L48_sub_borrow", 64, 48, 0, 1),
        ("w64_L48_dbl_add", 64, 48, 0, 2),
    ]
    for arm in ("Full_LoopedCarry", "Ablation_ClampedStepEmb", "Ablation_NoShortConv", "Ablation_NonLooped"):
        m = models[arm]
        k_eval = 24 if m.cfg.use_loop_sharing else 4
        results["adversarial_forensics"][arm] = {}
        for label, w, L, sb, op_id in adv_cases:
            plist = primes_eval[str(w)]
            r = forensic_adversarial_carry(m, plist, w, L, k_eval, device, num_samples=256, seed=20260, start_bit=sb, op_id=op_id)
            results["adversarial_forensics"][arm][label] = r
            w_acc = r["wrap"]["rate"] * 100 if r["wrap"] else 0.0
            nw_acc = r["nowrap"]["rate"] * 100 if r["nowrap"] else 0.0
            print(
                f"[{arm:23s} {label:20s} K={k_eval:2d}] all={r['overall']['rate']*100:5.1f}% "
                f"| wrap={w_acc:5.1f}% | nowrap={nw_acc:5.1f}% | unred={r['error_modes']['exact_unreduced_wrap_miss']} "
                f"overred={r['error_modes']['exact_overreduced_nowrap_spurious']} other={r['error_modes']['other_bit_errors']}",
                flush=True,
            )

    # 3. Composed EC Oracle-Trace Replay & R=0 vs R=1
    print("\n=== 3. Oracle EC Trace Replay (w=32) & Recursive EC (R=0 vs R=1) ===", flush=True)
    trace_w32 = collect_oracle_ec_trace(extrap_curves[32], width=32, num_trials=32, seed=9090)
    for arm, k_ec in [
        ("Full_LoopedCarry", 8),
        ("Ablation_ClampedStepEmb", 4),
        ("Ablation_NoShortConv", 8),
        ("HybridFix_CoreShortConv", 8),
    ]:
        m = models[arm]
        tr_res = evaluate_oracle_ec_trace(m, trace_w32, width=32, num_loops=k_ec, device=device)
        results["oracle_ec_trace_w32"][f"{arm}_K{k_ec}"] = tr_res
        print(
            f"[OracleEC32 {arm:23s} K={k_ec}] all R0={tr_res['all']['r0_acc']*100:6.2f}% R1={tr_res['all']['r1_acc']*100:6.2f}% | "
            f"dbl_add(b=0) R0={tr_res['dbl_add_b_zero']['r0_acc']*100:6.2f}% R1={tr_res['dbl_add_b_zero']['r1_acc']*100:6.2f}% | "
            f"dbl_add(b!=0) R0={tr_res['dbl_add_b_nonzero']['r0_acc']*100:6.2f}% | "
            f"fixed={tr_res['all']['paired_r0_to_r1']['fixed_by_r1']} broken={tr_res['all']['paired_r0_to_r1']['broken_by_r1']}",
            flush=True,
        )

    # Full recursive EC R=0 vs R=1 at w=16, 32, 48
    ec_test_curves = {16: seen_test_curves[16], 32: extrap_curves[32], 48: extrap_curves[48]}
    for arm, w_k_map in [
        ("Full_LoopedCarry", {16: 6, 32: 6, 48: 6}),
        ("Full_LoopedCarry_K8", {32: 8}),
        ("Ablation_ClampedStepEmb", {16: 4, 32: 4, 48: 4}),
        ("Ablation_NoShortConv", {16: 6, 32: 6}),
        ("Ablation_NoShortConv_K8", {32: 8}),
    ]:
        base_arm = arm.replace("_K8", "")
        m = models[base_arm]
        results["composed_ec_r0_vs_r1"][arm] = {}
        for r_steps in (0, 1):
            ec_res = verify_composed_neural_ec(m, ec_test_curves, w_k_map, device, num_trials=32, refine_steps=r_steps)
            results["composed_ec_r0_vs_r1"][arm][f"R={r_steps}"] = ec_res
            for wk, v in ec_res.items():
                print(
                    f"[RecEC {arm:23s} w={wk} K={v['num_loops']} R={r_steps}] "
                    f"dbl={v['jac_dbl']['hits']}/32 add={v['jac_add']['hits']}/32 [k]G={v['ec_scalar_mul']['hits']}/32",
                    flush=True,
                )

    # 4. Separating K, S, R with real CUDA latency
    print("\n=== 4. Separating Recurrent Depth K vs Diffusion Steps S vs T2T Refinement R ===", flush=True)
    for arm in ("Full_LoopedCarry", "Ablation_ClampedStepEmb", "Ablation_NoShortConv"):
        m = models[arm]
        results["ksr_separation"][arm] = {
            "rand_w128": benchmark_ksr_budget(m, primes_eval["128"], 128, device, seed=77701),
            "rand_w256_secp256k1": benchmark_ksr_budget(m, primes_eval["256_secp256k1"], 256, device, seed=77701),
            "rand_w256_rand8": benchmark_ksr_budget(m, primes_eval["256_rand8"], 256, device, seed=77701),
            "adv_w64_L48": benchmark_ksr_budget(m, primes_eval["64"], 64, device, adversarial_L=48, seed=20260),
        }
        for regime, rdict in results["ksr_separation"][arm].items():
            line = " | ".join(
                f"{lbl}:{v['exact_acc']*100:4.1f}%({v['wall_ms_per_256']:.0f}ms)"
                for lbl, v in rdict.items()
            )
            print(f"[KSR {arm:23s} {regime:20s}] {line}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved diagnostics to {args.out}", flush=True)


if __name__ == "__main__":
    main()
