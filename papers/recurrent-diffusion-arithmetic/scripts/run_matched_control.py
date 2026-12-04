"""Strictly matched causal control: Joint Masked-Diffusion+T2T vs. Direct All-Mask Sum-Bit CE
(plus Mask-Only `self_correct_prob=0.0` ablation to separate masking from T2T corruption).

Experimental discipline:
  - Identical `LoopedCarryDiffusion` architecture and bit-identical initial weights per (arch, seed),
    verified by `initial_param_sha256`.
  - Independently seeded data/width/loop RNG stream decoupled from model masking/noise RNG, so every
    step t=1..5500 receives the exact same `(w, k_loops, cond, ops, tgt)` batch across objectives,
    verified by `batch_stream_sha256`.
  - Identical prime-disjoint splits (b <= 16), optimizer (AdamW), LR (8e-4), warmup (250), cosine
    schedule (5,500 steps), batch size (256), BF16 precision, loop deep supervision (0.3/0.7),
    and validation-only checkpoint selection (`0.7*val16 + 0.3*val12` at K=6).
  - Pre-specified deployment policy (`K=6, S=1, R=0`) evaluated on fresh locked operand seeds across
    unseen widths up to 256-bit (both named secp256k1 and 8 independent random 256-bit primes),
    adversarial carry chains (wrap vs no-wrap), and composed Jacobian EC (R=0 and R=1), alongside
    the full exploratory K grid and paired sample-level exact McNemar tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sympy
import torch

from rda.curves import SECP256K1_P
from rda.model import (
    LoopedCarryConfig,
    LoopedCarryDiffusion,
    audit_zero_leakage,
    parameter_digest,
)
from rda.stats import exact_mcnemar_p, summarize_seeds
from rda.tasks import (
    evaluate_adversarial_carry_chains,
    evaluate_mod_alu,
    sample_mod_alu_batch,
    stage2_extrapolation_primes,
    training_width_curve_splits,
    verify_composed_neural_ec,
)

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


def make_arch_config(arch: str, self_correct_prob: float) -> LoopedCarryConfig:
    base = dict(
        cond_dim=5,
        num_ops=3,
        target_vocab=2,
        d_model=256,
        n_heads=8,
        d_ff=640,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        default_loops=4,
        conv_kernel_size=5,
        loop_noise_std=0.02,
        self_correct_prob=self_correct_prob,
    )
    if arch == "Full_LoopedCarry":
        return LoopedCarryConfig(**base, use_short_conv=True, use_loop_sharing=True, loop_use_step_emb=False)
    if arch == "Ablation_NoShortConv":
        return LoopedCarryConfig(**base, use_short_conv=False, use_loop_sharing=True, loop_use_step_emb=False)
    raise ValueError(f"Unknown arch: {arch!r}")


def train_matched_arm(
    arch: str,
    objective: str,
    seed: int,
    train_primes: dict[int, list[int]],
    val_primes: dict[int, list[int]],
    device: torch.device,
    *,
    steps: int = 5500,
    batch_size: int = 256,
    lr: float = 8e-4,
) -> tuple[LoopedCarryDiffusion, dict]:
    """Train one arm with decoupled data RNG vs model corruption RNG."""
    assert objective in {"diffusion_t2t", "direct_sum", "mask_only"}
    sc_prob = 0.25 if objective == "diffusion_t2t" else 0.0
    cfg = make_arch_config(arch, self_correct_prob=sc_prob)

    # 1. Model initialization RNG (strictly identical across objectives for a given (arch, seed))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = LoopedCarryDiffusion(cfg).to(device)
    init_sha = parameter_digest(model)
    leak = audit_zero_leakage(model, device)
    assert leak == 0.0

    # 2. Independent data/width/loop RNG stream (never touched by model corruption!)
    data_rng = random.Random(seed * 10007 + 13)
    batch_hasher = hashlib.sha256()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = 250
    min_lr_ratio = 0.05

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    train_widths = sorted(train_primes.keys())
    width_weights = [1.0, 1.2, 1.5, 2.0, 2.5][: len(train_widths)]
    loop_choices = [2, 3, 4, 6]

    t0 = time.perf_counter()
    best_val = -1.0
    best_step = 0
    best_state = None
    history = []
    grad_norms: list[float] = []
    sup_fracs: list[float] = []

    for step in range(1, steps + 1):
        model.train()
        w = data_rng.choices(train_widths, weights=width_weights, k=1)[0]
        k_loops = data_rng.choice(loop_choices)
        cond, ops, tgt, meta = sample_mod_alu_batch(train_primes[w], w, batch_size, data_rng, device)
        # Digest sampled problem metadata every 100 steps + first 16 steps for fast exact parity check
        if step <= 16 or step % 100 == 0:
            batch_hasher.update(f"{step}:{w}:{k_loops}:{meta[0]}:{meta[-1]};".encode("utf-8"))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if objective == "direct_sum":
                loss = model.compute_direct_sum_loss(cond, ops, tgt, num_loops=k_loops)
                sup_frac = 1.0
            else:
                noisy_ids, supervised = model.corrupt_targets(tgt)
                sup_frac = float(supervised.float().mean().item())
                exit_logits, _ = model.forward_with_exits(cond, ops, noisy_ids, num_loops=k_loops)
                loss = model._deep_supervision_ce(exit_logits, tgt, supervised)
        sup_fracs.append(sup_frac)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        grad_norms.append(gn)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == steps:
            v16 = evaluate_mod_alu(model, val_primes[16], 16, 512, 6, device, seed=777, refine_steps=0)
            v12 = evaluate_mod_alu(model, val_primes[12], 12, 256, 6, device, seed=778, refine_steps=0)
            val_score = 0.7 * v16["exact_acc"] + 0.3 * v12["exact_acc"]
            elapsed = time.perf_counter() - t0
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "grad_norm": round(gn, 3),
                "val12_exact": round(v12["exact_acc"], 4),
                "val16_exact": round(v16["exact_acc"], 4),
                "elapsed_s": round(elapsed, 1),
            }
            history.append(rec)
            print(
                f"[{arch} | {objective:13s} | s={seed}] step={step:4d}/{steps} loss={rec['loss']:.4f} "
                f"val12={rec['val12_exact']*100:5.1f}% val16={rec['val16_exact']*100:5.1f}% ({elapsed:.1f}s)",
                flush=True,
            )
            if val_score >= best_val:
                best_val = val_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    total_s = time.perf_counter() - t0
    gn_s = sorted(grad_norms)
    info = {
        "arch": arch,
        "objective": objective,
        "seed": seed,
        "cfg": asdict(cfg),
        "params": model.num_parameters(),
        "initial_param_sha256": init_sha,
        "batch_stream_sha256": batch_hasher.hexdigest(),
        "leakage_max_delta": leak,
        "mean_supervised_bit_frac": round(sum(sup_fracs) / len(sup_fracs), 6),
        "best_step": best_step,
        "best_val_score": round(best_val, 5),
        "train_seconds": round(total_s, 1),
        "grad_norm_summary": {
            "median": round(gn_s[len(gn_s) // 2], 4),
            "p95": round(gn_s[int(0.95 * (len(gn_s) - 1))], 4),
            "max": round(gn_s[-1], 4),
        },
        "history": history,
    }
    return model, info


def evaluate_trained_model(
    model: LoopedCarryDiffusion,
    primes_eval: dict[str, list[int]],
    ec_curves: dict[int, list],
    device: torch.device,
) -> tuple[dict, dict[str, list[int]]]:
    """Evaluate under prespecified fixed policy K=6 (S=1, R=0), exploratory K grid,
    adversarial carry chains, and composed EC (R=0 & R=1). Returns (report, paired_row_hits)."""
    report: dict = {"random_widths": {}, "adversarial_carries": {}, "composed_ec": {}}
    row_hits: dict[str, list[int]] = {}

    # Random widths (n=512, fresh locked operand seed=99001)
    for wkey, plist in primes_eval.items():
        w_int = 256 if wkey.startswith("256") else int(wkey)
        report["random_widths"][wkey] = {}
        for k in (4, 6, 8, 12, 16):
            need_rows = (k == 6)
            r = evaluate_mod_alu(
                model, plist, w_int, num_samples=512, num_loops=k, device=device,
                seed=99001, refine_steps=0, return_row_hits=need_rows,
            )
            if need_rows:
                row_hits[f"rand_{wkey}_K6"] = r.pop("row_hits")
            report["random_widths"][wkey][f"K={k}"] = r

    # Adversarial carry chains (n=256, seed=20260)
    for w, L in ((32, 24), (48, 36), (64, 48), (128, 96)):
        key = f"w{w}_L{L}"
        report["adversarial_carries"][key] = {}
        for k in (2, 4, 6, 8, 12, 16, 24):
            need_rows = (k in (6, 24))
            r = evaluate_adversarial_carry_chains(
                model, primes_eval[str(w)], w, L, k, device,
                num_samples=256, seed=20260, return_row_hits=need_rows,
            )
            if need_rows:
                row_hits[f"adv_{key}_K{k}"] = r.pop("row_hits")
            report["adversarial_carries"][key][f"K={k}"] = r

    # Composed EC at w=16, 32 under fixed K=6 for both R=0 and R=1
    for r_steps in (0, 1):
        report["composed_ec"][f"R={r_steps}"] = verify_composed_neural_ec(
            model, ec_curves, {16: 6, 32: 6}, device, num_trials=32, refine_steps=r_steps, seed=9090
        )
    return report, row_hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--archs", nargs="+", default=["Full_LoopedCarry", "Ablation_NoShortConv"])
    parser.add_argument("--include-mask-only-seed", type=int, default=2026)
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "runs" / "matched_control")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "results" / "matched_control_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    train_curves, val_curves, seen_test_curves = training_width_curve_splits(seed=2026)
    train_primes = {w: [c.p for c in cs] for w, cs in train_curves.items()}
    val_primes = {w: [c.p for c in cs] for w, cs in val_curves.items()}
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
    ec_curves = {16: seen_test_curves[16], 32: extrap_curves[32]}

    results: dict = {
        "protocol": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "pytorch": torch.__version__,
            "precision": "CUDA BF16 autocast" if device.type == "cuda" else "FP32 CPU",
            "steps": args.steps,
            "batch_size": 256,
            "lr": 8e-4,
            "seeds": args.seeds,
            "archs": args.archs,
            "prespecified_eval_k": 6,
            "fresh_random_eval_seed": 99001,
            "fresh_random_samples_per_cell": 512,
            "adversarial_samples_per_cell": 256,
            "prime_pool_sizes": {k: len(v) for k, v in primes_eval.items()},
        },
        "runs": {},
        "parity_checks": {},
        "paired_mcnemar": {},
        "seed_summaries": {},
    }

    all_row_hits: dict[str, dict[str, list[int]]] = {}

    for arch in args.archs:
        for seed in args.seeds:
            objectives = ["diffusion_t2t", "direct_sum"]
            if args.include_mask_only_seed is not None and seed == args.include_mask_only_seed:
                objectives.append("mask_only")

            init_digests = {}
            stream_digests = {}
            for obj in objectives:
                run_key = f"{arch}__{obj}__seed{seed}"
                print(f"\n================ {run_key} ================", flush=True)
                model, train_info = train_matched_arm(
                    arch, obj, seed, train_primes, val_primes, device, steps=args.steps
                )
                ckpt_path = args.ckpt_dir / f"{run_key}.pt"
                torch.save({"cfg": train_info["cfg"], "state_dict": model.state_dict(), "train_info": train_info}, ckpt_path)
                eval_res, r_hits = evaluate_trained_model(model, primes_eval, ec_curves, device)
                results["runs"][run_key] = {
                    "train_info": train_info,
                    "eval": eval_res,
                    "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)),
                }
                all_row_hits[run_key] = r_hits
                init_digests[obj] = train_info["initial_param_sha256"]
                stream_digests[obj] = train_info["batch_stream_sha256"]

                # Compact summary print
                r64 = eval_res["random_widths"]["64"]["K=6"]["exact_acc"] * 100
                r128 = eval_res["random_widths"]["128"]["K=6"]["exact_acc"] * 100
                r256s = eval_res["random_widths"]["256_secp256k1"]["K=6"]["exact_acc"] * 100
                r256r = eval_res["random_widths"]["256_rand8"]["K=6"]["exact_acc"] * 100
                a64 = eval_res["adversarial_carries"]["w64_L48"]["K=24"]["exact_acc"] * 100
                ec32_r0 = eval_res["composed_ec"]["R=0"]["32"]["jac_dbl"]["hits"]
                ec32_r1 = eval_res["composed_ec"]["R=1"]["32"]["jac_dbl"]["hits"]
                print(
                    f"[SUMMARY {run_key}] K=6 rand: w64={r64:5.1f}% w128={r128:5.1f}% "
                    f"secp256={r256s:5.1f}% rand256={r256r:5.1f}% | adv_w64L48(K24)={a64:5.1f}% | "
                    f"EC32 dbl R0={ec32_r0}/32 R1={ec32_r1}/32",
                    flush=True,
                )

            # Verify strict init & batch-stream parity across matched objectives
            assert len(set(init_digests.values())) == 1, f"Init digest mismatch: {init_digests}"
            assert len(set(stream_digests.values())) == 1, f"Batch stream mismatch: {stream_digests}"
            results["parity_checks"][f"{arch}__seed{seed}"] = {
                "initial_param_sha256_all_equal": True,
                "initial_param_sha256": next(iter(init_digests.values())),
                "batch_stream_sha256_all_equal": True,
                "batch_stream_sha256": next(iter(stream_digests.values())),
            }

            # Paired McNemar tests: diffusion_t2t vs direct_sum on identical test examples
            k_diff = f"{arch}__diffusion_t2t__seed{seed}"
            k_dir = f"{arch}__direct_sum__seed{seed}"
            pair_dict = {}
            for metric_key in all_row_hits[k_diff]:
                h_diff = all_row_hits[k_diff][metric_key]
                h_dir = all_row_hits[k_dir][metric_key]
                n10 = sum(1 for a, b in zip(h_diff, h_dir) if a == 1 and b == 0)
                n01 = sum(1 for a, b in zip(h_diff, h_dir) if a == 0 and b == 1)
                n11 = sum(1 for a, b in zip(h_diff, h_dir) if a == 1 and b == 1)
                n00 = sum(1 for a, b in zip(h_diff, h_dir) if a == 0 and b == 0)
                pair_dict[metric_key] = {
                    "diff_only_hits": n10,
                    "direct_only_hits": n01,
                    "both_hits": n11,
                    "both_miss": n00,
                    "delta_diff_minus_direct": round((n10 - n01) / len(h_diff), 6),
                    "exact_mcnemar_p": round(exact_mcnemar_p(n10, n01), 6),
                }
            results["paired_mcnemar"][f"{arch}__seed{seed}"] = pair_dict

            # Incremental checkpoint save so partial progress is durable
            args.out.write_text(json.dumps(results, indent=2) + "\n")

    # Across-seed summaries for each (arch, objective)
    for arch in args.archs:
        for obj in ("diffusion_t2t", "direct_sum"):
            s_key = f"{arch}__{obj}"
            summary = {"random_K6": {}, "adversarial_K24": {}, "ec32_R0_jac_dbl": None, "ec32_R1_jac_dbl": None, "train_seconds": None}
            run_objs = [results["runs"][f"{arch}__{obj}__seed{s}"] for s in args.seeds]
            summary["train_seconds"] = summarize_seeds(r["train_info"]["train_seconds"] for r in run_objs)
            summary["mean_supervised_bit_frac"] = summarize_seeds(r["train_info"]["mean_supervised_bit_frac"] for r in run_objs)
            for wkey in primes_eval:
                summary["random_K6"][wkey] = {
                    "exact": summarize_seeds(r["eval"]["random_widths"][wkey]["K=6"]["exact_acc"] for r in run_objs),
                    "bit": summarize_seeds(r["eval"]["random_widths"][wkey]["K=6"]["bit_acc"] for r in run_objs),
                }
            for adv_key in ("w32_L24", "w48_L36", "w64_L48", "w128_L96"):
                summary["adversarial_K24"][adv_key] = {
                    "exact": summarize_seeds(r["eval"]["adversarial_carries"][adv_key]["K=24"]["exact_acc"] for r in run_objs),
                    "bit": summarize_seeds(r["eval"]["adversarial_carries"][adv_key]["K=24"]["bit_acc"] for r in run_objs),
                }
            summary["ec32_R0_jac_dbl"] = summarize_seeds(r["eval"]["composed_ec"]["R=0"]["32"]["jac_dbl"]["rate"] for r in run_objs)
            summary["ec32_R0_jac_add"] = summarize_seeds(r["eval"]["composed_ec"]["R=0"]["32"]["jac_add"]["rate"] for r in run_objs)
            summary["ec32_R0_scalar_mul"] = summarize_seeds(r["eval"]["composed_ec"]["R=0"]["32"]["ec_scalar_mul"]["rate"] for r in run_objs)
            summary["ec32_R1_jac_dbl"] = summarize_seeds(r["eval"]["composed_ec"]["R=1"]["32"]["jac_dbl"]["rate"] for r in run_objs)
            summary["ec32_R1_jac_add"] = summarize_seeds(r["eval"]["composed_ec"]["R=1"]["32"]["jac_add"]["rate"] for r in run_objs)
            summary["ec32_R1_scalar_mul"] = summarize_seeds(r["eval"]["composed_ec"]["R=1"]["32"]["ec_scalar_mul"]["rate"] for r in run_objs)
            results["seed_summaries"][s_key] = summary

    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved complete matched control results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
