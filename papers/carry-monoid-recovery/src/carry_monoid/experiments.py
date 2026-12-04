"""Predeclared multi-seed experiment suite, ablations, and exact statistical inference."""

from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing as mp
import platform
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .evaluate import cross_runtime_check, evaluate_model_comprehensive, exact_k2_theoretical_ceiling
from .extract import extract_certificate
from .model import (
    BottleneckMode,
    ComposeMode,
    KStatePrefixScanAdder,
    TrainConfig,
    sample_training_batch,
)
from .verifier import verify_certificate


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval (Wilson, 1927)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def _beta_cdf_via_incomplete(x: float, a: int, b: int) -> float:
    """Exact Beta(a, b) CDF at x in [0, 1] for positive integers a, b via binomial identity:
    P(Beta(a, b) <= x) = P(Binomial(a + b - 1, x) >= a).
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    n = a + b - 1
    total = 0.0
    for i in range(a, n + 1):
        total += math.comb(n, i) * (x**i) * ((1.0 - x) ** (n - i))
    return total


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval (1934)."""
    if n == 0:
        return (0.0, 1.0)
    if k == 0:
        lo = 0.0
    else:
        # Solve P(Bin(n, lo) >= k) = alpha/2 via bisection
        a_lo, a_hi = 0.0, 1.0
        target = alpha / 2.0
        for _ in range(80):
            mid = 0.5 * (a_lo + a_hi)
            if _beta_cdf_via_incomplete(mid, k, n - k + 1) < target:
                a_lo = mid
            else:
                a_hi = mid
        lo = 0.5 * (a_lo + a_hi)

    if k == n:
        hi = 1.0
    else:
        # Solve P(Bin(n, hi) <= k) = alpha/2  <=>  1 - P(Bin(n, hi) >= k+1) = alpha/2
        b_lo, b_hi = 0.0, 1.0
        target = 1.0 - alpha / 2.0
        for _ in range(80):
            mid = 0.5 * (b_lo + b_hi)
            if _beta_cdf_via_incomplete(mid, k + 1, n - k) < target:
                b_lo = mid
            else:
                b_hi = mid
        hi = 0.5 * (b_lo + b_hi)
    return (lo, hi)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for 2x2 table [[a, b], [c, d]]."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    denom = math.comb(n, c1)

    def prob(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / denom

    p_obs = prob(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_val = sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs + 1e-12)
    return min(1.0, p_val)


def mcnemar_exact_two_sided(b_only: int, c_only: int) -> float:
    """Exact two-sided McNemar test for paired binary outcomes (discordant counts b, c)."""
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def train_single_seed(
    cfg: TrainConfig,
    device: torch.device,
    *,
    include_w1024: bool = True,
    return_model: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], KStatePrefixScanAdder | None]:
    """Train ONE independent seed at fixed budget; NO test-set selection or early stopping."""
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    rng = random.Random(cfg.seed)

    model = KStatePrefixScanAdder(
        K=cfg.K, d_model=cfg.d_model, compose_mode=cfg.compose_mode
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=cfg.eta_min)
    hard_ste = cfg.bottleneck_mode == "hard_ste"

    t0 = time.perf_counter()
    final_loss = float("nan")
    for step in range(cfg.steps):
        if cfg.use_curriculum:
            if step < cfg.steps // 5:
                W = rng.choice((2, 3, 4, 6))
            else:
                W = rng.choice((3, 4, 6, 8, 10, 12))
        else:
            W = 12

        a_t, b_t, y_t = sample_training_batch(
            W=W,
            batch_size=cfg.batch_size,
            stress_fraction=cfg.stress_fraction,
            rng=rng,
            device=device,
        )
        frac = step / max(1, cfg.steps - 1)
        tau = max(cfg.tau_end, cfg.tau_start * ((cfg.tau_end / cfg.tau_start) ** frac))

        logits, _ent = model(a_t, b_t, tau=tau, hard_ste=hard_ste)
        loss = F.binary_cross_entropy_with_logits(logits, y_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        final_loss = float(loss.item())

    train_s = time.perf_counter() - t0

    cert, ver = extract_certificate(model, device=device, dtype=torch.float32)
    # Double-check independently via standalone verifier
    ver_indep = verify_certificate(cert, require_margins=True, min_margin_threshold=0.0)
    assert ver.passed == ver_indep.passed, "Extractor and independent verifier disagreed!"

    eval_metrics = evaluate_model_comprehensive(
        model, cert, device=device, eval_seed=100_000 + cfg.seed, include_w1024=include_w1024
    )

    # Assert soundness invariant: certified symbolic LUT MUST have 0 errors on every tested width!
    if ver.passed:
        assert eval_metrics["W1_exhaustive_symbolic"] == "4/4"
        assert eval_metrics["W2_exhaustive_symbolic"] == "16/16"
        assert eval_metrics["W3_exhaustive_symbolic"] == "64/64"
        assert eval_metrics["W256_stress_symbolic"] == "128/128"
        if include_w1024:
            assert eval_metrics["W1024_stress_symbolic"] == "64/64"

    record = {
        "config": asdict(cfg),
        "param_count": model.parameter_count(),
        "train_s": round(train_s, 3),
        "final_loss": round(final_loss, 6) if math.isfinite(final_loss) else None,
        "certificate_passed": ver.passed,
        "primary_status": ver.primary_status,
        "checks": ver.checks,
        "reasons": ver.reasons,
        "phi": None if ver.phi is None else cert.get("claimed_phi"),
        "encoder_table": cert["encoder_table"],
        "init_state": cert["init_state"],
        "compose_table": cert["compose_table"],
        "decoder_table": cert["decoder_table"],
        "reachable_states": ver.reachable_states,
        "reachable_count": len(ver.reachable_states),
        "raw_assoc": f"{ver.raw_assoc_hits}/{ver.raw_assoc_total}",
        "raw_assoc_exact": ver.raw_assoc_hits == ver.raw_assoc_total,
        "congruence_classes": ver.congruence_classes,
        "quotient_table": ver.quotient_table,
        "quotient_assoc": f"{ver.quotient_assoc_hits}/{ver.quotient_assoc_total}",
        "abstract_iso_kpg": ver.abstract_iso_kpg,
        "margins": cert["margins"],
        "certificate_sha256": cert["certificate_sha256"],
        "model_state_sha256": cert["model_state_sha256"],
        "eval": eval_metrics,
    }
    return record, cert, (model if return_model else None)


def summarize_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact Binomial CIs, failure taxonomy, and evaluation summary for an arm."""
    n = len(records)
    n_cert = sum(1 for r in records if r["certificate_passed"])
    n_w256_exact = sum(
        1
        for r in records
        if r["eval"]["W256_random_acc"] == 1.0 and r["eval"]["W256_stress_acc"] == 1.0
    )
    n_abstract_iso = sum(1 for r in records if r["abstract_iso_kpg"])
    n_raw_nonassoc_but_cert = sum(
        1 for r in records if r["certificate_passed"] and not r["raw_assoc_exact"]
    )
    n_redundant_reach_but_cert = sum(
        1 for r in records if r["certificate_passed"] and r["reachable_count"] > 3
    )
    n_w256_exact_without_cert = sum(
        1
        for r in records
        if (not r["certificate_passed"])
        and r["eval"]["W256_random_acc"] == 1.0
        and r["eval"]["W256_stress_acc"] == 1.0
    )
    n_cert_with_any_err = sum(
        1
        for r in records
        if r["certificate_passed"]
        and (
            r["eval"]["W256_random_acc"] < 1.0
            or r["eval"]["W256_stress_acc"] < 1.0
            or r["eval"].get("W1024_random_acc", 1.0) < 1.0
            or r["eval"].get("W1024_stress_acc", 1.0) < 1.0
        )
    )

    taxonomy: dict[str, int] = {}
    for r in records:
        st = r["primary_status"]
        taxonomy[st] = taxonomy.get(st, 0) + 1

    w_lo, w_hi = wilson_ci(n_cert, n)
    cp_lo, cp_hi = clopper_pearson_ci(n_cert, n)
    cert_margins = [r["margins"]["global_relevant_min_margin"] for r in records if r["certificate_passed"]]

    return {
        "n_seeds": n,
        "param_count": records[0]["param_count"] if records else 0,
        "certified_count": n_cert,
        "certified_rate": round(n_cert / n, 4) if n else 0.0,
        "wilson_95_ci": [round(w_lo, 4), round(w_hi, 4)],
        "clopper_pearson_95_ci": [round(cp_lo, 4), round(cp_hi, 4)],
        "w256_all_exact_count": n_w256_exact,
        "abstract_iso_kpg_count": n_abstract_iso,
        "certified_with_redundant_reachable_states": n_redundant_reach_but_cert,
        "certified_with_raw_nonassociative_table": n_raw_nonassoc_but_cert,
        "w256_exact_without_certificate": n_w256_exact_without_cert,
        "certified_with_any_eval_error": n_cert_with_any_err,
        "mean_W12_acc": round(sum(r["eval"]["W12_random_acc"] for r in records) / n, 4) if n else 0.0,
        "mean_W256_acc": round(sum(r["eval"]["W256_random_acc"] for r in records) / n, 4) if n else 0.0,
        "mean_W256_stress_acc": round(sum(r["eval"]["W256_stress_acc"] for r in records) / n, 4) if n else 0.0,
        "mean_train_s": round(sum(r["train_s"] for r in records) / n, 3) if n else 0.0,
        "min_certified_margin": round(min(cert_margins), 4) if cert_margins else None,
        "median_certified_margin": (
            round(sorted(cert_margins)[len(cert_margins) // 2], 4) if cert_margins else None
        ),
        "failure_taxonomy": taxonomy,
    }


def environment_metadata(device: torch.device) -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _worker_run_seed(args: tuple[TrainConfig, bool]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg, include_w1024 = args
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec, cert, _ = train_single_seed(cfg, device, include_w1024=include_w1024, return_model=False)
    return rec, cert


def _run_arm(
    cfgs: list[TrainConfig],
    device: torch.device,
    *,
    include_w1024: bool,
    workers: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if workers <= 1:
        out: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for cfg in cfgs:
            rec, cert, _ = train_single_seed(cfg, device, include_w1024=include_w1024, return_model=False)
            out.append((rec, cert))
        return out
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        return list(ex.map(_worker_run_seed, [(c, include_w1024) for c in cfgs]))


def run_experiment_suite(
    output_dir: Path,
    *,
    n_seeds: int = 30,
    steps: int = 1600,
    base_seed: int = 42000,
    include_w1024: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    """Run the full predeclared independent-seed primary study and ablation suite."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    cert_dir = output_dir / "certified_examples"
    cert_dir.mkdir(parents=True, exist_ok=True)

    # Predeclared independent seeds: base_seed + 0 .. base_seed + n_seeds - 1
    # Note: paired seed indices across K=3 ablation arms allow exact McNemar paired tests!
    seeds = [base_seed + i for i in range(n_seeds)]

    primary_records: dict[str, list[dict[str, Any]]] = {}
    primary_summary: dict[str, dict[str, Any]] = {}
    cross_runtime_reports: dict[str, Any] = {}

    print(
        f"=== Running Primary Predeclared Study (K in {{2,3,4,5}}, N={n_seeds} seeds each, steps={steps}, workers={workers}) ===",
        flush=True,
    )
    for K in (2, 3, 4, 5):
        cfgs = [TrainConfig(K=K, seed=sd + 1000 * K, steps=steps) for sd in seeds]
        pairs = _run_arm(cfgs, device, include_w1024=include_w1024, workers=workers)
        arm_recs = [p[0] for p in pairs]
        primary_records[f"K={K}"] = arm_recs
        primary_summary[f"K={K}"] = summarize_arm(arm_recs)
        sm = primary_summary[f"K={K}"]
        print(
            f"  K={K}: certified={sm['certified_count']}/{sm['n_seeds']} "
            f"(Wilson 95% CI {sm['wilson_95_ci']}, CP 95% CI {sm['clopper_pearson_95_ci']}), "
            f"W256_all={sm['w256_all_exact_count']}/{sm['n_seeds']}, "
            f"mean_s={sm['mean_train_s']}s, taxonomy={sm['failure_taxonomy']}",
            flush=True,
        )
        # Save the first certified example per K >= 3 and run cross-device/dtype (CPU/CUDA x FP32/BF16) check
        if K >= 3:
            for cfg, (rec, cert) in zip(cfgs, pairs):
                if rec["certificate_passed"]:
                    cert_path = cert_dir / f"K{K}_seed{cfg.seed}_certificate.json"
                    cert_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")
                    # Re-train that exact certified seed serially to collect live model weights for cross-runtime check
                    _, _, model_obj = train_single_seed(cfg, device, include_w1024=False, return_model=True)
                    assert model_obj is not None
                    cross_runtime_reports[f"K={K}_seed{cfg.seed}"] = cross_runtime_check(model_obj)
                    break
            # Also save an example with redundant reachable states (>3) if one exists
            for cfg, (rec, cert) in zip(cfgs, pairs):
                if rec["certificate_passed"] and rec["reachable_count"] > 3:
                    cert_path = cert_dir / f"K{K}_seed{cfg.seed}_redundant_reach_certificate.json"
                    cert_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")
                    break

    # Predeclared Ablations at K=3 (using paired seeds sd + 3000 matching primary K=3 baseline!)
    ablation_specs: list[tuple[str, dict[str, Any]]] = [
        ("K3_curr_on_stress0", {"use_curriculum": True, "stress_fraction": 0.0}),
        ("K3_curr_off_stress30", {"use_curriculum": False, "stress_fraction": 0.30}),
        ("K3_curr_off_stress0", {"use_curriculum": False, "stress_fraction": 0.0}),
        ("K3_hard_ste", {"bottleneck_mode": "hard_ste"}),
        ("K3_compose_mlp_only", {"compose_mode": "mlp_only"}),
        ("K3_compose_bilinear_only", {"compose_mode": "bilinear_only"}),
    ]

    ablation_records: dict[str, list[dict[str, Any]]] = {}
    ablation_summary: dict[str, dict[str, Any]] = {}
    print(f"\n=== Running Predeclared K=3 Ablations (6 arms x N={n_seeds} paired seeds, workers={workers}) ===", flush=True)
    for arm_name, overrides in ablation_specs:
        cfgs = [TrainConfig(K=3, seed=sd + 3000, steps=steps, **overrides) for sd in seeds]
        pairs = _run_arm(cfgs, device, include_w1024=include_w1024, workers=workers)
        arm_recs = [p[0] for p in pairs]
        ablation_records[arm_name] = arm_recs
        ablation_summary[arm_name] = summarize_arm(arm_recs)
        sm = ablation_summary[arm_name]
        print(
            f"  {arm_name:26s}: certified={sm['certified_count']}/{sm['n_seeds']} "
            f"(Wilson {sm['wilson_95_ci']}), W256_all={sm['w256_all_exact_count']}/{sm['n_seeds']}, "
            f"taxonomy={sm['failure_taxonomy']}",
            flush=True,
        )

    # Paired exact McNemar comparisons against K=3 baseline (same 30 paired seeds!)
    base_k3 = primary_records["K=3"]
    paired_tests: dict[str, Any] = {}
    for arm_name, arm_recs in ablation_records.items():
        both_pass = sum(1 for a, b in zip(base_k3, arm_recs) if a["certificate_passed"] and b["certificate_passed"])
        base_only = sum(1 for a, b in zip(base_k3, arm_recs) if a["certificate_passed"] and not b["certificate_passed"])
        arm_only = sum(1 for a, b in zip(base_k3, arm_recs) if not a["certificate_passed"] and b["certificate_passed"])
        both_fail = sum(1 for a, b in zip(base_k3, arm_recs) if not a["certificate_passed"] and not b["certificate_passed"])
        p_mcnemar = mcnemar_exact_two_sided(base_only, arm_only)
        paired_tests[f"K=3_baseline_vs_{arm_name}"] = {
            "both_pass": both_pass,
            "baseline_only": base_only,
            "ablation_only": arm_only,
            "both_fail": both_fail,
            "mcnemar_exact_two_sided_p": round(p_mcnemar, 6),
        }

    # Independent Fisher exact tests across K in {3, 4, 5}
    k_comparisons: dict[str, Any] = {}
    for k_a, k_b in (("K=3", "K=4"), ("K=3", "K=5"), ("K=4", "K=5")):
        sa, sb = primary_summary[k_a], primary_summary[k_b]
        p_f = fisher_exact_two_sided(
            sa["certified_count"],
            sa["n_seeds"] - sa["certified_count"],
            sb["certified_count"],
            sb["n_seeds"] - sb["certified_count"],
        )
        k_comparisons[f"{k_a}_vs_{k_b}"] = {"fisher_exact_two_sided_p": round(p_f, 6)}

    # Budgeted certificate-guided multi-restart analysis (zero peeking at W256!)
    cert_guided_budget: dict[str, Any] = {}
    for K_key in ("K=3", "K=4", "K=5"):
        p_hat = primary_summary[K_key]["certified_rate"]
        cert_guided_budget[K_key] = {
            "single_seed_rate": p_hat,
            "prob_at_least_one_certified_in_3_restarts": round(1.0 - (1.0 - p_hat) ** 3, 4),
            "prob_at_least_one_certified_in_5_restarts": round(1.0 - (1.0 - p_hat) ** 5, 4),
            "expected_restarts_until_first_certified": round(1.0 / p_hat, 2) if p_hat > 0 else None,
        }

    summary_payload = {
        "environment": environment_metadata(device),
        "protocol": {
            "n_seeds_per_arm": n_seeds,
            "steps": steps,
            "base_seed": base_seed,
            "include_w1024": include_w1024,
            "estimand": "Probability that a randomly initialized run passes the finite homomorphism certificate at fixed last checkpoint (step=steps) with zero test-set selection.",
        },
        "k2_theoretical_ceiling": exact_k2_theoretical_ceiling(),
        "primary_summary": primary_summary,
        "ablation_summary": ablation_summary,
        "paired_mcnemar_tests_vs_K3_baseline": paired_tests,
        "fisher_exact_tests_across_K": k_comparisons,
        "certificate_guided_restart_analysis": cert_guided_budget,
        "cross_runtime_verification": cross_runtime_reports,
    }

    (output_dir / "primary_seeds.json").write_text(json.dumps(primary_records, indent=2), encoding="utf-8")
    (output_dir / "ablations.json").write_text(json.dumps(ablation_records, indent=2), encoding="utf-8")
    (output_dir / "summary_stats.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload
