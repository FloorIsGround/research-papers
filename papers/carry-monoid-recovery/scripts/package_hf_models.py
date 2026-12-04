#!/usr/bin/env python3
"""Package selected sum-bit-supervised K-state adder checkpoints for Hugging Face upload.

Selection criteria (strictly predeclared, zero W=256 test-set peeking):
  1. For each K in {3, 4, 5}: the FIRST predeclared seed (ordered by seed ID in
     data/results/primary_seeds.json) that passes the finite homomorphism certificate.
  2. If a certified K in {4, 5} run has redundant reachable states (|R| > 3) and is
     not already selected above, include the FIRST such seed to illustrate quotient collapse.
  3. For K = 2: the FIRST predeclared seed (seed 44000) as a clearly labeled negative-control
     reference illustrating Theorem 1 (structural impossibility at K <= 2).

No state-supervised Track 3A checkpoints are included in this export.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from carry_monoid.experiments import train_single_seed  # noqa: E402
from carry_monoid.model import TrainConfig  # noqa: E402
from carry_monoid.verifier import verify_certificate  # noqa: E402


def select_representative_runs(primary_records: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen_ids: set[tuple[int, int]] = set()

    # 1. First certified seed for K in {3, 4, 5}
    for K in (3, 4, 5):
        recs = primary_records[f"K={K}"]
        for idx, rec in enumerate(recs):
            if rec["certificate_passed"]:
                sd = rec["config"]["seed"]
                selected.append(
                    {
                        "run_id": f"k{K}_seed{sd}_certified",
                        "role": "certified_primary",
                        "selection_criterion": (
                            f"First predeclared K={K} seed (index {idx}/{len(recs)}) passing the "
                            "finite homomorphism certificate at fixed last checkpoint (zero W256 selection)."
                        ),
                        "record": rec,
                    }
                )
                seen_ids.add((K, sd))
                break

    # 2. First certified redundant-reachable-state seed (|R| > 3) among K in {4, 5}
    for K in (4, 5):
        recs = primary_records[f"K={K}"]
        for idx, rec in enumerate(recs):
            sd = rec["config"]["seed"]
            if rec["certificate_passed"] and rec["reachable_count"] > 3 and (K, sd) not in seen_ids:
                selected.append(
                    {
                        "run_id": f"k{K}_seed{sd}_certified_redundant_reach",
                        "role": "certified_redundant_quotient",
                        "selection_criterion": (
                            f"First predeclared K={K} seed (index {idx}/{len(recs)}) passing full certification "
                            f"while retaining |R|={rec['reachable_count']} > 3 reachable states (quotient collapse example)."
                        ),
                        "record": rec,
                    }
                )
                seen_ids.add((K, sd))
                break

    # 3. First predeclared K=2 seed as negative-control structural impossibility artifact
    rec_k2 = primary_records["K=2"][0]
    sd_k2 = rec_k2["config"]["seed"]
    selected.append(
        {
            "run_id": f"k2_seed{sd_k2}_negative_control",
            "role": "negative_control_k2_impossibility",
            "selection_criterion": (
                "First predeclared K=2 seed (index 0/30); included strictly as a negative control "
                "illustrating Theorem 1 (structural impossibility of K <= 2 prefix-scan addition)."
            ),
            "record": rec_k2,
        }
    )
    return selected


def write_inference_example(export_dir: Path, default_run_id: str) -> None:
    code = f'''#!/usr/bin/env python3
"""Minimal standalone load, inference, and finite-certificate verification example.

Dependencies: torch>=2.4, safetensors>=0.4
Usage:
    python inference_example.py --checkpoint checkpoints/{default_run_id}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from modeling_carry_monoid import KStatePrefixScanAdder, bits_to_ints, ints_to_bits
from verifier import symbolic_kogge_stone_add, verify_certificate


def main() -> None:
    parser = argparse.ArgumentParser(description="Load safetensors checkpoint, run 256-bit addition, and verify certificate.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints" / "{default_run_id}",
        help="Path to a checkpoint directory containing model.safetensors, config.json, and certificate.json.",
    )
    args = parser.parse_args()

    cfg = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    cert = json.loads((args.checkpoint / "certificate.json").read_text(encoding="utf-8"))

    # 1. Independently verify the finite homomorphism certificate (zero-PyTorch verifier)
    ver = verify_certificate(cert, require_margins=True)
    print(f"Checkpoint: {{args.checkpoint.name}} (K={{cfg['K']}}, seed={{cfg['seed']}})")
    print(f"Certificate passed: {{ver.passed}} | status={{ver.primary_status}} | phi={{ver.to_dict()['phi']}}")

    # 2. Load safetensors weights into KStatePrefixScanAdder
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KStatePrefixScanAdder(
        K=cfg["K"],
        d_model=cfg["d_model"],
        compose_mode=cfg["compose_mode"],
    ).to(device)
    state_dict = load_file(str(args.checkpoint / "model.safetensors"), device=str(device))
    model.load_state_dict(state_dict)
    model.eval()

    # 3. Run 256-bit zero-shot addition (including full-width carry ripple!)
    mask256 = (1 << 256) - 1
    test_pairs = [
        (mask256, 1),  # 256-bit full carry ripple
        (mask256, mask256),  # all-ones generate
        ((1 << 255) - 1, (1 << 255) + 12345678901234567890),
        (0xDEADBEEFCAFEBABE0123456789ABCDEF, 0x11112222333344445555666677778888),
    ]
    aa = [p[0] for p in test_pairs]
    bb = [p[1] for p in test_pairs]
    with torch.no_grad():
        logits, _ = model(ints_to_bits(aa, 257, device), ints_to_bits(bb, 257, device))
    preds = bits_to_ints((logits > 0).long())

    exact = 0
    for a, b, pred in zip(aa, bb, preds):
        sym = symbolic_kogge_stone_add(cert, a, b, 256)
        ok = (pred == a + b) and (sym == a + b)
        exact += int(ok)
    print(f"256-bit smoke tests exact (neural & symbolic == a+b): {{exact}}/{{len(test_pairs)}}")
    if ver.passed:
        assert exact == len(test_pairs), "Certified model failed a 256-bit test!"


if __name__ == "__main__":
    main()
'''
    (export_dir / "inference_example.py").write_text(code, encoding="utf-8")


def write_model_card(export_dir: Path, manifest: dict[str, Any], stats: dict[str, Any]) -> None:
    prim = stats["primary_summary"]
    rows = []
    for item in manifest["checkpoints"]:
        rec = item["summary"]
        rows.append(
            f"| `{item['run_id']}` | {rec['K']} | {rec['seed']} | `{item['role']}` | "
            f"{'Pass' if rec['certificate_passed'] else 'Fail (`' + rec['primary_status'] + '`)'} | "
            f"{rec['reachable_count']} | {rec['W256_random_exact']} | {rec['W256_stress_neural']} | "
            f"`{rec['certificate_sha256'][:12]}...` |"
        )
    table_md = "\n".join(rows)

    default_id = manifest["checkpoints"][0]["run_id"]
    card = f"""---
license: other
library_name: pytorch
tags:
  - algorithmic-reasoning
  - finite-state-automata
  - parallel-prefix-scan
  - carry-monoid
  - formal-verification
  - binary-addition
---

# Carry Monoid Recovery: Sum-Bit-Supervised K-State Prefix-Scan Adder Checkpoints

This model repository hosts the selected neural checkpoints (`safetensors`), exact configurations, extracted finite carry-transfer tables, and standalone zero-PyTorch verification code for the paper:

> **Sum-Bit Supervised Recovery and Finite Homomorphism Certification of the Carry-Transfer Monoid in Parallel-Prefix Neural Adders**

## Scope & Supervision Regime (Important Distinction)

- **Included here:** Newly trained **sum-bit-only supervised** `K`-state Kogge-Stone prefix-scan adder checkpoints (`KStatePrefixScanAdder`) trained from random initialization on short integers (`W <= 12` bits) using only end-to-end binary cross-entropy on the `W + 1` final output sum bits (zero intermediate carry/state labels, zero compose-cell teacher loss), with deterministic temperature-annealed softmax (`tau: 1.2 -> 0.12`) and a 30% synthetic carry-stress training mixture.
- **NOT included here:** No separately state-supervised reference checkpoints (such as preliminary Track 3A's `PrefixScanCell.pt` or `MontgomeryCSACell.pt`, which were trained with explicit intermediate Boolean/3-state teacher labels) are uploaded to this repository.

## Representative Runs & Selection Criteria

All checkpoints were drawn from the predeclared independent-seed primary study (`N = 30` independent seeds per `K in {{2, 3, 4, 5}}`, fixed last checkpoint at 1,600 steps, **zero `W = 256` test-set selection**):

- **Certified primary runs (`K = 3, 4, 5`):** For each `K in {{3, 4, 5}}`, we selected the **first predeclared seed** (in deterministic seed order) passing the finite homomorphism certificate (Theorem 2).
- **Redundant-state quotient collapse (`|R| > 3`):** Where a certified `K in {{4, 5}}` seed retained more than 3 reachable states while collapsing to the 3-state carry-transfer monoid `M_carry = ({{K, P, G}}, o)`, we also included the first such seed.
- **Negative control (`K = 2`):** The first predeclared `K = 2` seed is included strictly as a structural-impossibility demonstration (Theorem 1: no `K <= 2` prefix-scan adder can compute exact addition even at `W = 2`).

| Run ID | K | Seed | Role | Finite Cert | Reachable States | W=256 Random | W=256 Stress | Cert SHA-256 |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | :--- |
{table_md}

### Full Predeclared Primary Study Context (`N = 30` Seeds per `K`)

- **`K = 2`:** {prim['K=2']['certified_count']}/30 certified (exact CP 95% CI {prim['K=2']['clopper_pearson_95_ci']}), structurally impossible.
- **`K = 3`:** {prim['K=3']['certified_count']}/30 certified (exact CP 95% CI {prim['K=3']['clopper_pearson_95_ci']}).
- **`K = 4`:** {prim['K=4']['certified_count']}/30 certified (exact CP 95% CI {prim['K=4']['clopper_pearson_95_ci']}).
- **`K = 5`:** {prim['K=5']['certified_count']}/30 certified (exact CP 95% CI {prim['K=5']['clopper_pearson_95_ci']}).

Every certified checkpoint in the study achieved **0 errors** across exhaustive `W in {{1, 2, 3}}`, random `W in {{12, 32, 256, 1024}}`, and targeted carry-stress at `W in {{256, 1024}}`.

## Repository Contents

- `checkpoints/<run_id>/model.safetensors`: Float32 weights in `safetensors` format.
- `checkpoints/<run_id>/config.json`: Exact architecture, seed, and training configuration.
- `checkpoints/<run_id>/certificate.json`: Extracted finite encoder/compose/decoder/boundary tables, logit margins, derived homomorphism `phi`, and SHA-256 fingerprints.
- `modeling_carry_monoid.py`: Standalone PyTorch model definition (`KStatePrefixScanAdder`).
- `verifier.py`: Standalone zero-PyTorch finite homomorphism verifier and symbolic lookup-table adder.
- `inference_example.py`: Minimal runnable load, 256-bit inference, and certificate verification script.
- `manifest.json`: Full provenance, selection criteria, and checksum manifest.
- `requirements.txt`: Minimal runtime dependencies (`torch>=2.4`, `safetensors>=0.4`).

## Minimal Load, Inference & Verification Example

```bash
pip install -r requirements.txt
python inference_example.py --checkpoint checkpoints/{default_id}
```

Or run the zero-PyTorch verifier directly on any extracted certificate:

```bash
python verifier.py checkpoints/{default_id}/certificate.json --require-margins
```

## Provenance & Limitations

- Derived from standalone re-implementation and predeclared multi-seed auditing of preliminary Track 3B experiments (`track3_finite_cert_and_minimal_state.py`).
- Width-universal exactness is proved formally for the extracted discrete lookup tables (`certificate.json`); floating-point neural runtime execution across hardware kernels and precisions is corroborated empirically (CPU/CUDA x FP32/BF16).
"""
    (export_dir / "README.md").write_text(card, encoding="utf-8")


def main() -> int:
    results_dir = ROOT / "data" / "results"
    export_dir = ROOT / "hf_export"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = export_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    primary_records = json.loads((results_dir / "primary_seeds.json").read_text(encoding="utf-8"))
    stats = json.loads((results_dir / "summary_stats.json").read_text(encoding="utf-8"))
    selected = select_representative_runs(primary_records)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_entries: list[dict[str, Any]] = []

    for item in selected:
        run_id = item["run_id"]
        rec_ref = item["record"]
        cfg = TrainConfig(**rec_ref["config"])
        rec_new, cert, model = train_single_seed(cfg, device, include_w1024=False, return_model=True)
        assert model is not None

        # Verify exact reproducibility against the archived predeclared run!
        assert rec_new["certificate_passed"] == rec_ref["certificate_passed"], f"Cert status mismatch for {run_id}"
        assert rec_new["encoder_table"] == rec_ref["encoder_table"], f"Encoder table mismatch for {run_id}"
        assert rec_new["compose_table"] == rec_ref["compose_table"], f"Compose table mismatch for {run_id}"
        assert rec_new["decoder_table"] == rec_ref["decoder_table"], f"Decoder table mismatch for {run_id}"
        assert rec_new["init_state"] == rec_ref["init_state"], f"Init state mismatch for {run_id}"

        run_dir = ckpt_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save weights strictly as safetensors (CPU float32 contiguous)
        tensors = {k: v.detach().cpu().contiguous().float() for k, v in model.state_dict().items()}
        save_file(tensors, str(run_dir / "model.safetensors"))

        config_payload = dict(rec_ref["config"])
        config_payload["param_count"] = rec_ref["param_count"]
        config_payload["supervision_regime"] = "end_to_end_sum_bit_only_with_30pct_carry_stress"
        config_payload["state_labels_used"] = False
        config_payload["selection_criterion"] = item["selection_criterion"]
        config_payload["role"] = item["role"]
        (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

        # Save extracted certificate JSON (with full tables, margins, derived phi, SHA-256)
        (run_dir / "certificate.json").write_text(json.dumps(cert, indent=2), encoding="utf-8")

        ver = verify_certificate(cert, require_margins=True)
        assert ver.passed == rec_ref["certificate_passed"]

        manifest_entries.append(
            {
                "run_id": run_id,
                "role": item["role"],
                "selection_criterion": item["selection_criterion"],
                "files": [
                    f"checkpoints/{run_id}/model.safetensors",
                    f"checkpoints/{run_id}/config.json",
                    f"checkpoints/{run_id}/certificate.json",
                ],
                "summary": {
                    "K": cfg.K,
                    "seed": cfg.seed,
                    "param_count": rec_ref["param_count"],
                    "certificate_passed": rec_ref["certificate_passed"],
                    "primary_status": rec_ref["primary_status"],
                    "reachable_count": rec_ref["reachable_count"],
                    "raw_assoc": rec_ref["raw_assoc"],
                    "W12_random_exact": rec_ref["eval"]["W12_random_exact"],
                    "W256_random_exact": rec_ref["eval"]["W256_random_exact"],
                    "W256_stress_neural": rec_ref["eval"]["W256_stress_neural"],
                    "W1024_random_exact": rec_ref["eval"].get("W1024_random_exact"),
                    "W1024_stress_neural": rec_ref["eval"].get("W1024_stress_neural"),
                    "global_relevant_min_margin": cert["margins"]["global_relevant_min_margin"],
                    "model_state_sha256": cert["model_state_sha256"],
                    "certificate_sha256": cert["certificate_sha256"],
                },
            }
        )
        print(
            f"  Packaged {run_id}: cert={rec_ref['certificate_passed']}, "
            f"|R|={rec_ref['reachable_count']}, margin={cert['margins']['global_relevant_min_margin']:.3f}"
        )

    # Copy standalone model & verifier files (no relative package imports required!)
    model_src = (ROOT / "src" / "carry_monoid" / "model.py").read_text(encoding="utf-8")
    (export_dir / "modeling_carry_monoid.py").write_text(model_src, encoding="utf-8")
    verifier_src = (ROOT / "src" / "carry_monoid" / "verifier.py").read_text(encoding="utf-8")
    (export_dir / "verifier.py").write_text(verifier_src, encoding="utf-8")

    (export_dir / "requirements.txt").write_text("torch>=2.4\nsafetensors>=0.4\n", encoding="utf-8")

    manifest = {
        "repository": "FloorIsAwake/carry-monoid-recovery",
        "supervision_regime": "end_to_end_sum_bit_only_with_30pct_carry_stress",
        "state_supervised_track3a_included": False,
        "environment": stats["environment"],
        "checkpoints": manifest_entries,
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    write_inference_example(export_dir, default_run_id=manifest_entries[0]["run_id"])
    write_model_card(export_dir, manifest, stats)
    print(f"Packaged {len(manifest_entries)} checkpoints cleanly into {export_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
