"""Package selected paper checkpoints as safetensors, verify private=True on
FloorIsAwake/recurrent-diffusion-arithmetic, upload ONLY the selected model artifacts,
and smoke-test downloading and running inference from the pinned Hub revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rda.model import LoopedCarryConfig, LoopedCarryDiffusion, audit_zero_leakage, parameter_digest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = Path(os.environ.get("RDA_SOURCE_ROOT", "."))
HF_REPO_ID = "FloorIsAwake/recurrent-diffusion-arithmetic"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_checkpoint_to_safetensors(
    pt_path: Path,
    out_dir: Path,
    *,
    model_id: str,
    architecture: str,
    objective: str,
    seed: int,
    source_note: str,
    metrics_summary: dict,
) -> dict:
    """Convert a .pt checkpoint to safetensors + config.json and verify exact tensor parity."""
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    cfg_dict = dict(ckpt["cfg"])
    state_dict = {k: v.detach().cpu().contiguous() for k, v in ckpt["state_dict"].items()}

    # Validate strict loading before exporting
    cfg = LoopedCarryConfig(**cfg_dict)
    m_orig = LoopedCarryDiffusion(cfg).eval()
    m_orig.load_state_dict(state_dict, strict=True)
    orig_digest = parameter_digest(m_orig)

    model_dir = out_dir / "models" / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    st_path = model_dir / "model.safetensors"
    save_file(state_dict, str(st_path))

    # Reload from safetensors and assert bit-identical weights and zero leakage
    loaded_sd = load_file(str(st_path))
    m_reloaded = LoopedCarryDiffusion(cfg).eval()
    m_reloaded.load_state_dict(loaded_sd, strict=True)
    assert parameter_digest(m_reloaded) == orig_digest
    assert audit_zero_leakage(m_reloaded, torch.device("cpu")) == 0.0

    config_payload = {
        "model_id": model_id,
        "architecture": architecture,
        "objective": objective,
        "seed": seed,
        "num_parameters": m_orig.num_parameters(),
        "weights_file": "model.safetensors",
        "weights_format": "safetensors",
        "safetensors_sha256": sha256_file(st_path),
        "parameter_digest_sha256": orig_digest,
        "source_pt_sha256": sha256_file(pt_path),
        "source_note": source_note,
        "looped_carry_config": cfg_dict,
        "metrics_summary": metrics_summary,
    }
    (model_dir / "config.json").write_text(json.dumps(config_payload, indent=2) + "\n")
    return config_payload


def write_example_inference(stage_dir: Path) -> None:
    shutil.copy2(REPO_ROOT / "src" / "rda" / "model.py", stage_dir / "model.py")
    (stage_dir / "requirements.txt").write_text(
        "torch>=2.4\nsafetensors>=0.4\nhuggingface_hub>=0.25\n"
    )
    example_code = '''"""Minimal standalone load and inference example for FloorIsAwake/recurrent-diffusion-arithmetic.

Usage:
  pip install -r requirements.txt
  python example_inference.py --model-id stage12_full_looped_carry --revision <PINNED_SHA>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from model import LoopedCarryConfig, LoopedCarryDiffusion

REPO_ID = "FloorIsAwake/recurrent-diffusion-arithmetic"
SECP256K1_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F


def ints_to_bits(values: list[int], width: int) -> torch.Tensor:
    out = torch.zeros((len(values), width), dtype=torch.float32)
    for row, val in enumerate(values):
        for bit in range(width):
            if (val >> bit) & 1:
                out[row, bit] = 1.0
    return out


def bits_to_int(bits: torch.Tensor) -> int:
    val = 0
    for i, b in enumerate(bits.tolist()):
        if int(b):
            val |= 1 << i
    return val


def load_model(model_id: str, revision: str | None = None, local_dir: Path | None = None):
    if local_dir is not None:
        cfg_path = local_dir / "models" / model_id / "config.json"
        st_path = local_dir / "models" / model_id / "model.safetensors"
    else:
        cfg_path = Path(hf_hub_download(REPO_ID, f"models/{model_id}/config.json", revision=revision))
        st_path = Path(hf_hub_download(REPO_ID, f"models/{model_id}/model.safetensors", revision=revision))
    meta = json.loads(cfg_path.read_text())
    cfg = LoopedCarryConfig(**meta["looped_carry_config"])
    model = LoopedCarryDiffusion(cfg).eval()
    model.load_state_dict(load_file(str(st_path)), strict=True)
    return model, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="stage12_full_looped_carry")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--local-dir", type=Path, default=None)
    parser.add_argument("--num-loops", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(args.model_id, revision=args.revision, local_dir=args.local_dir)
    model = model.to(device)
    print(f"Loaded {args.model_id} ({meta['num_parameters']:,} params, objective={meta['objective']}) on {device}")

    # Test exact modular arithmetic on unseen 32-bit prime and 256-bit secp256k1 prime
    cases = [
        ("32-bit add_mod", 32, 0, 2202411193, 1234567890, 1987654321),
        ("32-bit sub_mod", 32, 1, 2202411193, 1234567890, 1987654321),
        ("32-bit dbl_add_mod", 32, 2, 2202411193, 1234567890, 1987654321),
        ("256-bit secp256k1 add_mod", 256, 0, SECP256K1_P, (1 << 200) + 12345, (1 << 199) + 67890),
    ]
    for label, W, op_id, p, a, b in cases:
        p_bits = ints_to_bits([p], W)
        a_bits = ints_to_bits([a], W)
        b_bits = ints_to_bits([b], W)
        is_lsb = torch.zeros((1, W)); is_lsb[:, 0] = 1.0
        is_msb = torch.zeros((1, W)); is_msb[:, W - 1] = 1.0
        cond = torch.stack([p_bits, a_bits, b_bits, is_lsb, is_msb], dim=-1).to(device)
        ops = torch.tensor([op_id], dtype=torch.long, device=device)
        k = args.num_loops if model.cfg.use_loop_sharing else model.cfg.default_loops
        with torch.no_grad():
            preds, _ = model.denoise_predict(cond, ops, num_loops=k, refine_steps=0)
        pred_int = bits_to_int(preds[0].cpu())
        ref = (a + b) % p if op_id == 0 else ((a - b) % p if op_id == 1 else (2 * a + b) % p)
        print(f"  {label:26s}: exact={pred_int == ref} (pred={pred_int}, ref={ref})")


if __name__ == "__main__":
    main()
'''
    (stage_dir / "example_inference.py").write_text(example_code)


def write_model_card(stage_dir: Path, entries: list[dict], provenance: dict) -> None:
    rows = []
    for e in entries:
        m = e["metrics_summary"]
        rows.append(
            f"| `{e['model_id']}` | `{e['architecture']}` | `{e['objective']}` | {e['seed']} | "
            f"{e['num_parameters']:,} | {m.get('w32_exact', 'N/A')} | {m.get('w256_secp_exact', 'N/A')} | "
            f"{m.get('adv_w64L48_K24', 'N/A')} | `{e['safetensors_sha256'][:12]}...` |"
        )
    table = "\n".join(rows)
    card = f"""---
library_name: pytorch
tags:
  - modular-arithmetic
  - looped-transformer
  - discrete-diffusion
  - length-generalization
  - safetensors
---

# Recurrent Diffusion Arithmetic: Model Checkpoints

This repository hosts the verified PyTorch (`safetensors`) checkpoints associated with the paper *Recurrent Depth Versus Discrete Diffusion for Exact Modular Arithmetic, Long Carries, and Composed Elliptic-Curve Operations*, covering width-extrapolating modular arithmetic (`add_mod`, `sub_mod`, `dbl_add_mod`), adversarial carry chains, and supplied forward Jacobian elliptic-curve composition.

> **Scope & Privacy Notice:** Only the selected forward modular-arithmetic checkpoints, configurations, provenance manifest, and minimal inference code are stored here. The paper manuscript, PDF, and public release remain separate and local pending publication decisions.

## Included Checkpoints

All models were trained strictly on prime-disjoint moduli of bit-width `W in {{8, 10, 12, 14, 16}}` (`5,500` steps, `batch_size=256`, AdamW `lr=8e-4`, CUDA BF16) and selected strictly on validation primes (`val12`/`val16`).

| Model ID | Architecture | Training Objective | Seed | Params | Zero-Shot `w=32` | Zero-Shot `256b secp256k1` | Adv `w64_L48` (`K=24`) | `safetensors` SHA-256 |
|---|---|---|---:|---:|---:|---:|---:|---|
{table}

### Architecture & Objective Reference

- **`Full_LoopedCarry`** (`3,649,664` params): `LoopedCarryDiffusion` with Gated `ShortConv` (`k=5`) prelude + weight-tied recurrent core (`GatedShortConvBlock` + `ALiBiAttentionBlock` with directional LSB/MSB/global slopes), loop anchor residual, `loop_noise_std=0.02`, no `step_emb`.
- **`Ablation_ClampedStepEmb`** (`3,650,688` params): Same as `Full_LoopedCarry` with learnable 4-row clamped `step_emb` (`min(step, 3)`).
- **`Ablation_NoShortConv`** (`3,841,856` params): Pure directional-ALiBi attention throughout prelude and weight-tied recurrent core (`use_short_conv=False`).
- **`Ablation_NonLooped`** (`7,982,912` params): Unshared 4-core fixed-depth comparator (`use_loop_sharing=False`, `K=4`).
- **Objectives:**
  - `diffusion_t2t`: Masked discrete diffusion (`25%` explicit all-mask + `75%` `t ~ U(0.05, 1.0)`) combined with T2T visible-token self-correction (`self_correct_prob=0.25`) and loop deep supervision (`0.3` intermediate + `0.7` final).
  - `direct_sum`: Strictly matched direct all-mask sum-bit cross-entropy control (always all-`MASK` input, supervising all `W` bits, bit-identical initial parameter digest and training batch stream per `(architecture, seed)`).
  - `mask_only`: Strictly matched masked diffusion without visible-token corruption (`self_correct_prob=0.0`).

## Minimal Load & Inference Example

```bash
pip install -r requirements.txt
python example_inference.py --model-id stage12_full_looped_carry --num-loops 6
```

Pin a specific commit revision with `--revision <COMMIT_SHA>` for exact reproducibility.

## Provenance

- Original frozen Stage 1-2 checkpoints originate from baseline commit `{provenance['source_git_head']}`.
- Full SHA-256 checksums for every `.safetensors` artifact, parameter tensor digest, and source `.pt` checkpoint are recorded in `models_manifest.json` and each `models/<model_id>/config.json`.
"""
    (stage_dir / "README.md").write_text(card)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--stage-dir", type=Path, default=REPO_ROOT / "runs" / "hf_staging")
    parser.add_argument("--upload", action="store_true", help="Verify private=True and upload to HF Hub")
    parser.add_argument("--receipt", type=Path, default=REPO_ROOT / "data" / "results" / "hf_upload_receipt.json")
    args = parser.parse_args()

    provenance = json.loads((REPO_ROOT / "data" / "provenance_manifest.json").read_text())
    frozen_diag = json.loads((REPO_ROOT / "data" / "results" / "frozen_repro_and_diagnostics.json").read_text())
    matched_res = json.loads((REPO_ROOT / "data" / "results" / "matched_control_results.json").read_text())

    if args.stage_dir.exists():
        shutil.rmtree(args.stage_dir)
    args.stage_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []

    # 1. Core frozen Stage 1–2 checkpoints (4 original arms)
    frozen_specs = [
        ("stage12_full_looped_carry", "Full_LoopedCarry", "Full_LoopedCarry.pt"),
        ("stage12_clamped_step_emb", "Ablation_ClampedStepEmb", "Ablation_ClampedStepEmb.pt"),
        ("stage12_no_short_conv", "Ablation_NoShortConv", "Ablation_NoShortConv.pt"),
        ("stage12_non_looped", "Ablation_NonLooped", "Ablation_NonLooped.pt"),
    ]
    for model_id, arm, fname in frozen_specs:
        pt_path = args.source_root / "runs" / "stage1_2" / fname
        k_key = "K=6" if arm != "Ablation_NonLooped" else "K=4"
        r32 = frozen_diag["repro_fresh_random"][arm]["32"][k_key]["exact_acc"]
        r256 = frozen_diag["repro_fresh_random"][arm]["256_secp256k1"][k_key]["exact_acc"]
        adv64 = frozen_diag["adversarial_forensics"][arm]["w64_L48_add"]["overall"]["rate"]
        entry = export_checkpoint_to_safetensors(
            pt_path,
            args.stage_dir,
            model_id=model_id,
            architecture=arm,
            objective="diffusion_t2t",
            seed=2026,
            source_note=f"Frozen Stage 1-2 checkpoint ({fname}) from archived baseline commit {provenance['source_git_head']}",
            metrics_summary={
                "w32_exact": f"{r32*100:.1f}% ({k_key})",
                "w256_secp_exact": f"{r256*100:.1f}% ({k_key})",
                "adv_w64L48_K24": f"{adv64*100:.1f}%",
            },
        )
        entries.append(entry)
        print(f"Exported {model_id} -> safetensors ({entry['safetensors_sha256'][:12]}...)", flush=True)

    # 2. Matched control checkpoints (all 3 seeds for diffusion_t2t & direct_sum, plus seed 2026 mask_only)
    for run_key, rdata in sorted(matched_res["runs"].items()):
        ti = rdata["train_info"]
        ev = rdata["eval"]
        pt_path = REPO_ROOT / rdata["checkpoint_path"]
        arch = ti["arch"]
        obj = ti["objective"]
        seed = ti["seed"]
        short_arch = "full_looped_carry" if arch == "Full_LoopedCarry" else "no_short_conv"
        model_id = f"matched_{short_arch}_{obj}_seed{seed}"
        r32 = ev["random_widths"]["32"]["K=6"]["exact_acc"]
        r256 = ev["random_widths"]["256_secp256k1"]["K=6"]["exact_acc"]
        adv64 = ev["adversarial_carries"]["w64_L48"]["K=24"]["exact_acc"]
        entry = export_checkpoint_to_safetensors(
            pt_path,
            args.stage_dir,
            model_id=model_id,
            architecture=arch,
            objective=obj,
            seed=seed,
            source_note=f"Matched control run ({run_key}) trained locally with bit-identical init & batch stream",
            metrics_summary={
                "w32_exact": f"{r32*100:.1f}% (K=6)",
                "w256_secp_exact": f"{r256*100:.1f}% (K=6)",
                "adv_w64L48_K24": f"{adv64*100:.1f}%",
                "initial_param_sha256": ti["initial_param_sha256"],
                "batch_stream_sha256": ti["batch_stream_sha256"],
            },
        )
        entries.append(entry)
        print(f"Exported {model_id} -> safetensors ({entry['safetensors_sha256'][:12]}...)", flush=True)

    write_example_inference(args.stage_dir)
    write_model_card(args.stage_dir, entries, provenance)
    manifest_payload = {
        "repo_id": HF_REPO_ID,
        "num_models": len(entries),
        "source_provenance": {
            "source_git_head": provenance["source_git_head"],
            "access_mode": provenance["access_mode"],
        },
        "models": entries,
    }
    (args.stage_dir / "models_manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n")
    print(f"Staged {len(entries)} safetensors models + README.md + example_inference.py in {args.stage_dir}", flush=True)

    if not args.upload:
        print("Dry-run staging complete (pass --upload to verify private=True and push to HF Hub).")
        return

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info_before = api.model_info(HF_REPO_ID)
    assert info_before.private is True, f"ABORTING: HF repo {HF_REPO_ID} is NOT private (private={info_before.private})!"
    print(f"Verified HF repo {HF_REPO_ID} has private={info_before.private} immediately before upload.", flush=True)

    commit_info = api.upload_folder(
        repo_id=HF_REPO_ID,
        repo_type="model",
        folder_path=str(args.stage_dir),
        commit_message="Upload verified Stage 1-2 denoising and matched direct sum-bit control safetensors checkpoints",
    )
    pinned_rev = commit_info.oid
    info_after = api.model_info(HF_REPO_ID, revision=pinned_rev)
    assert info_after.private is True, f"Post-upload privacy check failed: private={info_after.private}"
    print(f"Uploaded cleanly. Pinned revision: {pinned_rev} (private={info_after.private})", flush=True)

    # Smoke-test fetching pinned revision into a fresh temporary cache and running inference
    with tempfile.TemporaryDirectory() as tmpdir:
        smoke_results = {}
        for smoke_id in (
            "stage12_full_looped_carry",
            "matched_full_looped_carry_direct_sum_seed2026",
            "matched_no_short_conv_direct_sum_seed2026",
        ):
            cfg_p = Path(hf_hub_download(HF_REPO_ID, f"models/{smoke_id}/config.json", revision=pinned_rev, cache_dir=tmpdir))
            st_p = Path(hf_hub_download(HF_REPO_ID, f"models/{smoke_id}/model.safetensors", revision=pinned_rev, cache_dir=tmpdir))
            meta = json.loads(cfg_p.read_text())
            assert sha256_file(st_p) == meta["safetensors_sha256"], "Downloaded safetensors SHA-256 mismatch!"
            cfg = LoopedCarryConfig(**meta["looped_carry_config"])
            m = LoopedCarryDiffusion(cfg).eval()
            m.load_state_dict(load_file(str(st_p)), strict=True)
            assert parameter_digest(m) == meta["parameter_digest_sha256"]
            assert audit_zero_leakage(m, torch.device("cpu")) == 0.0

            # Run a real 32-bit exact add_mod check on CPU
            W, p, a, b = 32, 2202411193, 1234567890, 1987654321
            p_b = torch.tensor([[(p >> i) & 1 for i in range(W)]], dtype=torch.float32)
            a_b = torch.tensor([[(a >> i) & 1 for i in range(W)]], dtype=torch.float32)
            b_b = torch.tensor([[(b >> i) & 1 for i in range(W)]], dtype=torch.float32)
            lsb = torch.zeros((1, W)); lsb[:, 0] = 1.0
            msb = torch.zeros((1, W)); msb[:, W - 1] = 1.0
            cond = torch.stack([p_b, a_b, b_b, lsb, msb], dim=-1)
            ops = torch.tensor([0], dtype=torch.long)
            with torch.no_grad():
                preds, _ = m.denoise_predict(cond, ops, num_loops=6, refine_steps=0)
            pred_int = sum(int(v) << i for i, v in enumerate(preds[0].tolist()))
            ref = (a + b) % p
            assert pred_int == ref, f"Smoke inference mismatch for {smoke_id}: {pred_int} != {ref}"
            smoke_results[smoke_id] = {
                "downloaded_sha256_verified": True,
                "param_digest_verified": True,
                "zero_leakage_verified": True,
                "w32_add_mod_exact": True,
            }
            print(f"Smoke-test PASS for {smoke_id} @ revision {pinned_rev}", flush=True)

    receipt = {
        "repo_id": HF_REPO_ID,
        "repo_url": f"https://huggingface.co/{HF_REPO_ID}",
        "private_verified_before_upload": True,
        "private_verified_after_upload": True,
        "pinned_revision": pinned_rev,
        "num_models_uploaded": len(entries),
        "model_ids": [e["model_id"] for e in entries],
        "smoke_tests": smoke_results,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved HF upload receipt to {args.receipt}", flush=True)


if __name__ == "__main__":
    main()
