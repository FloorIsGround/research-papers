"""Verify private=True on FloorIsAwake/diffusion-for-low-collision-subsets, upload ONLY
`hf_model_package/`, then fetch the pinned commit revision into a clean temporary directory
and smoke-test both safetensors checkpoints.

Saves verification metadata to `data/hf_upload_verification.json`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "hf_model_package"
REPO_ID = "FloorIsAwake/diffusion-for-low-collision-subsets"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def score_subset(xs: np.ndarray, M: int = 512) -> dict[str, float]:
    xs = np.sort(np.asarray(xs, dtype=np.int64))
    J = xs.size
    iu = np.triu_indices(J, k=0)
    sum_counts = np.bincount((xs[:, None] + xs[None, :])[iu], minlength=2 * M + 2)
    sum_4cyc = int(np.sum(sum_counts * (sum_counts - 1) // 2))
    iu_s = np.triu_indices(J, k=1)
    diff_counts = np.bincount(xs[iu_s[1]] - xs[iu_s[0]], minlength=M + 1)
    diff_4cyc = int(np.sum(diff_counts * (diff_counts - 1) // 2))
    mean_x = float(np.mean(xs))
    ov = float(np.mean(xs.astype(np.float64) ** 2)) / max(1e-9, mean_x * mean_x)
    energy = float(sum_4cyc + diff_4cyc) + 120.0 * (ov - 1.0) + 80.0 * ((mean_x - 0.5 * M) / M) ** 2
    return {
        "sum_4cyc": sum_4cyc,
        "diff_4cyc": diff_4cyc,
        "total_4cyc": sum_4cyc + diff_4cyc,
        "overshoot": round(ov, 4),
        "energy": round(energy, 2),
    }


def main() -> None:
    api = HfApi()

    # 1. Verify repository exists and private=True IMMEDIATELY before upload
    info_before = api.repo_info(repo_id=REPO_ID, repo_type="model")
    if info_before.private is not True:
        raise RuntimeError(f"ABORTING UPLOAD: {REPO_ID} has private={info_before.private!r} (expected True).")
    print(f"Verified Hub repo {REPO_ID}: private={info_before.private} (sha before: {info_before.sha})", flush=True)

    # List exact local files to upload (strict allowlist)
    allowed_files = sorted(p.name for p in PKG_DIR.iterdir() if p.is_file())
    print(f"Uploading {len(allowed_files)} model package files: {allowed_files}", flush=True)

    commit_info = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(PKG_DIR),
        ignore_patterns=["__pycache__/*", "*.pyc"],
        delete_patterns=["__pycache__/*"],
        commit_message="Upload reproducibly retrained SmallJumpDiffusion safetensors checkpoints and model card",
    )
    revision = commit_info.oid
    commit_url = commit_info.commit_url
    print(f"Uploaded successfully. Revision: {revision}", flush=True)

    # Re-verify private=True post-upload
    info_after = api.repo_info(repo_id=REPO_ID, repo_type="model", revision=revision)
    assert info_after.private is True, f"Post-upload private check failed: {info_after.private}"

    # 2. Fetch pinned revision into a fresh temporary directory and smoke-test both checkpoints
    smoke_results = {}
    with tempfile.TemporaryDirectory(prefix="hf_smoke_test_") as tmp:
        tmp_path = Path(tmp)
        dl_files = {}
        for fname in [
            "config.json",
            "model.py",
            "small_jump_diffusion_m512_j48_repro.safetensors",
            "small_jump_diffusion_m512_j48_1fft.safetensors",
        ]:
            local_fp = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="model",
                filename=fname,
                revision=revision,
                local_dir=str(tmp_path),
                force_download=True,
            )
            dl_files[fname] = Path(local_fp)

        cfg = json.loads(dl_files["config.json"].read_text())

        # Dynamically import downloaded model.py from the fresh temp directory
        spec = importlib.util.spec_from_file_location("hf_downloaded_model", dl_files["model.py"])
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        SmallJumpDiffusion = mod.SmallJumpDiffusion

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for variant_key, v_cfg in cfg["variants"].items():
            w_path = dl_files[v_cfg["filename"]]
            got_sha = sha256_file(w_path)
            assert got_sha == v_cfg["sha256"], f"SHA mismatch for {v_cfg['filename']}: {got_sha} != {v_cfg['sha256']}"

            model = SmallJumpDiffusion(M=v_cfg["M"], channels=v_cfg["channels"], fft_mode=v_cfg["fft_mode"]).to(device)
            sd = load_file(str(w_path), device=str(device))
            model.load_state_dict(sd)
            model.eval()
            n_params = sum(p.numel() for p in model.parameters())
            assert n_params == v_cfg["num_parameters"]

            gen = torch.Generator(device=device).manual_seed(20261299)
            samples = model.sample_batch(batch_size=8, J=v_cfg["J"], steps=16, temp=0.6, generator=gen)
            assert samples.shape == (8, v_cfg["J"])
            scores = []
            for row in samples:
                assert len(np.unique(row)) == v_cfg["J"]
                assert int(row[0]) >= 1 and int(row[-1]) <= v_cfg["M"]
                scores.append(score_subset(row, M=v_cfg["M"]))
            mean_e = round(float(np.mean([s["energy"] for s in scores])), 2)
            mean_4c = round(float(np.mean([s["total_4cyc"] for s in scores])), 2)
            smoke_results[variant_key] = {
                "filename": v_cfg["filename"],
                "sha256_verified": True,
                "num_parameters": n_params,
                "smoke_batch_size": 8,
                "mean_total_4cyc": mean_4c,
                "mean_energy": mean_e,
                "sample_0_score": scores[0],
            }
            print(
                f"Smoke-tested pinned revision {revision[:12]} [{variant_key}]: "
                f"sha256 OK | params={n_params:,} | mean_4cyc={mean_4c} | mean_E={mean_e}",
                flush=True,
            )

    report = {
        "repo_id": REPO_ID,
        "repo_url": f"https://huggingface.co/{REPO_ID}",
        "private_verified_before_upload": bool(info_before.private),
        "private_verified_after_upload": bool(info_after.private),
        "revision": revision,
        "commit_url": commit_url,
        "uploaded_files": allowed_files,
        "pinned_fetch_smoke_test": smoke_results,
    }
    out_path = ROOT / "data" / "hf_upload_verification.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved HF verification report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
