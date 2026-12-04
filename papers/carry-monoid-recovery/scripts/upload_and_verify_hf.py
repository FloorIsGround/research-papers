#!/usr/bin/env python3
"""Verify HF repo privacy, upload packaged model artifacts, fetch pinned revision, and smoke-test."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "FloorIsAwake/carry-monoid-recovery"


def main() -> int:
    export_dir = ROOT / "hf_export"
    if not (export_dir / "manifest.json").exists():
        print("Error: hf_export/manifest.json missing. Run package_hf_models.py first.", file=sys.stderr)
        return 1

    api = HfApi()
    # 1. Verify Hub private == True IMMEDIATELY before upload!
    info = api.repo_info(repo_id=REPO_ID, repo_type="model")
    if info.private is not True:
        print(f"ABORTING UPLOAD: {REPO_ID} has private={info.private!r} (must be True)!", file=sys.stderr)
        return 2
    pre_check_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"Verified private=True on {REPO_ID} at {pre_check_ts} (pre-upload sha={info.sha})")

    # 2. Upload strictly the packaged model export folder (excluding and deleting any __pycache__/*.pyc)
    commit_info = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(export_dir),
        commit_message="Update model card (model-focused metadata, plain Markdown formatting)",
        ignore_patterns=["__pycache__/*", "**/__pycache__/*", "*.pyc"],
        delete_patterns=["__pycache__/*", "**/__pycache__/*", "*.pyc", "checkpoints/*", "*.py", "*.json", "requirements.txt"],
    )
    rev_sha = commit_info.oid
    commit_url = commit_info.commit_url
    repo_url = f"https://huggingface.co/{REPO_ID}"
    print(f"Uploaded to {repo_url} at pinned revision {rev_sha}")

    # Verify zero __pycache__ or .pyc files remain in the remote repository
    remote_files = api.list_repo_files(repo_id=REPO_ID, repo_type="model", revision=rev_sha)
    bad_files = [f for f in remote_files if "__pycache__" in f or f.endswith(".pyc")]
    assert not bad_files, f"Unexpected cache files still on Hub: {bad_files}"
    print(f"Verified {len(remote_files)} clean files on Hub (zero __pycache__/*.pyc).")

    # 3. Fetch pinned revision into a fresh temporary directory and smoke-test EVERY certified model!
    smoke_results = []
    with tempfile.TemporaryDirectory(prefix="hf_carry_monoid_smoke_") as tmpdir:
        local_snap = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                revision=rev_sha,
                local_dir=tmpdir,
            )
        )
        manifest = json.loads((local_snap / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["checkpoints"]:
            run_id = entry["run_id"]
            ckpt_path = local_snap / "checkpoints" / run_id
            proc = subprocess.run(
                [sys.executable, str(local_snap / "inference_example.py"), "--checkpoint", str(ckpt_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            smoke_results.append(
                {
                    "run_id": run_id,
                    "role": entry["role"],
                    "returncode": proc.returncode,
                    "stdout": proc.stdout.strip(),
                }
            )
            print(f"  [SMOKE OK] {run_id}:\n    " + proc.stdout.strip().replace("\n", "\n    "))

    # Confirm still private after upload
    info_post = api.repo_info(repo_id=REPO_ID, repo_type="model")
    assert info_post.private is True

    out = {
        "repo_id": REPO_ID,
        "repo_url": repo_url,
        "verified_private_pre_upload": True,
        "verified_private_post_upload": bool(info_post.private),
        "pre_upload_check_utc": pre_check_ts,
        "pinned_revision_sha": rev_sha,
        "commit_url": commit_url,
        "uploaded_checkpoints": [e["run_id"] for e in manifest["checkpoints"]],
        "smoke_tests": smoke_results,
    }
    out_path = ROOT / "data" / "results" / "hf_upload_verification.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Hugging Face upload verification record to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
