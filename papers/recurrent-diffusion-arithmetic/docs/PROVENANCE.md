# Source Provenance & Integrity Ledger

This standalone repository derives its baseline Stage 1-2 code, prime splits, and frozen checkpoints read-only from the baseline research snapshot:

- **Baseline Git `HEAD` Commit:** `54ae69f6597e47c746beab677618de7b84293531`
- **Exact Checksum Manifest:** [data/provenance_manifest.json](../data/provenance_manifest.json) (20 SHA-256 entries covering source code, unit tests, Stage 1-2 JSON outputs, and frozen `.pt` checkpoints).

## Scope Boundary

- **Included in This Paper:** Stages 1-2 of the baseline study: forward modular arithmetic (`add_mod`, `sub_mod`, `dbl_add_mod`), adversarial long-carry/borrow stress tests, monolithic direct `mul_mod` boundary probe, composed inversion-free Jacobian elliptic-curve arithmetic (`dbl-2009-l`, `add-2007-bl`, 4-bit `[k]G`), architectural/objective ablations (`ShortConv`, `ClampedStepEmb`, `NonLooped`, `HybridFix`, `FixedLogScale`), and new local reproductions, forensic diagnostics, `(K, S, R)` separation, and 3-seed matched direct sum-bit controls.
- **Explicitly Excluded (Owned Elsewhere):**
  - Prefix-scan monoid state discovery (`Track 3B`) and width-universal inductive certificates (`PrefixScanCell.pt`, `MontgomeryCSACell.pt`) are covered in a separate companion paper.
  - Elliptic-curve discrete logarithm (ECDLP) probes, Semaev summation polynomials, Xedni calculus, CUDA batch-affine/Kangaroo kernels, and fault/twist cryptanalysis are outside the scope of this manuscript.

## Preserved Stage 1-2 Raw JSON Artifacts

The four original Stage 1-2 JSON artifacts are preserved verbatim in `data/original_stage12/`:

| File | Bytes | SHA-256 |
|---|---:|---|
| `data/original_stage12/stage1_2_results.json` | 66,025 | `ed3ae6cc919439e39ecc037cefe6cb8d35a74d59d90cfdcc47db97c7b0f8b943` |
| `data/original_stage12/stage2_extreme_stress.json` | 10,198 | `ef900a237c8615eec88d2c74d7b8eb315520820b5b44176e3ca2e5d80307a514` |
| `data/original_stage12/stage2_hybrid_fix.json` | 5,059 | `0a91c7c5f5d662fe0b700e4cdcb9b8db47aa93ae0c50cd360447e63fc78ccb36` |
| `data/original_stage12/stage2_logscale_results.json` | 56,450 | `266e593f1b76ede1c38eef2a9788e9807f086e05b82ddc89798d29a10fda8e87` |

## Frozen Stage 1-2 Checkpoints Verified Read-Only

| Checkpoint | Params | Bytes | SHA-256 |
|---|---:|---:|---|
| `Full_LoopedCarry.pt` | 3,649,664 | 14,622,149 | `32ca792d66f055f37627a2b9ca4b7446b1d2f06a18106ebace820d736f38fd28` |
| `Ablation_ClampedStepEmb.pt` | 3,650,688 | 14,622,605 | `0fcfcea6661da421bd90f72a91af389f354f461b5402c39a78b6602d15c8` (see manifest for full 64-hex) |
| `Ablation_NoShortConv.pt` | 3,841,856 | 15,391,205 | `8d952d8e173a374bf48055d17525f9b63aa8320e2e22e83283acc37cd48ef12d` |
| `Ablation_NonLooped.pt` | 7,982,912 | 31,974,709 | `0730879e8da1bf9d4301022057c2dbc8932ffb8cfcef58b1bbf1068caad1f7ed` |
| `HybridFix_CoreShortConv.pt` | 3,778,816 | 15,135,181 | `51f5ede24dbfe8910ef5ba1992bc65ae1613f85d3fce00ce100888cb63693b74` |
| `NoShortConv_FixedLogScale.pt` | 3,841,856 | 15,393,085 | `b69334c008e314e0be3d9818ee93cd6bd6dbb60956774287f6e31a5d7074e58c` |
| `NoShortConv_FixedLogScale_Adv10.pt` | 3,841,856 | 15,393,421 | `6f4c7151478b6c3d5b57835fcb4aa88d4d9c7eea57d94a0da8e85ead8cc30d17` |

*(Full 64-character SHA-256 digests are stored verbatim in `data/provenance_manifest.json` and programmatically asserted before loading in `scripts/reproduce_and_diagnose_frozen.py`.)*
