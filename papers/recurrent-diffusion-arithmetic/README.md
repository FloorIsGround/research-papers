# Recurrent Depth Versus Discrete Diffusion for Exact Modular Arithmetic, Long Carries, and Composed Elliptic-Curve Operations

Standalone research repository containing the compiled PDF manuscript, primary bibliography verification ledger, standalone Python package (`rda`), reproduction and forensic diagnostic scripts, three-seed matched direct sum-bit control receipts, and SHA-256 provenance ledger.

## Key Deliverables

- **Manuscript PDF (16 pages, vector PGFPlots figures):** [`paper/main.pdf`](paper/main.pdf)
- **Primary Bibliography Verification Ledger (24/24 entries verified):** [`docs/BIBLIOGRAPHY_VERIFICATION.md`](docs/BIBLIOGRAPHY_VERIFICATION.md)
- **Citation Metadata:** [`CITATION.cff`](CITATION.cff)
- **Standalone Package & Tests:** [`src/rda/`](src/rda/) (`curves.py`, `model.py`, `tasks.py`, `stats.py`) and [`tests/test_rda.py`](tests/test_rda.py)
- **Experiment & Figure Scripts:** [`scripts/reproduce_and_diagnose_frozen.py`](scripts/reproduce_and_diagnose_frozen.py), [`scripts/run_matched_control.py`](scripts/run_matched_control.py), [`scripts/generate_figures.py`](scripts/generate_figures.py), [`scripts/verify_bibliography.py`](scripts/verify_bibliography.py), [`scripts/package_hf_models.py`](scripts/package_hf_models.py)
- **Provenance & Reproduction Docs:**
  - Source Provenance & SHA-256 Manifest: [`docs/PROVENANCE.md`](docs/PROVENANCE.md), [`data/provenance_manifest.json`](data/provenance_manifest.json)
  - Tested Reproduction Guide: [`REPRODUCE.md`](REPRODUCE.md)

## Model Checkpoints (Hugging Face)

Selected forward modular-arithmetic `safetensors` checkpoints underlying this paper (18 models: the 4 frozen Stage 1-2 denoising checkpoints plus all 14 matched `diffusion_t2t`, `direct_sum`, and `mask_only` control checkpoints, with `config.json`, `models_manifest.json`, `model.py`, `requirements.txt`, `example_inference.py`, and Model Card `README.md`) are hosted at:

- **Repository:** https://huggingface.co/FloorIsAwake/recurrent-diffusion-arithmetic
- **Verified Snapshot (Commit SHA):** `f2c371f611a0eaa7bb7003ce8cae525609eb9817` (latest card revision `172dabcef10c0ce494eab65df8bca2631a06059c`)
- **Fetched Pinned-Revision Smoke Tests (`PASS`):**
  - `stage12_full_looped_carry` (frozen Stage 1-2 `diffusion_t2t`)
  - `matched_full_looped_carry_direct_sum_seed2026` (matched `direct_sum` control)
  - `matched_no_short_conv_direct_sum_seed2026` (matched pure-attention `direct_sum` control)
  - Downloaded `config.json` and `model.safetensors` from pinned revision `f2c371f611a0eaa7bb7003ce8cae525609eb9817` into a clean temporary cache, asserted exact file SHA-256 and tensor parameter-digest parity, verified zero target-mask leakage (`max_delta == 0.0`), and verified exact unseen 32-bit `add_mod` inference on CPU.
- **Full Receipt:** [`data/results/hf_upload_receipt.json`](data/results/hf_upload_receipt.json)

## Companion Papers

- **Primary Companion (Carry-Monoid Certification):** *Sum-Bit Supervised Recovery and Finite Homomorphism Certification of the Carry-Transfer Monoid in Parallel-Prefix Neural Adders* (checkpoints at https://huggingface.co/FloorIsAwake/carry-monoid-recovery). Whereas this paper studies unconstrained 3.65M-3.84M-parameter recurrent Transformers on dynamic-modulus multi-operation modular arithmetic and composed Jacobian EC, the companion paper shows that imposing fixed Kogge-Stone parallel-prefix wiring and a discrete finite-state bottleneck (1.5K-2.3K params) turns end-to-end sum-bit supervision on `W <= 12` into finitely certifiable exact binary addition for all widths `W`.
- **Contextual Companion (Stage 3 ECDLP Probe Audit):** *Statistical and Reproducibility Audit of Recorded Small-Width Elliptic-Curve Scalar-Prediction Probes*. Audits the separate Stage 3 ECDLP probe battery on the same 3.65M-parameter architecture, independently confirming one-pass all-masked evaluation (`S=1, R=0`).

## Headline Measured Findings

1. **Zero-Shot Extrapolation Holds Beyond `secp256k1`:** Frozen $`W \le 16`$ checkpoints generalize zero-shot to $`16\times`$ width on both named `secp256k1` and 8 independently generated random 256-bit primes (`Ablation_ClampedStepEmb`: `59.0%` exact / `99.33%` bitwise on `secp256k1` and `59.8%` exact / `99.03%` bitwise on random primes at prespecified `K=6`; `64.5%` / `99.34%` and `65.6%` / `99.56%` exploratory best-of-grid at `K=16`).
2. **Recurrent Depth $K$ Dominates Diffusion Steps $S$ and Refinement $R$:** At matched $16$ core evaluations, `(K=16, S=1, R=0)` outperforms `(K=4, S=4, R=0)` and `(K=4, S=1, R=3)` in both accuracy and synchronized CUDA wall-clock latency (`Ablation_NoShortConv` on `w64_L48`: `93.0%` in `66 ms` vs. `60.5%` in `84 ms` and `64.5%` in `82 ms`).
3. **Matched 3-Seed Direct Sum-Bit Control:** With bit-identical initial weights and training batch streams, `direct_sum` outperforms `diffusion_t2t` through $`4\times`$ width (`w=64`: `99.2 ± 0.4%` vs. `96.9 ± 4.9%`) and achieves **`32/32` (`100%`) affine-equivalent `[2]P`, `P+Q`, and `[k]G` at `w=32` with `R=0` across all 3 seeds** (vs. `88.5 ± 11.0%` `[k]G` for `diffusion_t2t`). Extreme $`8\times`$ to $`16\times`$ extrapolation has high seed variance (`±11-20 pp`), rendering any denoising-training benefit inconclusive.
4. **Adversarial Carry Forensics & Seed Sensitivity:** We prove algebraically why subtracting odd $p$ collapses the wrap branch (`a+b >= p`) carry horizon to $1$ (`100%` wrap vs. `0%` no-wrap across ShortConv models, with a $+16$-shift-invariant failure horizon of `15-24` bits), and show via 3-seed replication that the frozen `NoShortConv` checkpoint's `94.9%` `w64_L48` scaling is seed-contingent and fails on adversarial `sub_mod` borrows (`7.0%`) and `dbl_add_mod` (`9.4%`).
