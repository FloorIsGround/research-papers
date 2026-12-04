# Reproducibility Guide

All commands below were executed and verified on Linux (AMD Ryzen 9 9900X, NVIDIA GeForce RTX 4070 Ti 12 GiB VRAM, Python 3.13.15, PyTorch `2.15.0+cu132`, TeX Live 2023).

## 1. Environment Setup

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch numpy sympy pytest safetensors huggingface_hub
uv pip install --no-deps --python .venv/bin/python -e .
```

*(If offline with a populated `uv` cache containing `torch`, `numpy`, `sympy`, `pytest`, add `--offline`.)*

## 2. Unit Tests (~2 s, CPU)

```bash
.venv/bin/pytest -v
```

Expected: `4 passed` (`curves`, `zero-leakage / init-digest / NFE accounting`, `Clopper-Pearson / Wilson / McNemar`, `adversarial wrap & EC ALU op counts`).

## 3. Reproduce Frozen Stage 1-2 Diagnostics (~15 min, RTX 4070 Ti)

Requires local access to the frozen Stage 1-2 `.pt` checkpoints (specify `--source-root <DIR>`), or see Section 5 to load the public `safetensors` checkpoints directly from Hugging Face:

```bash
.venv/bin/python scripts/reproduce_and_diagnose_frozen.py \
  --source-root /path/to/stage1_2_snapshot \
  --out data/results/frozen_repro_and_diagnostics.json
```

This asserts exact SHA-256 checksums against `data/provenance_manifest.json` before loading, evaluates fresh locked operand seeds across `w in {16, 32, 48, 64, 128, 256_secp256k1, 256_rand8}`, runs wrap/no-wrap & shifted-start adversarial forensics, replays all `24,384` oracle EC calls at `w=32`, and measures synchronized CUDA wall-clock latency across `(K, S, R)`.

## 4. Run 3-Seed Matched Direct Sum-Bit Causal Control (~35-40 min, RTX 4070 Ti)

Trains all 14 controlled runs (`Full_LoopedCarry` and `Ablation_NoShortConv` x `{diffusion_t2t, direct_sum}` x 3 seeds `{2026, 2027, 2028}`, plus `mask_only` on seed `2026`) with asserted bit-identical `initial_param_sha256` and `batch_stream_sha256`:

```bash
.venv/bin/python scripts/run_matched_control.py \
  --steps 5500 \
  --seeds 2026 2027 2028 \
  --archs Full_LoopedCarry Ablation_NoShortConv \
  --include-mask-only-seed 2026 \
  --out data/results/matched_control_results.json
```

*(For a quick CPU/GPU smoke test of the training harness, pass `--steps 20 --seeds 2026 --archs Full_LoopedCarry --include-mask-only-seed 2026`.)*

## 5. Load & Smoke-Test Public Hugging Face Models

The 18 packaged `safetensors` checkpoints (`model.py`, `example_inference.py`, `models_manifest.json`, and per-model `config.json`) are hosted publicly at `https://huggingface.co/FloorIsAwake/recurrent-diffusion-arithmetic` (verified snapshot `f2c371f611a0eaa7bb7003ce8cae525609eb9817`, latest card revision `172dabcef10c0ce494eab65df8bca2631a06059c`):

```bash
.venv/bin/python -c '
from huggingface_hub import snapshot_download
d = snapshot_download("FloorIsAwake/recurrent-diffusion-arithmetic", revision="f2c371f611a0eaa7bb7003ce8cae525609eb9817")
print("Downloaded to:", d)
'
```

Then run `example_inference.py` from the downloaded snapshot directory:

```bash
.venv/bin/python <downloaded_dir>/example_inference.py \
  --model-id stage12_full_looped_carry \
  --revision f2c371f611a0eaa7bb7003ce8cae525609eb9817 \
  --num-loops 6
```

## 6. Regenerate PGFPlots Data, Bibliography Check, and Manuscript PDF (Local LaTeX-Source Checkout Only)

Because `paper/main.tex` and `paper/references.bib` are gitignored (only the compiled `paper/main.pdf` is tracked in git), the bibliography verifier and PDF rebuild commands below apply only to a local checkout that includes the editable LaTeX sources:

```bash
.venv/bin/python scripts/generate_figures.py
.venv/bin/python scripts/verify_bibliography.py
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Expected: `OK: 24 cited keys verified against 24 BibTeX entries and BIBLIOGRAPHY_VERIFICATION.md (missing=0, uncited=0)` and `paper/main.pdf` (16 pages).
