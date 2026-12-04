# Diffusion for Low-Collision Subsets: Standalone Paper Repository

Standalone paper repository providing a mathematical analysis, exact small-instance verification, faithful reproduction, and compute-fair amortization audit of discrete masked diffusion for low-collision finite integer subsets $`A \subset \{1, \dots, M\}`$ of cardinality $J$.

## Repository Structure

```text
.
├── README.md                                   # Overview & tested reproduction commands
├── CITATION.cff                                # Citation metadata
├── pyproject.toml                              # Standalone Python package specification
├── requirements.txt                            # Runtime dependencies
├── src/low_collision_subsets/
│   ├── objectives.py                           # Exact Q4/T3/E(A)/sum/diff/cyclic/aperiodic scorers & bounds
│   ├── baselines.py                            # Random, Best-of-K GPU, Greedy, 0-param FFT-Greedy, Python/NumPy/GPU SA, cached reuse
│   ├── _sa_fast.c                              # Single-core C99 (-O3) exact SA control
│   ├── diffusion_model.py                      # SmallJumpDiffusion (2-FFT, 1-FFT, 0-FFT) & exact FFT triple-sum audit
│   └── metrics.py                              # Diversity, memorization, statistics, and CUDA-synchronized timing
├── scripts/
│   ├── verify_small_instances.py               # Exhaustive small-(M,J) verification & FFT identity checks
│   ├── reproduce_original.py                   # Faithful reproduction of diffusion_jump_amortization.py
│   ├── run_full_audit.py                       # 3-seed baseline, timing, ablation, diversity, Pareto & generalization audit
│   ├── benchmark_compiled_c_sa.py              # Compiled C99 (-O3) 1-core SA control
│   ├── generate_latex_tables.py                # Generates local gitignored LaTeX tables & plot data from JSON (paper/main.pdf is tracked)
│   ├── package_and_upload_hf.py                # Packages safetensors checkpoints + model card into hf_model_package/
│   └── upload_and_verify_hf.py                 # Verifies private=True, uploads hf_model_package/, smoke-tests pinned revision
├── tests/
│   └── test_low_collision_subsets.py           # 8 pytest suites verifying propositions, FFT identities, and SA deltas
├── data/                                       # Verified JSON outputs & environment snapshot
├── provenance/
│   ├── SOURCE_PROVENANCE.md                    # Source provenance & discrepancy audit
│   └── source_diffusion_jump_amortization.json # Verbatim archived copy of original JSON
├── hf_model_package/                           # Packaged safetensors checkpoints, config, metrics, model card, inference example
└── paper/
    └── main.pdf                                # Compiled manuscript PDF (editable LaTeX sources are gitignored)
```

## Source Provenance

- **Audited source artifacts:** `diffusion_jump_amortization.py`, `diffusion_jump_amortization.json` (verbatim copy in [provenance/source_diffusion_jump_amortization.json](provenance/source_diffusion_jump_amortization.json)), and associated summary notes at commit `54ae69f6597e47c746beab677618de7b84293531`.
- Full provenance and discrepancy log: [provenance/SOURCE_PROVENANCE.md](provenance/SOURCE_PROVENANCE.md).

## Model Checkpoints

Because the original run (`diffusion_jump_amortization.json`) did not retain model weights, reproducibly retrained `safetensors` checkpoints (`SmallJumpDiffusion` only) are packaged in `hf_model_package/` and hosted at `https://huggingface.co/FloorIsAwake/diffusion-for-low-collision-subsets`:

- **Pinned Revision SHA:** `ca1d98851260cdc78ffd22f8a38c929e6869ac75`
- **Packaged Files (9 files):** `small_jump_diffusion_m512_j48_repro.safetensors` (`70,945` params, `fft_mode="both"`), `small_jump_diffusion_m512_j48_1fft.safetensors` (`70,705` params, `fft_mode="single"`), `config.json`, `metrics.json`, `model.py`, `example_inference.py`, `PROVENANCE.md`, `README.md`, `requirements.txt`.
- **Pinned-Revision Smoke Test Verification (`data/hf_upload_verification.json`):** Downloaded both checkpoints at revision `ca1d98851260cdc78ffd22f8a38c929e6869ac75` into a clean temporary directory, verified SHA-256 checksums against `config.json`, loaded weights, and ran 8-sample inference:
  - `faithful_2fft_repro`: `70,945` params, SHA-256 verified, `mean_4cyc = 1675.12`, `mean_energy = 1727.10`
  - `deduplicated_1fft`: `70,705` params, SHA-256 verified, `mean_4cyc = 1675.88`, `mean_energy = 1732.48`

## Tested Reproduction Commands

All commands below were executed and verified in Python 3.13.15 (`PyTorch 2.15.0+cu132`, `NumPy 2.5.5`, `GCC 13.3.0`, NVIDIA RTX 4070 Ti + AMD Ryzen 9 9900X):

```bash
# 1. Create virtual environment and install dependencies (use --offline if wheels are cached)
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Run mathematical & solver unit tests (8/8 passing)
.venv/bin/pytest -v

# 3. Exhaustive small-instance verification & FFT channel identity checks
.venv/bin/python scripts/verify_small_instances.py

# 4. Faithful standalone reproduction of the original (M=512, J=48) experiment
.venv/bin/python scripts/reproduce_original.py

# 5. Full 3-seed audit (baselines, latency vs throughput, ablations, diversity, Pareto, generalization)
.venv/bin/python scripts/run_full_audit.py

# 6. Compiled C99 (-O3) single-core SA control
.venv/bin/python scripts/benchmark_compiled_c_sa.py
```
