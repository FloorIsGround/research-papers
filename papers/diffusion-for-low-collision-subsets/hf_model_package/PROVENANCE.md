# Checkpoint Provenance

- **Original Source Script:** `diffusion_jump_amortization.py` (commit `54ae69f6597e47c746beab677618de7b84293531`).
- **Original Reported Metrics:** `diffusion_jump_amortization.json` (original run did **not** serialize model weights).
- **Retrained Checkpoints Packaged Here:**
  1. `small_jump_diffusion_m512_j48_repro.safetensors` (`70,945` parameters, `fft_mode="both"`, SHA-256: `1eeac8c5dedc26284c6db2d95b60797c7d575a82c64706f513476e90f41faada`): faithful architectural and seed (`202612`) reproduction trained on 120 SA-1200 integer subsets (`M=512, J=48`, seeds `1000..1119`).
  2. `small_jump_diffusion_m512_j48_1fft.safetensors` (`70,705` parameters, `fft_mode="single"`, SHA-256: `2e990596eac87240a767d0efd1af80dd8e84f842d49915b5d171cb95e9af0bf7`): deduplicated ablation removing the algebraically identical `diff_p` FFT input channel.
- **Training Environment:** Python `3.13.15`, PyTorch `2.15.0+cu132`, NumPy `2.5.5`, GPU `NVIDIA GeForce RTX 4070 Ti`.
- **Scope:** Standalone combinatorial integer-subset generator only (finite subsets `A` of `{1, ..., M}` with cardinality `J`).
- **Related Paper:** *When Does Diffusion Amortize Combinatorial Subset Design? A Mathematical Analysis and Empirical Audit of Low-Collision Integer Subsets*
