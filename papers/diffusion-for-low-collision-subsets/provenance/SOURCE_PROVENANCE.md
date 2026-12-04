# Source Provenance Record

## Origin of the Audited Experiment

This standalone repository isolates and audits the offline integer-subset synthesis experiment originally implemented in:

1. `diffusion_jump_amortization.py` (446 lines)
2. `diffusion_jump_amortization.json` (51 lines; verbatim copy archived locally at `provenance/source_diffusion_jump_amortization.json`)
3. Associated experimental summary notes (`RESULTS.md`, Part VI, Section 6, commit `54ae69f6597e47c746beab677618de7b84293531`)

## Scope Separation

- All scripts, objectives, models, tests, and evaluations in this repository operate strictly on finite integer subsets $`A \subset \{1, \dots, M\}`$ of cardinality $J$, scored solely by exact additive collision counts, additive energy, normalized second-moment overshoot, and mean-centering penalties.
- Three unused imports present in the source script were never invoked by `diffusion_jump_amortization.py` and are omitted here.
- No cryptographic search, curve arithmetic, or walk experiments are included.

## Source Discrepancies Documented During Audit

1. **Model parameter count:** The source docstring states `~35k params` / `~36k params`, whereas both the source JSON (`model_params: 70945`) and standalone instantiation of `SmallJumpDiffusion(M=512, channels=48)` yield exactly **70,945** trainable parameters.
2. **Docstring vs. implemented procedure:** The source docstring mentions unseen targets, multi-restart SA, a 50-swap deterministic polish, and walk metrics; the implemented `main()` executes single-instance fixed `(M=512, J=48)` generation, single-start SA (1,200 swap attempts), and a 100-swap randomized SA polish, with no walk execution and no checkpoint saving.
3. **Duplicate FFT channels:** `SmallJumpDiffusion._collision_pressures` computes `sum_p` and `diff_p`, which are algebraically identical ($`\mathcal{F}^{-1}(\hat{x}^2\overline{\hat{x}}) = \mathcal{F}^{-1}(|\hat{x}|^2\hat{x})`$) up to floating-point rounding.
4. **No saved weights in source:** The original run did not serialize model weights; therefore, all model checkpoints saved in this repository are reproducibly retrained checkpoints with metrics explicitly distinguished from the original recorded JSON run.
