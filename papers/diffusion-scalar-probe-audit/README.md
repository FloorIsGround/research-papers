# Statistical and Reproducibility Audit of Recorded Small-Width Elliptic-Curve Scalar-Prediction Probes

> **Scope Boundary:** This standalone repository contains **statistical reanalysis scripts, mathematical proposition verifiers, minimal saved aggregate JSON inputs, and the compiled audit manuscript PDF**. It intentionally **does not** implement, train, optimize, or distribute neural models, checkpoints, or scalar-recovery/prediction workflows.

## Overview

This repository audits the recorded Stage 3 empirical probe outputs (`stage3_results.json`, `stage3_audit.json`, and the Stage 3 section of `RESULTS.md`) from an upstream empirical study evaluating a $`3.65\mathrm{M}`$-parameter looped masked discrete diffusion model on small-width ($`b \in \{10, 12, 14, 16\}`$) elliptic-curve discrete logarithm probes over $`E/\mathbb{F}_p\colon y^2 = x^3 + 7`$.

Key audit findings:
1. **Bounded empirical null on prime-order LSB and rank probes:** Under one-pass all-masked inference (`iterative_steps=1, refine_steps=0`), recorded unseen prime-order LSB accuracies ($`48.1\%`$ to $`52.5\%`$, $N=1000$/width; Holm-adjusted $`p \ge 0.485`$) and factorized-prior rank scaling ($`\alpha = 0.9566`$ vs. saved exact-random baseline slope $`\alpha_{\mathrm{rand}} = 0.9276`$) show no statistically compelling advantage over chance.
2. **Baseline, clustering, and control defects:**
   - **Upper-interior range bias (Proposition 1):** Bit $w-2$ has continuous uniform-order limit $`\mathbb{E}[P(K_{w-2}=1)] = \frac{1}{2}+\frac{1}{2}\ln\frac{3}{2}-\ln\frac{4}{3} \approx 0.4151 < 0.5`$, explaining both the primary model's $`4.49\sigma`$ flag at $w=10$ (`57.1%` vs. `62.4%` empirical majority) and `null_shuffled`'s $`4.36\sigma`$ to $`7.78\sigma`$ flags (matching trivial bit $(w-2)$ majority $z$-scores to 3 decimal places at $w=12, 14$).
   - **Held-out prime scarcity:** Only `2`, `4`, `3`, and `30` prime-order curves populate the held-out pools across `w = 10, 12, 14, 16` (with validation merged into test at `w = 10`).
   - **Smooth-subgroup positive control confounds (Proposition 2):** A separately trained single-task model on tiny subgroups ($`d \in \{2,4,6,10,14\}`$) where rejection sampling biases $`\Pr(\mathrm{LSB}(k)=1)`$ to `58.3%` to `63.5%`, zero-arithmetic coordinate flags ($`\mathbf{1}[Q_x=G_x \lor Q_y=0]`$) achieve `84.0%` to `93.2%` (outperforming `pos_model` at every width), `lsb_bpb` at `w=10, 12` is `1.333, 1.472 > 1.0`, and Probe 5's $`\alpha=-0.1677`$ is dominated by shrinking $O(1)$ subgroup sizes ($`\alpha_{\mathrm{rand}}=-0.1249`$).
   - **Probe attribution and non-diffusion proxies (Propositions 3 to 5):** No Stage 3 probe runs multi-step diffusion sampling; Probe 2's `known_k_lsb_control` sanity check fails (`51.0%` to `54.5%`); Probe 3 is an off-distribution external ridge probe with a transposed SVD projection (`X_te @ Vt[:8].T`); and Probe 4 never runs model inference at all, using a static 4-row weight slice reducible to coordinate Hamming weights.
3. **Missing instance-level data:** Saved aggregates omit per-instance predictions, curve IDs, tie counts, per-trial step/rank arrays, and non-primary checkpoints, preventing curve-clustered standard errors, paired tests, and bootstrap re-execution.

## Companion Work

- *Recurrent Depth Versus Discrete Diffusion for Exact Modular Arithmetic, Long Carries, and Composed Elliptic-Curve Operations* (2026 companion manuscript evaluating the forward modular-arithmetic capabilities and one-pass `S=1, R=0` inference behavior of the same `3.65M`-parameter `LoopedCarryDiffusion` architecture; checkpoints at `https://huggingface.co/FloorIsAwake/recurrent-diffusion-arithmetic`).

## Environment Requirements

- **Python:** Python 3.12+ (**standard library only**, zero `pip` installs required)

## Tested Reproduction Commands

Run from the repository root:

```bash
# 1. Tier-1 reanalysis strictly from saved aggregate JSONs (verifies SHA-256 provenance and writes results/audit_summary.json)
python3 scripts/audit_stage3_aggregates.py

# 2. Tier-2 mathematical proposition verification and pure-stdlib deterministic input-specification audit (16/16 saved fingerprint check)
python3 scripts/verify_propositions_and_inputs.py

# 3. Run standalone unittest suite
python3 -m unittest discover -s tests -v
```

## Repository Map

- `CITATION.cff`: Machine-readable citation metadata.
- `data/stage3_results.json`, `data/stage3_audit.json`: Verbatim SHA-256-pinned aggregate inputs copied from the upstream read-only snapshot.
- `data/PROVENANCE.json`: Machine-readable provenance manifest, upstream commit hash, SHA-256 checksums, and missing-artifact inventory.
- `scripts/audit_stage3_aggregates.py`: Tier-1 pure-stdlib statistical reanalysis (Wilson and Clopper-Pearson CIs, exact binomial and Holm/Sidak $p$-values, Cohen's $h$, MDEs, Probe 4 censoring sensitivity, Probe 5 exact-random baseline slopes).
- `scripts/verify_propositions_and_inputs.py`: Tier-2 pure-stdlib verification of Propositions 1 to 5 and deterministic input-specification audit (16/16 fingerprint match; zero ML or scalar-recovery code).
- `results/audit_summary.json`, `results/input_and_propositions_audit.json`: Machine-generated audit outputs.
- `tests/test_audit_reproducibility.py`: Zero-dependency `unittest` verification suite.
- `paper/main.pdf`: Compiled audit manuscript PDF.
- `docs/PROVENANCE_AND_LIMITATIONS.md`: Detailed provenance, missing data, and bounded-claim documentation.
