# Carry Monoid Recovery

**Sum-Bit Supervised Recovery and Finite Homomorphism Certification of the Carry-Transfer Monoid in Parallel-Prefix Neural Adders**

## Main Supported Claim & Scope

Within a fixed **Kogge-Stone** parallel-prefix neural adder equipped with a position-shared local encoder, a weight-shared binary composition cell, a local decoder with raw bit-pair skip connections, and a hard-discretized $K$-state bottleneck:

- **$`K \le 2`$ is structurally impossible (Theorem 1):** No deterministic $`K \le 2`$ prefix-scan adder with this wiring can compute exact binary addition even at width $W = 2$ (contrasted with 2-state sequential ripple-carry automata). Within the restricted one-step class $T(h,l)=h$, the 1-step carry-lookahead rule achieves the exact maximum of **18.05%** ($`3{,}028{,}544/4^{12}`$, attained non-uniquely by 4 decoders) at $W=12$ and $`< 10^{-16}`$ at $W=256$ (Proposition 1); over unrestricted binary $T$, inclusive prefix-OR ($`T(h,l)=h\lor l`$) reaches $15/16$ at $W=2$ and beats left-projection for $`2 \le W \le 9`$ before crossing over at $W=10$ ($15.84\%$ at $W=12$).
- **$`K \ge 3`$ recovers certifiable carry-transfer algebras from sum bits alone:** Trained strictly on short-width ($`W \le 12`$) end-to-end binary sum-bit labels (zero intermediate carry/state labels, zero compose-cell teacher loss), a measurable fraction of independent random seeds recovers a discrete local algebra admitting a **finite sufficient homomorphism certificate** $`\phi: R \to \mathcal{M}_{\mathrm{carry}} = (\{\mathsf{K},\mathsf{P},\mathsf{G}\}, \circ) \cong U_2`$ (Theorem 2). Passing this certificate proves exact integer addition for **every bit-width $`W \in \mathbb{N}`$** on the extracted lookup-table circuit, including when $K > 3$ yields redundant reachable states ($`|R| > 3`$) or even a **non-associative raw reachable magma** (Proposition 2, observed in 5 certified runs across $`K \in \{4,5\}`$).
- **Distinction from Track 3A (state-supervised checkpoints):** Upstream Track 3A certified separately trained checkpoints (`PrefixScanCell.pt`, `MontgomeryCSACell.pt`) that used explicit intermediate state/trace supervision. This paper and its model checkpoints cover **only** the end-to-end sum-bit-supervised $K$-state scan regime (Track 3B), audited and reproduced cleanly on fresh predeclared seeds.

## Verification Summary (Executed Results)

All experiments were executed locally on **NVIDIA GeForce RTX 4070 Ti** (Python 3.13.15, PyTorch `2.15.0+cu132`) with **$N = 30$ predeclared independent seeds per arm** (300 runs total, fixed last checkpoint at 1,600 steps, **zero $W=256$ test-set selection**):

### Primary Capacity Sweep ($N = 30$ Independent Seeds per $K$)

| Capacity | Params | Certified | Wilson 95% CI | Exact Clopper-Pearson 95% CI | $W=256$ Exact (Rand+Stress) | Certified $`\lvert R \rvert>3`$ | Non-Assoc Raw Magma Certified |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| $K=2$ | 1,167 | **0/30** (0.0%) | [0.0%, 11.4%] | [0.0%, 11.6%] | 0/30 | 0 | 0 |
| $K=3$ | 1,509 | **16/30** (53.3%) | [36.1%, 69.8%] | [34.3%, 71.7%] | 16/30 | 0 | 0 |
| $K=4$ | 1,869 | **18/30** (60.0%) | [42.3%, 75.4%] | [40.6%, 77.3%] | 18/30 | 11 | 2 |
| $K=5$ | 2,253 | **25/30** (83.3%) | [66.4%, 92.7%] | [65.3%, 94.4%] | 25/30 | 18 | 3 |

(Fisher exact two-sided $p$-values: $K=3$ vs. $K=4$: $p = 0.795$; $K=3$ vs. $K=5$: $p = 0.025$; $K=4$ vs. $K=5$: $p = 0.084$.)

### Predeclared Paired $K=3$ Ablations ($N = 30$ Paired Seeds per Arm)

| $K=3$ Configuration | Params | Certified | Exact CP 95% CI | Discordant (Base:Abl) | Exact McNemar $p$ |
| :--- | ---: | ---: | :--- | ---: | ---: |
| Baseline (Curr ON, 30% stress, annealed, bil.+MLP) | 1,509 | **16/30** (53.3%) | [34.3%, 71.7%] | n/a | n/a |
| Curriculum ON, 0% stress (uniform) | 1,509 | **12/30** (40.0%) | [22.7%, 59.4%] | 10:6 | 0.454 |
| Curriculum OFF (fixed $W=12$), 30% stress | 1,509 | **16/30** (53.3%) | [34.3%, 71.7%] | 8:8 | 1.000 |
| **Curriculum OFF (fixed $W=12$), 0% stress (pure uniform)** | 1,509 | **22/30** (73.3%) | [54.1%, 87.7%] | 7:13 | 0.263 |
| **Hard STE bottleneck (`hard_ste=True`)** | 1,509 | **2/30** (6.7%) | [0.8%, 22.1%] | 14:0 | **0.00012** |
| MLP-only compose cell (no bilinear tensor) | 1,482 | **10/30** (33.3%) | [17.3%, 52.8%] | 11:5 | 0.210 |
| Bilinear-only compose cell (no MLP) | 866 | **19/30** (63.3%) | [43.9%, 80.1%] | 6:9 | 0.607 |

### Soundness, Unit/Mutation Tests, and Cross-Runtime Checks

- **Zero evaluation errors on all certified models:** Across all **300** runs, **140/300** passed the finite homomorphism certificate; **0/140** exhibited any error on exhaustive $`W \in \{1,2,3\}`$, random $`W \in \{12,32,256,1024\}`$, or targeted carry-stress at $`W \in \{256,1024\}`$, with 0 neural-vs.-symbolic discrepancies. Conversely, **0/160** uncertified runs passed $W=256$ random + stress.
- **Standalone zero-PyTorch verifier & mutation suite:** `pytest -v` passes **18/18** tests (`tests/test_verifier_mutations.py`, `tests/test_scan_and_model.py`), verifying rejection of $`\mathsf{K} \leftrightarrow \mathsf{G}`$ swaps, operand reversal, encoder/table/decoder/boundary corruptions, and zero/non-finite margins, while confirming Kogge-Stone disjoint adjacent interval invariance, the exact 4,096-table $T(h,l)=h$ one-step optimum, and the $15/16$ prefix-OR counterexample at $W=2$.
- **Cross-runtime corroboration:** Representative certified checkpoints (`K=3 seed 45002`, `K=4 seed 46000`, `K=5 seed 47001`) passed full certification and 128/128 $W=256$ targeted stress across all four backends: CPU FP32, CPU BF16, CUDA FP32, and CUDA BF16.

## Model Checkpoints (Hugging Face)

Selected sum-bit-supervised `safetensors` checkpoints, configurations, extracted finite certificates, standalone model/verifier code, and model card are hosted publicly at https://huggingface.co/FloorIsAwake/carry-monoid-recovery (verified snapshot `568aa3d710630f33720d5baacfcfd9187f21ac28`, latest card `c91584cb642ff250e6e15e7a26a5da70c46ba63d`).

- **Included checkpoints (6 total; zero state-supervised Track 3A checkpoints included):**
  1. `k3_seed45002_certified` (first certified predeclared $K=3$ seed; $`|R|=3`$, `raw_assoc=27/27`, margin `0.960`)
  2. `k4_seed46000_certified` (first certified predeclared $K=4$ seed; $`|R|=3`$, `raw_assoc=27/27`, margin `0.090`)
  3. `k5_seed47001_certified` (first certified predeclared $K=5$ seed; $`|R|=5`$, **non-associative raw magma `100/125`** collapsing to exact $`\mathcal{M}_{\mathrm{carry}}`$, margin `0.129`)
  4. `k4_seed46002_certified_redundant_reach` (first certified $K=4$ seed with $`|R|=4 > 3`$, margin `0.234`)
  5. `k5_seed47004_certified_redundant_reach` (certified $K=5$ seed with $`|R|=5`$, margin `0.593`)
  6. `k2_seed44000_negative_control` (first predeclared $K=2$ seed; negative control illustrating Theorem 1 impossibility)
- **Verification record:** Pinned-revision smoke tests (loading `safetensors`, 256-bit neural + symbolic addition, and zero-PyTorch finite verification) are recorded in `data/results/hf_upload_verification.json`.

## Companion Paper

This work is paired with a complementary study on unconstrained looped Transformers for modular arithmetic and elliptic-curve operations:

- **Title:** *Recurrent Depth Versus Discrete Diffusion for Exact Modular Arithmetic, Long Carries, and Composed Elliptic-Curve Operations* (2026)
- **Hugging Face Checkpoints:** `https://huggingface.co/FloorIsAwake/recurrent-diffusion-arithmetic` (18 `safetensors` models)
- **Relationship:** That study examines 3.65M-3.84M-parameter column-aligned looped Transformers (`LoopedCarryDiffusion`) trained on prime-disjoint modular arithmetic ($`W \le 16`$) and shows that test-time gains come from recurrent loop depth $`K_{\mathrm{loop}}`$ (distinct from discrete state capacity $`K \in \{2,3,4,5\}`$ here) rather than iterative unmasking or refinement, while worst-case carry/borrow extrapolation remains seed-contingent and susceptible to adversarial collapse. The present paper isolates a minimal fixed-topology Kogge-Stone parallel-prefix circuit to establish finite homomorphism certification of exact carry propagation for all bit-widths $`W \in \mathbb{N}`$.

## Repository Structure

- `paper/main.pdf`: Compiled manuscript PDF (16 pages).
- `src/carry_monoid/`: Standalone package (`model.py`, `extract.py`, `verifier.py`, `evaluate.py`, `experiments.py`, `historical_audit.py`).
- `scripts/`: Reproducible experiment runner (`run_all.py`), LaTeX table/figure generator (`generate_tables_and_figs.py`), and checkpoint packaging/verification scripts (`package_hf_models.py`, `upload_and_verify_hf.py`).
- `tests/`: 17 unit, invariance, and adversarial mutation tests.
- `data/provenance/track3_historical_snapshot.json`: Verbatim provenance copy of the upstream exploratory Track 3 JSON (kept strictly separate from new independent-seed results; audited in `PROVENANCE.md` and `data/results/historical_audit.json`).
- `data/results/`: Full archived per-seed records (`primary_seeds.json`, `ablations.json`), statistical summaries (`summary_stats.json`), saved certificates (`certified_examples/`), and checkpoint verification log (`hf_upload_verification.json`).

## Tested Reproduction Commands

### 1. Environment Setup (Python 3.11-3.13)

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. Run Unit & Adversarial Mutation Tests

```bash
.venv/bin/pytest -v
```

### 3. Verify Existing Archived Certificates (Zero-PyTorch, <1 second)

```bash
.venv/bin/python scripts/run_all.py --mode verify-only
```

### 4. Quick Smoke Reproduction (3 Seeds/Arm) or Full Paper Reproduction (30 Seeds/Arm, ~10 min on RTX 4070 Ti)

```bash
# Quick check (~1 min)
.venv/bin/python scripts/run_all.py --mode quick --workers 4 --output-dir /tmp/carry_monoid_quick

# Full 300-seed reproduction (regenerates data/results/)
.venv/bin/python scripts/run_all.py --mode full --workers 4
```
