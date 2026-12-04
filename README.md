# Research Papers

A collection of standalone research papers, supporting statistical audit notes, mathematical verification scripts, and reproducible experimental artifacts covering neural algorithmic arithmetic, discrete diffusion, p-ary carry polynomials, and finite-field elliptic-curve geometry.

Each subdirectory under `papers/` is self-contained and includes its compiled manuscript PDF (`paper/main.pdf`), citation metadata (`CITATION.cff`), documentation (`README.md`), minimal reproduction data, and verification suite.

## Primary Papers

| Paper | Topic | PDF | Directory | Model Checkpoints |
|---|---|---|---|---|
| **Sum-Bit Supervised Recovery and Finite Homomorphism Certification of the Carry-Transfer Monoid in Parallel-Prefix Neural Adders** | Neural algorithmic reasoning, carry-transfer monoid, finite certification (`W <= 12 -> all W`) | [main.pdf](papers/carry-monoid-recovery/paper/main.pdf) (16 pp) | [`papers/carry-monoid-recovery`](papers/carry-monoid-recovery) | [HF Model Repo](https://huggingface.co/FloorIsAwake/carry-monoid-recovery) |
| **Recurrent Depth Versus Discrete Diffusion for Exact Modular Arithmetic, Long Carries, and Composed Elliptic-Curve Operations** | Looped Transformers vs. discrete diffusion, matched controls, carry forensics, EC composition | [main.pdf](papers/recurrent-diffusion-arithmetic/paper/main.pdf) (16 pp) | [`papers/recurrent-diffusion-arithmetic`](papers/recurrent-diffusion-arithmetic) | [HF Model Repo](https://huggingface.co/FloorIsAwake/recurrent-diffusion-arithmetic) |
| **Exact Invariant Monomial Strata of Two-Digit p-Ary Carry Polynomials Modulo p^3** | Number theory, Witt carry polynomials, section invariance and completeness for all primes | [main.pdf](papers/higher-carry-invariants/paper/main.pdf) (14 pp) | [`papers/higher-carry-invariants`](papers/higher-carry-invariants) | N/A (exact proof + script) |
| **Exact Fiber Classification for Zero-Sum Rational Triples on j=0 Elliptic Curves under the x and x^3 Projections** | Finite-field elliptic curves, `j=0` automorphism orbits, fiber multiplicities and `gcd(N, 1729)` exceptions | [main.pdf](papers/elliptic-triple-projection/paper/main.pdf) (13 pp) | [`papers/elliptic-triple-projection`](papers/elliptic-triple-projection) | N/A (exact proof + script) |
| **When Does Diffusion Amortize Combinatorial Subset Design?** | Combinatorial integer subsets, exact FFT energy-gradient identity, GPU FFT-Greedy and C99 SA baselines | [main.pdf](papers/diffusion-for-low-collision-subsets/paper/main.pdf) (15 pp) | [`papers/diffusion-for-low-collision-subsets`](papers/diffusion-for-low-collision-subsets) | [HF Model Repo](https://huggingface.co/FloorIsAwake/diffusion-for-low-collision-subsets) |

## Supporting Audit Notes

| Paper | Scope | PDF | Directory |
|---|---|---|---|
| **Statistical and Reproducibility Audit of Recorded Small-Width Elliptic-Curve Scalar-Prediction Probes** | Statistical reanalysis, marginal baselines, and control-validity audit of recorded small-width ECDLP probes | [main.pdf](papers/diffusion-scalar-probe-audit/paper/main.pdf) (12 pp) | [`papers/diffusion-scalar-probe-audit`](papers/diffusion-scalar-probe-audit) |
| **Statistical Audit and Probabilistic Bounds for Recorded Bounded-Interval Collision-Search Benchmarks** | Analysis-only statistical audit and probabilistic bounds for 34 recorded synthetic bounded-interval benchmark instances | [main.pdf](papers/bounded-interval-benchmark-evidence/paper/main.pdf) (12 pp) | [`papers/bounded-interval-benchmark-evidence`](papers/bounded-interval-benchmark-evidence) |

## Cross-Paper Structure

- **Neural Arithmetic Pair:** [`recurrent-diffusion-arithmetic`](papers/recurrent-diffusion-arithmetic) establishes what unconstrained 3.65M-parameter looped Transformers can and cannot guarantee on modular arithmetic and long carry chains, while [`carry-monoid-recovery`](papers/carry-monoid-recovery) resolves the worst-case binary carry boundary via fixed parallel-prefix wiring and finite homomorphism certification.
- **Forward vs. Probe Context:** [`diffusion-scalar-probe-audit`](papers/diffusion-scalar-probe-audit) audits the small-width scalar-prediction probe battery evaluated on the same 3.65M-parameter `LoopedCarryDiffusion` architecture studied in [`recurrent-diffusion-arithmetic`](papers/recurrent-diffusion-arithmetic).
- **Independent Works:** [`higher-carry-invariants`](papers/higher-carry-invariants), [`elliptic-triple-projection`](papers/elliptic-triple-projection), [`diffusion-for-low-collision-subsets`](papers/diffusion-for-low-collision-subsets), and [`bounded-interval-benchmark-evidence`](papers/bounded-interval-benchmark-evidence) are self-contained standalone manuscripts with independent verification suites.

## Quick Verification

Each subdirectory includes its own setup and reproduction instructions in its local `README.md`. The fast verification checks for each paper are:

```bash
# Pure-Python / exact mathematical & statistical suites (no GPU required)
(cd papers/higher-carry-invariants && python3 scripts/verify_higher_carry_invariants.py --out /tmp/verify_hci.json)
(cd papers/elliptic-triple-projection && python3 scripts/verify_classification.py --out /tmp/verify_etp.json)
(cd papers/diffusion-scalar-probe-audit && python3 -m unittest discover -s tests -v)
(cd papers/bounded-interval-benchmark-evidence && python3 scripts/verify_reproduction.py)

# PyTorch / pytest suites (install each paper's requirements or pyproject.toml first)
(cd papers/carry-monoid-recovery && pytest -v)
(cd papers/recurrent-diffusion-arithmetic && pytest -v)
(cd papers/diffusion-for-low-collision-subsets && pytest -v)
```

## Citation

Each paper provides a machine-readable `CITATION.cff` file inside its directory (`papers/<paper-name>/CITATION.cff`).
