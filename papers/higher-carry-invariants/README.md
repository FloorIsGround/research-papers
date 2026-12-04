# Exact Invariant Monomial Strata of Two-Digit $p$-Ary Carry Polynomials Modulo $`p^3`$

Standalone manuscript PDF and zero-dependency exact verification suite for higher carry polynomial invariants modulo $`p^2`$ and $`p^3`$.

## 1. Main Results & Scope

For any prime $`p \ge 2`$ and arbitrary digit-lift sections $`s_0, s_1 \colon \mathbb{F}_p \to \mathbb{Z}/p^3\mathbb{Z}`$ satisfying $`s_k(x) \equiv x \pmod p`$, the two-digit base $p$ addition carry modulo $`p^3`$,

```math
(s_0(x_0) + p s_1(x_1)) + (s_0(y_0) + p s_1(y_1)) \equiv s_0(z_0) + p s_1(z_1) + p^2 c_2^{(s_0,s_1)}(x_0, y_0, x_1, y_1) \pmod{p^3},
```

has a unique reduced polynomial representative $`C_2^{(s_0,s_1)} \in \mathcal{R}_{p,4} = \mathbb{F}_p[x_0,y_0,x_1,y_1]/(x_0^p-x_0, y_0^p-y_0, x_1^p-x_1, y_1^p-y_1)`$, graded by bidegree $`(d_0, d_1) = (i_0 + j_0, i_1 + j_1)`$.

- **Proved for all primes $`p \ge 2`$ (Theorems 4.1 and 4.4 in `paper/main.pdf`):**
  1. **Invariance:** Uniformly across all unrestricted or normalized ($`s_k(0)=0`$), shared ($`s_0=s_1`$) or independent section pairs, the bidegree $(0, p)$ stratum is identically the Witt carry polynomial $`S_1(x_1, y_1) = -\sum_{k=1}^{p-1}\frac{\binom{p}{k}}{p} x_1^k y_1^{p-k}`$ ($p - 1$ monomials) and the bidegree $(p, p-1)$ stratum is identically $`-(x_1 + y_1)^{p-1} S_1(x_0, y_0)`$ ($p(p - 1)$ monomials).
  2. **Completeness of nonzero monomial invariants:** No other monomial in $`\mathcal{R}_{p,4}`$ has a constant nonzero coefficient across all normalized shared sections $`\mathcal{S}_0(p)`$ (and hence across any larger section family). The exact set of invariant nonzero monomials is $`(0, p) \cup (p, p-1)`$ (count $`p^2 - 1`$).
- **Structural invariant-zero families and small-prime exceptions (Propositions 5.1 and 5.2):**
  - Four disjoint invariant-zero families $`Z_1\text{–}Z_4`$ hold for all unrestricted sections (count $Z_{\mathrm{unnorm}}(p) = (p+1)\binom{p-1}{2} + 2(p-1)p^2 + (p-1)^2\binom{p}{2}$), plus $Z_5$ (count $2p-1$) for normalized sections.
  - Exact normalized rigidity exceptions occur at $p=2$ (all $13$ non-strata monomials are invariant zero) and $p=3$ (single-digit normalized carries satisfy $`D_s(x,y) = \lambda(s)\,xy`$, producing $3$ extra invariant zeros $`x_0^2y_0, x_0y_0^2, x_0^2y_0^2`$ and $60$ total invariant zeros).
- **Witt vector comparison (Section 6):** For Teichmüller lifts $`\omega(x) = x^{p^2} \bmod p^3`$, $`C_2^{(\omega)}`$ is the image of the universal integral length-3 Witt polynomial $`T_2(X_0, X_1, 0; Y_0, Y_1, 0)`$ under reduction modulo $`(p, x_k^p - x_k, y_k^p - y_k)`$.

## 2. Repository Structure

```text
.
├── CITATION.cff                          # Citation metadata
├── README.md                             # Project overview and reproduction instructions
├── paper/
│   └── main.pdf                          # Compiled manuscript PDF
├── scripts/
│   └── verify_higher_carry_invariants.py # Exact Python 3 verification suite (stdlib only)
└── data/
    └── verification_results.json         # Machine-readable exact verification output
```

## 3. Dependencies & Reproduction Command

### Exact Computational Verification (Zero External Python Dependencies)
- **Dependency:** Python 3.10+ standard library only (`numpy` and `sympy` are not required).
- **Command:**
  ```bash
  python3 scripts/verify_higher_carry_invariants.py --out data/verification_results.json
  ```
- **Expected result:** All assertions pass in under 1 second, regenerating `data/verification_results.json`.

## 4. Verification Summary

The verification suite separates algebraic theorems proved for all primes from exhaustive finite enumerations, certified exact ranks, and non-exhaustive witness checks:

| Check | Primes | Scope / Rigor | Result |
| - | - | - | - |
| $(0,p)$ and $(p,p-1)$ invariance and nonzero completeness | All $`p \ge 2`$ | **Algebraic proof** (Theorems 4.1 and 4.4) | Exact count $`p^2-1`$, all 4 section regimes |
| Integral Witt polynomial $`T_2`$ vs. Teichmüller $`C_2^{(\omega)}`$ | $`p \in \{2,3,5,7\}`$ (4-var), $`\{2,3,5,7,11\}`$ (2-var) | **Exact independent cross-check** over $`\mathbb{Z}`$ | 100% pointwise and coefficient match |
| Proof lemmas (parity lemma, $r=1$ and even $r$ witnesses, naive 2-digit formula) | $`p \in \{3,5,7,11,13\}`$ | **Exact algebraic identity verification** | All assertions pass |
| Two-digit $`C_2^{(s)}`$ full monomial classification | $p = 2, 3$ | **Exhaustive** ($16/4$ at $p=2$; $729/81$ at $p=3$; plus $64/8$ independent at $p=2$) | Inv. NZ $= 3, 8$; inv. zero $= 9/13$ ($p=2$), $52/60$ ($p=3$) |
| Single-digit $`D_s`$ variation rank and annihilator basis | $`p \in \{2,3,5,7,11\}`$ | **Exhaustive** ($p=2,3$) / **Certified exact** ($p=5,7,11$, witness rank $=$ proved upper bound) | Norm. ann. $= 3,5,5,7,11$; Unrest. ann. $= 1,2,4,6,10$ |
| Two-digit $`C_2^{(s)}`$ invariant zeros and independent pairs | $p = 5, 7$ | **Non-exhaustive** (proof witnesses + seeded random sections; $39$ at $p=5$, $35$ at $p=7$, $+12$ independent pairs) | Matches $`Z_{\mathrm{unnorm}}(p)`$ ($396, 1464$) and $`Z_{\mathrm{norm}}(p)`$ ($405, 1477$) with $0$ extra zeros |

## 5. Open Problems

As noted in Section 5 of `paper/main.pdf`:
1. **Completeness of invariant zero coordinates for $`p \ge 5`$:** Proving whether $`Z_1\text{–}Z_4`$ (unrestricted) and $`Z_1\text{–}Z_5`$ (normalized) exhaust all invariant zero monomials of $C_2^{(s)}$ for all $p \ge 5$ remains open (consistent with witness+sample checks at $p=5, 7$).
2. **Full linear-functional annihilators:** Proving that the single-digit normalized variation rank equals $`\binom{p}{2}`$ for all $`p \ge 5`$ (certified here for $`p \in \{5,7,11\}`$) and finding a closed-form basis for the full variation annihilator inside $`\mathcal{R}_{p,4}`$ remain open.
3. **Higher moduli ($`p^4`$ and beyond):** Extending the exact invariant strata classification to $k$-digit carries modulo $`p^{k+1}`$ ($`k \ge 3`$) is left to future work.
