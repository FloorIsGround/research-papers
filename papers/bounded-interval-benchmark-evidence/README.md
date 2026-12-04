# Bounded-Interval Collision-Search Benchmark Evidence

Standalone, analysis-only empirical and statistical audit repository evaluating recorded synthetic bounded-interval collision-search benchmark measurements across bit-widths $`b \in \{52, 56, 60, 64\}`$ ($`W = 2^b`$, $N = 34$ recorded instances per arm, $68$ total runs).


## Scope and Exclusions

- **In scope:** Exact numeric reproduction and statistical validation of the recorded `synthetic_interval_benchmarks` observations; audit of denominators ($`\sqrt{W} = 2^{b/2}`$), work-unit consistency, rounding behavior, timing decomposition, and run-pairing identifiability; conditional multi-method inference and weighting sensitivity; verified primary-source bibliography; self-contained abstract probability propositions separated from heuristic conjectures; candid documentation of replication limits.
- **Strictly excluded:** Key-recovery software, walk or kernel implementations, low-level optimization details, reruns of recovery workflows, and any work on public targets.
- **Source provenance:** Extracted read-only from the authorized `synthetic_interval_benchmarks` section of `runs/cuda_ceiling/cuda_ec_variational_kangaroo.json` and `RESULTS.md` lines `300-311` (see [`data/PROVENANCE.md`](data/PROVENANCE.md) for full SHA-256 digests and excluded sections).

## Repository Structure

Only the compiled manuscript PDF (`paper/main.pdf`) is tracked in git; editable LaTeX source files and generated `.tex` table/macro fragments are excluded via `.gitignore` and maintained locally.

```text
bounded-interval-benchmark-evidence/
├── CITATION.cff                           # Citation metadata for the paper and audit bundle
├── Makefile                               # Local build & verification (`make analyze`, `make verify`, `make reproduce`)
├── README.md                              # Scope, verification summary, archive comparison & recommendation
├── requirements.txt                       # Pure Python 3 stdlib + optional local TeX Live notes
├── data/
│   ├── PROVENANCE.md                      # Source identifiers, SHA-256 hashes, excluded sections, caveats
│   └── synthetic_interval_benchmarks.json # Extracted numeric-only benchmark observations (68 runs)
├── scripts/
│   ├── analyze_benchmarks.py              # Deterministic pure-stdlib statistical audit & output generator
│   └── verify_reproduction.py             # Automated verification tests (metrics, scope, PDF, hygiene)
├── outputs/                               # Generated deterministically by scripts/analyze_benchmarks.py
│   ├── summary_metrics.json               # Full machine-readable statistical audit results
│   └── plot_data_*.dat                    # Vector plot data used for the figures in paper/main.pdf
└── paper/
    └── main.pdf                           # Compiled PDF manuscript (tracked artifact)
```

## Tested Reproduction Command

**Dependencies:** Python $`\ge 3.10`$ (tested on Python 3.12.3, standard library only, with no `pip` packages required). When rebuilding the PDF from local LaTeX sources, TeX Live (`pdflatex`, `bibtex`, `latexmk`, `pgfplots`, `booktabs`, `natbib`, `hyperref`, `microtype`, `amsmath`, `amsthm`, `geometry`) is used.

Reproduce all statistical calculations, machine-readable outputs, and verification checks from the tracked repository files:

```bash
python3 scripts/analyze_benchmarks.py
python3 scripts/verify_reproduction.py
```

When local LaTeX sources are present on disk, run the full local analysis, PDF rebuild, and verification pipeline via:

```bash
make reproduce
```

## Summary of Verified Results

- **Main supported descriptive claim:** Across the 34 recorded synthetic instances per arm ($68/68$ entries marked `exact_recovered: true`), `parity_locked_hollow_shell` (PLHS) achieved lower mean normalized reported work $`c = \mathrm{total\_ops}/2^{b/2}`$ than `gpr_uniform_negation` (GPR) at every recorded width:
  - **Pooled ($`12{:}10{:}8{:}4`$ sample-size weights):** PLHS $`1.09359\sqrt{W}`$ vs. GPR $`1.41240\sqrt{W}`$ ($`\hat{\Delta}_{\mathrm{pool}} = +0.3188`$, $`-22.57\%`$).
  - **Equal-width ($1/4$ each):** PLHS $`1.1055\sqrt{W}`$ vs. GPR $`1.4501\sqrt{W}`$ ($`\hat{\Delta}_{\mathrm{eq}} = +0.3446`$, $`-23.77\%`$).
- **Conditional uncertainty (working-model independent arms, $`B = 100{,}000`$, seed `20261203`):**
  - PLHS pooled width-stratified percentile bootstrap 95% CI: $[0.920, 1.275]$ (BCa: $[0.926, 1.281]$).
  - $`\Delta_{\mathrm{pool}}`$ width-stratified percentile bootstrap 95% CI: $[+0.0190, +0.6301]$; stratified Welch $t = 1.925$ ($`\nu = 43.0`$, $p = 0.0608$); within-width permutation $p = 0.0541$.
  - **Unverified index-alignment sensitivity:** Because no instance IDs, seeds, or target positions are recorded, pairing is unidentified. Aligning by array index yields negative correlation in three widths and pooled $`r_{\mathrm{idx}} = -0.336`$, inflating SE and shifting the 95% bootstrap CI to $[-0.0322, +0.6830]$ (unstratified paired $`t_{33} = 1.718`$, $p = 0.0952$).
- **Baseline vs. published heuristic constants:** PLHS's 95% CI $[0.920, 1.275]$ contains Zhu et al.'s (2019) 1D asymptotic constant $`1.253\sqrt{W}`$, and finite $W$ sample means from an undocumented instance distribution cannot establish asymptotic improvement over Galbraith-Ruprai ($`1.361\sqrt{W}`$), Zhang-Hu-Xu ($`1.338\sqrt{W}`$), or Zhu et al. ($`1.253\sqrt{W}`$).
- **Methodological safeguards:** The manuscript separates Galbraith-Ruprai (2010), Galbraith-Pollard-Ruprai (2013), Zhang-Hu-Xu (2013), and Zhu et al. (2019); qualifies work-unit and DP-lag accounting; documents three IEEE-754 round-half-to-even median discrepancies; uses contrast-level inverse-variance weighting; separates conditional abstract probability propositions from heuristic conjectures; and reports Clopper-Pearson upper failure bounds ($`8.43\%`$ per arm at 95% confidence for $0/34$ observed failures).

## Preprint and Archive Options Comparison

Comparison based on current official repository policies (checked December 2026):

| Option | Persistent Identifier / DOI | Endorsement and Moderation | Bundled Data and Scripts | Key Fit Considerations |
| :-- | :-- | :-- | :-- | :-- |
| **Zenodo** ([zenodo.org](https://zenodo.org), [help.zenodo.org](https://help.zenodo.org/)) | Mints both **Version DOI** (`10.5281/zenodo.*`) and **Concept DOI** (latest version) via DataCite | Open deposition (no domain endorsement gate); policy/spam enforcement; immutable published snapshots (new versions for substantive changes) | **Native**: up to 50 GB/record; accepts PDF, JSON data, Python scripts, and reproduction metadata together | Best match for an analysis-only empirical audit whose core value is an immutable, citable PDF plus reproducible data/script bundle. Less automatic crypto-community feed visibility than IACR ePrint. |
| **IACR Cryptology ePrint Archive** ([eprint.iacr.org](https://eprint.iacr.org/), [operations](https://eprint.iacr.org/operations.html)) | Persistent `YYYY/NNN` report ID plus versioned archive URLs (no default DataCite dataset DOI; links external DOIs when published) | Fast manual editorial screening for scope, readability, self-containment, and non-empty arguments; **no anonymous submissions** (author name and contact/affiliation required on page 1) | PDF-centric (supplementary archives are secondary rather than first-class DataCite bundles) | High visibility in cryptography; requires real author metadata and explicit license selection. Best used as a companion preprint if cryptology community visibility is desired alongside a Zenodo artifact DOI. |
| **arXiv** ([arxiv.org](https://arxiv.org/), [endorsement](https://info.arxiv.org/help/endorsement.html), [DOI policy](https://info.arxiv.org/help/prep.html)) | Automatic DataCite DOI (`10.48550/arXiv.YYMM.NNNNN`) resolving to latest version | **Strict endorsement policy** (updated late 2025/2026): institutional email alone is no longer sufficient; new submitters to `cs.CR` or `math.ST` need either institutional email plus prior paper ownership in that exact domain, or a **personal endorsement** from an established domain author | LaTeX source plus ancillary files (`anc/`), secondary to manuscript PDF | Broadest academic reach (`math.ST` / `cs.CR`), but the endorsement gate can block independent or first-time domain submitters. |
| **OSF Preprints** ([osf.io/preprints](https://osf.io/preprints/)) | Versioned DOIs minted upon passing moderation | Pre-moderation by community server; COS policies restrict LLM-heavy submissions and bulk DOI minting | Integrates with OSF project storage for code and datasets | No dedicated cryptography community server; pre-moderation criteria vary by community. |
| **HAL** ([hal.science](https://hal.science/)) | Persistent HAL ID (`hal-*`); imports external Crossref/DataCite DOIs | Administrative moderation/quality check against research criteria and copyright policy | Supports full-text plus annex files, primarily oriented toward institutional/French open-archive workflows | Strong archival metadata, but not primarily designed as a standalone DataCite DOI minter for international independent reproducibility packages. |

### Recommended Route

**Recommended single primary route: Zenodo** (release a versioned archive containing `paper/main.pdf`, `data/synthetic_interval_benchmarks.json`, `data/PROVENANCE.md`, `scripts/`, `outputs/summary_metrics.json`, `requirements.txt`, and `Makefile`).

**Rationale:**
1. **Atomic reproducibility and DOI versioning:** Zenodo mints both a permanent Version DOI for the exact audited snapshot and a Concept DOI that automatically tracks future revisions (for example, if seeded independent reruns are added later), keeping the compiled manuscript, numeric records, and verification scripts permanently bound together.
2. **No endorsement friction:** Unlike arXiv's post-2025/2026 endorsement rules for `cs.CR`/`math.ST`, Zenodo allows immediate, policy-compliant archival deposition once licensing and any optional affiliation metadata are finalized.
3. **Composable with future venues:** A Zenodo DOI can be cited cleanly inside an optional later **IACR ePrint** or **arXiv** submission without duplication or version ambiguity.

