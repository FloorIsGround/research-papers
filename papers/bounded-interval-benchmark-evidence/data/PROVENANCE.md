# Data Provenance and Scope Boundaries

## Authorized Source Materials

This standalone repository contains **analysis-only numeric observations** extracted verbatim from a single authorized section of an existing read-only research record:

- **Source JSON file (relative identifier):** `runs/cuda_ceiling/cuda_ec_variational_kangaroo.json`
  - **Full source JSON SHA-256:** `b73fb5dab88fdc5f40c3f88c17701a03da3d94343d421448e682aeb25c50b0de`
  - **Extracted section:** `synthetic_interval_benchmarks` only (`4` widths x `2` arms, `34` synthetic instances per arm, `68` total recorded runs).
  - **Excluded sections (not imported):** `kernel_resources`, `parity_gate`, `walk_throughput`.
- **Source summary excerpt (relative identifier):** `RESULTS.md`, lines `300-311` only.
  - **Excerpt SHA-256:** `9668dcc7724edcb4c31cfd2edf5f26364726efd9582469d18fe5e0f1dddac4fc`

## Scope Exclusions

To maintain strict analysis-only scope, this repository deliberately excludes:
1. Key-recovery software, walk implementations, GPU/C++ kernels, and build scripts.
2. Low-level implementation or optimization details.
3. Reruns of recovery workflows or benchmark harnesses.
4. Any work on public targets, external keys, or real-world instances.

## Provenance and Integrity Caveats

- The SHA-256 digests above certify exact byte-level identity against the read-only source files at extraction time; they do **not** independently establish experimental authenticity, absence of excluded or failed runs, or correctness of the upstream operation counter.
- The extracted `synthetic_interval_benchmarks` object contains **no** instance identifiers, RNG seeds, target offsets or distributions, wall-clock timestamps, execution ordering, walker counts, jump-table specifications, hardware identifiers, or software commit hashes.
- Consequently, cross-arm run pairing, within-arm independence, and representativeness of the recorded synthetic instances cannot be verified from the data alone.
