# Source Provenance, Missing Data Inventory, and Limitations

## 1. Source Provenance

All audited inputs originate read-only from the upstream Stage 3 experimental snapshot:

- **Git HEAD Commit:** `54ae69f6597e47c746beab677618de7b84293531`
- **Working-Tree Status at Capture:** `RESULTS.md`, `runs/stage3/*`, and `src/ec_looped_diffusion/*` were untracked/uncommitted in the upstream snapshot at capture time. All files are pinned cryptographically by SHA-256 in `data/PROVENANCE.json`.

### Minimal Aggregate Inputs Copied Verbatim into `data/`

| Local File | Source Relative Path | Bytes | SHA-256 |
|---|---|---:|---|
| `data/stage3_results.json` | `runs/stage3/stage3_results.json` | 10,170 | `2b9e6684d92790cddcaa1332228397100404ca541d4f5fc454fc3e58ae6d7929` |
| `data/stage3_audit.json` | `runs/stage3/stage3_audit.json` | 2,642 | `34a5958b7d0296422e47211092319c40adaebd847e255fb98c30d14075ed8eb0` |

### Read-Only Inspected Reference Files (Not Redistributed Here)

| Source Relative Path | SHA-256 | Role in Audit |
|---|---|---|
| `RESULTS.md` (lines 1-16, 71-99) | `115b3bb98edf4dcaef1b3c6dd5dcf3d78a82510b983999c13829202cd952ee65` | Recorded Stage 3 claims audited |
| `src/ec_looped_diffusion/stage3_dlp_probes.py` | `82d5cc30ca16770f8c7f8c265778baf76407a4d9bab52b94d0924ad35fcd56d3` | Probe definitions, training setup, control inputs |
| `src/ec_looped_diffusion/stage3_audit_patch.py` | `8a89abcd03010b52bbbf2065c7dd7bec96e83449a631605197112e3dba811017` | `w=10` bit audit and Probe 3 same-`(p,G)` control |
| `src/ec_looped_diffusion/curves.py` | `771ceaf85053aa3e0becc7ca4cbfa5e4fb96fe85b82b6527aa6c4179643d0352` | Prime-order and even-order curve generation rules |
| `src/ec_looped_diffusion/model.py` | `22d8a75f68199c6445c30b2facadda8a2289a7a8fe37e544567932156bf7ab6b` | `denoise_predict` one-pass all-masked behavior |

No model checkpoints (`joint_ladder.pt`), model training code, or scalar-recovery/prediction workflows are included in this repository.

## 2. Explicit Inventory of Missing Data and Unreproducible Metrics

The saved run artifacts omit the following instance-level and checkpoint records:

1. **Per-instance predictions, logits, and ground-truth labels `(p, n, G, Q, k, y_hat, p_hat)`** across all five probes, blocking paired McNemar tests, paired log-loss comparisons, calibration curves, and exact tie-rate audits.
2. **Per-curve identifiers per evaluation instance**, blocking curve-clustered standard errors and between-curve generalization inference (critical given only 2, 4, 3, and 30 held-out prime-order curves across `w = 10, 12, 14, 16`).
3. **Per-bit accuracies and empirical marginals** for `w = 12, 14, 16` (`hard_prime_unseen`) and all widths of `null_shuffled`, `null_untrained`, `positive_control_smooth`, and `memorization_alarm_12b` (only `w = 10` hard prime appears in `stage3_audit.json`).
4. **Probe 2 per-instance `(ll_true, ll_alt)` scores, tie counts, and per-bit `M_x` accuracies**, blocking paired `unknown_k` vs `known_k_lsb` tests and MSB-excluded `M_x` bit accuracy.
5. **Probe 3 per-point hidden vectors and residuals**, blocking confidence intervals on raw and anchor-differenced excess $`R^2`$.
6. **Probe 4 per-trial step counts, censoring logs, and per-walk 16-bucket visitation tables**, blocking reproduction of bootstrap CIs for $`\alpha`$ and survival analysis of the unsolved `w = 16` neural trial.
7. **Probe 5 per-trial scalar ranks, tie counts, and subgroup orders $`d_i`$**, blocking reproduction of bootstrap CIs for $`\alpha`$ and paired Wilcoxon/sign tests.
8. **Saved checkpoints and training logs** for `Null_ShuffledK`, `untrained_model`, `pos_model`, and `mem_model`.

## 3. Bounded Scope and Limitations

- **Toy-width bounded null:** Any absence of statistically compelling signal is strictly bounded to $`b \in \{10, 12, 14, 16\}`$, the single $`3.65\mathrm{M}`$-parameter `LoopedCarryDiffusion` checkpoint trained for 4,000 steps, and one-pass all-masked inference (`iterative_steps=1, refine_steps=0`).
- **Not a complexity lower bound:** Non-rejection at $N=1000$ (idealized single-test 80% power MDE $`\approx 4.42`$ pp; clustered power strictly lower) does not establish equivalence to random chance or a cryptographic complexity obstruction.
- **Tier-2 input reconstruction caveat:** While `scripts/verify_propositions_and_inputs.py` reproduces 16/16 independent saved input fingerprints (`w=10` 10 bit marginals plus 6 Probe 5 `expected_random_rank` values) to the last saved decimal, it verifies the deterministic input generator specification under Python's `random.Random`/`blake2b` rather than reading a logged per-instance export.
