# Provenance & Source Audit

## Upstream Exploratory Origin

This standalone repository re-implements and audits exploratory Track 3 experiments from an earlier neural arithmetic codebase (`track3_finite_cert_and_minimal_state.py` and `track3_finite_cert_and_minimal_state.json`).

- **Snapshot preserved locally:**
  `data/provenance/track3_historical_snapshot.json` (verbatim copy of the historical Track 3 JSON, retained strictly as an exploratory reference and never pooled with the new predeclared independent-seed experiments).

## Distinction Between Track 3A and Track 3B

The upstream script contained two fundamentally different regimes that must not be conflated:

1. **Track 3A (Separately State-Supervised Checkpoints, Out of Main Claim):**
   Certifies two previously saved checkpoints (`PrefixScanCell.pt` and `MontgomeryCSACell.pt`) that were trained with explicit intermediate teacher supervision (`ExactReferencePrefixScan` and `_exact_mont_trace`), supplying ground-truth 3-state carry labels, half-bits, compose-cell targets, and CSA intermediate bits. Track 3A verifies 49/49 discrete local decisions for `PrefixScanCell` and 32/32 for `MontgomeryCSACell` (81/81 combined).
2. **Track 3B (End-to-End Sum-Bit Supervised $K$-State Scan Adder, Primary Focus):**
   Trains `UnsupervisedKStateScanAdder` from random initialization using *only* end-to-end binary cross-entropy on the $W+1$ output sum bits of $a+b$ for short bit-widths ($`W \le 12`$), with zero intermediate carry-state supervision and zero compose-cell teacher loss.

## Methodological & Verification Issues Audited in Upstream Track 3B

Code audit of the upstream Track 3B script identified four concrete issues that this standalone repository resolves:

1. **Test-Set Restart Selection Bias (`W256` peeking):**
   The upstream `train_and_eval_k_state` loop ran up to 5 restarts (`n_restarts = 2` for $K=2$, `5` for $`K \in \{3,4,5\}`$), evaluated every restart on `W256_acc`, `W256_ripple_kill_exact`, and `isomorphic_to_KPG_monoid`, selected the best restart by `W256_acc`, and broke early on success. In the upstream JSON, $K=3$ succeeded only on `restart_used = 2` (hiding two failed restarts).
2. **Selection vs. Early-Break Logic Bug:**
   `best_res` was updated only when `accs["W256_acc"] > best_res["eval_zero_shot"]["W256_acc"]` (strict inequality on rounded accuracy), whereas the `break` condition checked the *current* candidate's W256 accuracy, stress accuracy, and isomorphism. Thus an earlier candidate with equal rounded `W256_acc` that failed stress or isomorphism could be returned even after a later candidate triggered `break`.
3. **Incomplete Certificate (`isomorphic_to_KPG_monoid` only):**
   Checking abstract $`3 \times 3`$ isomorphism of the quotient Cayley table does not certify addition correctness: it leaves the $`K \leftrightarrow G`$ monoid automorphism unresolved, does not check the encoder mapping $`(0,0)\mapsto K`$, $`(0,1),(1,0)\mapsto P`$, $`(1,1)\mapsto G`$, does not verify the decoder outputs $`a \oplus b \oplus \phi(s)(0)`$ for all reachable states $s$, does not check the boundary state $`s_{\mathrm{init}}`$ decoder contract, and does not verify margins or tie-freedom.
4. **Docstring vs. Implementation Discrepancies:**
   The upstream docstring described a "Straight-Through bottleneck", whereas training passed `hard_ste=False` (deterministic temperature-annealed softmax $`\tau: 1.2 \to 0.12`$ with no Gumbel noise and no STE), and the returned bottleneck entropy `ent_sum` was discarded (`_ent`) rather than added to the loss.
