"""Audit of the historical Track 3B snapshot from the preliminary reference script."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .verifier import (
    BIT_PAIRS,
    REF_CAYLEY,
    REF_ENC_BY_PAIR,
    REF_NAMES,
    check_abstract_kpg_iso,
    check_associativity,
    compute_reachable_states,
    verify_certificate,
)


def audit_historical_snapshot(snapshot_path: Path) -> dict[str, Any]:
    """Audit what the historical Track 3B JSON actually certifies vs omits.

    Crucially, the historical JSON did NOT save `decoder_table` or logits/margins!
    Therefore, from the historical JSON alone, one can check encoder consistency and
    homomorphism on (R, compose_table), but CANNOT independently verify the decoder
    contract, boundary contract, or tie-free margins without re-running or loading a checkpoint.
    """
    raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
    part3b = raw["part_3b_minimal_state_discovery"]
    entries: dict[str, Any] = {}

    for k_label, rec in part3b.items():
        ac = rec["automaton_certificate"]
        K = ac["K_capacity"]
        enc = ac["encoder_states_00_01_10_11"]
        tbl = ac["cayley_table"]
        init_s = ac["init_state"]

        reach = compute_reachable_states(enc, tbl)
        assoc_hits, assoc_tot = check_associativity(reach, tbl)

        # Check encoder + homomorphism without decoder_table (since decoder_table was omitted!)
        phi: dict[int, int] = {}
        enc_ok = True
        for pair_idx, ref_val in enumerate(REF_ENC_BY_PAIR):
            st = enc[pair_idx]
            if st in phi and phi[st] != ref_val:
                enc_ok = False
            else:
                phi[st] = ref_val

        homo_ok = enc_ok
        if enc_ok:
            changed = True
            while changed and homo_ok:
                changed = False
                for h in list(phi.keys()):
                    for l in list(phi.keys()):
                        nxt = tbl[h][l]
                        exp = REF_CAYLEY[phi[h]][phi[l]]
                        if nxt not in phi:
                            phi[nxt] = exp
                            changed = True
                        elif phi[nxt] != exp:
                            homo_ok = False
                            break
                    if not homo_ok:
                        break
            if homo_ok:
                homo_ok = set(phi.keys()) == set(reach) and all(
                    phi[tbl[h][l]] == REF_CAYLEY[phi[h]][phi[l]] for h in reach for l in reach
                )

        # Check whether raw reachable table is a monoid (has a two-sided identity) vs semigroup
        identities = [
            e for e in reach if all(tbl[e][x] == x and tbl[x][e] == x for x in reach)
        ]

        entries[k_label] = {
            "K": K,
            "restart_used": rec["restart_used"],
            "W256_exact_reported": rec["eval_zero_shot"]["W256_exact"],
            "W256_ripple_kill_reported": rec["eval_zero_shot"]["W256_ripple_kill_exact"],
            "reported_iso_KPG": ac["isomorphic_to_KPG_monoid"],
            "reachable_states": reach,
            "raw_assoc": f"{assoc_hits}/{assoc_tot}",
            "raw_has_two_sided_identity": len(identities) > 0,
            "raw_identities": identities,
            "init_state": init_s,
            "init_state_phi_if_in_R": REF_NAMES[phi[init_s]] if (homo_ok and init_s in phi) else None,
            "encoder_consistent": enc_ok,
            "homomorphism_on_R_verified": homo_ok,
            "derived_phi": {str(k): REF_NAMES[v] for k, v in sorted(phi.items())} if homo_ok else None,
            "decoder_table_present_in_snapshot": False,
            "margins_present_in_snapshot": False,
            "full_certificate_verifiable_from_snapshot_alone": False,
            "note": (
                "Historical JSON omits decoder_table and logit margins, and used W256 restart selection; "
                "homomorphism on R holds for K=3,4,5, while K=5 raw reachable set {0,2,3,4} is a 4-state "
                "semigroup without two-sided identity (0*4=2!=4) whose quotient collapses to M_carry."
                if K in (3, 4, 5)
                else "K=2 cannot represent M_carry (encoder collides K and P into state 1)."
            ),
        }

    try:
        rel_snap = str(snapshot_path.resolve().relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        rel_snap = snapshot_path.name

    return {
        "provenance_snapshot": rel_snap,
        "part_3a_summary": {
            "note": "Track 3A certifies separately step/state-supervised checkpoints (PrefixScanCell.pt 49/49, MontgomeryCSACell.pt 32/32 = 81/81); excluded from sum-bit-only recovery claim.",
            "backends_recorded": sorted(raw["part_3a_finite_certificates"].keys()),
        },
        "part_3b_historical_audit": entries,
    }
