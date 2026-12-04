"""Standalone, zero-PyTorch verifier for finite carry-monoid addition certificates.

This module intentionally depends ONLY on the Python standard library so that any
published certificate JSON can be verified independently of PyTorch, GPU kernels, or
the extraction code.

Reference carry-transfer monoid M_carry = ({K=0, P=1, G=2}, o):
  K(c) = 0  (kill / reset-to-0)
  P(c) = c  (propagate / identity)
  G(c) = 1  (generate / reset-to-1)
Composition convention: (h o l)(c) = h(l(c)) ("higher segment acts after lower segment").
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Canonical reference state IDs: K=0, P=1, G=2
REF_K, REF_P, REF_G = 0, 1, 2
REF_NAMES = {REF_K: "K", REF_P: "P", REF_G: "G"}

# Bit-pair ordering: index 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
BIT_PAIRS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
REF_ENC_BY_PAIR: tuple[int, int, int, int] = (REF_K, REF_P, REF_P, REF_G)

# Reference Cayley table REF_CAYLEY[hi][lo] = hi o lo
REF_CAYLEY: tuple[tuple[int, int, int], ...] = (
    (REF_K, REF_K, REF_K),  # K o x = K
    (REF_K, REF_P, REF_G),  # P o x = x
    (REF_G, REF_G, REF_G),  # G o x = G
)


def ref_carry_out(ref_state: int) -> int:
    """Apply transfer function phi(s) to carry-in 0: K(0)=0, P(0)=0, G(0)=1."""
    if ref_state == REF_G:
        return 1
    if ref_state in (REF_K, REF_P):
        return 0
    raise ValueError(f"Invalid reference state: {ref_state}")


def compute_reachable_states(encoder_table: list[int], compose_table: list[list[int]]) -> list[int]:
    """Closure of {E(a,b) : (a,b) in {0,1}^2} under binary composition T(hi, lo)."""
    reach = set(encoder_table)
    changed = True
    while changed:
        changed = False
        snapshot = list(reach)
        for h in snapshot:
            for l in snapshot:
                nxt = compose_table[h][l]
                if nxt not in reach:
                    reach.add(nxt)
                    changed = True
    return sorted(reach)


def coarsest_decoder_congruence(
    reach: list[int],
    compose_table: list[list[int]],
    decoder_table: list[list[int]],
) -> tuple[dict[int, int], list[list[int]]]:
    """Compute coarsest two-sided congruence on finite magma (reach, compose_table)
    refining decoder equivalence (two states share a class only if they have identical
    4-bit decoder outputs and identical left/right class transitions on reach).
    """
    part: dict[int, int] = {}
    sigs_seen: dict[tuple[int, ...], int] = {}
    for s in reach:
        sg = tuple(decoder_table[s])
        if sg not in sigs_seen:
            sigs_seen[sg] = len(sigs_seen)
        part[s] = sigs_seen[sg]

    for _ in range(len(reach) + 2):
        new_sigs: dict[Any, int] = {}
        new_part: dict[int, int] = {}
        for s in reach:
            sg = (
                part[s],
                tuple(part[compose_table[h][s]] for h in reach),
                tuple(part[compose_table[s][l]] for l in reach),
            )
            if sg not in new_sigs:
                new_sigs[sg] = len(new_sigs)
            new_part[s] = new_sigs[sg]
        if len(set(new_part.values())) == len(set(part.values())):
            break
        part = new_part

    n_cls = len(set(part.values()))
    rep_for_cls: dict[int, int] = {}
    for s in reach:
        rep_for_cls.setdefault(part[s], s)
    q_tbl = [
        [part[compose_table[rep_for_cls[h]][rep_for_cls[l]]] for l in range(n_cls)]
        for h in range(n_cls)
    ]
    return part, q_tbl


def check_associativity(states: list[int], table: list[list[int]]) -> tuple[int, int]:
    """Count associative triples (a * b) * c == a * (b * c) over states."""
    hits = 0
    total = len(states) ** 3
    for a in states:
        for b in states:
            ab = table[a][b]
            for c in states:
                if table[ab][c] == table[a][table[b][c]]:
                    hits += 1
    return hits, total


def check_abstract_kpg_iso(q_tbl: list[list[int]]) -> bool:
    """Check whether a 3x3 table is abstractly isomorphic to M_carry (up to permutation)."""
    if len(q_tbl) != 3 or any(len(row) != 3 for row in q_tbl):
        return False
    perms = (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    )
    for perm in perms:
        if all(
            q_tbl[perm[h]][perm[l]] == perm[REF_CAYLEY[h][l]]
            for h in range(3)
            for l in range(3)
        ):
            return True
    return False


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    checks: dict[str, bool]
    phi: dict[int, int] | None
    reachable_states: list[int]
    raw_assoc_hits: int
    raw_assoc_total: int
    congruence_classes: int
    quotient_table: list[list[int]]
    quotient_assoc_hits: int
    quotient_assoc_total: int
    abstract_iso_kpg: bool
    primary_status: str
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": dict(self.checks),
            "phi": None if self.phi is None else {str(k): REF_NAMES[v] for k, v in sorted(self.phi.items())},
            "reachable_states": list(self.reachable_states),
            "raw_assoc": f"{self.raw_assoc_hits}/{self.raw_assoc_total}",
            "raw_assoc_exact": self.raw_assoc_hits == self.raw_assoc_total,
            "congruence_classes": self.congruence_classes,
            "quotient_table": self.quotient_table,
            "quotient_assoc": f"{self.quotient_assoc_hits}/{self.quotient_assoc_total}",
            "abstract_iso_kpg": self.abstract_iso_kpg,
            "primary_status": self.primary_status,
            "reasons": list(self.reasons),
        }


def _validate_structure(cert: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    K = cert.get("K")
    if not isinstance(K, int) or K < 2:
        return [f"Invalid K={K!r}"]

    enc = cert.get("encoder_table")
    if not isinstance(enc, list) or len(enc) != 4 or any(not isinstance(s, int) or not (0 <= s < K) for s in enc):
        errors.append("encoder_table must be a list of 4 state indices in [0, K)")

    tbl = cert.get("compose_table")
    if (
        not isinstance(tbl, list)
        or len(tbl) != K
        or any(
            not isinstance(row, list)
            or len(row) != K
            or any(not isinstance(v, int) or not (0 <= v < K) for v in row)
            for row in tbl
        )
    ):
        errors.append("compose_table must be a K x K matrix of state indices in [0, K)")

    dec = cert.get("decoder_table")
    if (
        not isinstance(dec, list)
        or len(dec) != K
        or any(
            not isinstance(row, list)
            or len(row) != 4
            or any(v not in (0, 1) for v in row)
            for row in dec
        )
    ):
        errors.append("decoder_table must be a K x 4 matrix of bits in {0, 1}")

    init_s = cert.get("init_state")
    if not isinstance(init_s, int) or not (0 <= init_s < K):
        errors.append("init_state must be an integer state index in [0, K)")

    return errors


def _check_margins(cert: dict[str, Any], min_margin_threshold: float) -> tuple[bool, list[str]]:
    margins = cert.get("margins")
    if margins is None:
        return True, []  # Symbolic-only certificate without neural margins
    if not isinstance(margins, dict):
        return False, ["margins field must be a dict if present"]
    reasons: list[str] = []
    required_keys = (
        "encoder_min_margin",
        "compose_reachable_min_margin",
        "decoder_reachable_min_margin",
        "init_state_min_margin",
        "decoder_init_min_margin",
    )
    for k in required_keys:
        val = margins.get(k)
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            reasons.append(f"non-finite or missing margin: {k}={val!r}")
        elif val <= min_margin_threshold:
            reasons.append(f"margin below threshold ({min_margin_threshold}): {k}={val}")
    return len(reasons) == 0, reasons


def verify_certificate(
    cert: dict[str, Any],
    *,
    require_margins: bool = False,
    min_margin_threshold: float = 0.0,
) -> VerificationResult:
    """Independently verify the finite homomorphism certificate for width-universal addition.

    Constructs the unique candidate homomorphism phi: R -> {K, P, G} forced by the
    encoder contract and exhaustively checks:
      1. Closure R of {E(a,b)} under T.
      2. Encoder contract: phi(E(0,0))=K, phi(E(0,1))=phi(E(1,0))=P, phi(E(1,1))=G
         (and well-definedness on E: distinct reference classes cannot collide).
      3. Homomorphism contract on ALL pairs (h, l) in R^2: phi(T(h,l)) == phi(h) o phi(l).
      4. Decoder contract on ALL (a, b) in {0,1}^2 and ALL s in R:
         D(a, b, s) == a XOR b XOR phi(s)(0).
      5. Boundary contract on ALL (a, b) in {0,1}^2:
         D(a, b, s_init) == a XOR b.
      6. Optional numerical tie-freedom / finite margin check on extracted logits.
    """
    struct_errors = _validate_structure(cert)
    if struct_errors:
        return VerificationResult(
            passed=False,
            checks={"structure": False},
            phi=None,
            reachable_states=[],
            raw_assoc_hits=0,
            raw_assoc_total=0,
            congruence_classes=0,
            quotient_table=[],
            quotient_assoc_hits=0,
            quotient_assoc_total=0,
            abstract_iso_kpg=False,
            primary_status="malformed_certificate",
            reasons=struct_errors,
        )

    enc: list[int] = cert["encoder_table"]
    tbl: list[list[int]] = cert["compose_table"]
    dec: list[list[int]] = cert["decoder_table"]
    init_s: int = cert["init_state"]

    reach = compute_reachable_states(enc, tbl)
    raw_assoc_hits, raw_assoc_total = check_associativity(reach, tbl)
    part, q_tbl = coarsest_decoder_congruence(reach, tbl, dec)
    n_cls = len(q_tbl)
    q_assoc_hits, q_assoc_total = check_associativity(list(range(n_cls)), q_tbl)
    abstract_iso = check_abstract_kpg_iso(q_tbl)

    reasons: list[str] = []

    # Step 1: Check encoder contract consistency & propagate phi over all of R by BFS
    phi: dict[int, int] = {}
    encoder_consistent = True
    for pair_idx, ref_val in enumerate(REF_ENC_BY_PAIR):
        st = enc[pair_idx]
        if st in phi and phi[st] != ref_val:
            encoder_consistent = False
            reasons.append(
                f"encoder collision: state {st} assigned both {REF_NAMES[phi[st]]} and {REF_NAMES[ref_val]}"
            )
        else:
            phi[st] = ref_val

    homomorphism_ok = encoder_consistent
    if encoder_consistent:
        # Propagate phi(T(h,l)) = phi(h) o phi(l) to all reachable states; any conflict fails homomorphism!
        changed = True
        while changed and homomorphism_ok:
            changed = False
            known = list(phi.keys())
            for h in known:
                for l in known:
                    nxt = tbl[h][l]
                    expected = REF_CAYLEY[phi[h]][phi[l]]
                    if nxt not in phi:
                        phi[nxt] = expected
                        changed = True
                    elif phi[nxt] != expected:
                        homomorphism_ok = False
                        reasons.append(
                            f"homomorphism violation: T({h},{l})={nxt} has phi={REF_NAMES[phi[nxt]]}, "
                            f"expected {REF_NAMES[phi[h]]} o {REF_NAMES[phi[l]]} = {REF_NAMES[expected]}"
                        )
                        break
                if not homomorphism_ok:
                    break

    # Explicitly verify phi covers all of R and holds on EVERY (h, l) in R^2
    if homomorphism_ok:
        if set(phi.keys()) != set(reach):
            homomorphism_ok = False
            reasons.append("phi did not cover all reachable states")
        else:
            for h in reach:
                for l in reach:
                    if phi[tbl[h][l]] != REF_CAYLEY[phi[h]][phi[l]]:
                        homomorphism_ok = False
                        reasons.append(
                            f"homomorphism check failed on reachable pair ({h}, {l})"
                        )
                        break
                if not homomorphism_ok:
                    break

    # If a claimed phi was provided in the certificate, verify exact agreement
    claimed_phi = cert.get("claimed_phi")
    claimed_phi_ok = True
    if claimed_phi is not None and homomorphism_ok:
        inv_names = {v: k for k, v in REF_NAMES.items()}
        for s in reach:
            val = claimed_phi.get(str(s))
            if val not in inv_names or inv_names[val] != phi[s]:
                claimed_phi_ok = False
                reasons.append(f"claimed_phi mismatch on state {s}: claimed={val!r}, derived={REF_NAMES[phi[s]]}")

    # Step 2: Check decoder contract on ALL (a, b) in {0,1}^2 and ALL s in R
    decoder_ok = homomorphism_ok
    if homomorphism_ok:
        for s in reach:
            c_in = ref_carry_out(phi[s])
            for pair_idx, (a_bit, b_bit) in enumerate(BIT_PAIRS):
                expected_bit = a_bit ^ b_bit ^ c_in
                if dec[s][pair_idx] != expected_bit:
                    decoder_ok = False
                    reasons.append(
                        f"decoder violation on state {s} (phi={REF_NAMES[phi[s]]}), pair {(a_bit, b_bit)}: "
                        f"got {dec[s][pair_idx]}, expected {expected_bit}"
                    )

    # Step 3: Check boundary contract on ALL (a, b) in {0,1}^2 (init_state need not lie in R)
    boundary_ok = True
    for pair_idx, (a_bit, b_bit) in enumerate(BIT_PAIRS):
        expected_bit = a_bit ^ b_bit
        if dec[init_s][pair_idx] != expected_bit:
            boundary_ok = False
            reasons.append(
                f"boundary violation on init_state={init_s}, pair {(a_bit, b_bit)}: "
                f"got {dec[init_s][pair_idx]}, expected {expected_bit}"
            )

    # Step 4: Check margins if present or required
    if require_margins and cert.get("margins") is None:
        margins_ok = False
        reasons.append("margins required but missing")
    else:
        margins_ok, margin_reasons = _check_margins(cert, min_margin_threshold)
        reasons.extend(margin_reasons)

    # Step 5: Verify coarsest congruence agreement (sanity cross-check)
    congruence_ok = (n_cls == 3 and q_assoc_hits == 27 and abstract_iso)

    checks = {
        "structure": True,
        "encoder_contract": encoder_consistent,
        "homomorphism_contract": homomorphism_ok,
        "claimed_phi_match": claimed_phi_ok,
        "decoder_contract": decoder_ok,
        "boundary_contract": boundary_ok,
        "congruence_3state_kpg": congruence_ok,
        "margins_tie_free": margins_ok,
    }
    passed = all(checks.values())

    # Primary failure classification (mutually exclusive, ordered by algebraic causality)
    if passed:
        primary_status = "certified_pass"
    elif not margins_ok and all(v for k, v in checks.items() if k != "margins_tie_free"):
        primary_status = "margin_or_tie_failure"
    elif not encoder_consistent:
        primary_status = "encoder_collision"
    elif not homomorphism_ok:
        primary_status = "homomorphism_failure"
    elif not decoder_ok:
        primary_status = "decoder_contract_failure"
    elif not boundary_ok:
        primary_status = "boundary_contract_failure"
    else:
        primary_status = "other_contract_failure"

    return VerificationResult(
        passed=passed,
        checks=checks,
        phi=phi if homomorphism_ok else None,
        reachable_states=reach,
        raw_assoc_hits=raw_assoc_hits,
        raw_assoc_total=raw_assoc_total,
        congruence_classes=n_cls,
        quotient_table=q_tbl,
        quotient_assoc_hits=q_assoc_hits,
        quotient_assoc_total=q_assoc_total,
        abstract_iso_kpg=abstract_iso,
        primary_status=primary_status,
        reasons=reasons,
    )


def symbolic_kogge_stone_add(cert: dict[str, Any], a: int, b: int, width: int) -> int:
    """Execute exact W-bit addition using ONLY the discrete lookup tables in ``cert``."""
    enc: list[int] = cert["encoder_table"]
    tbl: list[list[int]] = cert["compose_table"]
    dec: list[list[int]] = cert["decoder_table"]
    init_s: int = cert["init_state"]

    L = width + 1
    a_bits = [(a >> i) & 1 for i in range(L)]
    b_bits = [(b >> i) & 1 for i in range(L)]
    pair_ids = [(a_bits[i] << 1) | b_bits[i] for i in range(L)]

    state = [enc[p] for p in pair_ids]
    offset = 1
    while offset < L:
        nxt = state[:offset] + [tbl[state[i]][state[i - offset]] for i in range(offset, L)]
        state = nxt
        offset *= 2

    incoming = [init_s] + state[:-1]
    out_val = 0
    for i in range(L):
        bit = dec[incoming[i]][pair_ids[i]]
        if bit:
            out_val |= 1 << i
    return out_val


def certificate_sha256(cert: dict[str, Any]) -> str:
    canonical = json.dumps(cert, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_certificate_file(path: Path, *, require_margins: bool = False) -> VerificationResult:
    data = json.loads(path.read_text(encoding="utf-8"))
    return verify_certificate(data, require_margins=require_margins)


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Independent zero-PyTorch carry-monoid certificate verifier.")
    parser.add_argument("cert_json", type=Path, help="Path to certificate JSON file.")
    parser.add_argument("--require-margins", action="store_true", help="Require strictly positive finite margins.")
    args = parser.parse_args()
    res = verify_certificate_file(args.cert_json, require_margins=args.require_margins)
    print(json.dumps(res.to_dict(), indent=2))
    sys.exit(0 if res.passed else 1)
