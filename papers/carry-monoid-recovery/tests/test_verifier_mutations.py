"""Mutation and soundness tests for the independent zero-PyTorch verifier."""

from __future__ import annotations

import copy
import itertools
import math

import pytest

from carry_monoid.verifier import symbolic_kogge_stone_add, verify_certificate


def _canonical_k3_cert() -> dict:
    # Permuted labeling: 0=P, 1=K, 2=G
    return {
        "schema_version": "carry-monoid-cert-v1",
        "K": 3,
        "encoder_table": [1, 0, 0, 2],  # 00->K(1), 01->P(0), 10->P(0), 11->G(2)
        "init_state": 0,  # P also has carry-out 0!
        "compose_table": [
            [0, 1, 2],  # P o x = x
            [1, 1, 1],  # K o x = K
            [2, 2, 2],  # G o x = G
        ],
        "decoder_table": [
            [0, 1, 1, 0],  # P -> a XOR b
            [0, 1, 1, 0],  # K -> a XOR b
            [1, 0, 0, 1],  # G -> a XOR b XOR 1
        ],
        "margins": {
            "encoder_min_margin": 1.5,
            "compose_reachable_min_margin": 2.0,
            "decoder_reachable_min_margin": 1.2,
            "init_state_min_margin": 0.9,
            "decoder_init_min_margin": 1.2,
        },
    }


def test_valid_permuted_k3_certificate_passes_and_computes_exact_addition() -> None:
    cert = _canonical_k3_cert()
    res = verify_certificate(cert, require_margins=True)
    assert res.passed, res.reasons
    assert res.primary_status == "certified_pass"
    assert res.to_dict()["phi"] == {"0": "P", "1": "K", "2": "G"}

    for W in (1, 2, 3, 4):
        for a, b in itertools.product(range(1 << W), repeat=2):
            assert symbolic_kogge_stone_add(cert, a, b, W) == a + b


def test_boundary_state_outside_reachable_set_is_valid_if_decoder_matches() -> None:
    # K=4 where state 3 is unreachable from encoder, used ONLY as init_state!
    cert = {
        "K": 4,
        "encoder_table": [0, 1, 1, 2],  # 0=K, 1=P, 2=G
        "init_state": 3,  # outside R={0,1,2}
        "compose_table": [
            [0, 0, 0, 3],
            [0, 1, 2, 3],
            [2, 2, 2, 3],
            [3, 3, 3, 3],
        ],
        "decoder_table": [
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [0, 1, 1, 0],  # valid carry-in=0 decoder signature
        ],
    }
    res = verify_certificate(cert, require_margins=False)
    assert res.passed, res.reasons
    assert res.reachable_states == [0, 1, 2]
    for a, b in itertools.product(range(16), repeat=2):
        assert symbolic_kogge_stone_add(cert, a, b, 4) == a + b


def test_raw_nonassociative_magma_with_valid_3state_homomorphism_passes_and_is_exact() -> None:
    # K=4: 0=K, 1=P, 2=G_a, 3=G_b.
    # Make raw table NON-ASSOCIATIVE on {2, 3} while phi(2)=phi(3)=G is an exact homomorphism!
    # Wait: check (3 o 2) o 0 vs 3 o (2 o 0):
    # Let G_a=2, G_b=3:
    #   2 o x = 3 for x in {0,1,3}, 2 o 2 = 2
    #   3 o x = 2 for x in {0,1,2}, 3 o 3 = 3
    # Check: (2 o 0) o 0 = 3 o 0 = 2, whereas 2 o (0 o 0) = 2 o 0 = 3 -> RAW NON-ASSOCIATIVE!
    # Yet phi(2)=phi(3)=G, phi(0)=K, phi(1)=P is a strict magma homomorphism onto M_carry!
    cert = {
        "K": 4,
        "encoder_table": [0, 1, 1, 2],  # 0->K, 1->P, 2->G_a; 2 o 0 = 3 makes 3 reachable!
        "init_state": 0,
        "compose_table": [
            [0, 0, 0, 0],  # K o x = K
            [0, 1, 2, 3],  # P o x = x
            [3, 3, 2, 3],  # G_a o x in {G_a, G_b}
            [2, 2, 2, 3],  # G_b o x in {G_a, G_b}
        ],
        "decoder_table": [
            [0, 1, 1, 0],  # K -> 0
            [0, 1, 1, 0],  # P -> 0
            [1, 0, 0, 1],  # G_a -> 1
            [1, 0, 0, 1],  # G_b -> 1
        ],
    }
    res = verify_certificate(cert, require_margins=False)
    assert res.passed, res.reasons
    assert res.reachable_states == [0, 1, 2, 3]
    assert res.raw_assoc_hits < res.raw_assoc_total  # strictly non-associative raw magma!
    assert res.congruence_classes == 3
    assert res.quotient_assoc_hits == 27
    # Still computes exact addition at every width!
    for W in (1, 2, 3, 4):
        for a, b in itertools.product(range(1 << W), repeat=2):
            assert symbolic_kogge_stone_add(cert, a, b, W) == a + b
    # Check 256-bit stress
    x = (1 << 255) - 1
    y = (1 << 255) + 123456789
    assert symbolic_kogge_stone_add(cert, x, y, 256) == x + y


def test_mutation_swap_K_and_G_rejected() -> None:
    # Swapping K and G in encoder while keeping the SAME abstractly isomorphic Cayley table!
    cert = _canonical_k3_cert()
    cert["encoder_table"] = [2, 0, 0, 1]  # 00->2, 11->1 (swapped K and G!)
    res = verify_certificate(cert, require_margins=True)
    # Abstract table is STILL isomorphic to M_carry, yet decoder contract MUST catch it!
    assert res.abstract_iso_kpg is True
    assert res.passed is False
    assert res.checks["decoder_contract"] is False


def test_mutation_reverse_compose_operands_rejected() -> None:
    # Transpose compose_table (lo o hi instead of hi o lo) -> right-zero instead of left-zero!
    cert = _canonical_k3_cert()
    tbl = cert["compose_table"]
    cert["compose_table"] = [[tbl[l][h] for l in range(3)] for h in range(3)]
    res = verify_certificate(cert, require_margins=True)
    assert res.passed is False
    assert res.checks["homomorphism_contract"] is False


def test_mutation_corrupt_encoder_collision_rejected() -> None:
    cert = _canonical_k3_cert()
    cert["encoder_table"][0] = 0  # 00 and 01 collide
    res = verify_certificate(cert, require_margins=True)
    assert res.passed is False
    assert res.primary_status == "encoder_collision"


def test_mutation_corrupt_single_reachable_table_entry_rejected() -> None:
    cert = _canonical_k3_cert()
    cert["compose_table"][1][2] = 2  # K o G wrongly becomes G
    res = verify_certificate(cert, require_margins=True)
    assert res.passed is False
    assert res.primary_status == "homomorphism_failure"


def test_mutation_corrupt_single_decoder_bit_rejected() -> None:
    cert = _canonical_k3_cert()
    cert["decoder_table"][2][3] ^= 1  # flip G on (1,1)
    res = verify_certificate(cert, require_margins=True)
    assert res.passed is False
    assert res.primary_status == "decoder_contract_failure"


def test_mutation_corrupt_boundary_state_rejected() -> None:
    cert = _canonical_k3_cert()
    cert["init_state"] = 2  # G has carry-in=1 at bit 0!
    res = verify_certificate(cert, require_margins=True)
    assert res.passed is False
    assert res.primary_status == "boundary_contract_failure"


@pytest.mark.parametrize("bad_val", [0.0, -0.01, float("nan"), float("inf")])
def test_mutation_zero_or_nonfinite_margin_rejected(bad_val: float) -> None:
    cert = copy.deepcopy(_canonical_k3_cert())
    cert["margins"]["compose_reachable_min_margin"] = bad_val
    res = verify_certificate(cert, require_margins=True, min_margin_threshold=0.0)
    assert res.passed is False
    assert res.primary_status == "margin_or_tie_failure"
