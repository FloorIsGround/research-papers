"""Carry Monoid Recovery: end-to-end sum-bit supervised recovery and finite verification."""

from .model import KStatePrefixScanAdder, TrainConfig, bits_to_ints, ints_to_bits
from .verifier import VerificationResult, symbolic_kogge_stone_add, verify_certificate

__all__ = [
    "KStatePrefixScanAdder",
    "TrainConfig",
    "VerificationResult",
    "bits_to_ints",
    "ints_to_bits",
    "symbolic_kogge_stone_add",
    "verify_certificate",
]
