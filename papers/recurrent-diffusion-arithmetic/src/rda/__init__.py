"""Standalone package for Recurrent Diffusion Arithmetic (Stages 1–2 study)."""

from rda.model import LoopedCarryConfig, LoopedCarryDiffusion, audit_zero_leakage, parameter_digest
from rda.stats import clopper_pearson_ci, exact_mcnemar_p, wilson_ci

__all__ = [
    "LoopedCarryConfig",
    "LoopedCarryDiffusion",
    "audit_zero_leakage",
    "parameter_digest",
    "clopper_pearson_ci",
    "wilson_ci",
    "exact_mcnemar_p",
]
