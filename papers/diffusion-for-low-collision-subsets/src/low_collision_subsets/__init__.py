"""Standalone verification and audit package for low-collision finite integer subsets."""

from .objectives import (
    SubsetScore,
    additive_energy,
    brute_force_collision_counts,
    cyclic_collision_counts,
    exact_random_uniform_expectations,
    pigeonhole_lower_bounds,
    subset_energy,
)

__all__ = [
    "SubsetScore",
    "additive_energy",
    "brute_force_collision_counts",
    "cyclic_collision_counts",
    "exact_random_uniform_expectations",
    "pigeonhole_lower_bounds",
    "subset_energy",
]
