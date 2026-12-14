"""Shared validation helpers for physical scalar inputs."""

import math
from numbers import Real


def _validate_positive_real(value, name):
    """Return a finite positive float, rejecting Boolean coercion."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a finite, strictly positive real number"
        )
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be finite and strictly positive")
    return normalized
