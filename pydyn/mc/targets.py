"""Target distributions for Monte Carlo sampling."""

import math
from numbers import Real
from typing import Any

from .._validation import _validate_positive_real
from ..constants import Constants


class CanonicalTarget:
    """Canonical configurational target at a static positive temperature."""

    def validate(self, conditions: Any) -> None:
        """Validate the resolved canonical target temperature."""
        _validate_positive_real(conditions.target_temp, "target_temp")

    @staticmethod
    def _finite_delta(delta_energy: Any) -> float:
        if isinstance(delta_energy, bool) or not isinstance(delta_energy, Real):
            raise TypeError("delta_energy must be a finite real number")
        delta = float(delta_energy)
        if not math.isfinite(delta):
            raise ValueError("delta_energy must be a finite real number")
        return delta

    def log_weight_ratio(
        self,
        delta_energy: float,
        state: Any,
        proposal: Any,
        conditions: Any,
    ) -> float:
        """Return the canonical log-weight difference ``-beta * delta_U``."""
        temperature = _validate_positive_real(
            conditions.target_temp, "target_temp"
        )
        delta = self._finite_delta(delta_energy)
        return -delta / (Constants.kB * temperature)
