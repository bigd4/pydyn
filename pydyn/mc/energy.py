"""Energy adapters used by Monte Carlo samplers."""

import math
from numbers import Real
from typing import Any, Iterable, Optional, Tuple


class NonFiniteEnergyError(ValueError):
    """Signal a non-finite energy value that makes a trial rejectable."""


class ForceEvaluatorEnergy:
    """Combine scalar energy properties produced by a ForceEvaluator."""

    def __init__(self, force_evaluator: Any, properties: Iterable[str]) -> None:
        self.force_evaluator = force_evaluator
        self.properties: Tuple[str, ...] = tuple(properties)
        if not self.properties:
            raise ValueError("properties must contain at least one energy property")
        self.force_evaluator.validate_properties(self.properties)

    def _scope_components(self):
        return (self.force_evaluator,)

    def validate(self, state: Any, conditions: Any) -> None:
        """Validate that every requested property can be routed."""
        self.force_evaluator.validate_properties(self.properties)

    @staticmethod
    def _finite_scalar(value: Any, name: str) -> float:
        shape = getattr(value, "shape", None)
        if shape is not None:
            if tuple(shape) != ():
                raise TypeError(f"{name} must be a finite real scalar")
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a finite real scalar")
        result = float(value)
        if not math.isfinite(result):
            raise NonFiniteEnergyError(
                f"{name} must be a finite real scalar"
            )
        return result

    def total_energy(self, state: Any, conditions: Any) -> float:
        """Compute and sum the configured scalar energy properties."""
        results = self.force_evaluator.compute(
            state, conditions, properties=list(self.properties)
        )
        values = [
            self._finite_scalar(results[name], name) for name in self.properties
        ]
        return float(sum(values))

    def delta_energy(
        self, state: Any, proposal: Any, conditions: Any
    ) -> Optional[float]:
        """Use a provider-local energy difference when one provider owns all.

        The provider sees the unchanged current state and the pending proposal.
        Returning ``None`` selects the sampler's full-energy fallback.
        """
        grouped = self.force_evaluator.registry.group_by_model(self.properties)
        if len(grouped) != 1:
            return None
        provider = next(iter(grouped))
        local_delta = getattr(provider, "delta_energy", None)
        if not callable(local_delta):
            return None

        total = 0.0
        for property_name in self.properties:
            value = local_delta(state, proposal, conditions, property_name)
            if value is None:
                return None
            total += self._finite_scalar(
                value, f"delta_energy[{property_name}]"
            )
        return float(total)

    def synchronize_energy(self, state, conditions):
        """Refresh the sampler scalar, reusing only declared exact provider caches."""
        providers = self.force_evaluator.registry.group_by_model(self.properties)
        if not all(getattr(p, "has_exact_cache", False) for p in providers):
            self.invalidate()
        return self.total_energy(state, conditions)

    def invalidate(self) -> None:
        """Clear cached results without changing force-property routing."""
        providers = self.force_evaluator.registry.group_by_model(
            self.properties
        )
        for provider in providers:
            invalidate = getattr(provider, "invalidate_results", None)
            if callable(invalidate):
                invalidate()
                continue
            results = getattr(provider, "results", None)
            if results is not None:
                results.clear()
            if hasattr(provider, "state"):
                provider.state = None
        self.force_evaluator.results.clear()
