"""Structural protocols for Monte Carlo extension points."""

from typing import Any, Dict, Mapping, Optional, Protocol, Sequence


class ProposalLike(Protocol):
    """Transactional state change proposed by a Monte Carlo move."""

    state: Any
    log_proposal_ratio: float
    metadata: Mapping[str, Any]
    status: str

    def apply(self) -> None:
        """Apply the proposed change to its state."""
        ...

    def commit(self) -> None:
        """Finalize an applied proposal."""
        ...

    def revert(self) -> None:
        """Reject the proposal, restoring any applied changes."""
        ...


class MoveLike(Protocol):
    """A proposal generator independent of thermodynamic acceptance."""

    name: str

    def validate(self, state: Any, conditions: Any) -> None:
        """Validate the move against a state and resolved conditions."""
        ...

    def propose(
        self, state: Any, conditions: Any, rng: Any
    ) -> ProposalLike:
        """Create a pending proposal using the injected random generator."""
        ...

    def default_attempts(self, state: Any) -> int:
        """Return this move's natural number of attempts per sweep."""
        ...

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable move configuration."""
        ...


class EnergyLike(Protocol):
    """Configurational energy and optional proposal-local energy difference."""

    def validate(self, state: Any, conditions: Any) -> None:
        """Validate availability for a state and conditions."""
        ...

    def total_energy(self, state: Any, conditions: Any) -> float:
        """Return the finite scalar total configurational energy."""
        ...

    def delta_energy(
        self, state: Any, proposal: ProposalLike, conditions: Any
    ) -> Optional[float]:
        """Return a local energy difference or ``None`` for full recompute."""
        ...

    def invalidate(self) -> None:
        """Invalidate any cached energy-provider results."""
        ...


class TargetDistributionLike(Protocol):
    """Target-distribution contribution to Metropolis-Hastings acceptance."""

    def validate(self, conditions: Any) -> None:
        """Validate target parameters in resolved conditions."""
        ...

    def log_weight_ratio(
        self,
        delta_energy: float,
        state: Any,
        proposal: ProposalLike,
        conditions: Any,
    ) -> float:
        """Return ``log pi(trial) - log pi(current)``."""
        ...


class RandomStreamLike(Protocol):
    """Deterministic source of independent attempt-local generators."""

    def generator(self, attempt_index: int) -> Any:
        """Create the generator for an attempt index."""
        ...

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable stream configuration."""
        ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore stream configuration."""
        ...


class MoveScheduleLike(Protocol):
    """Weighted schedule used by a sampler."""

    moves: Sequence[MoveLike]

    def choose(self, rng: Any) -> MoveLike:
        """Choose one move using an attempt-local generator."""
        ...
