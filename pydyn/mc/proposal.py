"""Transactional proposals for localized state changes."""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Dict, Hashable, Iterable, Mapping, Optional, Tuple


@dataclass(frozen=True)
class ArrayPatch:
    """One indexed replacement in a backend array."""

    array: Any
    index: Hashable
    old_value: Any
    new_value: Any


class PatchProposal:
    """A proposal composed of reversible indexed array replacements."""

    def __init__(
        self,
        state: Any,
        patches: Iterable[ArrayPatch],
        log_proposal_ratio: float = 0.0,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        patch_tuple = tuple(patches)
        if not patch_tuple:
            raise ValueError("patches must contain at least one ArrayPatch")
        if isinstance(log_proposal_ratio, bool) or not isinstance(
            log_proposal_ratio, Real
        ):
            raise TypeError("log_proposal_ratio must be a finite real number")
        if not math.isfinite(float(log_proposal_ratio)):
            raise ValueError("log_proposal_ratio must be a finite real number")

        self.state = state
        self.patches: Tuple[ArrayPatch, ...] = patch_tuple
        self.log_proposal_ratio = float(log_proposal_ratio)
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.status = "pending"

    def apply(self) -> None:
        """Apply every patch exactly once."""
        if self.status != "pending":
            raise RuntimeError(
                f"Cannot apply proposal in {self.status} state"
            )
        applied = []
        try:
            for patch in self.patches:
                patch.array[patch.index] = patch.new_value
                applied.append(patch)
        except Exception:
            for patch in reversed(applied):
                patch.array[patch.index] = patch.old_value
            self.status = "reverted"
            raise
        self.status = "applied"

    def commit(self) -> None:
        """Finalize an applied proposal."""
        if self.status != "applied":
            raise RuntimeError(
                f"Cannot commit proposal in {self.status} state; apply first"
            )
        self.status = "committed"

    def revert(self) -> None:
        """Reject a pending proposal or restore an applied proposal."""
        if self.status == "pending":
            self.status = "reverted"
            return
        if self.status != "applied":
            raise RuntimeError(
                f"Cannot revert proposal in {self.status} state"
            )
        for patch in reversed(self.patches):
            patch.array[patch.index] = patch.old_value
        self.status = "reverted"
