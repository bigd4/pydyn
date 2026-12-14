"""Reproducible attempt-indexed random streams."""

from collections.abc import Mapping
from typing import Any, Dict

import numpy as np


class AttemptRandomStream:
    """Derive one independent NumPy generator from each attempt index."""

    _VERSION = 1

    def __init__(self, seed: int) -> None:
        self.seed = self._validate_seed(seed)

    @staticmethod
    def _validate_seed(seed: Any) -> int:
        if isinstance(seed, (bool, np.bool_)) or not isinstance(
            seed, (int, np.integer)
        ):
            raise TypeError("seed must be an integer")
        return int(seed)

    def generator(self, attempt_index: int) -> np.random.Generator:
        """Return the deterministic generator for ``attempt_index``."""
        if isinstance(attempt_index, (bool, np.bool_)) or not isinstance(
            attempt_index, (int, np.integer)
        ):
            raise TypeError("attempt_index must be a nonnegative integer")
        if int(attempt_index) < 0:
            raise ValueError("attempt_index must be a nonnegative integer")
        return np.random.default_rng(
            np.random.SeedSequence([self.seed, int(attempt_index)])
        )

    def state_dict(self) -> Dict[str, int]:
        """Return the stream's versioned serializable configuration."""
        return {"version": self._VERSION, "seed": self.seed}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a strictly compatible stream configuration."""
        if not isinstance(state, Mapping):
            raise TypeError("random stream state must be a mapping")
        if set(state) != {"version", "seed"}:
            raise ValueError(
                "random stream state must contain exactly version and seed"
            )
        if state["version"] != self._VERSION:
            raise ValueError(
                f"unsupported random stream state version: {state['version']!r}"
            )
        self.seed = self._validate_seed(state["seed"])
