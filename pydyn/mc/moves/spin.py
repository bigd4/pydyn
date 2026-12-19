"""Magnetic Monte Carlo moves for canonical Cartesian spins."""

from typing import Any, Dict, Optional

import cupy as cp
import numpy as np

from ..._validation import _validate_positive_real
from ...state import CanonicalSpinExtension
from ..proposal import ArrayPatch, PatchProposal


def _canonical_spin(state: Any) -> CanonicalSpinExtension:
    spin = state.get_extension("spin", required=True)
    if not isinstance(spin, CanonicalSpinExtension):
        raise TypeError("magnetic MC moves require CanonicalSpinExtension")
    spin.validate_atom_count(state.local.n_owned)
    return spin


def _active_indices(spin: CanonicalSpinExtension) -> np.ndarray:
    indices = cp.asnumpy(cp.flatnonzero(spin.active_mask))
    if indices.size == 0:
        raise ValueError("magnetic MC moves require at least one active site")
    return indices


class CartesianSpinMove:
    """Symmetric Gaussian displacement of one full Cartesian spin."""

    def __init__(self, width: float, name: str = "spin_cartesian") -> None:
        self.width = _validate_positive_real(width, "width")
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a nonempty string")
        self.name = name
        self._validated_state: Optional[Any] = None
        self._spin: Optional[CanonicalSpinExtension] = None
        self._active_sites: Optional[np.ndarray] = None

    def validate(self, state: Any, conditions: Any) -> None:
        """Validate canonical spin storage and cache active host indices."""
        spin = _canonical_spin(state)
        self._active_sites = _active_indices(spin)
        self._spin = spin
        self._validated_state = state

    def default_attempts(self, state: Any) -> int:
        """Use one attempted update per active spin as the natural sweep."""
        if (self._validated_state is state and self._active_sites is not None
                and self._spin is state.get_extension("spin", required=True)):
            return int(self._active_sites.size)
        return int(_active_indices(_canonical_spin(state)).size)

    def propose(self, state: Any, conditions: Any, rng: Any) -> PatchProposal:
        """Create a pending single-site Cartesian spin displacement."""
        if (
            self._validated_state is not state
            or self._active_sites is None
            or self._spin is not state.get_extension("spin", required=True)
        ):
            self.validate(state, conditions)
        assert self._active_sites is not None
        assert self._spin is not None
        spin = self._spin
        site = int(rng.choice(self._active_sites))
        old_spin = spin.spins[site].copy()
        displacement = cp.asarray(rng.normal(size=3), dtype=spin.spins.dtype)
        new_spin = old_spin + self.width * displacement
        return PatchProposal(
            state=state,
            patches=[
                ArrayPatch(
                    spin.spins,
                    site,
                    old_spin.copy(),
                    new_spin.copy(),
                )
            ],
            log_proposal_ratio=0.0,
            metadata={
                "domain": "canonical_spin",
                "changed_fields": ("spin.spins",),
                "move": self.name,
                "site": site,
                "old_spin": old_spin.copy(),
                "new_spin": new_spin.copy(),
            },
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable move configuration."""
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "width": self.width,
        }


class SpinRotationMove:
    """Uniformly rotate one spin direction within a spherical cap."""

    def __init__(
        self, theta_max: float, name: str = "spin_rotation"
    ) -> None:
        self.theta_max = _validate_positive_real(theta_max, "theta_max")
        if self.theta_max > np.pi:
            raise ValueError("theta_max must be no greater than pi")
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a nonempty string")
        self.name = name
        self._validated_state: Optional[Any] = None
        self._spin: Optional[CanonicalSpinExtension] = None
        self._active_sites: Optional[np.ndarray] = None

    def validate(self, state: Any, conditions: Any) -> None:
        """Validate active, nonzero canonical spins and cache their indices."""
        spin = _canonical_spin(state)
        active_sites = _active_indices(spin)
        if bool(cp.any(cp.linalg.norm(spin.spins[active_sites], axis=1) == 0)):
            raise ValueError(
                "SpinRotationMove cannot rotate an active zero-length spin"
            )
        self._active_sites = active_sites
        self._spin = spin
        self._validated_state = state

    def default_attempts(self, state: Any) -> int:
        """Use one attempted rotation per active spin as the natural sweep."""
        if (self._validated_state is state and self._active_sites is not None
                and self._spin is state.get_extension("spin", required=True)):
            return int(self._active_sites.size)
        return int(_active_indices(_canonical_spin(state)).size)

    @staticmethod
    def _orthogonal_basis(direction: np.ndarray):
        reference = (
            np.asarray([1.0, 0.0, 0.0])
            if abs(direction[0]) < 0.9
            else np.asarray([0.0, 1.0, 0.0])
        )
        basis_1 = np.cross(direction, reference)
        basis_1 /= np.linalg.norm(basis_1)
        basis_2 = np.cross(direction, basis_1)
        return basis_1, basis_2

    def propose(self, state: Any, conditions: Any, rng: Any) -> PatchProposal:
        """Create a symmetric fixed-magnitude single-spin proposal."""
        if (
            self._validated_state is not state
            or self._active_sites is None
            or self._spin is not state.get_extension("spin", required=True)
        ):
            self.validate(state, conditions)
        assert self._active_sites is not None
        assert self._spin is not None
        spin = self._spin
        site = int(rng.choice(self._active_sites))
        old_spin = spin.spins[site].copy()
        old_host = cp.asnumpy(old_spin).astype(float, copy=False)
        magnitude = float(np.linalg.norm(old_host))
        if magnitude == 0.0:
            raise ValueError(
                "SpinRotationMove cannot rotate an active zero-length spin"
            )
        direction = old_host / magnitude
        basis_1, basis_2 = self._orthogonal_basis(direction)
        cos_theta = rng.uniform(np.cos(self.theta_max), 1.0)
        sin_theta = np.sqrt(max(0.0, 1.0 - cos_theta**2))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        new_direction = (
            cos_theta * direction
            + sin_theta
            * (np.cos(phi) * basis_1 + np.sin(phi) * basis_2)
        )
        new_direction /= np.linalg.norm(new_direction)
        new_spin = cp.asarray(
            magnitude * new_direction, dtype=spin.spins.dtype
        )
        return PatchProposal(
            state=state,
            patches=[
                ArrayPatch(
                    spin.spins,
                    site,
                    old_spin.copy(),
                    new_spin.copy(),
                )
            ],
            log_proposal_ratio=0.0,
            metadata={
                "domain": "canonical_spin",
                "changed_fields": ("spin.spins",),
                "move": self.name,
                "site": site,
                "old_spin": old_spin.copy(),
                "new_spin": new_spin.copy(),
            },
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable move configuration."""
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "theta_max": self.theta_max,
        }
