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


class _ActiveSites:
    """Host indices for one validated extension and its current mask."""

    def __init__(self, state: Any) -> None:
        self.state = state
        self.spin = _canonical_spin(state)
        self.mask = self.spin.active_mask
        self.indices = _active_indices(self.spin)
        self.mask_snapshot = self.mask.copy()

    def matches(self, state: Any) -> bool:
        # ASE reimport can keep the extension but replace its active mask.
        return (
            self.state is state
            and self.spin is state.get_extension("spin", required=True)
            and self.mask is self.spin.active_mask
        )


class _SpinMove:
    """Share site selection metadata between synchronization boundaries."""

    _sites: Optional[_ActiveSites] = None

    def validate(self, state: Any, conditions: Any) -> None:
        """Validate canonical spin storage and cache active host indices."""
        self._sites = _ActiveSites(state)

    def synchronize_state(self, state: Any, conditions: Any) -> None:
        """Check mask contents only at the external synchronization boundary."""
        sites = self._sites
        if (
            sites is None
            or not sites.matches(state)
            or not cp.array_equal(sites.mask, sites.mask_snapshot)
        ):
            self.validate(state, conditions)

    def default_attempts(self, state: Any) -> int:
        """Use one attempted update per active spin as the natural sweep."""
        if self._sites is not None and self._sites.matches(state):
            return int(self._sites.indices.size)
        return int(_ActiveSites(state).indices.size)


class CartesianSpinMove(_SpinMove):
    """Symmetric Gaussian displacement of one full Cartesian spin."""

    def __init__(self, width: float, name: str = "spin_cartesian") -> None:
        self.width = _validate_positive_real(width, "width")
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a nonempty string")
        self.name = name

    def propose(self, state: Any, conditions: Any, rng: Any) -> PatchProposal:
        """Create a pending single-site Cartesian spin displacement."""
        if self._sites is None or not self._sites.matches(state):
            self.validate(state, conditions)
        assert self._sites is not None
        spin = self._sites.spin
        site = int(rng.choice(self._sites.indices))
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


class SpinRotationMove(_SpinMove):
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

    def validate(self, state: Any, conditions: Any) -> None:
        """Validate active, nonzero canonical spins and cache their indices."""
        sites = _ActiveSites(state)
        active_spins = sites.spin.spins[sites.indices]
        if bool(cp.any(cp.linalg.norm(active_spins, axis=1) == 0)):
            raise ValueError(
                "SpinRotationMove cannot rotate an active zero-length spin"
            )
        self._sites = sites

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
        if self._sites is None or not self._sites.matches(state):
            self.validate(state, conditions)
        assert self._sites is not None
        spin = self._sites.spin
        site = int(rng.choice(self._sites.indices))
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
