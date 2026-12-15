"""Eager Torch molecular-count CV and static harmonic restraint."""

import math

import numpy as np
import torch
from ase.geometry import find_mic, minkowski_reduce
from ase.neighborlist import primitive_neighbor_list

from ..constants import Constants
from ..dynamics.pimd.ringpolymer import _array_module
from pygas.base.colvar import CoordNum
from pygas.base.neighbor import PCVectorLB
from .centroid import _checkpoint_identity, _periodic_axes, _to_host


def _cell_and_axes(cell, pbc):
    cell = np.zeros((3, 3)) if cell is None else np.asarray(_to_host(cell), dtype=np.float64)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("the centroid cell must be a finite (3, 3) array")
    flags = _periodic_axes(pbc)
    periodic = cell.any(axis=1) if flags is None else np.array(flags, dtype=bool)
    if periodic.any() and np.linalg.matrix_rank(cell[periodic]) != periodic.sum():
        raise ValueError("the periodic centroid axes require independent cell vectors")
    return cell, periodic


def centroid_pairs(positions, cell, cutoff, *, pbc=None):
    """Return unique directed pairs of distinct atoms within the centroid cutoff.

    A pair enters the graph if any image is within the cutoff. The CV uses
    the nearest image, once in each direction.
    """
    if not math.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError("the centroid neighbor cutoff must be finite and positive")
    cell, periodic = _cell_and_axes(cell, pbc)
    coordinates = np.asarray(_to_host(positions), dtype=np.float64)
    first, second = primitive_neighbor_list("ij", periodic, cell, coordinates, cutoff)
    distinct = first != second
    pairs = np.column_stack((first[distinct], second[distinct]))
    return np.unique(pairs, axis=0)


class GaussianBead(torch.nn.Module):
    """Gaussian-smoothed interval weight with width smear * (upper - lower)."""

    def __init__(self, lower, upper, smear):
        super().__init__()
        if not all(map(math.isfinite, (lower, upper, smear))) or not lower < upper or smear <= 0:
            raise ValueError("GaussianBead needs finite lower < upper and positive smear")
        self.lower = float(lower)
        self.upper = float(upper)
        self._scale = math.sqrt(2.0) * smear * (upper - lower)

    def forward(self, value):
        return 0.5 * (torch.erf((value - self.lower) / self._scale)
                      - torch.erf((value - self.upper) / self._scale))


class CartesianPCVectorLB(PCVectorLB):
    """Nearest-image Cartesian vectors with position and cell derivatives."""

    def forward(self, pos, cell, side_array, pbc=None):
        # Keep the full coordinates and cell in FP64 until the periodic
        # subtraction has produced short Cartesian vectors.
        positions = pos.to(torch.float64)
        displacement = positions[side_array[:, 1]] - positions[side_array[:, 0]]
        host_cell, periodic = _cell_and_axes(
            None if cell is None else cell.detach().to(torch.float64).cpu().numpy(), pbc,
        )
        if periodic.any() and len(side_array):
            reduced_cell, _ = minkowski_reduce(host_cell, pbc=periodic)
            raw = displacement.detach().cpu().numpy()
            images, _ = find_mic(raw, reduced_cell, pbc=periodic)
            # Reconstruct the integer windings in the original cell basis.
            # Hold them fixed when differentiating the chosen image branch.
            winding = np.rint(np.linalg.lstsq(host_cell[periodic].T, (raw - images).T,
                                             rcond=None)[0].T)
            live_cell = cell.to(torch.float64)[periodic.tolist()]
            displacement = (displacement.new_tensor(images) + (displacement - displacement.detach())
                            - displacement.new_tensor(winding) @ (live_cell - live_cell.detach()))
        if self.use_internal_dtype:
            displacement = displacement.to(self.internal_dtype)
        return displacement.to(pos.dtype)


class MolecularCount(torch.nn.Module):
    """Sum Gaussian interval weights of each atom's smooth coordination count."""

    def __init__(self, n_atoms, bond_switch, lower=0.8, upper=1.2, smear=0.2,
                 normalize=False, internal_dtype=None):
        super().__init__()
        self.n_atoms = n_atoms
        self.normalize = normalize
        self.vectors = CartesianPCVectorLB(internal_dtype=internal_dtype)
        self.coord = CoordNum(n_atoms, bond_switch, internal_dtype=internal_dtype)
        self.bead = GaussianBead(lower, upper, smear)

    def checkpoint_identity(self):
        from pygas.base.switch import LessThanCubic

        switch = self.coord.switch
        if type(switch) is LessThanCubic:
            switch_identity = {"type": "LessThanCubic", "d0": switch.d0, "dmax": switch.dmax}
        else:
            switch_identity = _checkpoint_identity(switch)
        return {
            "n_atoms": self.n_atoms, "normalize": self.normalize,
            "lower": self.bead.lower, "upper": self.bead.upper, "scale": self.bead._scale,
            "vector_dtype": (str(self.vectors.internal_dtype)
                             if self.vectors.use_internal_dtype else None),
            "coordination_dtype": (str(self.coord.internal_dtype)
                                   if self.coord.use_internal_dtype else None),
            "switch": switch_identity,
        }

    def forward(self, pos, cell, side_array, *, pbc=None):
        if pos.shape != (self.n_atoms, 3):
            raise ValueError(f"MolecularCount expects positions of shape ({self.n_atoms}, 3)")
        if (not isinstance(side_array, torch.Tensor) or side_array.ndim != 2
                or side_array.shape[1] != 2 or side_array.is_floating_point()
                or side_array.is_complex() or side_array.dtype == torch.bool):
            raise ValueError("MolecularCount needs an (M, 2) integer pair list")
        pairs = [tuple(pair) for pair in side_array.tolist()]
        directed = set(pairs)
        if len(directed) != len(pairs) or any(
            i == j or not (0 <= i < self.n_atoms and 0 <= j < self.n_atoms) or (j, i) not in directed
            for i, j in directed
        ):
            raise ValueError("supply unique pairs of distinct atoms in both directions")
        indices = side_array.to(dtype=torch.long, device=pos.device)
        count = self.coord(self.vectors(pos, cell, indices, pbc), indices)
        weights = self.bead(count)
        return (weights.mean() if self.normalize else weights.sum()).reshape(1)


class CoordinationRestraint:
    """Harmonic restraint V = ½ kappa (CV - target)², evaluated with CPU autograd.

    The eager CV receives ``(positions, cell, side_array, pbc=...)`` and
    returns one scalar. The restraint returns Cartesian forces and the
    compression-positive virial, both on the bead backend.
    """

    def __init__(self, cv, target, kappa):
        self._cv = cv
        self._target = float(target)
        self._kappa = float(kappa)
        if not math.isfinite(self._target):
            raise ValueError("the restraint target must be finite")
        if not math.isfinite(self._kappa) or self._kappa < 0.0:
            raise ValueError("kappa must be finite and nonnegative")

    @classmethod
    def from_sigma(cls, cv, target, sigma, temperature):
        """Set kappa = kB * temperature / sigma² for a width in CV units."""
        if not math.isfinite(sigma) or sigma <= 0 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("sigma and temperature must be finite and positive")
        return cls(cv, target, Constants.kB * temperature / sigma**2)

    @property
    def target(self):
        return self._target

    @property
    def kappa(self):
        return self._kappa

    def checkpoint_identity(self):
        return {"target": self.target, "kappa": self.kappa,
                "cv": _checkpoint_identity(self._cv)}

    def evaluate(self, positions, cell=None, side_array=None, *, pbc=None):
        coordinates = _to_host(positions)
        host_cell, periodic = _cell_and_axes(cell, pbc)
        pairs = None if side_array is None else np.asarray(_to_host(side_array))
        if pairs is not None and pairs.dtype.kind not in "iu":
            raise ValueError("pair indices must be integers")
        # Build ordinary gradient-tracking tensors even inside a caller's
        # inference_mode or no_grad scope.
        with torch.inference_mode(False), torch.enable_grad():
            pos = torch.tensor(coordinates, dtype=torch.float64, device="cpu", requires_grad=True)
            box = torch.tensor(host_cell, dtype=torch.float64, device="cpu", requires_grad=True)
            indices = None if pairs is None else torch.as_tensor(pairs, device="cpu")
            cv = self._cv(pos, box, indices, pbc=tuple(map(bool, periodic)))
            if cv.shape not in ((), (1,)):
                raise ValueError("the centroid CV must return one scalar")
            energy = 0.5 * self.kappa * (cv.reshape(()) - self.target).square()
            # Each derivative is defined even when the CV ignores an input.
            energy = energy + 0.0 * (pos.sum() + box.sum())
            pos_grad, box_grad = torch.autograd.grad(energy, (pos, box))
            forces = -pos_grad
            virial = pos.detach().T @ forces - box.detach().T @ box_grad

        xp = _array_module(positions)
        if xp is np:
            force_array, virial_array = forces.numpy(), virial.numpy()
        else:
            with positions.device:
                force_array, virial_array = xp.asarray(forces.numpy()), xp.asarray(virial.numpy())
        return {"energy": float(energy.detach()), "cv": float(cv.detach()),
                "forces": force_array, "virial": virial_array}
