"""Independent CPU algebra, periodic geometry and model reads for NVE checks."""
from __future__ import annotations

import hashlib

import numpy as np


# amu Å² ps⁻² to eV in the PyDyn unit convention.
MV2_TO_EV = 1.0364269e-4


def image_digest(i, j, shifts):
    """Compare directed edges as a multiset, including images and duplicates."""
    edges = np.column_stack((i, j, shifts)).astype("<i8", copy=False)
    order = np.lexsort(edges.T[::-1])
    return hashlib.sha256(edges[order].tobytes()).hexdigest()


def verlet(r, p, m, dt, forces, evaluate):
    """CPU kick, drift, force at the predicted geometry, kick."""
    half = p + (0.5 * dt / MV2_TO_EV) * forces
    new_r = r + dt * half / m[:, None]
    new_forces = evaluate(new_r)
    return {"half": half, "r": new_r, "p": half + (0.5 * dt / MV2_TO_EV) * new_forces}


def hotpp_inputs(atoms, edges, *, dtype, requires_grad=False):
    """Build single-system HotPP input tensors from directed ASE images."""
    import torch

    i, j, shifts = edges
    r = torch.tensor(atoms.positions, dtype=dtype, requires_grad=requires_grad)
    deformation = torch.eye(3, dtype=dtype, requires_grad=requires_grad)
    cell = torch.tensor(atoms.cell.array, dtype=dtype) @ deformation
    data = {
        "atomic_number": torch.tensor(atoms.numbers),
        "coordinate": r @ deformation,
        "idx_i": torch.tensor(i, dtype=torch.long),
        "idx_j": torch.tensor(j, dtype=torch.long),
        "offset": torch.tensor(shifts, dtype=dtype) @ cell,
        "n_atoms": torch.tensor([len(atoms)]),
        "batch": torch.zeros(len(atoms), dtype=torch.long),
        "scaling": torch.eye(3, dtype=dtype).reshape(1, 3, 3),
        "cell": cell.reshape(1, 3, 3),
        "volume": torch.linalg.det(cell).reshape(1),
    }
    return data, r, deformation


def _hotpp_energy(model, atoms, edges):
    """Differentiate energy directly, including the cell dependence of offsets.

    The reference shares the model artifact, but neither the GPU input builder
    nor the model's own forces/virial branch. Use Cartesian row vectors.
    """
    import torch

    data, r, deformation = hotpp_inputs(atoms, edges, dtype=torch.float64, requires_grad=True)
    with torch.jit.optimized_execution(False):
        energy = model(data, ["energy"], False)["energy_p"].sum()
        forces, virial = torch.autograd.grad(-energy, (r, deformation))
    return float(energy.detach()), forces.numpy(), virial.numpy()


class CPUReference:
    """Use the same input weights with PyNEP CPU or HotPP TorchScript FP64."""

    def __init__(self, potential, path):
        if potential == "nep":
            from pynep.calculate import NEP

            self.calculator = NEP(str(path))
            self.kind = "PyNEP CPU"
        elif potential == "torchscript":
            import torch

            torch.set_num_threads(4)
            self.model = torch.jit.load(str(path), map_location="cpu").eval().double()
            self.kind = "HotPP CPU FP64 energy and external autograd"
        else:
            raise ValueError("Unknown NVE reference potential")

    def evaluate(self, frame, r):
        from ase import Atoms
        from ase.neighborlist import neighbor_list

        atoms = Atoms(numbers=frame["z"], positions=r, cell=frame["box"], pbc=True)
        edges = neighbor_list("ijS", atoms, float(frame["cutoff"]))
        if hasattr(self, "calculator"):
            # Use the complete Cartesian virial before ASE Voigt conversion.
            self.calculator.calculate(atoms, ["energy", "forces"])
            energy = self.calculator.results["energy"]
            forces = self.calculator.results["forces"]
            virial = np.array(self.calculator.calc.getVirials()).reshape(3, 3, -1).sum(axis=-1)
        else:
            energy, forces, virial = _hotpp_energy(self.model, atoms, edges)
        return {"energy": energy, "forces": forces, "virial": virial, "images": image_digest(*edges)}
