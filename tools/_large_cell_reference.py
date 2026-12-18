"""Independent CPU algebra, periodic geometry and model reads for NVE checks."""
from __future__ import annotations

import numpy as np

from ._hotpp_reference import _hotpp_energy, hotpp_inputs, image_digest


# amu Å² ps⁻² to eV in the PyDyn unit convention.
MV2_TO_EV = 1.0364269e-4


def verlet(r, p, m, dt, forces, evaluate):
    """CPU kick, drift, force at the predicted geometry, kick."""
    half = p + (0.5 * dt / MV2_TO_EV) * forces
    new_r = r + dt * half / m[:, None]
    new_forces = evaluate(new_r)
    return {"half": half, "r": new_r, "p": half + (0.5 * dt / MV2_TO_EV) * new_forces}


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
