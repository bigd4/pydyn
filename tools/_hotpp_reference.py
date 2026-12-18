"""CPU HotPP energy and independent derivatives for the NVE and NPT checks."""
import hashlib

import numpy as np


def image_digest(i, j, shifts):
    """Compare directed edges as a multiset, including images and duplicates."""
    edges = np.column_stack((i, j, shifts)).astype("<i8", copy=False)
    order = np.lexsort(edges.T[::-1])
    return hashlib.sha256(edges[order].tobytes()).hexdigest()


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
