import io
import math
from itertools import product

import numpy as np
import pytest
import torch

from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.colvars import CartesianPCVectorLB, CoordinationRestraint, MolecularCount


PAIRS = [[0, 1], [1, 0]]


def _enumerate_images(displacement, basis, center):
    windings = center + np.array(list(product(range(-2, 3), repeat=len(basis))))
    vectors = displacement - windings @ basis
    return vectors, windings


def _hexagonal_cell():
    return np.array([[2.1, 0.0, 0.0], [1.05, 1.05 * math.sqrt(3.0), 0.0], [0.0, 0.0, 8.0]])


def test_skew_umbrella_agrees_with_enumeration_and_finite_differences():
    cell = _hexagonal_cell()
    positions = np.stack((np.zeros(3), np.array([0.49, 0.35, 0.0]) @ cell))
    cutoff = 1.04
    lower, upper, smear = 0.45, 1.35, 0.2
    target, kappa = 0.75, 1.0
    cv = MolecularCount(2, LessThanCubic(0.91, cutoff), lower, upper, smear)
    restraint = CoordinationRestraint(cv, target, kappa)

    def reference(pos, box):
        vectors, _ = _enumerate_images(pos[1] - pos[0], box, np.zeros(3, dtype=int))
        lengths = np.linalg.norm(vectors, axis=1)
        assert np.count_nonzero(lengths < cutoff) == 1
        ratio = np.clip((lengths.min() - 0.91) / (cutoff - 0.91), 0, 1)
        coordination = 1 - 3 * ratio**2 + 2 * ratio**3
        width = math.sqrt(2) * smear * (upper - lower)
        count = math.erf((coordination - lower) / width) - math.erf((coordination - upper) / width)
        return count, 0.5 * kappa * (count - target)**2

    packet = restraint.evaluate(positions, cell, PAIRS)
    expected_cv, expected_energy = reference(positions, cell)
    assert packet["cv"] == pytest.approx(expected_cv, abs=1e-12)
    assert packet["energy"] == pytest.approx(expected_energy, abs=1e-12)

    step = 1e-6
    forces = np.zeros_like(positions)
    for index in np.ndindex(positions.shape):
        perturbation = np.zeros_like(positions)
        perturbation[index] = step
        forces[index] = -(reference(positions + perturbation, cell)[1]
                          - reference(positions - perturbation, cell)[1]) / (2 * step)
    virial = np.zeros_like(cell)
    for index in np.ndindex(cell.shape):
        strain = np.zeros_like(cell)
        strain[index] = step
        plus, minus = np.eye(3) + strain, np.eye(3) - strain
        virial[index] = -(reference(positions @ plus, cell @ plus)[1]
                          - reference(positions @ minus, cell @ minus)[1]) / (2 * step)
    assert abs(virial[0, 1]) > 0.5
    np.testing.assert_allclose(packet["forces"], forces, rtol=0, atol=2e-8)
    np.testing.assert_allclose(packet["virial"], virial, rtol=0, atol=2e-8)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
@pytest.mark.parametrize("dimension", [2, 3], ids=["singular-slab", "triclinic"])
def test_unwrapped_images_in_highly_sheared_cell(device, dimension):
    basis = _hexagonal_cell()[:dimension]
    if dimension == 2:
        change = np.array([[1, 0], [173, 1]])
        active = [1, 2]
        turns = np.array([-2009, 814])
        cell = np.empty((3, 3))
        cell[0] = 7 * basis[0] - 2 * basis[1]
    else:
        change = np.array([[1, 0, 0], [85, 1, 0], [-233, 51, 1]])
        active = [0, 1, 2]
        turns = np.array([307, -243, 184])
        cell = np.empty((3, 3))
    cell[active] = change @ basis
    displacement = (turns + np.array([0.49, 0.35, 0.07])[:dimension]) @ basis
    if dimension == 2:
        displacement += np.array([0.0, 0.0, 0.97])
    pbc = tuple(i in active for i in range(3))

    # The known short basis spans exactly the same lattice as the sheared one.
    vectors, windings = _enumerate_images(displacement, basis, turns)
    selected = np.argmin(np.linalg.norm(vectors, axis=1))
    expected = vectors[selected]
    winding = np.zeros(3)
    winding[active] = np.rint(np.linalg.solve(change.T, windings[selected]))
    assert abs(winding).max() > 10_000

    pos = torch.tensor(np.stack((np.zeros(3), displacement)), device=device, requires_grad=True)
    box = torch.tensor(cell, device=device, requires_grad=True)
    pairs = torch.tensor(PAIRS, device=device)
    vector = CartesianPCVectorLB()(pos, box, pairs, pbc)
    np.testing.assert_allclose(vector.detach().cpu(), [expected, -expected], rtol=0, atol=1e-9)
    assert vector.dtype == pos.dtype and vector.device == pos.device

    gradient = np.array([0.25, -0.5, 1.0])
    scalar = vector[0] @ torch.tensor(gradient, device=device)
    pos_grad, cell_grad = torch.autograd.grad(scalar, (pos, box))
    np.testing.assert_array_equal(pos_grad.cpu(), [-gradient, gradient])
    np.testing.assert_array_equal(cell_grad.cpu(), -np.outer(winding, gradient))


def test_cartesian_vectors_use_direct_displacement_with_zero_cell():
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3]], requires_grad=True)
    cell = torch.zeros((3, 3), requires_grad=True)
    vectors = CartesianPCVectorLB()(pos, cell, torch.tensor(PAIRS))
    torch.testing.assert_close(vectors, torch.stack((pos[1] - pos[0], pos[0] - pos[1])))
    cell_grad, = torch.autograd.grad(vectors[0].sum(), (cell,))
    torch.testing.assert_close(cell_grad, torch.zeros_like(cell))


def test_cartesian_vectors_survive_torchscript_save_and_load():
    stream = io.BytesIO()
    torch.jit.save(torch.jit.script(CartesianPCVectorLB()), stream)
    stream.seek(0)
    restored = torch.jit.load(stream)

    cell = _hexagonal_cell()
    displacement = np.array([0.49, 0.35, 0.7]) @ cell
    pos = torch.tensor([np.zeros(3).tolist(), displacement.tolist()], dtype=torch.float64)
    vectors, _ = _enumerate_images(displacement, cell[:2], np.zeros(2, dtype=int))
    expected = vectors[np.argmin(np.linalg.norm(vectors, axis=1))]
    result = restored(pos, torch.tensor(cell), torch.tensor(PAIRS), pbc=(True, True, False))
    np.testing.assert_allclose(result, [expected, -expected], rtol=0, atol=1e-12)
