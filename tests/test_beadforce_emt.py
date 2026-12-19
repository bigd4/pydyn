"""Check the built-in EMT scalar provider on ring-polymer bead geometries."""

import cupy as cp
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from pydyn.dynamics import BeadForceEvaluator
from pydyn.dynamics.pimd.beadforce import BeadView
from pydyn.forces import EMTForceModel, ForceEvaluator
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension, State


@pytest.mark.parametrize("distances", [(2.4,), (2.2, 2.6, 2.9)], ids=["single", "unequal"])
def test_bead_emt_matches_independent_ase_geometries(distances):
    properties = (POTENTIAL_ENERGY, FORCES, VIRIAL)
    atoms = Atoms("CuAg", positions=[[0, 0, 0], [np.mean(distances), 0.2, 0.1]],
                  masses=[65.0, 109.0], cell=[[6, 0, 0], [0.5, 7, 0], [0, 0, 8]],
                  pbc=[True, False, True])
    state = State().from_atoms(atoms)
    evaluator = ForceEvaluator.from_model(EMTForceModel())
    classical = evaluator.compute(state, None, properties)
    coords = cp.stack([state.local.r.copy() for _ in distances])
    coords[:, 1, 0] = cp.asarray(distances)
    state.register_extension(RingPolymerExtension(coords, cp.zeros_like(coords), T_ref=300.0))
    packet = BeadForceEvaluator(evaluator, properties).evaluate(state)

    for index, distance in enumerate(distances):
        reference = atoms.copy()
        reference.positions[1, 0] = distance
        reference.calc = EMT()
        np.testing.assert_allclose(packet.energy[index].get(), reference.get_potential_energy())
        np.testing.assert_allclose(packet.forces[index].get(), reference.get_forces(), atol=1e-12)
        virial = -reference.get_volume() * reference.get_stress(voigt=False)
        np.testing.assert_allclose(packet.virial[index].get(), virial, atol=1e-12)

        bead = BeadView(state, index)
        exported = bead.to_atoms()
        np.testing.assert_array_equal(exported.numbers, reference.numbers)
        np.testing.assert_array_equal(exported.positions, reference.positions)
        np.testing.assert_array_equal(exported.get_masses(), reference.get_masses())
        np.testing.assert_array_equal(exported.cell, reference.cell)
        np.testing.assert_array_equal(exported.pbc, reference.pbc)
        exported.positions[:] = -1.0
        np.testing.assert_array_equal(bead.r.get(), reference.positions)

    if len(distances) == 1:
        for prop in properties:
            cp.testing.assert_allclose(packet.require(prop)[0], classical[prop], atol=1e-12)
