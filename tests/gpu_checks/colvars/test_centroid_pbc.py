"""Periodic axes through the public centroid bias and estimator interfaces."""

import io
import math
from typing import Optional, Tuple

import cupy as cp
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.geometry import find_mic

from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.centroid import CentroidBiasBeadEvaluator
from pydyn.bias.colvars import CartesianPCVectorLB, CoordinationRestraint, MolecularCount
from pydyn.context import SimulationContext
from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, RingPolymerInitializer, Simulation
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension, State, use_backend


PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)
PAIRS = np.array([[0, 1], [1, 0]])
SLAB_PBC = (True, True, False)


class Spring:
    cache_state_fields = frozenset({"r", "box", "pbc"})
    cache_context_fields = frozenset()

    def cache_parameter_key(self):
        return ("spring",)

    def validate_properties(self, properties):
        assert set(properties) <= set(PROPERTIES)

    def compute_fresh(self, state, context, properties):
        xp = cp.get_array_module(state.r)
        forces = -2.0 * state.r
        values = {
            FORCES: forces,
            POTENTIAL_ENERGY: xp.sum(state.r**2),
            VIRIAL: state.r.T @ forces,
        }
        return {name: values[name] for name in properties}


def _molecular_restraint():
    cv = MolecularCount(2, LessThanCubic(0.91, 1.04), lower=0.45, upper=1.35)
    return CoordinationRestraint(cv, target=0.75, kappa=1.0)


def _driver(atoms, restraint, pairs_provider=None, *, without_cell=False):
    state = State().from_atoms(atoms)
    if without_cell:
        state.box = None
        state.pbc = None
    state.register_extension(RingPolymerExtension(P=2, T_ref=300.0))
    bias = CentroidBiasBeadEvaluator(
        BeadForceEvaluator(Spring(), PROPERTIES), restraint, pairs_provider=pairs_provider
    )
    context = SimulationContext(300.0, constraints=[])
    ensemble = PIMDNVT(bias, seed=7)
    xp = cp.get_array_module(state.r)
    sim = Simulation(
        state, context, 0.0001,
        [RingPolymerInitializer(rng=xp.random.default_rng(7))], ensemble,
    )
    sim.initialize()
    return sim, bias


def _cartesian_reference(displacement):
    def values(vector):
        ratio = np.clip((np.linalg.norm(vector) - 0.91) / (1.04 - 0.91), 0.0, 1.0)
        coord = (2.0 * ratio + 1.0) * (ratio - 1.0)**2
        width = math.sqrt(2.0) * 0.2 * (1.35 - 0.45)
        cv = math.erf((coord - 0.45) / width) - math.erf((coord - 1.35) / width)
        return cv, 0.5 * (cv - 0.75)**2

    cv, energy = values(displacement)
    step = 1e-6
    grad = np.array([
        (values(displacement + step * axis)[1] - values(displacement - step * axis)[1])
        / (2.0 * step) for axis in np.eye(3)
    ])
    return cv, energy, np.array([grad, -grad]), np.outer(displacement, -grad)


def _check_packet(sim, bias, displacement):
    cv, energy, forces, virial = _cartesian_reference(displacement)
    packet = bias.compute(sim.state, sim.conditions)
    physical = bias.evaluator.compute(sim.state, sim.conditions)
    np.testing.assert_allclose(packet.cv, cv, atol=1e-12)
    np.testing.assert_allclose(packet.bias_energy, energy, atol=1e-12)
    for platform_result, reference in (
        (packet.energy - physical.energy, energy),
        (packet.forces - physical.forces, forces),
        (packet.virial - physical.virial, virial),
    ):
        result = cp.asnumpy(platform_result)
        np.testing.assert_allclose(result, np.broadcast_to(reference, result.shape), atol=2e-7)
    last = bias.last_evaluation(sim.state)
    estimators = sim.ensemble.get_estimators(sim.state, sim.conditions)
    assert estimators["U_bias"] == last["energy"] == packet.bias_energy
    assert estimators["CV"] == last["cv"] == packet.cv
    assert estimators["PE"] == pytest.approx(float(physical.energy.mean()))
    return estimators


@pytest.mark.parametrize("vacuum", [1.75, 8.0])
def test_slab_centroid_bias_preserves_open_axis(vacuum):
    cell = np.diag([8.0, 9.0, vacuum])
    atoms = Atoms("H2", [[0.05, 0.0, 0.0], [7.85, 0.0, 0.95]], cell=cell, pbc=SLAB_PBC)
    observed = []

    def pairs_provider(positions, cell, *, pbc):
        observed.append(pbc)
        _, distance = find_mic(positions[1] - positions[0], cell, pbc=pbc)
        return PAIRS if distance < 1.04 else PAIRS[:0]

    with use_backend("numpy"):
        sim, bias = _driver(atoms, _molecular_restraint(), pairs_provider)
        _check_packet(sim, bias, np.array([-0.20, 0.0, 0.95]))
    assert observed and all(pbc == SLAB_PBC for pbc in observed)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_isolated_centroid_bias_with_missing_zero_and_nonperiodic_box(backend):
    if backend == "cupy":
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError:
            count = 0
        if count == 0:
            pytest.skip("requires a CUDA device")

    displacement = np.array([-0.20, 0.0, 0.95])
    atoms = Atoms("H2", np.array([np.zeros(3), displacement]), pbc=False)
    with use_backend(backend):
        sim, bias = _driver(
            atoms, _molecular_restraint(), lambda positions, cell: PAIRS, without_cell=True
        )
        xp = cp.get_array_module(sim.state.r)
        evaluations = bias.evaluator.evaluations
        for cell in (None, atoms.cell.array, 8.0 * np.eye(3)):
            if cell is not None:
                sim.state.box = xp.asarray(cell)
                sim.state.pbc = xp.asarray(atoms.pbc)
            estimators = _check_packet(sim, bias, displacement)
            evaluations += 2
            assert bias.evaluator.evaluations == evaluations
            if cell is None or not cell.any():
                assert estimators["p_cv"] is None


def test_in_place_pbc_change_invalidates_cached_composed_cv():
    class Distance(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vectors = CartesianPCVectorLB()
            self.register_buffer("pairs", torch.tensor(PAIRS))
            self.calls = 0

        def cache_parameter_key(self):
            return ("distance",)

        def forward(self, pos, cell, side_array, *, pbc):
            assert pbc in (SLAB_PBC, (True, True, True))
            self.calls += 1
            # Existing compositions can omit pbc when calling the vector helper.
            return self.vectors(pos, cell, self.pairs)[0].norm()

    atoms = Atoms(
        "H2", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]],
        cell=np.diag([8.0, 9.0, 1.75]), pbc=SLAB_PBC,
    )
    cv = Distance()
    with use_backend("numpy"):
        sim, bias = _driver(atoms, CoordinationRestraint(cv, target=0.5, kappa=2.0))
        first = bias.compute(sim.state, sim.conditions)
        assert first.cv == pytest.approx(0.95)
        assert bias.last_evaluation(sim.state)["cv"] == first.cv
        calls = cv.calls
        assert bias.compute(sim.state, sim.conditions).cv == first.cv
        assert cv.calls == calls
        # A direct invocation after the evaluation uses its own default flags.
        direct = cv.vectors(torch.as_tensor(sim.state.r), torch.as_tensor(sim.state.box), cv.pairs)
        assert direct[0].norm().item() == pytest.approx(0.8)
        sim.state.pbc[2] = True
        with pytest.raises(ValueError, match="stale"):
            bias.last_evaluation(sim.state)
        second = bias.compute(sim.state, sim.conditions)
        assert second.cv == pytest.approx(0.8)
        assert second.bias_energy != first.bias_energy
        assert cv.calls == calls + 1


def test_pairs_provider_type_error_is_not_retried_as_legacy_signature():
    observed = []

    def pairs_provider(positions, cell, *, pbc=None):
        observed.append(pbc)
        raise TypeError("error in pair callback")

    atoms = Atoms("H2", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]], cell=8.0 * np.eye(3), pbc=SLAB_PBC)
    with use_backend("numpy"):
        with pytest.raises(TypeError, match="error in pair callback"):
            sim, bias = _driver(atoms, _molecular_restraint(), pairs_provider)
            bias.compute(sim.state, sim.conditions)
    assert observed == [SLAB_PBC]


def test_loaded_scripted_cv_receives_explicit_periodicity():
    class AxialDistance(torch.nn.Module):
        def forward(
            self,
            pos: torch.Tensor,
            cell: torch.Tensor,
            pairs: Optional[torch.Tensor],
            pbc: Optional[Tuple[bool, bool, bool]] = None,
        ) -> torch.Tensor:
            delta = pos[1, 2] - pos[0, 2]
            if pbc is None or pbc[2]:
                length = cell[2, 2]
                delta = delta - torch.round(delta / length) * length
            return delta.abs()

    with io.BytesIO() as artifact:
        torch.jit.save(torch.jit.script(AxialDistance()), artifact)
        artifact.seek(0)
        cv = torch.jit.load(artifact)

    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]])
    cell = np.diag([8.0, 9.0, 1.75])
    restraint = CoordinationRestraint(cv, target=0.5, kappa=2.0)
    assert restraint.evaluate(positions, cell, pbc=SLAB_PBC)["cv"] == pytest.approx(0.95)
    assert restraint.evaluate(positions, cell, pbc=(True, True, True))["cv"] == pytest.approx(0.8)
