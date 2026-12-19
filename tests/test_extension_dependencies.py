"""A renamed extension and the particle position must remain distinct force inputs."""

import cupy as cp
import numpy as np
import pytest
from ase import Atoms

from pydyn import SimulationContext, State
from pydyn.constants import Constants
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import (
    EMTForceModel, FORCES, ForceEvaluator, ForceModel, LinearCombinationForceModel,
)
from pydyn.state import Extension


class AnchorAtom(Extension):
    descriptor = "atom"

    def __init__(self, position):
        self.position = cp.array(position, dtype=cp.float64, copy=True)

    def copy(self):
        return AnchorAtom(self.position)

    def configure_same_as(self, other):
        return type(other) is type(self) and bool(cp.array_equal(self.position, other.position))


class Spring(ForceModel):
    """Tether each particle to a prescribed tip with stiffness 1 eV/Å²."""

    implemented_properties = [FORCES]
    cache_context_fields = frozenset()

    def __init__(self, position_field):
        super().__init__()
        self.cache_state_fields = frozenset({position_field, "tip.position"})
        self.evaluations = []

    def compute(self, state, context, properties=None):
        _, needed = self.begin_compute(state, context, properties)
        if needed:
            tip = state.get_extension("tip", required=True)
            self.results[FORCES] = tip.position - state.local.r
            self.evaluations.append(self.results[FORCES].copy())


def test_combined_emt_and_spring_preserve_the_moving_tip_dependency():
    atoms = Atoms("Cu2", positions=[[4., 4., 4.], [6.5, 4., 4.]], cell=[10.] * 3)
    state = State().from_atoms(atoms)
    tip = AnchorAtom([4.1, 4., 4.])
    state.register_extension(tip, name="tip")
    emt = EMTForceModel()
    mixed = LinearCombinationForceModel({"emt": emt, "spring": Spring("atom.position")})
    mixed.compute(state, None, [FORCES])
    assert mixed.cache_matches(state, None)
    tip.position[0] += 0.05
    assert not mixed.cache_matches(state, None)
    assert emt.cache_matches(state, None)
    mixed.compute(state, None, [FORCES])
    reference = EMTForceModel()
    reference.compute(state, None, [FORCES])
    expected = reference.results[FORCES] + (tip.position - state.local.r)
    cp.testing.assert_array_equal(mixed.results[FORCES], expected)


@pytest.mark.parametrize("backend", [None, "auto"], ids=["ordinary", "auto"])
@pytest.mark.parametrize("position_field", ["atom.position", "r"])
def test_moved_tip_refreshes_first_verlet_kick(backend, position_field):
    atoms = Atoms("Cu", positions=[[4., 4., 4.]], cell=[10.] * 3)
    tip = np.array([4.1, 4., 4.])
    shift = np.array([0.05, 0., 0.])
    state = State().from_atoms(atoms)
    state.register_extension(AnchorAtom(tip), name="tip")
    spring = Spring(position_field)
    ensemble = VelocityVerlet(ForceEvaluator.from_model(spring))
    dt = 0.001  # ps
    sim = Simulation(state, SimulationContext(), dt, [], ensemble)
    if backend is not None:
        report = sim.prepare(backend=backend)
        assert report["execution_type"] == "fallback", report

    r = atoms.get_positions()
    p = np.zeros_like(r)
    mass = atoms.get_masses()[:, None]
    half_kick = 0.5 * dt * Constants.e_to_mv2
    for step, anchor in enumerate((tip, tip + shift), start=1):
        if step == 2:
            # Check the exact snapshot before the driver's conservative invalidation.
            assert spring.cache_matches(state, sim.conditions)
            state.get_extension("tip").position[0] += shift[0]
            assert not spring.cache_matches(state, sim.conditions)
            sim.invalidate_caches({"tip.position"})
        sim.run(1)

        # Independent Verlet reference. Never request extra forces between runs.
        initial_force = anchor - r
        p_half = p + half_kick * initial_force
        r = r + dt * p_half / mass
        final_force = anchor - r
        p = p_half + half_kick * final_force
        assert len(spring.evaluations) == 2 * step
        actual = cp.asnumpy(cp.stack(spring.evaluations[-2:]))
        np.testing.assert_allclose(actual, [initial_force, final_force], atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(cp.asnumpy(state.local.r), r, atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(cp.asnumpy(state.local.p), p, atol=2e-13, rtol=2e-13)
    sim.finalize()
