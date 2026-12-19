"""MTK mass conventions and in-memory piston adoption at public driver entry."""

from operator import attrgetter
import cupy as cp
import numpy as np
import pytest
from ase import Atoms

from pydyn import ForceEvaluator, SimulationContext, State, TargetStress
from pydyn.constants import Constants
from pydyn.dynamics import BarostatConfig, MTTKNPT, PIMDMTKNPT, Simulation, SpinMTTKNPT
from pydyn.dynamics.pimd import BeadForceEvaluator, RingPolymerInitializer
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, SPIN_TORQUES, VIRIAL
from pydyn.schedules import LinearRamp
from pydyn.state import RingPolymerExtension, SpinExtension
from tests.test_classical_nph import FreeParticles, UnexpectedInitializer, gas_state

pytestmark = pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")


class FreeSpins(FreeParticles):
    implemented_properties = (*FreeParticles.implemented_properties, SPIN_TORQUES)
    cache_state_fields = frozenset({"r"})
    cache_context_fields = frozenset()

    def compute(self, state, context, properties=None):
        super().compute(state, context, properties)
        self.results[SPIN_TORQUES] = cp.zeros_like(self.results[FORCES])


def make_sim(family, config, state, temperature=300., initializers=()):
    evaluator = ForceEvaluator.from_model(FreeSpins())
    if family == "ring":
        bead_forces = BeadForceEvaluator(evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL))
        ensemble = PIMDMTKNPT(bead_forces, config, seed=7)
    elif family == "classical":
        ensemble = MTTKNPT(.1, config, evaluator)
    else:
        ensemble = SpinMTTKNPT(.1, config, evaluator)
    targets = TargetStress(dict.fromkeys(config.components, 0.), unit="GPa")
    return Simulation(state, SimulationContext(temperature, targets), .0005, initializers, ensemble)


def add_ring(state, reference=None, *, beads=4):
    state.register_extension(RingPolymerExtension(
        bead_r=cp.repeat(state.local.r[None], beads, axis=0),
        bead_p=cp.repeat(state.local.p[None], beads, axis=0),
        T_ref=reference,
    ))


@pytest.mark.parametrize("ring_reference", [None, 375.])
@pytest.mark.parametrize("schedule", ["replacement", "ramp"])
def test_four_bead_reference_mass_at_initialization_first_step_and_hot_bath(ring_reference, schedule):
    state = gas_state()
    add_ring(state, ring_reference)
    taus = {"x": .25, "y": .5, "z": .75}
    config = BarostatConfig(tuple(taus), p_tau=taus)
    temperature = LinearRamp(300., 600., 0., .0005) if schedule == "ramp" else 300.
    sim = make_sim("ring", config, state, temperature)

    # Independent scalar reference for P=4 and four atoms. The chain is at
    # the initial physical bath temperature even when the ring supplies T_ref.
    reference = 300. if ring_reference is None else ring_reference
    expected = [4 * 4 * Constants.kB * reference * tau**2 for tau in (.25, .5, .75)]
    chain_mass = Constants.kB * 300. * .25**2
    def check_masses(step, target):
        assert sim.step_count == step and sim.conditions.target_temp == target
        piston = state.mttk_barostat
        np.testing.assert_allclose(piston.W.get(), expected, rtol=1e-15, atol=0.)
        np.testing.assert_allclose(piston.R.get(), [chain_mass] * 3 + [1.], rtol=1e-15, atol=0.)

    sim.initialize()
    check_masses(0, 300.)
    sim.step()
    check_masses(1, 300.)
    if schedule == "replacement":
        sim.context.target_temp = 600.
    sim.run(1)
    check_masses(2, 600.)


@pytest.mark.parametrize("sampling_temp,bath_temp", [(600., 300.), (None, 600.)],
                         ids=["explicit-sampling-temperature", "inherited-bath-temperature"])
def test_ring_resampling_conflict_precedes_rng_and_writes(sampling_temp, bath_temp):
    config = BarostatConfig.iso(.5)
    source = gas_state()
    add_ring(source, 300.)
    make_sim("ring", config, source).run(1)
    frame = source.copy()
    piston = frame.mttk_barostat
    rng = cp.random.default_rng(213)
    initializer = RingPolymerInitializer(target_temp=sampling_temp, rng=rng)
    sim = make_sim("ring", config, frame, temperature=bath_temp, initializers=[initializer])

    with pytest.raises(ValueError, match="sampling temperature.*bound PIMD piston reference"):
        sim.initialize()

    assert (sim.step_count, sim.time) == (0, 0.)
    assert frame.mttk_barostat is piston
    assert frame.ring_polymer.T_ref == source.ring_polymer.T_ref == 300.
    for name in ("local.r", "local.p", "box"):
        cp.testing.assert_array_equal(attrgetter(name)(frame), attrgetter(name)(source))
    for name in ("bead_r", "bead_p"):
        cp.testing.assert_array_equal(getattr(frame.ring_polymer, name), getattr(source.ring_polymer, name))
    np.testing.assert_equal(piston.state_dict(frame, None), source.mttk_barostat.state_dict(source, None))
    cp.testing.assert_array_equal(rng.standard_normal(8), cp.random.default_rng(213).standard_normal(8))


@pytest.mark.parametrize("sampling_temp,bath_temp", [(300., 300.), (None, 300.), (300., 600.)],
                         ids=["explicit-match", "inherited-match", "explicit-match-with-hot-bath"])
def test_ring_resampling_at_bound_temperature_keeps_evolved_piston(sampling_temp, bath_temp):
    config = BarostatConfig.iso(.5)
    source = gas_state()
    add_ring(source, 300.)
    make_sim("ring", config, source).run(1)
    frame = source.copy()
    piston = frame.mttk_barostat
    initializer = RingPolymerInitializer(target_temp=sampling_temp, rng=cp.random.default_rng(213))
    sim = make_sim("ring", config, frame, temperature=bath_temp, initializers=[initializer])
    sim.initialize()

    assert frame.ring_polymer.T_ref == 300.
    assert sim.conditions.target_temp == bath_temp
    assert not cp.array_equal(frame.ring_polymer.bead_p, source.ring_polymer.bead_p)
    assert frame.mttk_barostat is piston
    np.testing.assert_equal(piston.state_dict(frame, None), source.mttk_barostat.state_dict(source, None))
    sim.step()
    cp.testing.assert_array_equal(piston.W, source.mttk_barostat.W)
    cp.testing.assert_array_equal(piston.R, source.mttk_barostat.R)


@pytest.mark.parametrize("source,target", [
    ("classical", "ring"), ("ring", "classical"), ("spin", "ring"), ("ring", "spin"),
])
def test_incompatible_copied_piston_rejected_before_initializers(source, target):
    config = BarostatConfig.iso(.5)
    # At N=1, P=2 the two mass laws coincide numerically. Identity must
    # survive State.copy even here, without relying on the value of W.
    state = State().from_atoms(Atoms("He", cell=[8., 8., 8.], pbc=True))
    if source == "ring":
        add_ring(state, beads=2)
    if source == "spin":
        state.register_extension(SpinExtension(cp.ones_like(state.local.r)))
    origin = make_sim(source, config, state)
    origin.initialize()
    frame = state.copy()
    if target == "ring":
        add_ring(frame, beads=2)
    if target == "spin":
        frame.register_extension(SpinExtension(cp.ones_like(frame.local.r)))
    sim = make_sim(target, config, frame, initializers=[UnexpectedInitializer()])
    momenta = frame.local.p.copy()
    piston = frame.mttk_barostat
    np.testing.assert_allclose(piston.W.get(), 2 * Constants.kB * 300. * .5**2, rtol=1e-15)
    with pytest.raises(ValueError, match="Classical and PIMD piston masses are incompatible"):
        sim.run(1)
    cp.testing.assert_array_equal(frame.local.p, momenta)
    cp.testing.assert_array_equal(piston.W, state.mttk_barostat.W)
    assert frame.mttk_barostat is piston and sim.step_count == 0


@pytest.mark.parametrize("change", ["reference temperature", "bead count"])
def test_incompatible_ring_rejected_before_initializer(change):
    config = BarostatConfig.iso(.5)
    state = gas_state()
    add_ring(state, 300.)
    origin = make_sim("ring", config, state)
    origin.initialize()
    frame = state.copy()
    if change == "bead count":
        frame.register_extension(RingPolymerExtension(P=2, T_ref=300.))
    else:
        frame.ring_polymer.T_ref = 301.
    sim = make_sim("ring", config, frame, initializers=[UnexpectedInitializer()])
    with pytest.raises(ValueError, match="piston inertia differs"):
        sim.initialize()


def test_copied_piston_with_invalid_reference_volume_rejected_before_initializer():
    config = BarostatConfig.iso(.5)
    state = gas_state()
    add_ring(state)
    make_sim("ring", config, state).initialize()
    copied = state.copy()
    copied.mttk_barostat.reference_volume *= -1
    sim = make_sim("ring", config, copied, initializers=[UnexpectedInitializer()])
    with pytest.raises(ValueError, match="positive reference cell volume"):
        sim.initialize()
