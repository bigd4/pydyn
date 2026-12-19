"""Public fixed-cell runs and ring-Hamiltonian checks for centroid bias."""

import math
import subprocess
import sys

import cupy as cp
import numpy as np
import pytest

from pydyn import ForceEvaluator, RingPolymerExtension, SimulationContext, State, TargetStress
from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella, centroid_of
from pydyn.constants import Constants
from pydyn.dynamics import (
    BarostatConfig, BeadForceEvaluator, PIMDMTKNPH, PIMDMTKNPT, PIMDNVT,
    RingPolymerInitializer, Simulation,
)
from pydyn.forces.base import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)
TEMPERATURE = 300.0


class HarmonicModel(ForceModel):
    implemented_properties = PROPERTIES
    cache_state_fields = frozenset({"r"})
    cache_context_fields = frozenset()

    def __init__(self, xp, k):
        super().__init__()
        self.xp = xp
        self.k = k
        self.calls = 0

    def cache_parameter_key(self):
        return self.k

    def values(self, r):
        force = -self.k * r
        return {FORCES: force, POTENTIAL_ENERGY: 0.5 * self.k * (r**2).sum(axis=(-1, -2)),
                VIRIAL: r.swapaxes(-1, -2) @ force}

    def compute(self, view, context, properties=None):
        self.calls += 1
        self.results = self.values(view.r)
        self.results[POTENTIAL_ENERGY] = float(self.results[POTENTIAL_ENERGY])


class BatchedHarmonicModel(HarmonicModel):
    def __init__(self, xp, k):
        super().__init__(xp, k)
        self.batch_calls = 0

    def compute_batch(self, states, context, *, properties):
        self.batch_calls += 1
        return self.values(self.xp.stack([view.r for view in states]))


def _state(xp, positions, beads, *, bead_r=None, bead_p=None):
    r = xp.array(positions, dtype=xp.float64)
    p = xp.zeros_like(r) if bead_p is None else bead_p.mean(axis=0)
    state = State(r=r, p=p, m=xp.full(len(r), 4.0), box=10.0 * xp.eye(3),
                  atomic_number=xp.full(len(r), 2), pbc=xp.ones(3, dtype=bool))
    ring = RingPolymerExtension(P=beads, T_ref=TEMPERATURE, nm_factor=xp.ones(beads),
                                bead_r=bead_r, bead_p=bead_p)
    state.register_extension(ring)
    if bead_r is not None:
        ring.sync_from_beads(state)
    return state


def _bead(model):
    return BeadForceEvaluator(ForceEvaluator.from_model(model), PROPERTIES)


def test_four_bead_ring_term_and_single_bead_finite_difference(numpy_state):
    def frame(offset):
        q = np.zeros((4, 1, 3))
        q[:, 0, 0] = [offset, 2.0, 1.0, 3.0]
        return _state(np, q.mean(axis=0), 4, bead_r=q, bead_p=np.zeros_like(q))

    # The physical potential is flat. Independently shifting one bead probes
    # the derivative of the full ring potential used by the momentum kick.
    evaluator = CentroidBiasBeadEvaluator(_bead(HarmonicModel(np, 0.0)), HarmonicUmbrella(2.0))
    state = frame(0.0)
    packet = evaluator.compute(state)
    np.testing.assert_array_equal(centroid_of(state.ring_polymer.bead_r), [[1.5, 0.0, 0.0]])
    assert packet.bias_energy == 2.25
    assert packet.energy.sum() == 9.0
    np.testing.assert_array_equal(packet.forces[:, 0], [[-3.0, 0.0, 0.0]] * 4)
    assert evaluator.last_evaluation(state)["PE"] == 0.0
    eps = 1e-5
    plus = evaluator.compute(frame(eps)).energy.sum()
    minus = evaluator.compute(frame(-eps)).energy.sum()
    assert packet.forces[0, 0, 0] == pytest.approx(-(plus - minus) / (2 * eps), abs=1e-9)


def test_one_bead_nvt_matches_classical_langevin_umbrella(numpy_state):
    q = np.array([[1.1, 0.2, -0.3]])
    p = np.array([[0.5, -0.4, 0.3]])
    center = np.array([0.5, 0.0, 0.0])
    state = _state(np, q, 1, bead_r=q[None].copy(), bead_p=p[None].copy())
    model = HarmonicModel(np, 0.3)
    biased = CentroidBiasBeadEvaluator(_bead(model), HarmonicUmbrella(2.0, center))
    dt, tau = 0.0002, 0.08
    ensemble = PIMDNVT(biased, tau=tau, rng=np.random.default_rng(8))
    sim = Simulation(state, SimulationContext(TEMPERATURE), dt, [], ensemble)
    observed = []
    sim.attach(lambda driver: observed.append((driver.state.local.r.copy(), driver.state.local.p.copy())))
    sim.run(5)

    # Classical OU / velocity-Verlet / OU splitting with the same bath draws.
    rng = np.random.default_rng(8)
    decay = math.exp(-dt / (2 * tau))
    mass = 4.0
    noise = math.sqrt((1.0 - decay**2) * mass * Constants.kB * TEMPERATURE * Constants.e_to_mv2)
    for position, momentum in observed:
        p = decay * p + noise * rng.standard_normal((1, 3))
        p += 0.5 * dt * Constants.e_to_mv2 * (-0.3 * q - 2.0 * (q - center))
        q += dt * p / mass
        p += 0.5 * dt * Constants.e_to_mv2 * (-0.3 * q - 2.0 * (q - center))
        p = decay * p + noise * rng.standard_normal((1, 3))
        np.testing.assert_allclose(position, q, rtol=0, atol=1e-12)
        np.testing.assert_allclose(momentum, p, rtol=0, atol=1e-11)


def _run_window(xp, model, strength):
    state = _state(xp, [[0.3, 0.5, 0.7], [1.0, 0.5, 0.2]], 4)
    physical = _bead(model)
    evaluator = physical if strength is None else CentroidBiasBeadEvaluator(
        physical, HarmonicUmbrella(strength),
    )
    sim = Simulation(state, SimulationContext(TEMPERATURE), 0.0002, [RingPolymerInitializer()],
                     PIMDNVT(evaluator, kind="cayley"), trajectory_seed=2026)
    frames = []
    sim.attach(lambda driver: frames.append((driver.state.ring_polymer.bead_r.copy(),
                                             driver.state.ring_polymer.bead_p.copy())))
    sim.run(5)
    return sim, physical, frames


def test_zero_strength_preserves_seeded_nvt_trajectory(numpy_state):
    baseline, _, expected = _run_window(np, HarmonicModel(np, 0.3), None)
    biased, _, observed = _run_window(np, HarmonicModel(np, 0.3), 0.0)
    for (q, p), (biased_q, biased_p) in zip(expected, observed, strict=True):
        np.testing.assert_array_equal(q, biased_q)
        np.testing.assert_array_equal(p, biased_p)
    assert baseline.ensemble.thermostat.draws == biased.ensemble.thermostat.draws == 10
    assert biased.ensemble.force_evaluator.last_evaluation(biased.state)["U_bias"] == 0.0


@pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")
def test_serial_and_batched_biased_runs_keep_physical_packets_independent():
    scalar_model, batch_model = HarmonicModel(cp, 0.3), BatchedHarmonicModel(cp, 0.3)
    first, _, serial = _run_window(cp, scalar_model, 0.4)
    second, physical, batch = _run_window(cp, batch_model, 0.4)
    assert scalar_model.calls > 0
    assert batch_model.calls == 0 and batch_model.batch_calls * 4 == scalar_model.calls
    for (q, p), (batch_q, batch_p) in zip(serial, batch, strict=True):
        cp.testing.assert_allclose(q, batch_q, rtol=0, atol=1e-12)
        cp.testing.assert_allclose(p, batch_p, rtol=0, atol=1e-11)

    state, context = second.state, second.conditions
    before = physical.compute(state, context)
    expected = batch_model.values(state.ring_polymer.bead_r)
    merged = second.ensemble.force_evaluator.compute(state, context)
    after = physical.compute(state, context)
    assert before is after
    for prop in PROPERTIES:
        cp.testing.assert_allclose(after.require(prop), expected[prop], atol=1e-12)
        assert not cp.shares_memory(merged.require(prop), after.require(prop))
    assert not cp.shares_memory(merged.physical_energy, after.energy)
    assert float(merged.energy.sum() - after.energy.sum()) == pytest.approx(4 * merged.bias_energy)
    for sim in (first, second):
        values = sim.ensemble.get_estimators(sim.state, sim.conditions)
        assert values["PE"] == pytest.approx(float(expected[POTENTIAL_ENERGY].mean()))
        assert values["U_bias"] == pytest.approx(merged.bias_energy)


@pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
def test_variable_cell_refuses_umbrella_before_initializing(ensemble_type):
    state = _state(cp, [[0.2, 0.3, 0.4]], 4)
    model = HarmonicModel(cp, 0.3)
    evaluator = CentroidBiasBeadEvaluator(_bead(model), HarmonicUmbrella(1.0))
    stress = TargetStress.constant(dict.fromkeys("xyz", 1.0), unit="GPa")
    sim = Simulation(state, SimulationContext(TEMPERATURE, stress), 0.001,
                     [RingPolymerInitializer()], ensemble_type(evaluator, BarostatConfig.iso(p_tau=1.0)))
    with pytest.raises(ValueError, match="requires a fixed cell.*Use PIMDNVT"):
        sim.run(1)
    assert sim.step_count == model.calls == 0
    assert state.ring_polymer.bead_r is None
    assert not state.has_extension("mttk_barostat")


def test_generic_centroid_import_does_not_load_torch():
    subprocess.run([sys.executable, "-c", """
import sys
from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
"""], check=True)
