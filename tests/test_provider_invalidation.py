"""Plain Python providers can own physical parameters in their state attribute."""
from dataclasses import dataclass

import cupy as cp
import pytest
from ase import Atoms

from pydyn import CanonicalSpinExtension, State
from pydyn.forces import (
    FORCES, MAGNETIC_ENERGY, POTENTIAL_ENERGY, ForceEvaluator, LinearCombinationForceModel,
)
from pydyn.mc import (
    CanonicalTarget, ForceEvaluatorEnergy, MetropolisSampler, MonteCarlo, SpinRotationMove,
)


class DiatomicSurface:
    implemented_properties = (POTENTIAL_ENERGY, FORCES)
    coeffs = {"ground": (2.0, 1.0, 0.0), "excited": (1.0, 1.5, 0.5)}

    def __init__(self, electronic_state):
        self.state = electronic_state
        self.results = {}
        self.invalidations = 0

    def invalidate_results(self):
        self.results.clear()
        self.invalidations += 1

    def compute(self, state, context, properties=None):
        k, r0, offset = self.coeffs[self.state]
        displacement = state.local.r[1] - state.local.r[0]
        r = cp.linalg.norm(displacement)
        force = k * (r - r0) * displacement / r
        self.results = {
            POTENTIAL_ENERGY: 0.5 * k * (r - r0) ** 2 + offset,
            FORCES: cp.stack((force, -force)),
        }


def test_set_weights_preserves_electronic_states(mock_context):
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.25, 0, 0]], cell=[10] * 3)
    state = State().from_atoms(atoms)
    conditions = mock_context.resolve(step=0, time=0.0)
    ground, excited = DiatomicSurface("ground"), DiatomicSurface("excited")
    mixed = LinearCombinationForceModel(
        {"a": ground, "b": excited}, {"a": 0.75, "b": 0.25}
    )
    evaluator = ForceEvaluator.from_model(mixed)

    def check_window(energy, force_x):
        assert (ground.state, excited.state) == ("ground", "excited")
        packet = evaluator.compute(state, conditions, [POTENTIAL_ENERGY, FORCES])
        assert float(packet[POTENTIAL_ENERGY]) == pytest.approx(energy, abs=1e-12)
        expected = cp.asarray([[force_x, 0, 0], [-force_x, 0, 0]])
        cp.testing.assert_allclose(packet[FORCES], expected, rtol=0, atol=1e-12)

    # At 1.25 Å the pure surfaces give (E, F0x) of (0.0625, 0.5) and (0.53125, -0.25).
    check_window(0.1796875, 0.3125)
    mixed.set_weights({"a": 0.25, "b": 0.75})
    assert ground.invalidations == excited.invalidations == 1
    assert not ground.results and not excited.results
    check_window(0.4140625, -0.0625)


@dataclass(frozen=True)
class Fit:
    J: float


class Exchange:
    def __init__(self, fit):
        self.state = fit
        self.results = {}

    def compute(self, state, context, properties=None):
        a, b = state.spin.spins
        self.results = {MAGNETIC_ENERGY: -self.state.J * cp.dot(a, b)}


@pytest.fixture
def fitted_exchange():
    atoms = Atoms("Fe2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10] * 3, pbc=True)
    state = State().from_atoms(atoms)
    spins = cp.asarray([[1.0, 0, 0], [1.0, 0, 0]])
    state.register_extension(CanonicalSpinExtension(spins, inertias=1.0))
    fit = Fit(J=0.25)
    return state, fit, Exchange(fit)


def test_full_invalidation_preserves_exchange_fit(fitted_exchange, mock_context):
    state, fit, model = fitted_exchange
    evaluator = ForceEvaluator.from_model(model)
    conditions = mock_context.resolve(step=0, time=0.0)

    def energy():
        packet = evaluator.compute(state, conditions, [MAGNETIC_ENERGY])
        return float(packet[MAGNETIC_ENERGY])

    assert energy() == -0.25
    evaluator.invalidate()
    assert model.state is fit
    assert not model.results and not evaluator.results
    assert energy() == -0.25


def test_full_energy_mc_trial_preserves_exchange_fit(fitted_exchange, mock_context):
    state, fit, model = fitted_exchange
    sampler = MetropolisSampler(
        moves=[SpinRotationMove(theta_max=0.2)],
        target=CanonicalTarget(),
        energy=ForceEvaluatorEnergy(ForceEvaluator.from_model(model), [MAGNETIC_ENERGY]),
        seed=0,
    )
    mc = MonteCarlo(state, mock_context, sampler, attempts_per_sweep=1)
    mc.initialize()
    assert sampler.current_energy == -0.25
    mc.step()
    assert mc.step_count == mc.attempt_count == 1
    assert model.state is fit
    a, b = state.spin.spins
    assert sampler.current_energy == pytest.approx(-fit.J * float(a @ b), abs=1e-12)
