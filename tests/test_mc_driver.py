import cupy as cp
import numpy as np
import pytest

from pydyn.context import SimulationContext
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import MAGNETIC_ENERGY
from pydyn.mc.driver import MonteCarlo
from pydyn.mc.energy import ForceEvaluatorEnergy
from pydyn.mc.moves import CartesianSpinMove
from pydyn.mc.sampler import MetropolisSampler
from pydyn.mc.targets import CanonicalTarget
from pydyn.state import CanonicalSpinExtension, State


class RecordingSampler:
    def __init__(self, default_attempts=3):
        self.natural_attempts = default_attempts
        self.initialize_calls = 0
        self.attempt_calls = 0
        self.attempt_count = 0
        self.acceptance_rate = 0.5
        self.statistics = {}

    def initialize(self, state, conditions):
        self.initialize_calls += 1

    def default_attempts(self, state):
        return self.natural_attempts

    def run_attempts(self, state, conditions, attempts):
        self.attempt_calls += attempts
        self.attempt_count += attempts
        return [True] * attempts


class RecordingObserver:
    def __init__(self):
        self.initialize_calls = 0
        self.finalize_calls = 0
        self.steps = []

    def initialize(self):
        self.initialize_calls += 1

    def __call__(self, driver):
        self.steps.append(driver.step_count)

    def finalize(self):
        self.finalize_calls += 1


def test_monte_carlo_step_runs_one_sweep_and_notifies_observer():
    sampler = RecordingSampler(default_attempts=3)
    observer = RecordingObserver()
    mc = MonteCarlo(
        state=object(),
        context=SimulationContext(target_temp=300.0),
        sampler=sampler,
        observers=[observer],
    )

    mc.step()

    assert sampler.initialize_calls == 1
    assert sampler.attempt_calls == 3
    assert mc.step_count == 1
    assert mc.attempt_count == 3
    assert observer.steps == [1]
    assert not hasattr(mc, "time")


def test_monte_carlo_uses_explicit_attempts_per_sweep():
    sampler = RecordingSampler(default_attempts=7)
    mc = MonteCarlo(
        object(),
        SimulationContext(target_temp=300.0),
        sampler,
        attempts_per_sweep=2,
    )

    mc.step()

    assert sampler.attempt_calls == 2


def test_monte_carlo_initialize_is_idempotent():
    sampler = RecordingSampler()
    observer = RecordingObserver()
    mc = MonteCarlo(
        object(),
        SimulationContext(target_temp=300.0),
        sampler,
        observers=[observer],
    )

    mc.initialize()
    mc.initialize()

    assert sampler.initialize_calls == 1
    assert observer.initialize_calls == 1


def test_monte_carlo_run_and_finalize_observer_lifecycle():
    sampler = RecordingSampler(default_attempts=2)
    observer = RecordingObserver()
    mc = MonteCarlo(
        object(),
        SimulationContext(target_temp=300.0),
        sampler,
        observers=[observer],
    )

    mc.run(3)
    mc.finalize()

    assert mc.step_count == 3
    assert mc.attempt_count == 6
    assert observer.steps == [1, 2, 3]
    assert observer.finalize_calls == 1


@pytest.mark.parametrize("attempts", [True, 0, -1, 1.5, "2"])
def test_monte_carlo_rejects_invalid_attempts_per_sweep(attempts):
    with pytest.raises((TypeError, ValueError), match="attempts_per_sweep"):
        MonteCarlo(
            object(),
            SimulationContext(target_temp=300.0),
            RecordingSampler(),
            attempts_per_sweep=attempts,
        )


@pytest.mark.parametrize("nsweeps", [True, -1, 1.5, "2"])
def test_monte_carlo_run_rejects_invalid_sweep_count(nsweeps):
    mc = MonteCarlo(
        object(),
        SimulationContext(target_temp=300.0),
        RecordingSampler(),
    )

    with pytest.raises((TypeError, ValueError), match="nsweeps"):
        mc.run(nsweeps)


def test_monte_carlo_runs_real_spin_sampler_without_touching_atomic_state():
    state = State(
        r=cp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        p=cp.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        m=cp.ones(2),
        box=cp.eye(3) * 10.0,
        atomic_number=cp.asarray([26, 26]),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            spins=cp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            momenta=cp.asarray([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]]),
            inertias=1.0,
        )
    )
    before_r = state.r.copy()
    before_p = state.p.copy()
    before_pi = state.spin.momenta.copy()
    before_spins = state.spin.spins.copy()
    model = LandauHeisenbergForceModel(a=0.0, b=0.0, J=0.0)
    sampler = MetropolisSampler(
        moves=[CartesianSpinMove(0.2)],
        energy=ForceEvaluatorEnergy(
            ForceEvaluator.from_model(model), [MAGNETIC_ENERGY]
        ),
        target=CanonicalTarget(),
        seed=20260904,
    )
    mc = MonteCarlo(
        state,
        SimulationContext(target_temp=300.0),
        sampler,
    )

    mc.run(2)

    assert not bool(cp.array_equal(state.spin.spins, before_spins))
    cp.testing.assert_array_equal(state.r, before_r)
    cp.testing.assert_array_equal(state.p, before_p)
    cp.testing.assert_array_equal(state.spin.momenta, before_pi)
    assert 0.0 <= sampler.acceptance_rate <= 1.0
