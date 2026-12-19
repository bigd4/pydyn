from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest

from pydyn.context import SimulationContext
from pydyn.dynamics.ensembles.tspin import TSPINNVT
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import MAGNETIC_ENERGY
from pydyn.mc.energy import ForceEvaluatorEnergy
from pydyn.mc.moves import CartesianSpinMove
from pydyn.mc.sampler import MetropolisSampler
from pydyn.mc.targets import CanonicalTarget
from pydyn.mc.updater import MonteCarloUpdater
from pydyn.dynamics import Simulation, StepCandidate
from pydyn.state import CanonicalSpinExtension, State


class RecordingSampler:
    def __init__(self):
        self.initialize_calls = []
        self.synchronize_calls = []
        self.run_calls = []

    def initialize(self, state, conditions):
        self.initialize_calls.append((state, conditions))

    def synchronize(self, state, conditions):
        self.synchronize_calls.append((state, conditions))

    def run_attempts(self, state, conditions, attempts):
        self.run_calls.append((state, conditions, attempts))


def test_monte_carlo_updater_runs_at_completed_step_cadence():
    sampler = RecordingSampler()
    updater = MonteCarloUpdater(sampler=sampler, interval=3, attempts=5)
    state = object()
    conditions = SimpleNamespace(target_temp=300.0)
    updater.initialize(state, conditions)

    for completed_step in range(1, 7):
        updater.update(state, StepCandidate(
            completed_step, completed_step * .001, conditions, (completed_step - 1, (completed_step - 1) * .001)
        ))

    assert len(sampler.initialize_calls) == 1
    assert len(sampler.synchronize_calls) == 2
    assert [call[2] for call in sampler.run_calls] == [5, 5]
    assert [
        completed_step
        for completed_step in range(1, 7)
        if completed_step % 3 == 0
    ] == [3, 6]


@pytest.mark.parametrize(
    "keyword, value",
    [
        ("interval", True),
        ("interval", 0),
        ("interval", -1),
        ("interval", 1.5),
        ("attempts", True),
        ("attempts", 0),
        ("attempts", -1),
        ("attempts", "2"),
    ],
)
def test_monte_carlo_updater_rejects_invalid_integer_configuration(
    keyword, value
):
    arguments = {"sampler": RecordingSampler(), "interval": 1, "attempts": 2}
    arguments[keyword] = value

    with pytest.raises((TypeError, ValueError), match=keyword):
        MonteCarloUpdater(**arguments)


def test_monte_carlo_updater_rejects_invalid_candidate_step():
    updater = MonteCarloUpdater(RecordingSampler(), interval=1, attempts=1)

    with pytest.raises((TypeError, ValueError), match="candidate.step"):
        updater.update(object(), StepCandidate(True, .001, SimpleNamespace(), (0, 0.)))


def hybrid_state():
    state = State(
        r=cp.asarray([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        p=cp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        m=cp.ones(3),
        box=cp.eye(3) * 20.0,
        atomic_number=cp.asarray([26, 26, 26]),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            spins=cp.asarray(
                [[0.2, -0.1, 0.05], [0.0, 0.0, 0.0], [-0.15, 0.08, 0.03]]
            ),
            momenta=cp.asarray(
                [[0.04, -0.02, 0.01], [0.0, 0.0, 0.0], [-0.03, 0.01, 0.02]]
            ),
            inertias=cp.asarray([1.0, 2.0, 1.5]),
            active_mask=cp.asarray([True, False, True]),
        )
    )
    return state


def spin_sampler(model, seed=17):
    evaluator = ForceEvaluator.from_model(model)
    return evaluator, MetropolisSampler(
        moves=[CartesianSpinMove(0.05)],
        energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
        target=CanonicalTarget(),
        seed=seed,
    )


@pytest.mark.parametrize("initialized", [False, True])
def test_mc_energy_neighbor_binding_checked_before_spin_updates(initialized):
    from pydyn.dynamics import TSPINMaxwellBoltzmannDistribution
    from pydyn.neighbors import SharedNeighborList

    state = hybrid_state()
    service = SharedNeighborList({"short": 4., "full": 6.})
    # Same Hamiltonian. Only the MC updater requests the energy route.
    def model():
        return LandauHeisenbergForceModel(
            a=.05, b=.1, J=.005, cutoff=5.5, neighbor_list=service.view("full")
        )

    energy = model()
    evaluator = ForceEvaluator(ForceRegistry({MAGNETIC_ENERGY: energy}, default_model=model()))
    sampler = MetropolisSampler(
        moves=[CartesianSpinMove(.05)],
        energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
        target=CanonicalTarget(), seed=29,
    )
    sim = Simulation(
        state, SimulationContext(target_temp=300., constraints=[]), .0005,
        [TSPINMaxwellBoltzmannDistribution()], TSPINNVT(.08, evaluator),
        updaters=[MonteCarloUpdater(sampler, interval=1, attempts=2)],
    )
    if initialized:
        sim.initialize()
    spins, momenta = state.spin.spins.copy(), state.spin.momenta.copy()
    energy.neighbor_list = service.view("short")
    with pytest.raises(ValueError, match="cutoff"):
        sim.run(1)
    assert sim.step_count == sim.time == sampler.attempt_count == 0
    cp.testing.assert_array_equal(state.spin.spins, spins)
    cp.testing.assert_array_equal(state.spin.momenta, momenta)


def test_real_tspin_mc_hybrid_preserves_clock_and_exposes_mc_state_to_next_force():
    class RecordingLandauHeisenberg(LandauHeisenbergForceModel):
        def __init__(self):
            super().__init__(a=0.0, b=0.0, J=0.0)
            self.spin_inputs = []

        def compute(self, state, context, properties=None):
            self.spin_inputs.append(state.spin.spins.copy())
            return super().compute(state, context, properties)

    state = hybrid_state()
    initial_r = state.local.r.copy()
    initial_p = state.local.p.copy()
    model = RecordingLandauHeisenberg()
    evaluator, sampler = spin_sampler(model)
    updater = MonteCarloUpdater(sampler, interval=1, attempts=2)
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=300.0),
        dt=0.0005,
        initializer=[],
        ensemble=TSPINNVT(0.08, evaluator),
        updaters=[updater],
    )

    simulation.step()
    after_first_mc = state.spin.spins.copy()
    model.spin_inputs.clear()
    simulation.step()

    assert bool(cp.array_equal(model.spin_inputs[0], after_first_mc))
    assert simulation.step_count == 2
    assert simulation.time == pytest.approx(0.001)
    assert sampler.attempt_count == 4
    cp.testing.assert_array_equal(state.local.r, initial_r)
    cp.testing.assert_array_equal(state.local.p, initial_p)
    cp.testing.assert_array_equal(state.spin.spins[1], cp.zeros(3))
    cp.testing.assert_array_equal(state.spin.momenta[1], cp.zeros(3))
    assert bool(cp.all(cp.isfinite(state.spin.spins)))
    assert bool(cp.all(cp.isfinite(state.spin.momenta)))
    assert bool(cp.all(cp.isfinite(state.tspin_nh_thermostat.eta)))
    assert bool(cp.all(cp.isfinite(state.tspin_nh_thermostat.p_eta)))


def test_empty_updater_list_keeps_tspin_trajectory_bitwise_unchanged():
    def make_simulation(state, include_empty_updaters):
        evaluator = ForceEvaluator.from_model(
            LandauHeisenbergForceModel(a=0.7, b=0.4, J=0.0)
        )
        arguments = dict(
            state=state,
            context=SimulationContext(target_temp=300.0),
            dt=0.0005,
            initializer=[],
            ensemble=TSPINNVT(0.08, evaluator),
        )
        if include_empty_updaters:
            arguments["updaters"] = []
        return Simulation(**arguments)

    original = hybrid_state()
    omitted = make_simulation(original.copy(), False)
    empty = make_simulation(original.copy(), True)

    omitted.run(5)
    empty.run(5)

    cp.testing.assert_array_equal(omitted.state.spin.spins, empty.state.spin.spins)
    cp.testing.assert_array_equal(omitted.state.spin.momenta, empty.state.spin.momenta)
    cp.testing.assert_array_equal(
        omitted.state.tspin_nh_thermostat.eta,
        empty.state.tspin_nh_thermostat.eta,
    )
    cp.testing.assert_array_equal(
        omitted.state.tspin_nh_thermostat.p_eta,
        empty.state.tspin_nh_thermostat.p_eta,
    )
    assert omitted.step_count == empty.step_count == 5
    assert omitted.time == empty.time == pytest.approx(0.0025)


def test_updater_and_direct_sampler_generate_same_attempt_sequence():
    conditions = SimulationContext(target_temp=300.0).resolve(step=0, time=0.0)
    direct_state = hybrid_state()
    updater_state = direct_state.copy()
    _, direct = spin_sampler(
        LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=29
    )
    _, embedded = spin_sampler(
        LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=29
    )
    direct.initialize(direct_state, conditions)
    updater = MonteCarloUpdater(embedded, interval=1, attempts=10)
    updater.initialize(updater_state, conditions)

    direct_decisions = direct.run_attempts(direct_state, conditions, 10)
    updater.update(updater_state, StepCandidate(1, .001, conditions, (0, 0.)))

    cp.testing.assert_array_equal(
        direct_state.spin.spins, updater_state.spin.spins
    )
    assert direct.attempt_count == embedded.attempt_count == 10
    assert direct.statistics == embedded.statistics
    assert sum(direct_decisions) == sum(
        item.accepted for item in embedded.statistics.values()
    )


def _make_hybrid_simulation(state, interval=3, attempts=2, seed=23):
    evaluator, sampler = spin_sampler(
        LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=seed
    )
    updater = MonteCarloUpdater(sampler, interval=interval, attempts=attempts)
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=300.0),
        dt=0.0005,
        initializer=[],
        ensemble=TSPINNVT(0.08, evaluator),
        updaters=[updater],
    )
    return simulation, sampler, updater


def test_embedded_checkpoint_after_plain_md_step_continues_deterministically():
    reference, ref_sampler, ref_updater = _make_hybrid_simulation(hybrid_state())
    reference.run(7)
    assert reference.step_count % ref_updater.interval != 0
    snapshot = ref_updater.state_dict(reference.state, reference.conditions)
    checkpoint_state = reference.state.copy()
    reference.run(4)

    restored, restored_sampler, restored_updater = _make_hybrid_simulation(
        checkpoint_state
    )
    restored_conditions = SimulationContext(target_temp=300.0).resolve(
        step=0, time=0.0
    )
    restored_updater.load_state_dict(snapshot, restored.state, restored_conditions)
    restored.step_count = 7
    restored.time = 7 * restored.dt
    restored.run(4)

    cp.testing.assert_array_equal(
        reference.state.spin.spins, restored.state.spin.spins
    )
    cp.testing.assert_array_equal(
        reference.state.spin.momenta, restored.state.spin.momenta
    )
    cp.testing.assert_array_equal(
        reference.state.tspin_nh_thermostat.eta,
        restored.state.tspin_nh_thermostat.eta,
    )
    cp.testing.assert_array_equal(
        reference.state.tspin_nh_thermostat.p_eta,
        restored.state.tspin_nh_thermostat.p_eta,
    )
    assert reference.step_count == restored.step_count == 11
    assert ref_sampler.attempt_count == restored_sampler.attempt_count
    assert ref_sampler.statistics == restored_sampler.statistics
    assert ref_sampler.current_energy == pytest.approx(
        restored_sampler.current_energy, rel=1e-12
    )


def test_embedded_checkpoint_restore_rejects_tampered_state():
    simulation, _, updater = _make_hybrid_simulation(hybrid_state())
    simulation.run(7)
    assert simulation.step_count % updater.interval != 0
    snapshot = updater.state_dict(simulation.state, simulation.conditions)

    tampered = simulation.state.copy()
    tampered.spin.spins[0] += 1e-6
    _, restored_sampler = spin_sampler(
        LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=23
    )
    conditions = SimulationContext(target_temp=300.0).resolve(step=0, time=0.0)
    with pytest.raises(ValueError, match="does not match"):
        restored_sampler.load_state_dict(snapshot["sampler"], tampered, conditions)


def test_sampler_state_dict_refreshes_stale_energy_when_given_state():
    conditions = SimulationContext(target_temp=300.0).resolve(step=0, time=0.0)
    state = hybrid_state()
    _, sampler = spin_sampler(
        LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=31
    )
    sampler.initialize(state, conditions)
    sampler.run_attempts(state, conditions, 4)

    state.spin.spins[0] += 0.01

    with pytest.raises(ValueError, match="provided together"):
        sampler.state_dict(state)
    snapshot = sampler.state_dict(state, conditions)
    assert snapshot["current_energy"] == pytest.approx(
        float(sampler.energy.total_energy(state, conditions)), rel=1e-12
    )

    _, restored = spin_sampler(
        LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=31
    )
    restored.load_state_dict(snapshot, state.copy(), conditions)
    assert restored.attempt_count == sampler.attempt_count == 4
    assert restored.statistics == sampler.statistics


def test_updater_checkpoint_rejects_mismatched_cadence():
    simulation, sampler, updater = _make_hybrid_simulation(hybrid_state())
    simulation.run(3)
    snapshot = updater.state_dict(simulation.state, simulation.conditions)
    conditions = SimulationContext(target_temp=300.0).resolve(step=0, time=0.0)

    for bad_config in ({"interval": 4, "attempts": 2}, {"interval": 3, "attempts": 3}):
        _, fresh_sampler = spin_sampler(
            LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=23
        )
        bad_updater = MonteCarloUpdater(fresh_sampler, **bad_config)
        with pytest.raises(ValueError, match="cadence"):
            bad_updater.load_state_dict(
                snapshot, simulation.state.copy(), conditions
            )

    _, ok_sampler = spin_sampler(
        LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=23
    )
    ok_updater = MonteCarloUpdater(ok_sampler, interval=3, attempts=2)
    ok_updater.load_state_dict(snapshot, simulation.state.copy(), conditions)
    assert ok_sampler.attempt_count == sampler.attempt_count


def test_updater_checkpoint_rejects_malformed_snapshot():
    simulation, _, updater = _make_hybrid_simulation(hybrid_state())
    simulation.run(3)
    snapshot = updater.state_dict(simulation.state, simulation.conditions)
    conditions = SimulationContext(target_temp=300.0).resolve(step=0, time=0.0)
    _, fresh_sampler = spin_sampler(
        LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0), seed=23
    )
    fresh_updater = MonteCarloUpdater(fresh_sampler, interval=3, attempts=2)

    with pytest.raises(ValueError, match="incompatible fields"):
        fresh_updater.load_state_dict(
            snapshot["sampler"], simulation.state.copy(), conditions
        )
    with pytest.raises(ValueError, match="unsupported version"):
        fresh_updater.load_state_dict(
            dict(snapshot, version=999), simulation.state.copy(), conditions
        )


def test_rejected_spin_trial_consumes_attempt_without_committing_model_history(mock_state):
    """A full-energy trial visits a displaced spin but the MD history excludes it."""
    from pydyn.dynamics import TSPINNVE
    from pydyn.mc.random import AttemptRandomStream

    class HistoryModel(LandauHeisenbergForceModel):
        delta_energy = None  # Use the supported full-energy path.

        def __init__(self):
            super().__init__(a=1.0, b=0.0, J=0.0)
            self.evaluations = []
            self.history = []

        def compute(self, state, context, properties=None):
            self.evaluations.append(state.spin.spins.copy())
            super().compute(state, context, properties)

        def after_step(self, sim, candidate):
            self.history.append((candidate.step, sim.state.spin.spins.copy()))

    attempts = []

    class RecordedStream(AttemptRandomStream):
        def generator(self, attempt_index):
            rng = super().generator(attempt_index)
            attempts.append((attempt_index, rng))
            return rng

    # Start at the onsite minimum. The seeded uphill proposal is rejected at 300 K.
    initial = cp.zeros_like(mock_state.local.r)
    mock_state.register_extension(CanonicalSpinExtension(spins=initial, inertias=1.))
    model = HistoryModel()
    evaluator = ForceEvaluator.from_model(model)
    move = CartesianSpinMove(.25)
    sampler = MetropolisSampler([move], ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
                                CanonicalTarget(), random_stream=RecordedStream(42))
    sim = Simulation(mock_state, SimulationContext(target_temp=300.), .001, [],
                     TSPINNVE(evaluator), hooks=[model],
                     updaters=[MonteCarloUpdater(sampler, interval=1, attempts=1)])
    sim.step()

    expected = np.random.default_rng(np.random.SeedSequence([42, 0]))
    expected.choice(1, p=[1.])  # Move selection, site, displacement, acceptance.
    site = expected.choice(np.arange(mock_state.local.n_owned))
    proposal = initial.copy()
    proposal[site] = cp.asarray(move.width * expected.normal(size=3))
    expected.uniform()
    cp.testing.assert_array_equal(model.evaluations[-1], proposal)
    assert sampler.statistics[move.name].rejected == sampler.attempt_count == 1
    assert attempts[0][1].bit_generator.state == expected.bit_generator.state
    assert sampler.current_energy == 0.
    cp.testing.assert_array_equal(mock_state.spin.spins, initial)
    (step, committed), = model.history
    assert step == 1
    cp.testing.assert_array_equal(committed, initial)

    sim.step()
    assert [index for index, _ in attempts] == [0, 1]
    assert sampler.attempt_count == 2
