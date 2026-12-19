"""Public MD commit, output and recovery boundaries across execution modes."""

import cupy as cp
import pytest

from pydyn import SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.dynamics.ensembles.optimized_verlet import OptimizedVelocityVerlet
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.schedules import LinearRamp
from tests.test_force_cache import CountingForceModel


def assert_locked(sim, path):
    for operation in (sim.step, lambda: sim.run(1), sim.prepare,
                      lambda: sim.prepare(False), lambda: sim.save_checkpoint(path)):
        with pytest.raises(RuntimeError):
            operation()


class ErrorRecorder:
    def __init__(self, errors, *, fail=False):
        self.errors = errors
        self.fail = fail

    def on_error(self, sim, error):
        self.errors.append((error, sim.step_count, sim.time))
        if self.fail:
            raise OSError("unable to write error log")


@pytest.mark.parametrize("hooks", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_partial_force_failure(mock_state_with_momentum, tmp_path, hooks, prepared):
    """An inference error after the drift must stop even a hook-free run."""
    failure = RuntimeError("force inference failed")
    initial = mock_state_with_momentum.local.r.copy()

    class Provider(CountingForceModel):
        def compute(self, state, context, properties=None):
            if not cp.array_equal(state.local.r, initial):
                raise failure
            super().compute(state, context, properties)

    errors, observed = [], []
    handlers = [ErrorRecorder(errors, fail=True), ErrorRecorder(errors)] if hooks else []
    sim = Simulation(mock_state_with_momentum, SimulationContext(), .001, [],
                     VelocityVerlet(ForceEvaluator.from_model(Provider())), hooks=handlers)
    path = tmp_path / "checkpoint.npz"
    sim.checkpoint_every(1, path)
    sim.attach(lambda s: observed.append(s.step_count))
    if prepared:
        sim.prepare()
    with pytest.raises(RuntimeError, match="force inference") as raised:
        sim.run(2)
    assert raised.value is failure
    assert not cp.array_equal(sim.state.local.r, initial)
    assert (sim.step_count, sim.time) == (0, 0.)
    assert_locked(sim, path)
    assert not observed and not path.exists()
    assert errors == ([(failure, 0, 0.)] * 2 if hooks else [])


@pytest.mark.parametrize("hooks", [False, True])
def test_observer_failure_locks_completed_step(mock_state_with_momentum, tmp_path, hooks):
    """An unavailable output directory interrupts output before the scheduled save."""
    errors, observed = [], []
    path = tmp_path / "checkpoint.npz"
    sim = Simulation(mock_state_with_momentum, SimulationContext(), .001, [],
                     VelocityVerlet(ForceEvaluator.from_model(CountingForceModel())),
                     hooks=[ErrorRecorder(errors)] if hooks else [])
    sim.checkpoint_every(2, path)
    sim.attach(lambda s: (tmp_path / "missing" / "log").write_text(str(s.time)), interval=2)
    sim.attach(lambda s: observed.append(s.step_count), interval=2)
    sim.step()
    with pytest.raises(FileNotFoundError) as raised:
        sim.step()
    assert (sim.step_count, sim.time) == (2, .002)
    assert_locked(sim, path)
    assert not observed and not path.exists()
    assert errors == ([(raised.value, 2, .002)] if hooks else [])


def test_deferred_provider_failure_before_save(mock_state_with_momentum, tmp_path):
    """Optimized Verlet flushes deferred force checks on a save boundary."""
    class Provider(CountingForceModel):
        def end_batch(self):
            raise ValueError("provider batch validation failed")

    path = tmp_path / "checkpoint.npz"
    sim = Simulation(mock_state_with_momentum, SimulationContext(), .001, [],
                     OptimizedVelocityVerlet(ForceEvaluator.from_model(Provider())))
    sim.checkpoint_every(2, path)
    with pytest.raises(ValueError, match="batch validation"):
        sim.run(3)
    assert (sim.step_count, sim.time) == (2, .002)
    assert_locked(sim, path)
    assert not path.exists()


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("failure_at", [None, "update", "history"])
def test_candidate_clocks_and_commit_order(mock_state_with_momentum, tmp_path, prepared, failure_at):
    """A scheduled thermostat and two history hooks share one proposed end clock."""
    from pydyn.dynamics import NVTBerendsen, StepCandidate

    events, errors, proposals = [], [], []
    problem = OverflowError("history capacity exhausted")

    class Updater:
        def initialize(self, state, conditions):
            events.append(("init", sim.step_count))

        def update(self, state, candidate):
            assert isinstance(candidate, StepCandidate)
            proposals.append(candidate)
            events.append(("update", sim.step_count))
            assert candidate.conditions is sim.conditions
            assert candidate.conditions_clock == (sim.step_count, sim.time)
            assert (candidate.step, candidate.time) == (sim.step_count + 1, sim.time + sim.dt)
            if candidate.step == 2 and failure_at == "update":
                raise problem
            return ()

    class History:
        def __init__(self, name):
            self.name = name

        def after_step(self, sim, candidate):
            assert proposals[-1] is candidate
            assert candidate.conditions_clock == (sim.step_count, sim.time)
            events.append((self.name, sim.step_count))
            if candidate.step == 2 and failure_at == self.name:
                raise problem

        def on_output(self, sim):
            events.append(("output", sim.step_count))

    path = tmp_path / "checkpoint.npz"
    sim = Simulation(mock_state_with_momentum, SimulationContext(target_temp=LinearRamp(300, 303, 0, .003)),
                     .001, [], NVTBerendsen(.1, ForceEvaluator.from_model(CountingForceModel())),
                     updaters=[Updater()], hooks=[History("first"), History("history"), ErrorRecorder(errors)])
    sim.attach(lambda s: events.append(("observe", s.step_count)))
    if prepared:
        sim.prepare()
    sim.step()
    assert events == [("init", 0), ("update", 0), ("first", 0), ("history", 0),
                      ("output", 1), ("output", 1), ("observe", 1)]
    events.clear()
    if failure_at is None:
        sim.run(1)
        assert events == [("update", 1), ("first", 1), ("history", 1),
                          ("output", 2), ("output", 2), ("observe", 2)]
        assert (sim.step_count, sim.time) == (2, .002)
        assert not errors
    else:
        sim.checkpoint_every(2, path)
        with pytest.raises(OverflowError) as raised:
            sim.run(2)
        assert raised.value is problem
        assert events == ([("update", 1)] if failure_at == "update"
                          else [("update", 1), ("first", 1), ("history", 1)])
        assert (sim.step_count, sim.time) == (1, .001)
        assert_locked(sim, path)
        assert not path.exists() and errors == [(problem, 1, .001)]
    assert [p.conditions.target_temp for p in proposals] == pytest.approx([300, 301])
    assert [p.conditions_clock for p in proposals] == [(0, 0.), (1, .001)]


def test_old_commit_signature_rejected_before_initializer(mock_state):
    """A pre-migration hook can be corrected before any startup writes."""
    initialized = []

    class Initializer:
        def initialize(self, state, conditions):
            initialized.append(conditions)

    class OldHook:
        def after_step(self, sim):
            pass

    sim = Simulation(mock_state, SimulationContext(), .001, [Initializer()],
                     VelocityVerlet(ForceEvaluator.from_model(CountingForceModel())), hooks=[OldHook()])
    with pytest.raises(TypeError, match="after_step.*StepCandidate"):
        sim.step()
    assert not initialized
    sim.hooks.clear()
    sim.step()
    assert len(initialized) == 1 and sim.step_count == 1
